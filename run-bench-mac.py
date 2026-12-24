#!/usr/bin/env python3
"""Run a user-supplied scenario.jsonl benchmark track directly under WinMac on macOS.

Standalone wrapper that uses WinMac's existing WINMAC_MODS_DIR loader to load
a user-supplied benchmark mod DLL in-memory without modifying game files or saves,
tracks scenario.jsonl wall-clock phase timestamps live, stops the process
group cleanly when the track finishes, and scores WinMac's Metal log via
score-bench-log.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCORER = HERE / "score-bench-log.py"
VISUAL_BRIDGE_BUILDER = HERE / "build-visual-bridge.py"
DEFAULT_LOG_ROOT = HERE / "runs"

TRACK_ALIASES: dict[str, str] = {
    "downtown": "zones/vice-city-downtown-1.toml",
    "abismo": "zones/abismo-key-road.toml",
    "coast": "zones/atlantic-coast.toml",
    "port": "zones/port-gellhorn-road.toml",
    "house": "zones/jason-house.toml",
    "emerald": "zones/emerald-spring.toml",
    "fast-drive": "zones/fast-drive.toml",
    "reference": "virage-reference.toml",
}

FLIGHT_WEATHER: dict[str, int] = {
    "sunny": 0x614A1F91,
    "overcast": 0xBB898D2D,
    "fog": 0xD61BDE01,
}

PATH_COLUMNS = "seconds,x,y,z,pitch_deg,yaw_deg"
GPU_MEM_LIMIT_BYTES = 3_000_000_000
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
GPU_FAULT_RE = re.compile(
    r"kIOGPUCommandBufferCallbackErrorHang"
    r"|MTL4CommandQueueErrorDomain"
    r"|\bgpu_errors=[1-9]\d*"
    r"|unhandled exception 0xc0000005"
    r"|\b(?:SIGSEGV|SIGABRT|SIGBUS)\b|panicked at"
    r"|MTLCommandBufferStatusError|command buffer failed|GPU hang|faulted.*iogpu|iogpu=[1-9]"
)


def mac_to_wine_z(path: Path) -> str:
    return "Z:" + str(path.resolve()).replace("/", "\\")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass
class PassSpec:
    zone: str
    name: str
    motion: str
    seconds: int
    start: list[float]
    end: list[float]
    waypoints: list[list[float]] = field(default_factory=list)
    step_ms: int = 50
    hour: int = 12
    hour_after_half: int | None = None
    hour_changes: list[tuple[float, int]] = field(default_factory=list)
    weather: str = "sunny"
    weather_after_half: str = ""
    path_samples: list[list[float]] | None = None
    pedestrian_density: float | None = None
    vehicle_density: float | None = None
    env: dict[str, str] = field(default_factory=dict)


def resolve_bench_layout(
    virage_dir: Path | None,
    mods_dir: Path | None,
    tracks_dir: Path | None,
) -> tuple[Path, Path]:
    dll_candidates: list[Path] = []
    if mods_dir is not None:
        dll_candidates.append(mods_dir / "virage.dll")
    elif virage_dir is not None:
        dll_candidates.extend([
            virage_dir / "tools" / "virage.dll",
            virage_dir / "mods" / "virage.dll",
            virage_dir / "virage.dll",
        ])
        if virage_dir.is_dir():
            dll_candidates.extend(sorted(virage_dir.glob("*/tools/virage.dll")))
            dll_candidates.extend(sorted(virage_dir.glob("*/mods/virage.dll")))
            dll_candidates.extend(sorted(virage_dir.glob("*/virage.dll")))
    else:
        dll_candidates.append(HERE / "mods" / "virage.dll")
        upstream = HERE / "upstream"
        if upstream.is_dir():
            dll_candidates.extend(sorted(upstream.glob("**/virage.dll")))

    dll_path = next((p.resolve() for p in dll_candidates if p.is_file()), None)
    if dll_path is None:
        raise FileNotFoundError(
            "Could not locate tools/virage.dll. Unzip the VIrage release archive and pass "
            "--bench-dir /path/to/virage-vX.Y.Z-win-x64 (or set BENCH_DIR), or pass --mods-dir /path/to/dir."
        )

    track_candidates: list[Path] = []
    if tracks_dir is not None:
        track_candidates.append(tracks_dir)
    elif virage_dir is not None:
        track_candidates.append(virage_dir / "tracks")
        if virage_dir.is_dir():
            track_candidates.extend(sorted(virage_dir.glob("*/tracks")))
    else:
        upstream = HERE / "upstream"
        if upstream.is_dir():
            track_candidates.extend(sorted(upstream.glob("*/tracks")))
            track_candidates.extend(sorted(upstream.glob("*/*/tracks")))

    resolved_tracks = next((p.resolve() for p in track_candidates if p.is_dir()), None)
    if resolved_tracks is None:
        raise FileNotFoundError(
            "Could not locate tracks/ directory. Unzip the VIrage release archive and pass "
            "--bench-dir /path/to/virage-vX.Y.Z-win-x64 (or set BENCH_DIR), or pass --tracks-dir /path/to/tracks."
        )
    return dll_path, resolved_tracks


def resolve_mods_dir(dll_path: Path, run_dir: Path, create: bool) -> Path:
    parent = dll_path.parent.resolve()
    dlls = [p for p in parent.iterdir() if p.is_file() and p.suffix.lower() == ".dll"]
    if len(dlls) == 1 and dlls[0].name.lower() == "virage.dll":
        return parent
    staged = (run_dir / "_mod").resolve()
    if create:
        staged.mkdir(parents=True, exist_ok=True)
        link = staged / "virage.dll"
        if link.is_symlink() or link.exists():
            if not (link.is_symlink() and link.resolve() == dll_path.resolve()):
                link.unlink()
        if not link.exists():
            link.symlink_to(dll_path.resolve())
    return staged


def resolve_track_path(spec: str, tracks_dir: Path) -> Path:
    if spec in TRACK_ALIASES:
        return tracks_dir / TRACK_ALIASES[spec]
    p = Path(spec)
    if p.is_file():
        return p.resolve()
    cand = tracks_dir / spec
    if cand.is_file():
        return cand.resolve()
    if not spec.endswith(".toml"):
        cand2 = tracks_dir / "zones" / f"{spec}.toml"
        if cand2.is_file():
            return cand2.resolve()
    raise FileNotFoundError(f"Track not found: {spec}")


def load_track(
    path: Path,
    tracks_dir: Path,
    override: dict[str, Any] | None = None,
    stack: tuple[Path, ...] = (),
) -> list[PassSpec]:
    path = path.resolve()
    if path in stack:
        raise ValueError(f"Cyclic track include: {' -> '.join(p.name for p in (*stack, path))}")
    data = tomllib.loads(path.read_bytes().decode("utf-8"))
    ov = dict(override or {})

    if "include" in data:
        merged_ov = dict(data.get("override") or {})
        merged_ov.update(ov)
        shared_env = {str(k): str(v) for k, v in (data.get("environment") or {}).items()}
        out: list[PassSpec] = []
        for inc in data["include"]:
            rel = inc["track"]
            inc_path = (path.parent / rel).resolve()
            if not inc_path.is_file() and not rel.endswith(".toml"):
                inc_path = (path.parent / f"{rel}.toml").resolve()
            if not inc_path.is_file():
                inc_path = (tracks_dir / (rel if rel.endswith(".toml") else f"{rel}.toml")).resolve()
            subset = set(inc.get("passes") or [])
            sub = load_track(inc_path, tracks_dir, merged_ov, (*stack, path))
            for ps in sub:
                if subset and ps.name not in subset:
                    continue
                for k, v in shared_env.items():
                    ps.env.setdefault(k, v)
                out.append(ps)
        return out

    route = data.get("route") or {}
    motion = str(ov.get("motion", route.get("motion", "camera")))
    if motion in ("actor", "position", "smooth"):
        motion = "camera"
    step_ms = int(ov.get("step_ms", route.get("step_ms", 50)))
    track_env = {str(k): str(v) for k, v in (data.get("environment") or {}).items()}

    path_samples: list[list[float]] | None = None
    path_seconds: float | None = None
    if "path" in data:
        samples = data["path"]["samples"]
        path_samples = [[float(x) for x in row] for row in samples]
        path_seconds = path_samples[-1][0] - path_samples[0][0]
        start = path_samples[0][1:4]
        end = path_samples[-1][1:4]
        waypoints: list[list[float]] = []
        route_len = sum(math.dist(a[1:4], b[1:4]) for a, b in zip(path_samples, path_samples[1:]))
    else:
        start = [float(x) for x in route["start"]]
        end = [float(x) for x in route["end"]]
        waypoints = [[float(x) for x in wp] for wp in (route.get("waypoints") or [])]
        pts = [start, *waypoints, end]
        route_len = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))

    passes_raw = data.get("passes") or []
    out = []
    for raw in passes_raw:
        p = dict(raw)
        name = str(p.get("name", "pass"))
        if "seconds" in p:
            seconds = int(round(float(p["seconds"])))
        elif path_seconds is not None:
            seconds = int(round(path_seconds))
        elif "speed_mps" in p:
            seconds = max(1, int(round(route_len / float(p["speed_mps"]))))
        else:
            raise ValueError(f"{path.name}/{name}: missing seconds, speed_mps, or [path]")

        hour = int(ov.get("hour", p.get("hour", 12)))
        hour_after_half = ov.get("hour_after_half", p.get("hour_after_half"))
        if hour_after_half is not None:
            hour_after_half = int(hour_after_half)
        hour_changes = [
            (float(at), int(h)) for at, h in (p.get("hour_changes") or [])
        ]
        weather = str(ov.get("weather", p.get("weather", "sunny")))
        weather_after_half = str(ov.get("weather_after_half", p.get("weather_after_half", "")))

        out.append(PassSpec(
            zone=path.stem,
            name=name,
            motion=motion,
            seconds=seconds,
            start=start,
            end=end,
            waypoints=waypoints,
            step_ms=step_ms,
            hour=hour,
            hour_after_half=hour_after_half,
            hour_changes=hour_changes,
            weather=weather,
            weather_after_half=weather_after_half,
            path_samples=path_samples,
            pedestrian_density=float(p["pedestrian_density"]) if "pedestrian_density" in p else None,
            vehicle_density=float(p["vehicle_density"]) if "vehicle_density" in p else None,
            env=dict(track_env),
        ))
    return out


def format_path_csv(samples: list[list[float]]) -> bytes:
    rows = [PATH_COLUMNS, *(",".join(map(repr, s)) for s in samples)]
    return ("\n".join(rows) + "\n").encode("utf-8")


def build_benchmark_env(
    passes: list[PassSpec],
    game: Path,
    mods_dir: Path,
    run_dir: Path,
    startup_timeout: int,
    write_paths: bool,
) -> dict[str, str]:
    env: dict[str, str] = {}
    env["WINMAC_MODS_DIR"] = mac_to_wine_z(mods_dir)
    env["WINMAC_KEYS"] = ""
    env["VIRAGE_FLIGHT"] = "1"
    env["BENCHMARK_BOOT_FALLBACK"] = "1"
    env["BENCHMARK_CAMERA_ONLY"] = "1"
    env["BENCHMARK_PASS_COUNT"] = str(len(passes))
    env["BENCHMARK_SCENARIO_STARTUP_TIMEOUT"] = str(startup_timeout)
    env["BENCHMARK_RUN_DIR"] = mac_to_wine_z(run_dir)
    env["BENCHMARK_METRICS_DIR"] = mac_to_wine_z(run_dir / "metrics")
    env["BENCHMARK_GAME_EXE"] = mac_to_wine_z(game)
    env["BENCHMARK_FRAME_FILE"] = mac_to_wine_z(run_dir / "presents.csv")

    for idx, ps in enumerate(passes, start=1):
        p = f"BENCHMARK_P{idx}_"
        env[p + "SCENARIO_SECONDS"] = str(ps.seconds)
        env[p + "FLIGHT_START"] = " ".join(map(str, ps.start))
        env[p + "FLIGHT_END"] = " ".join(map(str, ps.end))
        env[p + "FLIGHT_TRACE"] = "0"
        env[p + "FLIGHT_STATIONARY"] = "0"
        env[p + "FLIGHT_FROM_SPAWN"] = "0"
        env[p + "FLIGHT_INPUT"] = "0"
        env[p + "FLIGHT_INPUT_REPOSITION"] = "0"
        env[p + "FLIGHT_SMOOTH"] = "1" if ps.motion in ("smooth", "camera") else "0"
        env[p + "FLIGHT_ACTOR"] = "0"
        env[p + "FLIGHT_CAMERA"] = "1" if ps.motion == "camera" else "0"
        env[p + "FLIGHT_HOUR"] = str(ps.hour)
        env[p + "FLIGHT_HOUR_AFTER_HALF"] = str(ps.hour if ps.hour_after_half is None else ps.hour_after_half)
        env[p + "FLIGHT_WEATHER"] = str(FLIGHT_WEATHER.get(ps.weather, 0))
        env[p + "FLIGHT_WEATHER_AFTER_HALF"] = str(FLIGHT_WEATHER.get(ps.weather_after_half, 0))
        env[p + "FLIGHT_STEP_MS"] = str(ps.step_ms)
        if ps.hour_changes:
            env[p + "FLIGHT_HOUR_CHANGES"] = ";".join(
                f"{round(at * 1000)}:{h}" for at, h in ps.hour_changes
            )
        if ps.waypoints:
            env[p + "FLIGHT_VIA"] = ";".join(
                " ".join(map(str, wp)) for wp in ps.waypoints
            )
        if ps.path_samples is not None:
            path_file = run_dir / f"p{idx}-path.csv"
            if write_paths:
                path_file.write_bytes(format_path_csv(ps.path_samples))
            env[p + "FLIGHT_PATH"] = mac_to_wine_z(path_file)
        if ps.pedestrian_density is not None:
            env[p + "FLIGHT_PEDESTRIAN_DENSITY"] = str(round(ps.pedestrian_density * 1000))
        if ps.vehicle_density is not None:
            env[p + "FLIGHT_VEHICLE_DENSITY"] = str(round(ps.vehicle_density * 1000))
        for k, v in ps.env.items():
            env.setdefault(k, v)
    return env


def git_short_head(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def check_gpu_memory() -> int | None:
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator", "-w0"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    m = re.search(r'"In use system memory"=([0-9]+)', out)
    return int(m.group(1)) if m else None


CHROMIUM_GPU_APPS: tuple[tuple[str, str], ...] = (
    ("Google Chrome", "Google Chrome Helper"),
    ("Arc", "Arc Helper"),
    ("Brave", "Brave Browser Helper"),
    ("Microsoft Edge", "Microsoft Edge Helper"),
    ("Chromium", "Chromium Helper"),
    ("Opera", "Opera Helper"),
    ("Vivaldi", "Vivaldi Helper"),
)


def detect_chromium_gpu_helpers(ps_output: str | None = None) -> list[str]:
    if ps_output is None:
        try:
            ps_output = subprocess.check_output(
                ["ps", "-axo", "command="],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return []
    found: list[str] = []
    for line in ps_output.splitlines():
        if "--type=gpu-process" not in line:
            continue
        for label, token in CHROMIUM_GPU_APPS:
            if token in line and label not in found:
                found.append(label)
    return found


def get_host_ram_bytes() -> int | None:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return int(out) if out else None
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


def wait_for_gpu_memory(timeout_s: float = 45.0) -> int | None:
    deadline = time.monotonic() + timeout_s
    last = check_gpu_memory()
    while last is not None and last >= GPU_MEM_LIMIT_BYTES and time.monotonic() < deadline:
        time.sleep(1.0)
        last = check_gpu_memory()
    return last


def is_arm64_macho(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        out = subprocess.check_output(
            ["file", "-bL", str(path)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    first_line = out.splitlines()[0] if out else ""
    return "arm64" in first_line


def find_arm64_msc_lib(
    caller_value: str | None = None,
    repo: Path | None = None,
) -> Path | None:
    candidates: list[Path] = []
    if caller_value:
        candidates.append(Path(caller_value))
    if repo is not None:
        candidates.append(repo / "target/wine-arm64/lib/external/libmetalirconverter.dylib")
        candidates.append(
            repo / "target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
        )
    candidates.append(Path("/usr/local/lib/libmetalirconverter.dylib"))
    crossover_rel = (
        "lib/apple_gptk/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
    )
    candidates.append(Path("/Applications/CrossOver.app/Contents/SharedSupport/CrossOver") / crossover_rel)
    candidates.append(
        Path("/Applications/CrossOver Preview.app/Contents/SharedSupport/CrossOver") / crossover_rel
    )
    home = os.environ.get("HOME")
    if home:
        candidates.append(
            Path(home) / "Applications/CrossOver.app/Contents/SharedSupport/CrossOver" / crossover_rel
        )
        candidates.append(
            Path(home) / "Applications/CrossOver Preview.app/Contents/SharedSupport/CrossOver" / crossover_rel
        )
    for cand in candidates:
        if is_arm64_macho(cand):
            return cand
    return None


def has_populated_metal_cache(cache_dir: Path | None) -> bool:
    if cache_dir is None or not cache_dir.is_dir():
        return False
    has_metallib = any(cache_dir.rglob("*.metallib"))
    if not has_metallib:
        return False
    metal_cache_files = 0
    for entry in cache_dir.glob("metal-cache-*"):
        if entry.is_dir():
            for child in entry.iterdir():
                if child.is_file():
                    metal_cache_files += 1
                    if metal_cache_files >= 2:
                        return True
    return False


def seed_pipelines_if_needed(cache_dir: Path, seed_path: Path) -> bool:
    dest = cache_dir / "pipelines"
    if dest.is_dir() and any(dest.iterdir()):
        return False
    src = seed_path / "pipelines" if (seed_path / "pipelines").is_dir() else seed_path
    if not src.is_dir() or not any(src.iterdir()):
        print(
            f"[bench-mac] warning: --seed-pipelines path has no pipelines content: {seed_path}",
            file=sys.stderr,
        )
        return False
    cache_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    print(f"[bench-mac] seeded pipelines: {src} -> {dest}", file=sys.stderr)
    return True


def cache_shader_dirs(cache_dir: Path | None) -> list[str]:
    if cache_dir is None:
        return []
    shaders = cache_dir / "shaders"
    if not shaders.is_dir():
        return []
    return sorted(p.name for p in shaders.iterdir() if p.is_dir())


def marker_path_for(cache_dir: Path | None, log_root: Path) -> Path:
    if cache_dir is not None:
        return cache_dir / ".bench-warm.json"
    return log_root / ".bench-warm-default.json"


def build_warm_key(
    track_path: Path,
    console: str,
    rays: str,
    winmac_metal4: str,
    runtime: str,
    repo_sha: str,
    shader_dirs: list[str],
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "track_path": str(track_path.resolve()),
        "console": console,
        "rays": rays,
        "winmac_metal4": winmac_metal4,
        "runtime": runtime,
        "repo_sha": repo_sha,
        "shader_dirs": shader_dirs,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return digest, payload


def load_warm_markers(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_warm_markers(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_offline_prewarm(
    repro: Path,
    repo: Path,
    game: Path,
    run_dir: Path,
    cache_dir: Path,
    base_env: dict[str, str],
) -> bool:
    cache_dir.mkdir(parents=True, exist_ok=True)
    msc_lib = find_arm64_msc_lib(
        base_env.get("WINMAC_MSC_LIB") or os.environ.get("WINMAC_MSC_LIB"),
        repo=repo,
    )
    if msc_lib is None:
        print(
            "[bench-mac] error: no arm64-capable libmetalirconverter.dylib found for offline prewarm",
            file=sys.stderr,
        )
        return False

    strip_keys = {
        "WINMAC_MODS_DIR",
        "VIRAGE_FLIGHT",
        "WINMAC_KEYS",
    }
    for mode in ("only", "recent"):
        pre_env = os.environ.copy()
        for k, v in base_env.items():
            if k in strip_keys or k.startswith("BENCHMARK_"):
                continue
            pre_env[k] = v
        for k in list(pre_env):
            if k in strip_keys or k.startswith("BENCHMARK_"):
                pre_env.pop(k, None)
        pre_env["WINMAC_CACHE_DIR"] = str(cache_dir)
        pre_env["WINMAC_MSC_LIB"] = str(msc_lib)
        pre_env["WINMAC_PREWARM"] = mode
        pre_env["WINMAC_PREWARM_WINDOW"] = "0"
        log_file = run_dir / f"prewarm-{mode}.log"
        print(
            f"[bench-mac] offline prewarm mode={mode} msc={msc_lib} cache={cache_dir}",
            file=sys.stderr,
            flush=True,
        )
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                ["bash", str(repro), str(game)],
                cwd=str(repo),
                env=pre_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if proc.returncode != 0:
            print(
                f"[bench-mac] error: offline prewarm mode={mode} failed (rc={proc.returncode}); see {log_file}",
                file=sys.stderr,
            )
            try:
                tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                for line in tail:
                    print(f"  {line}", file=sys.stderr)
            except OSError:
                pass
            return False

    if not any(cache_dir.rglob("*.metallib")):
        print(
            f"[bench-mac] error: offline prewarm produced no .metallib under {cache_dir}",
            file=sys.stderr,
        )
        return False
    return True


def run_scorer_json(run_dir: Path) -> dict[str, Any] | None:
    if not SCORER.is_file():
        return None
    try:
        out = subprocess.check_output(
            [sys.executable, str(SCORER), "--json", str(run_dir)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(out)
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError):
        return None


def archive_run_artifacts(run_dir: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "winmac.log",
        "scenario.jsonl",
        "phase-markers.json",
        "presents.csv",
        "metrics",
        "run-meta.json",
        "visual-shots",
    ]
    for name in names:
        src = run_dir / name
        if src.exists():
            shutil.move(str(src), str(dest_dir / name))
    for path_csv in run_dir.glob("p*-path.csv"):
        shutil.move(str(path_csv), str(dest_dir / path_csv.name))


def stop_process_group(proc: subprocess.Popen[Any], grace_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


def cleanup_wine_prefix(proc_env: dict[str, str], pass_label: str, game_name: str) -> None:
    wine_bin = proc_env.get("WINE")
    if wine_bin:
        wineserver = Path(wine_bin).parent / "wineserver"
        if wineserver.is_file():
            try:
                subprocess.run(
                    [str(wineserver), "-k"],
                    env=proc_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10.0,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError):
                pass
    time.sleep(1.0)
    game_needle = game_name.lower()
    if not game_needle:
        return
    try:
        ps_out = subprocess.check_output(
            ["ps", "-Ao", "pid=,comm=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        my_pid = os.getpid()
        survivors: list[int] = []
        for line in ps_out.splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if pid == my_pid:
                continue
            comm, cmdline = parts[1].lower(), parts[2]
            if any(x in comm for x in ("ssh", "bash", "zsh", "python", "sh")):
                continue
            cmdline_l = cmdline.lower()
            if game_needle in cmdline_l and "winmac" in cmdline_l:
                survivors.append(pid)
        for pid in survivors:
            print(
                f"[bench-mac] [{pass_label}] killing surviving game pid={pid}",
                file=sys.stderr,
                flush=True,
            )
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    except (subprocess.CalledProcessError, OSError):
        pass


def find_game_window_id() -> str | None:
    swift_code = (
        "import CoreGraphics\n"
        "let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []\n"
        "var bestId: Int = -1; var bestArea: Double = 0\n"
        "for w in list {\n"
        "  let owner = (w[kCGWindowOwnerName as String] as? String ?? \"\").lowercased()\n"
        "  if owner.contains(\"wine\") || owner.contains(\"winmac\") || owner.contains(\"game\") {\n"
        "    if let b = w[kCGWindowBounds as String] as? [String: Any],\n"
        "       let ww = b[\"Width\"] as? Double, let hh = b[\"Height\"] as? Double,\n"
        "       let wid = w[kCGWindowNumber as String] as? Int, ww >= 320, hh >= 200 {\n"
        "      let area = ww * hh\n"
        "      if area > bestArea { bestArea = area; bestId = wid }\n"
        "    }\n"
        "  }\n"
        "}\n"
        "if bestId > 0 { print(bestId) }\n"
    )
    try:
        out = subprocess.check_output(
            ["swift", "-e", swift_code],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        ).strip()
        return out if out.isdigit() else None
    except (subprocess.SubprocessError, OSError):
        return None


def capture_window_screencapture(out_png: Path) -> bool:
    tmp_png = out_png.with_suffix(".png.tmp")
    wid = find_game_window_id()
    cmds = []
    if wid:
        cmds.append(["screencapture", "-l", wid, "-x", "-o", str(tmp_png)])
    cmds.append(["screencapture", "-x", "-o", str(tmp_png)])
    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0, check=False)
            if proc.returncode == 0 and tmp_png.is_file() and tmp_png.stat().st_size > 0:
                os.replace(tmp_png, out_png)
                return True
        except (subprocess.SubprocessError, OSError):
            pass
    try:
        tmp_png.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def visual_bridge_dir_name(runtime: str, extra_env: dict[str, str]) -> tuple[str, str, bool]:
    arch = "arm64" if runtime in ("arm64-crossarch", "arm64-fex") else "x86_64"
    fsr4 = str(extra_env.get("WINMAC_FSR4", os.environ.get("WINMAC_FSR4", "0"))) in ("1", "412")
    if arch == "arm64":
        name = "metal-arm64-fsr4-visual" if fsr4 else "metal-arm64-visual"
    else:
        name = "metal-fsr4-visual" if fsr4 else "metal-visual"
    return name, arch, fsr4


def ensure_visual_bridge(repo: Path, runtime: str, extra_env: dict[str, str]) -> str | None:
    if not VISUAL_BRIDGE_BUILDER.is_file():
        return None
    name, arch, fsr4 = visual_bridge_dir_name(runtime, extra_env)
    cmd = [
        sys.executable,
        str(VISUAL_BRIDGE_BUILDER),
        "--repo", str(repo),
        "--out", str(repo / "target" / name),
        "--arch", arch,
    ]
    if fsr4:
        cmd.append("--fsr4")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        return None
    return name


def execute_single_pass(
    repro: Path,
    repo: Path,
    game: Path,
    mods_dir: Path,
    passes: list[PassSpec],
    pass_dir: Path,
    extra_env: dict[str, str],
    meta_template: dict[str, Any],
    startup_timeout: int,
    pass_timeout: int,
    pass_label: str,
    abort_on_gpu_error: bool = True,
    stall_timeout: int = 75,
    max_live_gpu_bytes: int | None = None,
    visual_shots: bool = False,
    visual_capture: str = "auto",
    visual_burst: int = 1,
    visual_burst_stride: int = 4,
    visual_bridge_dir: str | None = None,
) -> tuple[bool, bool]:
    pass_dir.mkdir(parents=True, exist_ok=True)
    (pass_dir / "metrics").mkdir(exist_ok=True)
    bench_env = build_benchmark_env(
        passes=passes,
        game=game,
        mods_dir=mods_dir,
        run_dir=pass_dir,
        startup_timeout=startup_timeout,
        write_paths=True,
    )
    combined_overrides = dict(bench_env)
    combined_overrides.update(extra_env)

    shots_dir: Path | None = None
    trigger_path: Path | None = None
    use_metal_shots = False
    if visual_shots:
        shots_dir = pass_dir / "visual-shots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        trigger_path = shots_dir / ".trigger"
        try:
            trigger_path.unlink(missing_ok=True)
        except OSError:
            pass
        if visual_capture in ("auto", "metal") and visual_bridge_dir:
            use_metal_shots = True
            combined_overrides.setdefault("BRIDGE_DIR", visual_bridge_dir)
            combined_overrides["WINMAC_VISUAL_SHOT_DIR"] = str(shots_dir)
            combined_overrides["WINMAC_VISUAL_SHOT_TRIGGER"] = str(trigger_path)

    pass_meta = dict(meta_template)
    pass_meta["run_dir"] = str(pass_dir)
    pass_meta["pass_label"] = pass_label
    pass_meta["env_overrides"] = combined_overrides
    (pass_dir / "run-meta.json").write_text(json.dumps(pass_meta, indent=2) + "\n", encoding="utf-8")

    proc_env = os.environ.copy()
    proc_env.update(combined_overrides)
    log_path = pass_dir / "winmac.log"
    scen_path = pass_dir / "scenario.jsonl"
    markers_path = pass_dir / "phase-markers.json"

    total_measured_s = sum(p.seconds for p in passes)
    markers: list[dict[str, Any]] = []
    seen_offset = 0
    log_offset = 0
    finished = False
    had_error = False
    flight_started = False
    abort_reason: str | None = None
    start_mono = time.monotonic()
    last_log_mono = start_mono
    last_log_poll = 0.0
    last_gpu_poll = 0.0
    hard_deadline = start_mono + startup_timeout + total_measured_s + len(passes) * pass_timeout

    cur_pass_idx = 0
    scheduled_shots: list[dict[str, Any]] = []
    pending_metal_shots: list[dict[str, Any]] = []
    completed_shots: list[dict[str, Any]] = []
    shot_timeout_s = max(2.5, 1.5 + visual_burst * 0.8)

    def expected_shot_files(label: str) -> list[Path]:
        assert shots_dir is not None
        if visual_burst <= 1:
            return [shots_dir / f"{label}.png"]
        return [shots_dir / f"{label}-b{i}.png" for i in range(visual_burst)]

    def schedule_shot(label: str, delay_s: float, ev: dict[str, Any]) -> None:
        prefix = f"p{max(1, cur_pass_idx)}-" if len(passes) > 1 else ""
        full_label = f"{prefix}{label}"
        scheduled_shots.append({
            "label": full_label,
            "due": time.monotonic() + delay_s,
            "event": f"{ev.get('event')}:{ev.get('name')}",
            "hour": ev.get("hour"),
            "position": ev.get("position"),
            "weather_hash": ev.get("weather_hash"),
        })

    def fire_shot(item: dict[str, Any]) -> None:
        assert shots_dir is not None
        label = item["label"]
        now_iso_s = utc_now_iso()
        if use_metal_shots and trigger_path is not None:
            tmp_trig = trigger_path.with_suffix(".trigger.tmp")
            tmp_trig.write_text(f"{label} {visual_burst} {visual_burst_stride}\n", encoding="utf-8")
            os.replace(tmp_trig, trigger_path)
            pending_metal_shots.append({
                **item,
                "triggered_utc": now_iso_s,
                "deadline": time.monotonic() + shot_timeout_s,
                "expected": expected_shot_files(label),
            })
            print(f"[{now_iso_s}] [{pass_label}] visual-shot trigger -> {label} (metal)", file=sys.stderr, flush=True)
        else:
            out_png = shots_dir / f"{label}.png"
            ok = capture_window_screencapture(out_png)
            completed_shots.append({
                "label": label,
                "files": [str(out_png)] if ok else [],
                "capture_method": "screencapture" if ok else "screencapture-failed",
                "wall_utc": now_iso_s,
                "scenario_event": item["event"],
                "hour": item["hour"],
                "position": item["position"],
                "weather_hash": item["weather_hash"],
            })
            print(
                f"[{now_iso_s}] [{pass_label}] visual-shot {'saved' if ok else 'FAILED'} -> {out_png.name} (screencapture)",
                file=sys.stderr,
                flush=True,
            )

    def poll_pending_metal(force_fallback: bool = False) -> None:
        if not pending_metal_shots or shots_dir is None:
            return
        now_m = time.monotonic()
        still_pending: list[dict[str, Any]] = []
        for item in pending_metal_shots:
            expected: list[Path] = item["expected"]
            present = [p for p in expected if p.is_file() and p.stat().st_size > 0]
            if len(present) == len(expected):
                completed_shots.append({
                    "label": item["label"],
                    "files": [str(p) for p in present],
                    "capture_method": "metal",
                    "wall_utc": item["triggered_utc"],
                    "scenario_event": item["event"],
                    "hour": item["hour"],
                    "position": item["position"],
                    "weather_hash": item["weather_hash"],
                })
                continue
            if now_m >= item["deadline"] or force_fallback:
                if present:
                    completed_shots.append({
                        "label": item["label"],
                        "files": [str(p) for p in present],
                        "capture_method": "metal-partial",
                        "wall_utc": item["triggered_utc"],
                        "scenario_event": item["event"],
                        "hour": item["hour"],
                        "position": item["position"],
                        "weather_hash": item["weather_hash"],
                    })
                elif visual_capture == "auto" and not force_fallback:
                    out_png = shots_dir / f"{item['label']}.png"
                    ok = capture_window_screencapture(out_png)
                    completed_shots.append({
                        "label": item["label"],
                        "files": [str(out_png)] if ok else [],
                        "capture_method": "screencapture-fallback" if ok else "metal-timeout",
                        "wall_utc": utc_now_iso(),
                        "scenario_event": item["event"],
                        "hour": item["hour"],
                        "position": item["position"],
                        "weather_hash": item["weather_hash"],
                    })
                    print(
                        f"[{utc_now_iso()}] [{pass_label}] visual-shot metal timeout -> "
                        f"{'screencapture-fallback OK' if ok else 'FAILED'} ({item['label']})",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    completed_shots.append({
                        "label": item["label"],
                        "files": [],
                        "capture_method": "metal-timeout",
                        "wall_utc": item["triggered_utc"],
                        "scenario_event": item["event"],
                        "hour": item["hour"],
                        "position": item["position"],
                        "weather_hash": item["weather_hash"],
                    })
                continue
            still_pending.append(item)
        pending_metal_shots[:] = still_pending

    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            ["bash", str(repro), str(game)],
            cwd=str(repo),
            env=proc_env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                now_mono = time.monotonic()
                if scen_path.is_file():
                    with scen_path.open("rb") as sf:
                        sf.seek(seen_offset)
                        chunk = sf.read()
                        if chunk:
                            last_nl = chunk.rfind(b"\n")
                            if last_nl != -1:
                                complete = chunk[: last_nl + 1]
                                seen_offset += len(complete)
                                now_iso = utc_now_iso()
                                for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                                    raw_line = raw_line.strip()
                                    if not raw_line:
                                        continue
                                    try:
                                        ev = json.loads(raw_line)
                                    except json.JSONDecodeError:
                                        continue
                                    ev["wall_utc"] = now_iso
                                    markers.append(ev)
                                    print(
                                        f"[{now_iso}] [{pass_label}] event={ev.get('event')} "
                                        f"name={ev.get('name')} hour={ev.get('hour')}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    if ev.get("event") == "pass":
                                        cur_pass_idx += 1
                                    elif ev.get("event") == "phase" and ev.get("name") == "flight":
                                        flight_started = True
                                        if visual_shots:
                                            schedule_shot("01-day-start", 2.0, ev)
                                    elif ev.get("event") == "checkpoint" and visual_shots:
                                        cname = ev.get("name")
                                        if cname == "quarter":
                                            schedule_shot("02-day-quarter", 0.0, ev)
                                        elif cname == "half":
                                            schedule_shot("03-night-half", 2.5, ev)
                                        elif cname == "three_quarters":
                                            schedule_shot("04-night-3q", 0.0, ev)
                                            ps_idx = min(max(0, cur_pass_idx - 1), len(passes) - 1)
                                            end_delay = min(12.0, max(2.0, passes[ps_idx].seconds * 0.20))
                                            schedule_shot("05-night-end", end_delay, ev)
                                    elif ev.get("event") == "finish" and ev.get("name") == "session":
                                        finished = True
                                    elif ev.get("event") == "error":
                                        had_error = True
                                        abort_reason = abort_reason or f"bench_error:{ev.get('name')}"
                                markers_path.write_text(
                                    json.dumps(markers, indent=2) + "\n", encoding="utf-8"
                                )
                if visual_shots:
                    due_now = [s for s in scheduled_shots if now_mono >= s["due"]]
                    if due_now:
                        scheduled_shots[:] = [s for s in scheduled_shots if now_mono < s["due"]]
                        for s in due_now:
                            fire_shot(s)
                    poll_pending_metal(force_fallback=False)
                if now_mono - last_log_poll >= 0.25 and log_path.is_file():
                    last_log_poll = now_mono
                    try:
                        cur_size = log_path.stat().st_size
                    except OSError:
                        cur_size = log_offset
                    if cur_size > log_offset:
                        last_log_mono = now_mono
                        with log_path.open("rb") as lf:
                            lf.seek(log_offset)
                            chunk = lf.read()
                        last_nl = chunk.rfind(b"\n")
                        if last_nl != -1:
                            complete = chunk[: last_nl + 1]
                            log_offset += len(complete)
                            if abort_on_gpu_error:
                                for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                                    clean = ANSI_RE.sub("", raw_line).strip()
                                    m = GPU_FAULT_RE.search(clean)
                                    if m:
                                        print(
                                            f"[bench-mac] [{pass_label}] GPU/CRASH EARLY EXIT: {clean[:240]}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                        had_error = True
                                        abort_reason = f"gpu_fault:{m.group(0)}"
                                        break
                if abort_reason is not None and not finished:
                    break
                if max_live_gpu_bytes is not None and now_mono - last_gpu_poll >= 2.0:
                    last_gpu_poll = now_mono
                    used = check_gpu_memory()
                    if used is not None and used >= max_live_gpu_bytes:
                        mib = used // (1024 * 1024)
                        cap_mib = max_live_gpu_bytes // (1024 * 1024)
                        print(
                            f"[bench-mac] [{pass_label}] GPU MEM CEILING EARLY EXIT: "
                            f"{mib} MiB >= {cap_mib} MiB",
                            file=sys.stderr,
                            flush=True,
                        )
                        had_error = True
                        abort_reason = "gpu_mem_ceiling"
                        break
                if finished:
                    if visual_shots and pending_metal_shots:
                        drain_until = time.monotonic() + shot_timeout_s
                        while pending_metal_shots and time.monotonic() < drain_until:
                            poll_pending_metal(force_fallback=False)
                            if pending_metal_shots:
                                time.sleep(0.1)
                    print(
                        f"[bench-mac] [{pass_label}] session finished; stopping WinMac...",
                        file=sys.stderr,
                    )
                    break
                if had_error:
                    print(
                        f"[bench-mac] [{pass_label}] benchmark mod reported error; stopping WinMac...",
                        file=sys.stderr,
                    )
                    break
                if proc.poll() is not None:
                    print(
                        f"[bench-mac] [{pass_label}] WinMac exited early (code={proc.returncode})",
                        file=sys.stderr,
                    )
                    break
                if (
                    stall_timeout > 0
                    and (flight_started or (now_mono - start_mono > 120.0))
                    and (now_mono - last_log_mono >= stall_timeout)
                ):
                    print(
                        f"[bench-mac] [{pass_label}] LOG STALL EARLY EXIT: "
                        f"no log output for {now_mono - last_log_mono:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    had_error = True
                    abort_reason = "log_stall"
                    break
                if now_mono >= hard_deadline:
                    print(
                        f"[bench-mac] [{pass_label}] watchdog timeout reached; stopping WinMac...",
                        file=sys.stderr,
                    )
                    had_error = True
                    abort_reason = "hard_deadline"
                    break
                time.sleep(0.1)
        except KeyboardInterrupt:
            print(f"\n[bench-mac] [{pass_label}] interrupted; stopping WinMac...", file=sys.stderr)
            had_error = True
            abort_reason = "keyboard_interrupt"
        finally:
            if visual_shots:
                poll_pending_metal(force_fallback=True)
            stop_process_group(proc)
            cleanup_wine_prefix(proc_env, pass_label, game.name)
            if visual_shots and shots_dir is not None:
                manifest = {
                    "track": meta_template.get("track"),
                    "console": meta_template.get("console"),
                    "repo_sha": meta_template.get("repo_sha"),
                    "capture_mode": "metal" if use_metal_shots else "screencapture",
                    "visual_capture_arg": visual_capture,
                    "visual_burst": visual_burst,
                    "shots": completed_shots,
                }
                (shots_dir / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
            if abort_reason is not None:
                pass_meta["abort_reason"] = abort_reason
                (pass_dir / "run-meta.json").write_text(
                    json.dumps(pass_meta, indent=2) + "\n", encoding="utf-8"
                )

    if not markers_path.is_file() and markers:
        markers_path.write_text(json.dumps(markers, indent=2) + "\n", encoding="utf-8")
    return finished, had_error


def main() -> int:
    env_repo = os.environ.get("WINMAC_REPO")
    env_game = os.environ.get("WINMAC_GAME")
    env_virage = os.environ.get("BENCH_DIR") or os.environ.get("VIRAGE_DIR")
    env_log_root = os.environ.get("BENCH_LOG_ROOT") or os.environ.get("VIRAGE_LOG_ROOT")

    ap = argparse.ArgumentParser(
        description="Run a user-supplied scenario.jsonl benchmark track directly under WinMac on macOS."
    )
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path(env_repo) if env_repo else None,
        help="WinMac checkout path (or set WINMAC_REPO)",
    )
    ap.add_argument(
        "--game",
        type=Path,
        default=Path(env_game) if env_game else None,
        help="Path to the game executable (or set WINMAC_GAME)",
    )
    ap.add_argument(
        "--bench-dir",
        "--virage-dir",
        dest="bench_dir",
        type=Path,
        default=Path(env_virage) if env_virage else None,
        help="Unzipped benchmark mod directory containing tools/ and tracks/ (or set BENCH_DIR)",
    )
    ap.add_argument(
        "--mods-dir",
        type=Path,
        default=None,
        help="Optional directory containing the benchmark mod DLL (overrides --bench-dir lookup)",
    )
    ap.add_argument(
        "--tracks-dir",
        type=Path,
        default=None,
        help="Optional tracks/ directory (overrides --bench-dir lookup)",
    )
    ap.add_argument(
        "--log-root",
        type=Path,
        default=Path(env_log_root) if env_log_root else DEFAULT_LOG_ROOT,
        help="Parent directory for run outputs (or set BENCH_LOG_ROOT; default: ./runs)",
    )
    ap.add_argument(
        "--track",
        default="downtown",
        help=f"Track alias ({', '.join(TRACK_ALIASES)}) or TOML path",
    )
    ap.add_argument("--tag", default="", help="Optional suffix label for the run directory")
    ap.add_argument("--out-dir", type=Path, help="Explicit output directory for logs and markers")
    ap.add_argument(
        "--runtime",
        choices=("rosetta", "arm64-crossarch", "arm64-fex"),
        default="rosetta",
        help="Wine runtime selection",
    )
    ap.add_argument("--console", choices=("series-s", "series-x"), default="series-s")
    ap.add_argument("--fg", choices=("0", "1"), default="0", help="WINMAC_METALFX_FG (default: 0 for clean A/B)")
    ap.add_argument("--rays", choices=("0", "1", "compute"), help="Optional RAYS override")
    ap.add_argument("--set", dest="winmac_set", help="Optional WINMAC_SET preset (e.g. 16gb, m4max-seriesx)")
    ap.add_argument("--cache-dir", type=Path, help="Explicit WINMAC_CACHE_DIR for shader/pipeline caches")
    ap.add_argument(
        "--seed-pipelines",
        type=Path,
        help="Optional warm cache root (with pipelines/) or pipelines/ dir to seed before prewarm=recent",
    )
    ap.add_argument(
        "--prewarm",
        choices=("auto", "always", "off"),
        default="auto",
        help="Offline host shader/PSO prebuild (default: auto)",
    )
    ap.add_argument(
        "--warmup",
        choices=("auto", "always", "off"),
        default="auto",
        help="Live track warmup and cold-cache self-healing retry (default: auto)",
    )
    ap.add_argument(
        "--max-warm-passes",
        type=int,
        default=2,
        help="Maximum total live warmup/rewarm passes before giving up (default: 2)",
    )
    ap.add_argument(
        "--allow-cold",
        action="store_true",
        help="Warn instead of exiting with code 2 if the final measured pass is still cold",
    )
    ap.add_argument("--fps-cap", type=int, help="Convenience flag to set WINMAC_FRAME_RATE")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL", help="Extra env var (repeatable)")
    ap.add_argument("--startup-timeout", type=int, default=300, help="Seconds allowed to reach first flight event")
    ap.add_argument("--pass-timeout", type=int, default=240, help="Extra watchdog margin per pass (seconds)")
    ap.add_argument("--skip-gpu-mem-check", action="store_true", help="Skip AGXAccelerator < 3 GB check")
    ap.add_argument(
        "--no-abort-on-gpu-error",
        action="store_true",
        help="Disable live GPU-error/hang/crash early exit during passes",
    )
    ap.add_argument(
        "--stall-timeout",
        type=int,
        default=75,
        help="Seconds of zero winmac.log growth before aborting as hung (0 disables; default: 75)",
    )
    ap.add_argument(
        "--max-live-gpu-gb",
        type=float,
        default=0.0,
        help="Live AGXAccelerator ceiling in GB (0 = auto 80%% of host RAM)",
    )
    ap.add_argument(
        "--visual-shots",
        action="store_true",
        help="Capture checkpoint PNGs during the measured pass (opt-in; off by default)",
    )
    ap.add_argument(
        "--visual-capture",
        choices=("auto", "metal", "screencapture"),
        default="auto",
        help="Visual capture backend when --visual-shots is set (default: auto)",
    )
    ap.add_argument(
        "--visual-burst",
        type=int,
        default=1,
        help="Frames to capture per checkpoint in Metal visual mode (1-16, default: 1)",
    )
    ap.add_argument(
        "--visual-burst-stride",
        type=int,
        default=4,
        help="Present frames between burst captures (default: 4)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print resolved config and env without launching")
    args = ap.parse_args()

    missing: list[str] = []
    if args.repo is None:
        missing.append("--repo (or WINMAC_REPO)")
    if args.game is None:
        missing.append("--game (or WINMAC_GAME)")

    dll_path: Path | None = None
    tracks_dir: Path | None = None
    layout_err: str | None = None
    try:
        dll_path, tracks_dir = resolve_bench_layout(
            args.bench_dir,
            args.mods_dir,
            args.tracks_dir,
        )
    except FileNotFoundError as exc:
        layout_err = str(exc)
        if args.bench_dir is None and args.mods_dir is None and args.tracks_dir is None:
            missing.append("--bench-dir (or BENCH_DIR)")

    if missing:
        detail = f"\n{layout_err}" if layout_err and "--bench-dir" not in " ".join(missing) else ""
        ap.error(f"missing required argument(s): {', '.join(missing)}{detail}")
    if layout_err or dll_path is None or tracks_dir is None:
        ap.error(layout_err or "could not resolve benchmark mod layout")

    repo: Path = args.repo.resolve()
    game: Path = args.game.resolve()
    log_root: Path = args.log_root.resolve()

    track_path = resolve_track_path(args.track, tracks_dir)
    passes = load_track(track_path, tracks_dir)
    if not passes:
        print(f"error: track has 0 passes: {track_path}", file=sys.stderr)
        return 1

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_track = re.sub(r"[^A-Za-z0-9_-]+", "-", args.track).strip("-")
    suffix = f"-{re.sub(r'[^A-Za-z0-9_-]+', '-', args.tag).strip('-')}" if args.tag else ""
    run_dir = (args.out_dir or (log_root / f"{ts}-{safe_track}{suffix}")).resolve()
    mods_dir = resolve_mods_dir(dll_path, run_dir, create=not args.dry_run)

    extra_env: dict[str, str] = {}
    extra_env["WINMAC_CONSOLE"] = args.console
    extra_env["WINMAC_METALFX_FG"] = args.fg
    extra_env["WINMAC_METAL_STATS"] = "1"
    extra_env["WINMAC_PREWARM"] = "0"
    extra_env["WINMAC_PREWARM_WINDOW"] = "0"
    if args.rays is not None:
        extra_env["RAYS"] = args.rays
    if args.winmac_set:
        extra_env["WINMAC_SET"] = args.winmac_set
    if args.cache_dir is not None:
        extra_env["WINMAC_CACHE_DIR"] = str(args.cache_dir.resolve())
    if args.fps_cap is not None:
        extra_env["WINMAC_FRAME_RATE"] = str(args.fps_cap)
    if args.runtime == "arm64-crossarch":
        extra_env["WINMAC_WINE_ARM64"] = "1"
        extra_env["WINMAC_ARM64_TRANSLATOR"] = "crossarch"
    elif args.runtime == "arm64-fex":
        extra_env["WINMAC_WINE_ARM64"] = "1"
        extra_env["WINMAC_ARM64_TRANSLATOR"] = "fex"

    for item in args.env:
        if "=" not in item:
            ap.error(f"--env expects KEY=VAL, got: {item}")
        k, v = item.split("=", 1)
        extra_env[k] = v

    resolved_cache_raw = extra_env.get("WINMAC_CACHE_DIR") or os.environ.get("WINMAC_CACHE_DIR")
    cache_dir: Path | None = Path(resolved_cache_raw).resolve() if resolved_cache_raw else None
    seed_pipelines: Path | None = args.seed_pipelines.resolve() if args.seed_pipelines else None

    bench_env = build_benchmark_env(
        passes=passes,
        game=game,
        mods_dir=mods_dir,
        run_dir=run_dir,
        startup_timeout=args.startup_timeout,
        write_paths=False,
    )
    # Explicit user --env / CLI flags win over defaults, except core VIRAGE/BENCHMARK wiring.
    combined_overrides = dict(bench_env)
    combined_overrides.update(extra_env)

    visual_bridge_dir: str | None = None
    if args.visual_shots and args.visual_capture in ("auto", "metal"):
        vb_name, _, _ = visual_bridge_dir_name(args.runtime, extra_env)
        visual_bridge_dir = vb_name
        shots_preview = run_dir / "visual-shots"
        combined_overrides.setdefault("BRIDGE_DIR", vb_name)
        combined_overrides["WINMAC_VISUAL_SHOT_DIR"] = str(shots_preview)
        combined_overrides["WINMAC_VISUAL_SHOT_TRIGGER"] = str(shots_preview / ".trigger")

    repo_sha = git_short_head(repo)
    rays_eff = str(combined_overrides.get("RAYS", os.environ.get("RAYS", "default")))
    metal4_eff = str(
        combined_overrides.get("WINMAC_METAL4_CMD", os.environ.get("WINMAC_METAL4_CMD", "default"))
    )
    marker_file = marker_path_for(cache_dir, log_root)
    markers_db = load_warm_markers(marker_file)
    warm_key, _warm_key_payload = build_warm_key(
        track_path=track_path,
        console=args.console,
        rays=rays_eff,
        winmac_metal4=metal4_eff,
        runtime=args.runtime,
        repo_sha=repo_sha,
        shader_dirs=cache_shader_dirs(cache_dir),
    )

    if args.prewarm == "always":
        would_offline_prewarm = cache_dir is not None
    elif args.prewarm == "auto":
        would_offline_prewarm = cache_dir is not None and not has_populated_metal_cache(cache_dir)
    else:
        would_offline_prewarm = False

    if args.warmup == "always":
        would_live_warmup = args.max_warm_passes > 0
    elif args.warmup == "auto":
        would_live_warmup = args.max_warm_passes > 0 and warm_key not in markers_db
    else:
        would_live_warmup = False

    cache_policy: dict[str, Any] = {
        "cache_dir": str(cache_dir) if cache_dir else None,
        "seed_pipelines": str(seed_pipelines) if seed_pipelines else None,
        "prewarm": args.prewarm,
        "warmup": args.warmup,
        "max_warm_passes": args.max_warm_passes,
        "allow_cold": args.allow_cold,
        "would_offline_prewarm": would_offline_prewarm,
        "would_live_warmup": would_live_warmup,
        "marker_file": str(marker_file),
        "warm_key": warm_key,
    }

    total_measured_s = sum(p.seconds for p in passes)
    meta_template: dict[str, Any] = {
        "track": args.track,
        "track_path": str(track_path),
        "mod_dll": str(dll_path),
        "mods_dir": str(mods_dir),
        "run_dir": str(run_dir),
        "repo": str(repo),
        "repo_sha": repo_sha,
        "game": str(game),
        "runtime": args.runtime,
        "console": args.console,
        "total_measured_seconds": total_measured_s,
        "cache_policy": cache_policy,
        "passes": [
            {
                "index": i,
                "zone": p.zone,
                "name": p.name,
                "seconds": p.seconds,
                "hour": p.hour,
                "hour_after_half": p.hour_after_half,
                "weather": p.weather,
                "has_path": p.path_samples is not None,
            }
            for i, p in enumerate(passes, start=1)
        ],
        "env_overrides": combined_overrides,
    }

    if args.dry_run:
        print(json.dumps(meta_template, indent=2))
        print("\nCommand:")
        print(f"  bash {repo / 'tools/macos/repro-native.sh'} {game}")
        return 0

    if not repo.is_dir():
        print(f"error: repo not found: {repo}", file=sys.stderr)
        return 1
    if not game.is_file():
        print(f"error: game executable not found: {game}", file=sys.stderr)
        return 1
    repro = repo / "tools" / "macos" / "repro-native.sh"
    if not repro.is_file():
        print(f"error: missing {repro}", file=sys.stderr)
        return 1

    if not args.skip_gpu_mem_check:
        used = check_gpu_memory()
        if used is not None and used >= GPU_MEM_LIMIT_BYTES:
            mib = used // (1024 * 1024)
            print(
                f"error: GPU still holds {mib} MiB from an earlier run; wait or reboot "
                "(or pass --skip-gpu-mem-check)",
                file=sys.stderr,
            )
            return 1

    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[bench-mac] track={args.track} passes={len(passes)} measured={total_measured_s}s "
        f"runtime={args.runtime} console={args.console} sha={repo_sha} "
        f"prewarm={args.prewarm} warmup={args.warmup}",
        file=sys.stderr,
    )
    print(f"[bench-mac] run_dir={run_dir}", file=sys.stderr)
    bg_browsers = detect_chromium_gpu_helpers()
    if bg_browsers:
        print(
            f"[bench-mac] warning: Chromium GPU helper active ({', '.join(bg_browsers)}); "
            "this can contend with WindowServer/CAMetalLayer nextDrawable and cause 300-980 ms present_wait_ms stalls — "
            "close the browser for clean A/B pacing",
            file=sys.stderr,
        )

    if args.visual_shots and args.visual_capture in ("auto", "metal"):
        built = ensure_visual_bridge(repo, args.runtime, extra_env)
        if built:
            visual_bridge_dir = built
        elif args.visual_capture == "metal":
            print("[bench-mac] error: failed to build visual Metal bridge (--visual-capture metal)", file=sys.stderr)
            return 1
        else:
            print(
                "[bench-mac] warning: visual Metal bridge build failed; falling back to screencapture",
                file=sys.stderr,
            )
            visual_bridge_dir = None

    # Step 1: seed pipelines + offline host prebuild when needed.
    if cache_dir is not None and seed_pipelines is not None:
        seed_pipelines_if_needed(cache_dir, seed_pipelines)
    if args.prewarm == "always" and cache_dir is None:
        print(
            "[bench-mac] warning: --prewarm always requires --cache-dir (or WINMAC_CACHE_DIR); skipping offline prewarm",
            file=sys.stderr,
        )
    if would_offline_prewarm and cache_dir is not None:
        ok = run_offline_prewarm(
            repro=repro,
            repo=repo,
            game=game,
            run_dir=run_dir,
            cache_dir=cache_dir,
            base_env=extra_env,
        )
        if not ok:
            return 1

    # Recompute warm key after any offline prewarm so newly populated shader dirs are seen.
    warm_key, _warm_key_payload = build_warm_key(
        track_path=track_path,
        console=args.console,
        rays=rays_eff,
        winmac_metal4=metal4_eff,
        runtime=args.runtime,
        repo_sha=repo_sha,
        shader_dirs=cache_shader_dirs(cache_dir),
    )
    meta_template["cache_policy"]["warm_key"] = warm_key
    if args.warmup == "always":
        need_initial_warmup = args.max_warm_passes > 0
    elif args.warmup == "auto":
        need_initial_warmup = args.max_warm_passes > 0 and warm_key not in markers_db
    else:
        need_initial_warmup = False

    abort_on_gpu_error = not args.no_abort_on_gpu_error
    if args.max_live_gpu_gb > 0:
        max_live_gpu_bytes: int | None = int(args.max_live_gpu_gb * (1024 ** 3))
    else:
        host_ram = get_host_ram_bytes()
        max_live_gpu_bytes = int(host_ram * 0.80) if host_ram else None

    # Step 2: dedicated live warmup pass when track marker is absent (or --warmup always).
    warm_passes_done = 0
    if need_initial_warmup:
        warm_passes_done += 1
        warm_dir = run_dir / f"warmup-{warm_passes_done}"
        print(
            f"[bench-mac] running live warmup pass {warm_passes_done}/{args.max_warm_passes} -> {warm_dir}",
            file=sys.stderr,
            flush=True,
        )
        if not args.skip_gpu_mem_check:
            used = wait_for_gpu_memory()
            if used is not None and used >= GPU_MEM_LIMIT_BYTES:
                mib = used // (1024 * 1024)
                print(
                    f"error: GPU still holds {mib} MiB before warmup; aborting",
                    file=sys.stderr,
                )
                return 1
        _w_fin, w_err = execute_single_pass(
            repro=repro,
            repo=repo,
            game=game,
            mods_dir=mods_dir,
            passes=passes,
            pass_dir=warm_dir,
            extra_env=extra_env,
            meta_template=meta_template,
            startup_timeout=args.startup_timeout,
            pass_timeout=args.pass_timeout,
            pass_label=f"warmup-{warm_passes_done}",
            abort_on_gpu_error=abort_on_gpu_error,
            stall_timeout=args.stall_timeout,
            max_live_gpu_bytes=max_live_gpu_bytes,
        )
        if w_err:
            print(
                f"[bench-mac] error: warmup pass failed/aborted (see {warm_dir}); aborting run",
                file=sys.stderr,
            )
            return 1

    # Step 3: measured pass with self-healing cold-cache detection & retry.
    finished = False
    had_error = False
    scored: dict[str, Any] | None = None
    while True:
        if not args.skip_gpu_mem_check:
            used = wait_for_gpu_memory()
            if used is not None and used >= GPU_MEM_LIMIT_BYTES:
                mib = used // (1024 * 1024)
                print(
                    f"error: GPU still holds {mib} MiB before measured pass; aborting",
                    file=sys.stderr,
                )
                return 1

        finished, had_error = execute_single_pass(
            repro=repro,
            repo=repo,
            game=game,
            mods_dir=mods_dir,
            passes=passes,
            pass_dir=run_dir,
            extra_env=extra_env,
            meta_template=meta_template,
            startup_timeout=args.startup_timeout,
            pass_timeout=args.pass_timeout,
            pass_label="measured",
            abort_on_gpu_error=abort_on_gpu_error,
            stall_timeout=args.stall_timeout,
            max_live_gpu_bytes=max_live_gpu_bytes,
            visual_shots=args.visual_shots,
            visual_capture=args.visual_capture,
            visual_burst=max(1, min(16, args.visual_burst)),
            visual_burst_stride=max(1, min(60, args.visual_burst_stride)),
            visual_bridge_dir=visual_bridge_dir,
        )
        scored = run_scorer_json(run_dir)
        cache_info = (scored or {}).get("cache") or {}
        is_warm = bool(cache_info.get("warm"))
        if is_warm or args.warmup == "off" or had_error or not finished:
            break
        if warm_passes_done >= args.max_warm_passes:
            break
        warm_passes_done += 1
        archive_dir = run_dir / f"warmup-cold-{warm_passes_done}"
        reasons = ", ".join(cache_info.get("cold_reasons") or ["unknown"])
        print(
            f"[bench-mac] measured pass was COLD ({reasons}); archiving to {archive_dir} "
            f"and retrying ({warm_passes_done}/{args.max_warm_passes})...",
            file=sys.stderr,
            flush=True,
        )
        archive_run_artifacts(run_dir, archive_dir)

    if SCORER.is_file():
        subprocess.run([sys.executable, str(SCORER), str(run_dir)], check=False)

    cache_info = (scored or {}).get("cache") or {}
    is_warm = bool(cache_info.get("warm"))
    if finished and not had_error and is_warm:
        post_key, post_payload = build_warm_key(
            track_path=track_path,
            console=args.console,
            rays=rays_eff,
            winmac_metal4=metal4_eff,
            runtime=args.runtime,
            repo_sha=repo_sha,
            shader_dirs=cache_shader_dirs(cache_dir),
        )
        markers_db = load_warm_markers(marker_file)
        markers_db[post_key] = {
            "updated_utc": utc_now_iso(),
            "run_dir": str(run_dir),
            "cache": cache_info,
            "key_payload": post_payload,
        }
        save_warm_markers(marker_file, markers_db)
        print(f"[bench-mac] recorded warm marker: {marker_file} ({post_key})", file=sys.stderr)

    if had_error or not finished:
        return 1
    if not is_warm and not args.allow_cold:
        reasons = ", ".join(cache_info.get("cold_reasons") or ["unknown"])
        print(
            f"[bench-mac] COLD_CACHE_ERROR: final measured pass is still cold ({reasons}). "
            "Pass --allow-cold to accept it or increase --max-warm-passes.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
