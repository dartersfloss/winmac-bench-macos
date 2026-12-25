#!/usr/bin/env python3
"""Slice and score WinMac native Metal logs using scenario.jsonl phase markers.

Reads a run directory created by run-bench-mac.py containing:
  - winmac.log          (stdout/stderr from WinMac / repro-native.sh)
  - scenario.jsonl      (written by the benchmark mod)
  - phase-markers.json  (live wall-clock UTC timestamps captured per scenario event)
  - presents.csv        (optional DXGI Present capture; usually empty on Metal)

Supports single-run scoring, side-by-side --compare A B, and --json output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ISO_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)")
KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
METAL_CACHE_RE = re.compile(
    r"winmac_metal:\s*shader cache\s+(.+?)\s+\(compiler=([^,]+),\s*(\d+)\s+(?:shards|pipeline archives) read"
)
SHADER_CACHE_DIR_RE = re.compile(r"winmac_gpu::shader_cache:\s*shader cache dir=(.+)$")

WARM_MAX_FLIGHT_SKIPPED = 50
WARM_MAX_FLIGHT_IR_MISSES = 15
WARM_MAX_TOTAL_IR_MISSES = 50


def parse_iso_utc(raw: str) -> datetime | None:
    if not raw:
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def load_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_scenario_events(run_dir: Path) -> list[dict[str, Any]]:
    """Prefer phase-markers.json (has wall_utc); merge/fallback to scenario.jsonl."""
    markers = load_json_if_exists(run_dir / "phase-markers.json")
    if isinstance(markers, list) and markers:
        return markers

    events: list[dict[str, Any]] = []
    scen = run_dir / "scenario.jsonl"
    if scen.is_file():
        for raw in scen.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                events.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    return events


def extract_passes(events: list[dict[str, Any]], meta: dict[str, Any] | None) -> list[dict[str, Any]]:
    meta_names: dict[int, str] = {}
    if meta and isinstance(meta.get("passes"), list):
        for p in meta["passes"]:
            if isinstance(p, dict) and "index" in p:
                meta_names[int(p["index"])] = str(p.get("name") or p.get("zone") or f"pass-{p['index']}")

    passes: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ev in events:
        event = ev.get("event")
        name = str(ev.get("name", ""))
        if event == "pass":
            try:
                idx = int(name)
            except ValueError:
                idx = len(passes) + 1
            cur = {
                "index": idx,
                "name": meta_names.get(idx, f"pass-{idx}"),
                "flight_start": None,
                "flight_end": None,
                "flight_start_qpc": None,
                "flight_end_qpc": None,
                "qpc_hz": ev.get("qpc_hz"),
                "error": None,
            }
            passes.append(cur)
        elif cur is None:
            continue
        elif event == "phase" and name == "flight":
            cur["flight_start"] = parse_iso_utc(ev.get("wall_utc", ""))
            cur["flight_start_qpc"] = ev.get("qpc_ticks")
            if ev.get("qpc_hz"):
                cur["qpc_hz"] = ev["qpc_hz"]
        elif event == "finish" and name == "flyover":
            cur["flight_end"] = parse_iso_utc(ev.get("wall_utc", ""))
            cur["flight_end_qpc"] = ev.get("qpc_ticks")
            if ev.get("qpc_hz"):
                cur["qpc_hz"] = ev["qpc_hz"]
        elif event == "error":
            cur["error"] = name
    return passes


def parse_winmac_log(
    log_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    cpus: list[dict[str, Any]] = []
    cache_raw: dict[str, Any] = {
        "metal_cache_path": None,
        "compiler": None,
        "shards_read": None,
        "shader_cache_dir": None,
        "ir_samples": [],
    }
    if not log_path.is_file():
        return summaries, cpus, cache_raw

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            is_summary = "metal frame summary" in raw
            is_cpu = "metal cpu breakdown" in raw
            is_metal_cache = "winmac_metal: shader cache" in raw
            is_shader_dir = "shader_cache" in raw and "shader cache " in raw
            is_ir = "shaders from the cache and translated so far" in raw
            if not (is_summary or is_cpu or is_metal_cache or is_shader_dir or is_ir):
                continue

            line = ANSI_RE.sub("", raw).strip()
            m_ts = ISO_TS_RE.match(line)
            ts = parse_iso_utc(m_ts.group(1)) if m_ts else None

            if is_metal_cache:
                m_mc = METAL_CACHE_RE.search(line)
                if m_mc:
                    cache_raw["metal_cache_path"] = m_mc.group(1).strip()
                    cache_raw["compiler"] = m_mc.group(2).strip()
                    try:
                        cache_raw["shards_read"] = int(m_mc.group(3))
                    except ValueError:
                        pass
                continue
            if is_shader_dir:
                m_sd = SHADER_CACHE_DIR_RE.search(line)
                if m_sd:
                    cache_raw["shader_cache_dir"] = m_sd.group(1).strip()
                continue
            if is_ir:
                kv = dict(KV_RE.findall(line))
                if "hits" in kv and "misses" in kv:
                    try:
                        cache_raw["ir_samples"].append({
                            "ts": ts,
                            "hits": int(float(kv["hits"])),
                            "misses": int(float(kv["misses"])),
                        })
                    except ValueError:
                        pass
                continue

            kv: dict[str, str] = {}
            for k, v in KV_RE.findall(line):
                kv[k] = v
            if is_summary:
                if not {"fps", "frame_ms", "gpu_ms"} <= kv.keys():
                    continue
                try:
                    fm = float(kv["frame_ms"])
                    gm = float(kv["gpu_ms"])
                    summaries.append({
                        "ts": ts,
                        "frame": int(kv["frame"]) if "frame" in kv else None,
                        "fps": float(kv["fps"]),
                        "frame_ms": fm,
                        "gpu_ms": gm,
                        "cpu_gap_ms": max(0.0, fm - gm),
                        "upload_ms": float(kv.get("upload_ms", 0.0)),
                        "present_ms": float(kv.get("present_ms", 0.0)),
                        "unmap_wait_ms": float(kv.get("unmap_wait_ms", 0.0)),
                        "worst_ms": float(kv.get("worst_ms", 0.0)),
                        "hitches": int(float(kv.get("hitches", 0))),
                        "gpu_errors": int(float(kv.get("gpu_errors", 0))),
                        "skipped": int(float(kv.get("skipped", 0))),
                    })
                except ValueError:
                    continue
            elif is_cpu:
                if "sync_ms" not in kv:
                    continue
                try:
                    cpus.append({
                        "ts": ts,
                        "frame": int(kv["frame"]) if "frame" in kv else None,
                        "sync_ms": float(kv["sync_ms"]),
                        "sub_ms": float(kv.get("sub_ms", 0.0)),
                        "p50_ms": float(kv.get("p50_ms", 0.0)),
                        "p95_ms": float(kv.get("p95_ms", 0.0)),
                        "p99_ms": float(kv.get("p99_ms", 0.0)),
                        "max_ms": float(kv.get("max_ms", 0.0)),
                        "over_100ms": int(float(kv.get("over_100ms", 0))),
                    })
                except ValueError:
                    continue
    return summaries, cpus, cache_raw


def slice_window(
    rows: list[dict[str, Any]],
    start: datetime | None,
    end: datetime | None,
) -> tuple[list[dict[str, Any]], str]:
    if start is None or end is None:
        return [], "missing_wall_timestamps"
    strict_start = start + timedelta(seconds=5.0)
    strict = [r for r in rows if r["ts"] is not None and strict_start <= r["ts"] <= end]
    if len(strict) >= 2:
        return strict, "strict_plus_5s"
    full = [r for r in rows if r["ts"] is not None and start <= r["ts"] <= end]
    return full, "full_fallback"


def summarize_rows(summaries: list[dict[str, Any]], cpus: list[dict[str, Any]]) -> dict[str, Any]:
    if not summaries:
        return {"windows": 0}
    fps = [r["fps"] for r in summaries]
    fm = [r["frame_ms"] for r in summaries]
    gm = [r["gpu_ms"] for r in summaries]
    cg = [r["cpu_gap_ms"] for r in summaries]
    up = [r["upload_ms"] for r in summaries]
    pr = [r["present_ms"] for r in summaries]
    wm = [r["worst_ms"] for r in summaries]
    out: dict[str, Any] = {
        "windows": len(summaries),
        "fps_min": min(fps),
        "fps_p5": percentile(fps, 5),
        "fps_p10": percentile(fps, 10),
        "fps_med": statistics.median(fps),
        "fps_mean": statistics.fmean(fps),
        "frame_ms_med": statistics.median(fm),
        "frame_ms_mean": statistics.fmean(fm),
        "gpu_ms_med": statistics.median(gm),
        "gpu_ms_mean": statistics.fmean(gm),
        "cpu_gap_ms_med": statistics.median(cg),
        "upload_ms_mean": statistics.fmean(up),
        "present_ms_mean": statistics.fmean(pr),
        "worst_ms_max": max(wm),
        "hitches": sum(r["hitches"] for r in summaries),
        "gpu_errors": max(r["gpu_errors"] for r in summaries),
        "skipped_draws": sum(r.get("skipped", 0) for r in summaries),
        "skipped_max_window": max((r.get("skipped", 0) for r in summaries), default=0),
    }
    if cpus:
        out["cpu_windows"] = len(cpus)
        out["p50_ms"] = statistics.median(r["p50_ms"] for r in cpus)
        out["p95_ms"] = statistics.median(r["p95_ms"] for r in cpus)
        out["p99_ms"] = statistics.median(r["p99_ms"] for r in cpus)
        out["max_ms"] = max(r["max_ms"] for r in cpus)
        out["over_100ms"] = sum(r["over_100ms"] for r in cpus)
        out["sync_ms_mean"] = statistics.fmean(r["sync_ms"] for r in cpus)
        out["sub_ms_mean"] = statistics.fmean(r["sub_ms"] for r in cpus)
    return out


def analyze_presents_csv(path: Path, passes: list[dict[str, Any]]) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "rows": 0}
    rows: list[tuple[int, int]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "qpc_ticks" in row and "qpc_hz" in row:
                    try:
                        t = int(row["qpc_ticks"])
                        hz = int(row["qpc_hz"])
                        if hz > 0:
                            rows.append((t, hz))
                    except ValueError:
                        continue
    except OSError:
        return {"exists": True, "rows": 0}

    info: dict[str, Any] = {"exists": True, "rows": len(rows), "passes": []}
    if not rows:
        return info

    for p in passes:
        s_qpc = p.get("flight_start_qpc")
        e_qpc = p.get("flight_end_qpc")
        if s_qpc is None or e_qpc is None:
            continue
        in_pass = [(t, hz) for t, hz in rows if s_qpc <= t <= e_qpc]
        if len(in_pass) >= 2:
            dts_ms = [
                (in_pass[i][0] - in_pass[i - 1][0]) * 1000.0 / in_pass[i][1]
                for i in range(1, len(in_pass))
            ]
            dur_s = (in_pass[-1][0] - in_pass[0][0]) / in_pass[0][1]
            info["passes"].append({
                "index": p["index"],
                "name": p["name"],
                "frames": len(in_pass),
                "fps": (len(in_pass) - 1) / dur_s if dur_s > 0 else 0.0,
                "p50_ms": percentile(dts_ms, 50),
                "p95_ms": percentile(dts_ms, 95),
                "p99_ms": percentile(dts_ms, 99),
            })
    return info


def summarize_cache(
    cache_raw: dict[str, Any],
    passes: list[dict[str, Any]],
    overall: dict[str, Any],
) -> dict[str, Any]:
    ir_samples = cache_raw.get("ir_samples") or []
    ir_hits = ir_samples[-1]["hits"] if ir_samples else None
    ir_misses_total = ir_samples[-1]["misses"] if ir_samples else None

    valid_windows = [
        (p["flight_start"], p["flight_end"])
        for p in passes
        if p.get("flight_start") is not None and p.get("flight_end") is not None
    ]
    if valid_windows and ir_samples:
        first_start = min(s for s, _ in valid_windows)
        last_end = max(e for _, e in valid_windows)
        before = [
            s["misses"]
            for s in ir_samples
            if s["ts"] is not None and s["ts"] <= first_start
        ]
        m_before = before[-1] if before else 0
        at_end = [
            s["misses"]
            for s in ir_samples
            if s["ts"] is not None and s["ts"] <= last_end + timedelta(seconds=2)
        ]
        m_after = at_end[-1] if at_end else m_before
        flight_ir_misses: int | None = max(0, m_after - m_before)
    else:
        flight_ir_misses = None

    flight_skipped_draws = int(overall.get("skipped_draws", 0))
    flight_skipped_max_window = int(overall.get("skipped_max_window", 0))
    shards_read = cache_raw.get("shards_read")

    cold_reasons: list[str] = []
    if overall.get("windows", 0) == 0:
        cold_reasons.append("no_measured_windows")
    if flight_skipped_draws > WARM_MAX_FLIGHT_SKIPPED:
        cold_reasons.append(f"flight_skipped={flight_skipped_draws}>{WARM_MAX_FLIGHT_SKIPPED}")
    if flight_ir_misses is not None and flight_ir_misses > WARM_MAX_FLIGHT_IR_MISSES:
        cold_reasons.append(f"flight_ir_misses=+{flight_ir_misses}>{WARM_MAX_FLIGHT_IR_MISSES}")
    if ir_misses_total is not None and ir_misses_total > WARM_MAX_TOTAL_IR_MISSES:
        cold_reasons.append(f"total_ir_misses={ir_misses_total}>{WARM_MAX_TOTAL_IR_MISSES}")
    if shards_read is not None and shards_read == 0:
        cold_reasons.append("shards_read=0")

    return {
        "warm": len(cold_reasons) == 0,
        "cold_reasons": cold_reasons,
        "compiler": cache_raw.get("compiler"),
        "shards_read": shards_read,
        "metal_cache_path": cache_raw.get("metal_cache_path"),
        "shader_cache_dir": cache_raw.get("shader_cache_dir"),
        "ir_hits": ir_hits,
        "ir_misses_total": ir_misses_total,
        "flight_ir_misses": flight_ir_misses,
        "flight_skipped_draws": flight_skipped_draws,
        "flight_skipped_max_window": flight_skipped_max_window,
    }


def score_run(run_dir: Path) -> dict[str, Any]:
    meta = load_json_if_exists(run_dir / "run-meta.json")
    events = load_scenario_events(run_dir)
    passes = extract_passes(events, meta)
    summaries, cpus, cache_raw = parse_winmac_log(run_dir / "winmac.log")
    presents = analyze_presents_csv(run_dir / "presents.csv", passes)

    pass_results: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    all_cpus: list[dict[str, Any]] = []

    for p in passes:
        qpc_dur = None
        if (
            p["flight_start_qpc"] is not None
            and p["flight_end_qpc"] is not None
            and p["qpc_hz"]
        ):
            qpc_dur = (p["flight_end_qpc"] - p["flight_start_qpc"]) / float(p["qpc_hz"])

        win_s, mode = slice_window(summaries, p["flight_start"], p["flight_end"])
        win_c, _ = slice_window(cpus, p["flight_start"], p["flight_end"])
        all_summaries.extend(win_s)
        all_cpus.extend(win_c)
        stats = summarize_rows(win_s, win_c)
        pass_results.append({
            "index": p["index"],
            "name": p["name"],
            "qpc_seconds": round(qpc_dur, 2) if qpc_dur is not None else None,
            "slice_mode": mode,
            "error": p["error"],
            "stats": stats,
        })

    overall = summarize_rows(all_summaries, all_cpus)
    cache = summarize_cache(cache_raw, passes, overall)
    errors = [
        {"event": ev.get("event"), "name": ev.get("name")}
        for ev in events
        if ev.get("event") == "error"
    ]
    return {
        "run_dir": str(run_dir),
        "label": run_dir.name,
        "meta": meta,
        "total_log_windows": len(summaries),
        "passes": pass_results,
        "overall": overall,
        "cache": cache,
        "presents": presents,
        "errors": errors,
    }


def format_stats_line(label: str, stats: dict[str, Any], qpc_s: float | None = None, mode: str | None = None) -> list[str]:
    if not stats or stats.get("windows", 0) == 0:
        return [f"  {label}: 0 windows (slice={mode or 'n/a'})"]
    dur = f" qpc={qpc_s:.1f}s" if qpc_s is not None else ""
    note = " [fallback: <2 strict windows]" if mode == "full_fallback" else ""
    lines = [
        f"  {label}{dur} win={stats['windows']}{note}: "
        f"fps min={stats['fps_min']:.1f} p5={stats['fps_p5']:.1f} p10={stats['fps_p10']:.1f} "
        f"med={stats['fps_med']:.2f} mean={stats['fps_mean']:.2f} | "
        f"frame={stats['frame_ms_med']:.1f}/{stats['frame_ms_mean']:.1f}ms "
        f"gpu={stats['gpu_ms_med']:.1f}/{stats['gpu_ms_mean']:.1f}ms "
        f"cpu_gap={stats['cpu_gap_ms_med']:.1f}ms "
        f"up={stats['upload_ms_mean']:.2f}ms pres={stats['present_ms_mean']:.2f}ms "
        f"worst={stats['worst_ms_max']:.0f}ms hitches={stats['hitches']} gpu_errors={stats['gpu_errors']} "
        f"skipped={stats.get('skipped_draws', 0)}"
    ]
    if "p50_ms" in stats:
        lines.append(
            f"    cpu_breakdown (win={stats['cpu_windows']}): "
            f"p50={stats['p50_ms']:.1f}ms p95={stats['p95_ms']:.1f}ms p99={stats['p99_ms']:.1f}ms "
            f"max={stats['max_ms']:.1f}ms over_100ms={stats['over_100ms']} "
            f"sync={stats['sync_ms_mean']:.2f}ms sub={stats['sub_ms_mean']:.2f}ms"
        )
    return lines


def format_cache_line(cache: dict[str, Any] | None, prefix: str = "  cache") -> str:
    if not cache:
        return f"{prefix}: unknown"
    status = "WARM" if cache.get("warm") else f"COLD WARNING [{', '.join(cache.get('cold_reasons') or [])}]"
    comp = cache.get("compiler") or "?"
    shards = cache.get("shards_read")
    shards_s = str(shards) if shards is not None else "?"
    hits = cache.get("ir_hits")
    hits_s = str(hits) if hits is not None else "?"
    miss = cache.get("ir_misses_total")
    miss_s = str(miss) if miss is not None else "?"
    fmiss = cache.get("flight_ir_misses")
    fmiss_s = f"+{fmiss}" if fmiss is not None else "n/a"
    fskip = cache.get("flight_skipped_draws", 0)
    return (
        f"{prefix}: {status} (compiler={comp}, shards={shards_s}, "
        f"ir_hits={hits_s}, ir_misses={miss_s}, flight_ir_misses={fmiss_s}, flight_skipped={fskip})"
    )


def print_single(res: dict[str, Any]) -> None:
    print(f"=== WinMac Metal Score: {res['label']} ===")
    print(format_cache_line(res.get("cache")))
    if res.get("errors"):
        print(f"  ERRORS: {res['errors']}")
    if not res["passes"]:
        print("  No pass markers found in scenario.jsonl / phase-markers.json.")
    for p in res["passes"]:
        label = f"P{p['index']} ({p['name']})"
        if p.get("error"):
            print(f"  {label}: ERROR={p['error']}")
        for line in format_stats_line(label, p["stats"], p["qpc_seconds"], p["slice_mode"]):
            print(line)
    if len(res["passes"]) > 1:
        for line in format_stats_line("OVERALL", res["overall"]):
            print(line)
    pres = res["presents"]
    if pres["rows"] == 0:
        print("  presents.csv: 0 rows (expected on WINMAC_GPU=metal)")
    else:
        print(f"  presents.csv: {pres['rows']} rows")
        for pp in pres.get("passes", []):
            print(
                f"    P{pp['index']} ({pp['name']}) DXGI: frames={pp['frames']} "
                f"fps={pp['fps']:.2f} p50={pp['p50_ms']:.1f}ms p95={pp['p95_ms']:.1f}ms p99={pp['p99_ms']:.1f}ms"
            )


def print_compare(a: dict[str, Any], b: dict[str, Any]) -> None:
    print(f"=== WinMac Bench Compare ===")
    print(f"  A: {a['label']}")
    print(format_cache_line(a.get("cache"), prefix="     cache A"))
    print(f"  B: {b['label']}")
    print(format_cache_line(b.get("cache"), prefix="     cache B"))
    if not (a.get("cache") or {}).get("warm") or not (b.get("cache") or {}).get("warm"):
        print("  WARNING: COLD CACHE DETECTED — comparison may be tainted by shader compilation!")
    sa, sb = a["overall"], b["overall"]
    if not sa.get("windows") or not sb.get("windows"):
        print("  Cannot compare: one or both runs have 0 measured windows.")
        return

    metrics: list[tuple[str, str, str, int]] = [
        ("fps_med", "fps (med)", "fps", 2),
        ("fps_mean", "fps (mean)", "fps", 2),
        ("frame_ms_med", "frame_ms (med)", "ms", 2),
        ("gpu_ms_med", "gpu_ms (med)", "ms", 2),
        ("gpu_ms_mean", "gpu_ms (mean)", "ms", 2),
        ("cpu_gap_ms_med", "cpu_gap_ms (med)", "ms", 2),
        ("p50_ms", "p50_ms", "ms", 2),
        ("p95_ms", "p95_ms", "ms", 2),
        ("p99_ms", "p99_ms", "ms", 2),
        ("worst_ms_max", "worst_ms (max)", "ms", 0),
        ("hitches", "hitches", "", 0),
        ("gpu_errors", "gpu_errors", "", 0),
        ("skipped_draws", "skipped_draws", "", 0),
    ]
    print(f"  {'Metric':<18} {'A':>10} {'B':>10} {'Delta (B-A)':>12} {'%':>8}")
    print("  " + "-" * 62)
    for key, label, unit, dec in metrics:
        if key not in sa or key not in sb:
            continue
        va, vb = float(sa[key]), float(sb[key])
        d = vb - va
        pct = f"{(d / va * 100.0):+.1f}%" if va != 0 else "n/a"
        fmt = f".{dec}f"
        suffix = f" {unit}" if unit else ""
        print(f"  {label:<18} {va:>10{fmt}} {vb:>10{fmt}} {d:>+12{fmt}} {pct:>8}{suffix}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Slice and score WinMac Metal logs using scenario.jsonl phase markers.")
    ap.add_argument("run_dir", nargs="?", type=Path, help="Run directory containing winmac.log and scenario.jsonl")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("RUN_A", "RUN_B"), help="Compare two run directories")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    if args.compare:
        res_a = score_run(args.compare[0])
        res_b = score_run(args.compare[1])
        if args.json:
            print(json.dumps({"a": res_a, "b": res_b}, indent=2))
        else:
            print_single(res_a)
            print()
            print_single(res_b)
            print()
            print_compare(res_a, res_b)
        return 0

    if not args.run_dir:
        ap.error("provide <run_dir> or --compare RUN_A RUN_B")

    res = score_run(args.run_dir)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print_single(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
