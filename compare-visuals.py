#!/usr/bin/env python3
"""Compare visual checkpoint captures between Reference and Candidate runs.

Pure Python 3.11+ stdlib + ffmpeg (no pip dependencies).
Computes SSIM, PSNR, signalstats luma/saturation, an 8x8 spatial tile diff map
with worst-tile localization, generates side-by-side contact sheets and 1:1
zoomed crops of the worst region, parses optional WINMAC_METAL_FRAME_LEVELS
flicker telemetry, and optionally runs a Gemini or local omlx vision judge.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_API_KEY_FILE = Path.home() / ".config/winmac-visual/gemini.env"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

GRID_X = 8
GRID_Y = 8
TILE_W = 40
TILE_H = 22
PIPE_W = GRID_X * TILE_W  # 320
PIPE_H = GRID_Y * TILE_H  # 176

SSIM_RE = re.compile(r"All:([0-9.]+)")
PSNR_RE = re.compile(r"average:([0-9.]+|inf)")
SIG_YAVG_RE = re.compile(r"lavfi\.signalstats\.YAVG=([0-9.]+)")
SIG_YMIN_RE = re.compile(r"lavfi\.signalstats\.YMIN=([0-9.]+)")
SIG_YMAX_RE = re.compile(r"lavfi\.signalstats\.YMAX=([0-9.]+)")
SIG_SATAVG_RE = re.compile(r"lavfi\.signalstats\.SATAVG=([0-9.]+)")
FRAME_LEVELS_RE = re.compile(r"frame levels t=(\d+) n=\d+ (?:from=\d+ )?m=([\d,]+) w=([\d,]+)")


def resolve_shots_dir(path: Path) -> tuple[Path, Path]:
    """Return (run_dir, shots_dir) from either a run dir or direct shots dir."""
    p = path.resolve()
    if (p / "visual-shots").is_dir():
        return p, p / "visual-shots"
    return p.parent, p


def load_manifest(shots_dir: Path) -> dict[str, Any]:
    mf = shots_dir / "manifest.json"
    if mf.is_file():
        try:
            return json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def list_checkpoint_images(shots_dir: Path) -> dict[str, Path]:
    """Map checkpoint label -> representative PNG path."""
    out: dict[str, Path] = {}
    if not shots_dir.is_dir():
        return out
    for p in sorted(shots_dir.glob("*.png")):
        if p.name.endswith("-sheet.png") or p.name.endswith("-zoom.png"):
            continue
        stem = p.stem
        # Collapse burst frames (<label>-b0.png) to <label> if primary isn't present
        m = re.match(r"^(.+)-b(\d+)$", stem)
        if m:
            base, idx = m.group(1), int(m.group(2))
            if base not in out and idx == 0:
                out[base] = p
        else:
            out[stem] = p
    return out


def probe_image_size(img: Path) -> tuple[int, int]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        str(img),
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    w_s, h_s = out.splitlines()[0].split("x")
    return int(w_s), int(h_s)


def run_ffmpeg_ssim_psnr(ref: Path, cand: Path, ref_w: int, ref_h: int, need_scale: bool) -> dict[str, float | None]:
    if need_scale:
        lavfi = (
            f"[1:v]scale={ref_w}:{ref_h}:flags=bicubic[c];"
            "[0:v]split=2[r1][r2];[c]split=2[c1][c2];"
            "[r1][c1]ssim;[r2][c2]psnr"
        )
    else:
        lavfi = "[0:v]split=2[r1][r2];[1:v]split=2[c1][c2];[r1][c1]ssim;[r2][c2]psnr"
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(ref), "-i", str(cand), "-lavfi", lavfi, "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc.stderr
    ssim_m = SSIM_RE.search(stderr)
    psnr_m = PSNR_RE.search(stderr)
    ssim_val = float(ssim_m.group(1)) if ssim_m else None
    psnr_val: float | None = None
    if psnr_m:
        psnr_val = 99.99 if psnr_m.group(1) == "inf" else float(psnr_m.group(1))
    return {"ssim": ssim_val, "psnr": psnr_val}


def run_ffmpeg_signalstats(img: Path) -> dict[str, float | None]:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", str(img),
            "-vf", "signalstats,metadata=mode=print:file=-",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    text = proc.stdout + "\n" + proc.stderr
    def grab(rx: re.Pattern[str]) -> float | None:
        m = rx.search(text)
        return float(m.group(1)) if m else None
    return {
        "yavg": grab(SIG_YAVG_RE),
        "ymin": grab(SIG_YMIN_RE),
        "ymax": grab(SIG_YMAX_RE),
        "satavg": grab(SIG_SATAVG_RE),
    }


def read_rgb24_downscaled(img: Path) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(img),
            "-vf", f"scale={PIPE_W}:{PIPE_H}:flags=area,format=rgb24",
            "-frames:v", "1",
            "-f", "rawvideo", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    expected = PIPE_W * PIPE_H * 3
    if len(proc.stdout) != expected:
        raise RuntimeError(f"unexpected rawvideo size for {img}: {len(proc.stdout)} != {expected}")
    return proc.stdout


def analyze_tile_diff(ref: Path, cand: Path) -> dict[str, Any]:
    r_bytes = read_rgb24_downscaled(ref)
    c_bytes = read_rgb24_downscaled(cand)
    n_px = PIPE_W * PIPE_H

    tile_sum = [0.0] * (GRID_X * GRID_Y)
    tile_vals: list[list[float]] = [[] for _ in range(GRID_X * GRID_Y)]
    total_diff = 0.0
    ref_black = 0
    cand_black = 0
    cand_hot = 0

    for y in range(PIPE_H):
        ty = y // TILE_H
        row_off = y * PIPE_W * 3
        for x in range(PIPE_W):
            tx = x // TILE_W
            off = row_off + x * 3
            rr, rg, rb = r_bytes[off], r_bytes[off + 1], r_bytes[off + 2]
            cr, cg, cb = c_bytes[off], c_bytes[off + 1], c_bytes[off + 2]
            if rr < 4 and rg < 4 and rb < 4:
                ref_black += 1
            if cr < 4 and cg < 4 and cb < 4:
                cand_black += 1
            if cr >= 252 or cg >= 252 or cb >= 252:
                cand_hot += 1
            d = (abs(rr - cr) + abs(rg - cg) + abs(rb - cb)) / 3.0
            total_diff += d
            ti = ty * GRID_X + tx
            tile_sum[ti] += d
            tile_vals[ti].append(d)

    tile_n = TILE_W * TILE_H
    best_ti = 0
    best_mean = -1.0
    grid: list[list[float]] = [[0.0] * GRID_X for _ in range(GRID_Y)]
    for ty in range(GRID_Y):
        for tx in range(GRID_X):
            ti = ty * GRID_X + tx
            m = tile_sum[ti] / tile_n
            grid[ty][tx] = round(m, 2)
            if m > best_mean:
                best_mean = m
                best_ti = ti

    w_tx = best_ti % GRID_X
    w_ty = best_ti // GRID_X
    vals = sorted(tile_vals[best_ti])
    p95 = vals[min(len(vals) - 1, int(0.95 * len(vals)))]

    return {
        "global_mean_abs_diff": round(total_diff / n_px, 3),
        "worst_tile": [w_tx, w_ty],
        "worst_tile_mean_diff": round(best_mean, 3),
        "worst_tile_p95_diff": round(p95, 3),
        "ref_black_pct": round(100.0 * ref_black / n_px, 2),
        "cand_black_pct": round(100.0 * cand_black / n_px, 2),
        "cand_hot_pct": round(100.0 * cand_hot / n_px, 2),
        "grid_8x8": grid,
    }


def build_composites(
    ref: Path,
    cand: Path,
    ref_w: int,
    ref_h: int,
    need_scale: bool,
    worst_tile: list[int],
    diff_gain: int,
    sheet_out: Path,
    zoom_out: Path,
) -> dict[str, int]:
    tx, ty = worst_tile
    panel_w, panel_h = 960, 540
    bar_h = 8

    # Box in 960x540 panel space for worst 8x8 tile
    bx = int(round(tx * panel_w / GRID_X))
    by = int(round(ty * panel_h / GRID_Y)) + bar_h
    bw = int(round(panel_w / GRID_X))
    bh = int(round(panel_h / GRID_Y))

    cand_prep = f"[1:v]scale={ref_w}:{ref_h}:flags=bicubic,format=rgb24[c0];" if need_scale else "[1:v]format=rgb24[c0];"
    gain_expr = f"clip(val*{diff_gain},0,255)"

    sheet_filter = (
        "[0:v]format=rgb24,split=2[r_p][r_d];"
        f"{cand_prep}"
        "[c0]split=2[c_p][c_d];"
        f"[r_d][c_d]blend=all_mode=difference,lutrgb=r='{gain_expr}':g='{gain_expr}':b='{gain_expr}'[diff_raw];"
        f"[r_p]scale={panel_w}:{panel_h}:flags=bicubic,pad={panel_w}:{panel_h + bar_h}:0:{bar_h}:color=0x22c55e[p1];"
        f"[c_p]scale={panel_w}:{panel_h}:flags=bicubic,pad={panel_w}:{panel_h + bar_h}:0:{bar_h}:color=0x3b82f6[p2];"
        f"[diff_raw]scale={panel_w}:{panel_h}:flags=bicubic,pad={panel_w}:{panel_h + bar_h}:0:{bar_h}:color=0xef4444,"
        f"drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=red@0.95:t=3[p3];"
        "[p1][p2][p3]hstack=inputs=3[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(ref), "-i", str(cand),
            "-filter_complex", sheet_filter,
            "-map", "[out]", "-frames:v", "1", str(sheet_out),
        ],
        check=True,
    )

    # 1:1 native resolution crop centered on worst tile
    cw = min(512, ref_w)
    ch = min(512, ref_h)
    center_x = int(round((tx + 0.5) * ref_w / GRID_X))
    center_y = int(round((ty + 0.5) * ref_h / GRID_Y))
    cx = max(0, min(ref_w - cw, center_x - cw // 2))
    cy = max(0, min(ref_h - ch, center_y - ch // 2))

    zoom_filter = (
        f"[0:v]format=rgb24,crop={cw}:{ch}:{cx}:{cy},split=2[rz_p][rz_d];"
        f"{cand_prep}"
        f"[c0]crop={cw}:{ch}:{cx}:{cy},split=2[cz_p][cz_d];"
        f"[rz_d][cz_d]blend=all_mode=difference,lutrgb=r='{gain_expr}':g='{gain_expr}':b='{gain_expr}'[dz];"
        f"[rz_p]pad={cw}:{ch + bar_h}:0:{bar_h}:color=0x22c55e[z1];"
        f"[cz_p]pad={cw}:{ch + bar_h}:0:{bar_h}:color=0x3b82f6[z2];"
        f"[dz]pad={cw}:{ch + bar_h}:0:{bar_h}:color=0xef4444[z3];"
        "[z1][z2][z3]hstack=inputs=3[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(ref), "-i", str(cand),
            "-filter_complex", zoom_filter,
            "-map", "[out]", "-frames:v", "1", str(zoom_out),
        ],
        check=True,
    )
    return {"cx": cx, "cy": cy, "cw": cw, "ch": ch}


def parse_frame_levels(log_path: Path) -> dict[str, Any] | None:
    if not log_path.is_file():
        return None
    means: list[float] = []
    whites: list[int] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = FRAME_LEVELS_RE.search(line)
        if m:
            means.extend(int(x) / 10.0 for x in m.group(2).split(","))
            whites.extend(int(x) for x in m.group(3).split(","))
    n = len(means)
    if not n:
        return None
    def med(v: list[Any]) -> Any:
        s = sorted(v)
        return s[len(s) // 2]
    all_med = med(means)
    kinds: list[str] = []
    for i in range(n):
        a, b = max(0, i - 15), min(n, i + 16)
        mm, mw = med(means[a:b]), med(whites[a:b])
        if means[i] < max(2.0, all_med * 0.06):
            k = "K"
        elif mw >= 20 and whites[i] < mw / 2:
            k = "n"
        elif means[i] < mm * 0.9:
            k = "d"
        elif means[i] > mm * 1.1:
            k = "b"
        else:
            k = "."
        kinds.append(k)
    flashes = sum(1 for i in range(n) if kinds[i] != "." and (i == 0 or kinds[i - 1] == "."))
    jumps = sum(
        1 for i in range(1, n)
        if means[i - 1] > 0 and abs(means[i] - means[i - 1]) / means[i - 1] >= 0.10
    )
    return {
        "frames": n,
        "level_median": round(all_med, 2),
        "bloom_median": med(whites),
        "flashes": flashes,
        "flashes_per_1000": round(flashes * 1000.0 / n, 1),
        "no_bloom": kinds.count("n"),
        "dark": kinds.count("d"),
        "bright": kinds.count("b"),
        "black": kinds.count("K"),
        "jumps_10pct": jumps,
    }


def resolve_gemini_api_key(key_file: Path) -> str | None:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    if not key_file.is_file():
        return None
    for raw in key_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
        else:
            val = line.strip('"').strip("'")
            if val:
                return val
    return None


def build_judge_prompt(ckpt: str, context: str, metrics: dict[str, Any], noise_floor: dict[str, Any] | None) -> str:
    nf_text = ""
    if noise_floor:
        nf_text = (
            f"\nBaseline-vs-Baseline noise floor at this checkpoint: "
            f"SSIM={noise_floor.get('ssim')}, PSNR={noise_floor.get('psnr')} dB, "
            f"worst_tile_mean_diff={noise_floor.get('worst_tile_mean_diff')}."
        )
    return (
        "You are a graphics QA engineer auditing a live 3D game rendering A/B test on Apple Silicon Metal.\n"
        f"Context: {context}\n"
        f"Checkpoint: {ckpt}\n"
        f"Numeric metrics: SSIM={metrics.get('ssim')}, PSNR={metrics.get('psnr')} dB, "
        f"luma_delta={metrics.get('luma_delta')}, worst_tile={metrics.get('worst_tile')} "
        f"(mean_diff={metrics.get('worst_tile_mean_diff')}, p95={metrics.get('worst_tile_p95_diff')}), "
        f"ref_black_pct={metrics.get('ref_black_pct')}%, cand_black_pct={metrics.get('cand_black_pct')}%.{nf_text}\n\n"
        "You are given TWO images:\n"
        "1) Full-frame contact sheet: LEFT (green top bar) = Reference, MIDDLE (blue top bar) = Candidate, "
        "RIGHT (red top bar) = 6x amplified absolute difference with a red box marking the worst 8x8 tile.\n"
        "2) 1:1 native-resolution zoomed crop of that red-boxed region: LEFT (green) = Reference, "
        "MIDDLE (blue) = Candidate, RIGHT (red) = 6x amplified diff.\n\n"
        "IMPORTANT — IGNORE expected harmless world variance between two live runs:\n"
        "- Cars/vehicles or pedestrians in different positions or different models\n"
        "- Cloud drift, minor foliage wind sway, tiny sub-pixel camera or TAA jitter\n\n"
        "FLAG real GPU/rendering regressions:\n"
        "- Missing or clipped geometry, buildings, foliage/trees, props, decals, or overhead wires\n"
        "- Missing, detached, or corrupted shadows\n"
        "- Black/magenta/neon/NaN blocks, checkerboard tiles, or geometry spikes\n"
        "- Whole-scene lighting, GI, RT reflection, bloom, or exposure breakage\n"
        "- Severe ghosting/smearing or corrupted UI/HUD\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "verdict": "PASS" | "WARN" | "FAIL",\n'
        '  "confidence": 0.0,\n'
        '  "summary": "1-2 concise sentences",\n'
        '  "issues": [{"category": "geometry|foliage|shadows|lighting|corruption|flicker|upscaling|other", '
        '"severity": "low|medium|high", "region": "...", "detail": "..."}],\n'
        '  "ignored_world_variance": "brief note of harmless differences ignored"\n'
        "}"
    )


def call_gemini_judge(
    api_key: str,
    model: str,
    prompt: str,
    sheet_png: Path,
    zoom_png: Path,
) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    sheet_b64 = base64.b64encode(sheet_png.read_bytes()).decode("ascii")
    zoom_b64 = base64.b64encode(zoom_png.read_bytes()).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": sheet_b64}},
                    {"inline_data": {"mime_type": "image/png", "data": zoom_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        return {"verdict": "WARN", "summary": f"Gemini HTTP {exc.code}: {err_body}", "issues": []}
    except Exception as exc:
        return {"verdict": "WARN", "summary": f"Gemini request error: {exc}", "issues": []}

    usage = body.get("usageMetadata") or {}
    text = ""
    for cand in body.get("candidates") or []:
        parts = (cand.get("content") or {}).get("parts") or []
        for part in parts:
            if "text" in part:
                text += part["text"]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {"verdict": "WARN", "summary": f"Unparseable Gemini response: {text[:240]}", "issues": []}
    parsed["usage"] = usage
    return parsed


def call_omlx_judge(
    base_url: str,
    model: str,
    prompt: str,
    sheet_png: Path,
    zoom_png: Path,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    sheet_b64 = base64.b64encode(sheet_png.read_bytes()).decode("ascii")
    zoom_b64 = base64.b64encode(zoom_png.read_bytes()).decode("ascii")
    payload = {
        "model": model or "default",
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{sheet_b64}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{zoom_b64}"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    tok = os.environ.get("OMLX_API_KEY", "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"verdict": "WARN", "summary": f"omlx request error: {exc}", "issues": []}
    text = (((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        parsed = json.loads(m.group(0) if m else text)
    except json.JSONDecodeError:
        parsed = {"verdict": "WARN", "summary": f"Unparseable omlx response: {text[:240]}", "issues": []}
    parsed["usage"] = body.get("usage") or {}
    return parsed


def deterministic_gate(metrics: dict[str, Any], noise_floor: dict[str, Any] | None) -> tuple[str, list[str]]:
    reasons: list[str] = []
    verdict = "PASS"
    ref_blk = metrics.get("ref_black_pct", 0.0)
    cand_blk = metrics.get("cand_black_pct", 0.0)
    ssim = metrics.get("ssim")
    luma_d = metrics.get("luma_delta")

    if cand_blk > 95.0 and ref_blk < 80.0:
        verdict = "FAIL"
        reasons.append(f"candidate frame nearly solid black ({cand_blk:.1f}% black vs ref {ref_blk:.1f}%)")
    if ssim is not None:
        if noise_floor and noise_floor.get("ssim") is not None:
            nf_ssim = float(noise_floor["ssim"])
            if ssim < max(0.35, nf_ssim - 0.25):
                verdict = "FAIL"
                reasons.append(f"SSIM {ssim:.4f} far below noise floor {nf_ssim:.4f}")
            elif ssim < nf_ssim - 0.10 and verdict == "PASS":
                verdict = "WARN"
                reasons.append(f"SSIM {ssim:.4f} below noise floor {nf_ssim:.4f}")
        elif ssim < 0.40:
            verdict = "FAIL"
            reasons.append(f"extreme SSIM collapse ({ssim:.4f})")
        elif ssim < 0.70 and verdict == "PASS":
            verdict = "WARN"
            reasons.append(f"low SSIM ({ssim:.4f})")
    if luma_d is not None and abs(luma_d) > 15.0 and verdict == "PASS":
        verdict = "WARN"
        reasons.append(f"large luma shift ({luma_d:+.1f})")
    return verdict, reasons


def combine_verdict(a: str, b: str) -> str:
    rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    return a if rank.get(a, 0) >= rank.get(b, 0) else b


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare visual checkpoint PNGs with ffmpeg + optional vision judge.")
    ap.add_argument("ref_dir", type=Path, help="Reference run dir or visual-shots dir")
    ap.add_argument("cand_dir", type=Path, help="Candidate run dir or visual-shots dir")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for composites and reports")
    ap.add_argument("--baseline2", type=Path, help="Optional second baseline run dir for noise-floor calibration")
    ap.add_argument("--label-ref", default="ref", help="Display label for reference arm")
    ap.add_argument("--label-cand", default="cand", help="Display label for candidate arm")
    ap.add_argument("--context", default="WinMac visual A/B comparison", help="Context string for judge prompt")
    ap.add_argument("--judge", choices=("auto", "none", "gemini", "omlx"), default="auto")
    ap.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    ap.add_argument("--api-key-file", type=Path, default=DEFAULT_API_KEY_FILE)
    ap.add_argument("--omlx-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--omlx-model", default="")
    ap.add_argument("--diff-gain", type=int, default=6, help="Amplification multiplier for diff panel (default: 6)")
    args = ap.parse_args()

    ref_run, ref_shots_dir = resolve_shots_dir(args.ref_dir)
    cand_run, cand_shots_dir = resolve_shots_dir(args.cand_dir)
    ref2_shots_dir: Path | None = None
    if args.baseline2 is not None:
        _, ref2_shots_dir = resolve_shots_dir(args.baseline2)

    ref_imgs = list_checkpoint_images(ref_shots_dir)
    cand_imgs = list_checkpoint_images(cand_shots_dir)
    ref2_imgs = list_checkpoint_images(ref2_shots_dir) if ref2_shots_dir else {}

    matched = sorted(set(ref_imgs) & set(cand_imgs))
    if not matched:
        print(
            f"error: no matched checkpoint PNGs between {ref_shots_dir} ({list(ref_imgs)}) "
            f"and {cand_shots_dir} ({list(cand_imgs)})",
            file=sys.stderr,
        )
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    ref_manifest = load_manifest(ref_shots_dir)
    cand_manifest = load_manifest(cand_shots_dir)
    ref_meta_by_label = {s.get("label"): s for s in (ref_manifest.get("shots") or []) if isinstance(s, dict)}
    cand_meta_by_label = {s.get("label"): s for s in (cand_manifest.get("shots") or []) if isinstance(s, dict)}

    # Resolve judge backend
    active_judge = args.judge
    gemini_key: str | None = None
    if active_judge in ("auto", "gemini"):
        gemini_key = resolve_gemini_api_key(args.api_key_file)
        if active_judge == "auto":
            active_judge = "gemini" if gemini_key else "none"
        elif active_judge == "gemini" and not gemini_key:
            print(
                f"error: --judge gemini requested but GEMINI_API_KEY not set and {args.api_key_file} missing",
                file=sys.stderr,
            )
            return 1

    records: list[dict[str, Any]] = []
    overall = "PASS"
    total_prompt_toks = 0
    total_cand_toks = 0

    for ckpt in matched:
        ref_p = ref_imgs[ckpt]
        cand_p = cand_imgs[ckpt]
        rw, rh = probe_image_size(ref_p)
        cw, ch = probe_image_size(cand_p)
        need_scale = (rw != cw or rh != ch)

        sp = run_ffmpeg_ssim_psnr(ref_p, cand_p, rw, rh, need_scale)
        sig_r = run_ffmpeg_signalstats(ref_p)
        sig_c = run_ffmpeg_signalstats(cand_p)
        tiles = analyze_tile_diff(ref_p, cand_p)

        luma_delta: float | None = None
        if sig_r["yavg"] is not None and sig_c["yavg"] is not None:
            luma_delta = round(sig_c["yavg"] - sig_r["yavg"], 2)

        sheet_path = args.out / f"{ckpt}-sheet.png"
        zoom_path = args.out / f"{ckpt}-zoom.png"
        crop_box = build_composites(
            ref=ref_p,
            cand=cand_p,
            ref_w=rw,
            ref_h=rh,
            need_scale=need_scale,
            worst_tile=tiles["worst_tile"],
            diff_gain=args.diff_gain,
            sheet_out=sheet_path,
            zoom_out=zoom_path,
        )

        noise_floor: dict[str, Any] | None = None
        if ckpt in ref2_imgs:
            r2_p = ref2_imgs[ckpt]
            r2w, r2h = probe_image_size(r2_p)
            nf_sp = run_ffmpeg_ssim_psnr(ref_p, r2_p, rw, rh, (rw != r2w or rh != r2h))
            nf_tiles = analyze_tile_diff(ref_p, r2_p)
            noise_floor = {
                "ssim": nf_sp["ssim"],
                "psnr": nf_sp["psnr"],
                "worst_tile_mean_diff": nf_tiles["worst_tile_mean_diff"],
            }

        metrics: dict[str, Any] = {
            "ref_size": [rw, rh],
            "cand_size": [cw, ch],
            "resized_candidate": need_scale,
            "ssim": round(sp["ssim"], 5) if sp["ssim"] is not None else None,
            "psnr": round(sp["psnr"], 2) if sp["psnr"] is not None else None,
            "ref_yavg": sig_r["yavg"],
            "cand_yavg": sig_c["yavg"],
            "luma_delta": luma_delta,
            "crop_box": crop_box,
            **tiles,
        }
        gate_verdict, gate_reasons = deterministic_gate(metrics, noise_floor)

        judge_res: dict[str, Any] | None = None
        if active_judge == "gemini" and gemini_key:
            prompt = build_judge_prompt(ckpt, args.context, metrics, noise_floor)
            judge_res = call_gemini_judge(gemini_key, args.gemini_model, prompt, sheet_path, zoom_path)
            u = judge_res.get("usage") or {}
            total_prompt_toks += int(u.get("promptTokenCount") or 0)
            total_cand_toks += int(u.get("candidatesTokenCount") or 0)
        elif active_judge == "omlx":
            prompt = build_judge_prompt(ckpt, args.context, metrics, noise_floor)
            judge_res = call_omlx_judge(args.omlx_url, args.omlx_model, prompt, sheet_path, zoom_path)

        ckpt_verdict = gate_verdict
        if judge_res and isinstance(judge_res.get("verdict"), str):
            jv = judge_res["verdict"].upper()
            if jv in ("PASS", "WARN", "FAIL"):
                ckpt_verdict = combine_verdict(ckpt_verdict, jv)
        overall = combine_verdict(overall, ckpt_verdict)

        cap_r = (ref_meta_by_label.get(ckpt) or {}).get("capture_method", "file")
        cap_c = (cand_meta_by_label.get(ckpt) or {}).get("capture_method", "file")
        records.append({
            "checkpoint": ckpt,
            "ref_image": str(ref_p),
            "cand_image": str(cand_p),
            "sheet_image": str(sheet_path),
            "zoom_image": str(zoom_path),
            "capture_ref": cap_r,
            "capture_cand": cap_c,
            "metrics": metrics,
            "noise_floor": noise_floor,
            "deterministic_verdict": gate_verdict,
            "deterministic_reasons": gate_reasons,
            "judge": judge_res,
            "verdict": ckpt_verdict,
        })

    ref_levels = parse_frame_levels(ref_run / "winmac.log")
    cand_levels = parse_frame_levels(cand_run / "winmac.log")

    report = {
        "context": args.context,
        "label_ref": args.label_ref,
        "label_cand": args.label_cand,
        "ref_dir": str(ref_shots_dir),
        "cand_dir": str(cand_shots_dir),
        "out_dir": str(args.out.resolve()),
        "judge_backend": active_judge,
        "gemini_model": args.gemini_model if active_judge == "gemini" else None,
        "overall_verdict": overall,
        "token_usage": {
            "prompt_tokens": total_prompt_toks,
            "output_tokens": total_cand_toks,
        } if active_judge == "gemini" else None,
        "frame_levels_ref": ref_levels,
        "frame_levels_cand": cand_levels,
        "checkpoints": records,
    }
    json_path = args.out / "visual-report.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Build Markdown report
    md_lines = [
        f"# Visual A/B Report — {args.context}",
        "",
        f"- **Overall verdict:** `{overall}`",
        f"- **Reference (`{args.label_ref}`):** `{ref_shots_dir}`",
        f"- **Candidate (`{args.label_cand}`):** `{cand_shots_dir}`",
        f"- **Judge backend:** `{active_judge}`" + (f" (`{args.gemini_model}`)" if active_judge == "gemini" else ""),
    ]
    if active_judge == "gemini":
        md_lines.append(f"- **Gemini tokens:** prompt={total_prompt_toks}, output={total_cand_toks}")
    md_lines.append("")
    md_lines.append("| Checkpoint | Capture (ref/cand) | Size | SSIM | PSNR (dB) | Worst Tile Δ | Luma Δ | Verdict | Notes |")
    md_lines.append("|---|---|---|---:|---:|---:|---:|---|---|")
    for r in records:
        m = r["metrics"]
        ssim_s = f"{m['ssim']:.4f}" if m["ssim"] is not None else "-"
        if r["noise_floor"] and r["noise_floor"].get("ssim") is not None:
            ssim_s += f" (nf {r['noise_floor']['ssim']:.4f})"
        psnr_s = f"{m['psnr']:.2f}" if m["psnr"] is not None else "-"
        luma_s = f"{m['luma_delta']:+.1f}" if m["luma_delta"] is not None else "-"
        size_s = f"{m['ref_size'][0]}x{m['ref_size'][1]}"
        note_parts = list(r["deterministic_reasons"])
        if r["judge"] and r["judge"].get("summary"):
            note_parts.append(str(r["judge"]["summary"]))
        notes = "; ".join(note_parts).replace("|", "/") or "clean"
        md_lines.append(
            f"| `{r['checkpoint']}` | `{r['capture_ref']}` / `{r['capture_cand']}` | {size_s} "
            f"| {ssim_s} | {psnr_s} | {m['worst_tile_mean_diff']:.2f} @ {tuple(m['worst_tile'])} "
            f"| {luma_s} | **{r['verdict']}** | {notes} |"
        )

    if ref_levels or cand_levels:
        md_lines.extend(["", "## Frame Levels (Temporal Flicker)", ""])
        if ref_levels:
            md_lines.append(f"- **Reference:** {json.dumps(ref_levels)}")
        if cand_levels:
            md_lines.append(f"- **Candidate:** {json.dumps(cand_levels)}")

    md_lines.extend(["", "## Contact Sheets & Worst-Tile Zooms", ""])
    for r in records:
        md_lines.append(f"- `{r['checkpoint']}`: [sheet]({r['sheet_image']}) | [zoom]({r['zoom_image']})")

    md_path = args.out / "visual-report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(md_path.read_text(encoding="utf-8"))
    if overall == "FAIL":
        return 3
    if overall == "WARN":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
