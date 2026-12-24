#!/usr/bin/env python3
"""Temporal blink / flicker analyzer for consecutive-frame visual bursts.

Pure Python 3.11+ stdlib + ffmpeg (no pip dependencies).
For each checkpoint burst (<ckpt>-b0.png .. <ckpt>-b{N-1}.png):
  - Computes per-frame signalstats luma (YAVG) and adjacent-frame SSIM / PSNR
  - Computes 2nd-order temporal blink residual:
      blink[k] = |frame[k] - 0.5 * (frame[k-1] + frame[k+1])|
    over an 8x8 tile grid (plus separately over the upper/far-scenery region ty=0..4)
  - Generates per-checkpoint:
      <ckpt>-blink-sheet.png        (b_{k-1} | b_k | 8x blink residual with red worst & yellow upper boxes)
      <ckpt>-blink-triplet-zoom.png (1:1 512x512 crop of worst tile across b_{k-1} | b_k | b_{k+1})
      <ckpt>-upper-triplet-zoom.png (1:1 512x512 crop of upper/far-scenery worst tile across b_{k-1} | b_k | b_{k+1})
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

GRID_X = 8
GRID_Y = 8
TILE_W = 40
TILE_H = 22
PIPE_W = GRID_X * TILE_W  # 320
PIPE_H = GRID_Y * TILE_H  # 176
UPPER_MAX_TY = 4  # ty in 0..4 (top ~62.5% of frame: sky, far skyline, far trees/buildings)

BURST_RE = re.compile(r"^(.+)-b(\d+)$")
SSIM_RE = re.compile(r"All:([0-9.]+)")
PSNR_RE = re.compile(r"average:([0-9.]+|inf)")
SIG_YAVG_RE = re.compile(r"lavfi\.signalstats\.YAVG=([0-9.]+)")


def resolve_shots_dir(path: Path) -> Path:
    p = path.resolve()
    if (p / "visual-shots").is_dir():
        return p / "visual-shots"
    return p


def discover_bursts(shots_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for p in sorted(shots_dir.glob("*.png")):
        m = BURST_RE.match(p.stem)
        if m:
            groups[m.group(1)].append((int(m.group(2)), p))
    out: dict[str, list[Path]] = {}
    for ckpt, items in sorted(groups.items()):
        items.sort(key=lambda t: t[0])
        if len(items) >= 3:
            out[ckpt] = [p for _, p in items]
    return out


def probe_image_size(img: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(img),
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    w_s, h_s = out.splitlines()[0].split("x")
    return int(w_s), int(h_s)


def run_ssim_psnr(a: Path, b: Path) -> tuple[float | None, float | None]:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", str(a), "-i", str(b),
            "-lavfi", "[0:v]split=2[a1][a2];[1:v]split=2[b1][b2];[a1][b1]ssim;[a2][b2]psnr",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    sm = SSIM_RE.search(proc.stderr)
    pm = PSNR_RE.search(proc.stderr)
    ssim = float(sm.group(1)) if sm else None
    psnr = None
    if pm:
        psnr = 99.99 if pm.group(1) == "inf" else float(pm.group(1))
    return ssim, psnr


def run_yavg(img: Path) -> float | None:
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
    m = SIG_YAVG_RE.search(proc.stdout + "\n" + proc.stderr)
    return float(m.group(1)) if m else None


def read_rgb24_small(img: Path) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(img),
            "-vf", f"scale={PIPE_W}:{PIPE_H}:flags=area,format=rgb24",
            "-frames:v", "1", "-f", "rawvideo", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    expected = PIPE_W * PIPE_H * 3
    if len(proc.stdout) != expected:
        raise RuntimeError(f"unexpected rgb24 length for {img}: {len(proc.stdout)} != {expected}")
    return proc.stdout


def analyze_temporal_blink(frames: list[Path]) -> dict[str, Any]:
    raws = [read_rgb24_small(p) for p in frames]
    n_px = PIPE_W * PIPE_H
    tile_n = TILE_W * TILE_H

    best_global_mean = -1.0
    best_k = 1
    best_tile = [0, 0]
    best_tile_mean = -1.0
    best_tile_p95 = 0.0

    upper_best_k = 1
    upper_best_tile = [0, 0]
    upper_best_mean = -1.0
    upper_best_p95 = 0.0

    per_k: list[dict[str, Any]] = []

    for k in range(1, len(raws) - 1):
        prev_b = raws[k - 1]
        cur_b = raws[k]
        next_b = raws[k + 1]
        tile_sum = [0.0] * (GRID_X * GRID_Y)
        tile_vals: list[list[float]] = [[] for _ in range(GRID_X * GRID_Y)]
        total = 0.0
        for y in range(PIPE_H):
            ty = y // TILE_H
            row_off = y * PIPE_W * 3
            for x in range(PIPE_W):
                tx = x // TILE_W
                off = row_off + x * 3
                dr = abs(cur_b[off] - 0.5 * (prev_b[off] + next_b[off]))
                dg = abs(cur_b[off + 1] - 0.5 * (prev_b[off + 1] + next_b[off + 1]))
                db = abs(cur_b[off + 2] - 0.5 * (prev_b[off + 2] + next_b[off + 2]))
                d = (dr + dg + db) / 3.0
                total += d
                ti = ty * GRID_X + tx
                tile_sum[ti] += d
                tile_vals[ti].append(d)

        g_mean = total / n_px
        k_best_ti = 0
        k_best_m = -1.0
        k_up_ti = 0
        k_up_m = -1.0
        for ty in range(GRID_Y):
            for tx in range(GRID_X):
                ti = ty * GRID_X + tx
                m = tile_sum[ti] / tile_n
                if m > k_best_m:
                    k_best_m = m
                    k_best_ti = ti
                if ty <= UPPER_MAX_TY and m > k_up_m:
                    k_up_m = m
                    k_up_ti = ti

        k_vals = sorted(tile_vals[k_best_ti])
        k_p95 = k_vals[min(len(k_vals) - 1, int(0.95 * len(k_vals)))]
        u_vals = sorted(tile_vals[k_up_ti])
        u_p95 = u_vals[min(len(u_vals) - 1, int(0.95 * len(u_vals)))]

        per_k.append({
            "frame_idx": k,
            "global_blink_mean": round(g_mean, 3),
            "worst_tile": [k_best_ti % GRID_X, k_best_ti // GRID_X],
            "worst_tile_mean": round(k_best_m, 3),
            "worst_tile_p95": round(k_p95, 3),
            "upper_worst_tile": [k_up_ti % GRID_X, k_up_ti // GRID_X],
            "upper_worst_mean": round(k_up_m, 3),
            "upper_worst_p95": round(u_p95, 3),
        })

        if g_mean > best_global_mean:
            best_global_mean = g_mean
        if k_best_m > best_tile_mean:
            best_tile_mean = k_best_m
            best_tile_p95 = k_p95
            best_tile = [k_best_ti % GRID_X, k_best_ti // GRID_X]
            best_k = k
        if k_up_m > upper_best_mean:
            upper_best_mean = k_up_m
            upper_best_p95 = u_p95
            upper_best_tile = [k_up_ti % GRID_X, k_up_ti // GRID_X]
            upper_best_k = k

    return {
        "global_blink_mean": round(best_global_mean, 3),
        "worst_blink_frame": best_k,
        "worst_blink_tile": best_tile,
        "worst_blink_tile_mean": round(best_tile_mean, 3),
        "worst_blink_tile_p95": round(best_tile_p95, 3),
        "upper_worst_frame": upper_best_k,
        "upper_worst_tile": upper_best_tile,
        "upper_worst_mean": round(upper_best_mean, 3),
        "upper_worst_p95": round(upper_best_p95, 3),
        "per_frame": per_k,
    }


def make_triplet_zoom(
    f_prev: Path,
    f_cur: Path,
    f_next: Path,
    w: int,
    h: int,
    tile: list[int],
    out_png: Path,
) -> dict[str, int]:
    tx, ty = tile
    cw = min(512, w)
    ch = min(512, h)
    bar_h = 8
    cx = max(0, min(w - cw, int(round((tx + 0.5) * w / GRID_X)) - cw // 2))
    cy = max(0, min(h - ch, int(round((ty + 0.5) * h / GRID_Y)) - ch // 2))
    filt = (
        f"[0:v]format=rgb24,crop={cw}:{ch}:{cx}:{cy},pad={cw}:{ch + bar_h}:0:{bar_h}:color=0x22c55e[z0];"
        f"[1:v]format=rgb24,crop={cw}:{ch}:{cx}:{cy},pad={cw}:{ch + bar_h}:0:{bar_h}:color=0x3b82f6[z1];"
        f"[2:v]format=rgb24,crop={cw}:{ch}:{cx}:{cy},pad={cw}:{ch + bar_h}:0:{bar_h}:color=0xa855f7[z2];"
        "[z0][z1][z2]hstack=inputs=3[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(f_prev), "-i", str(f_cur), "-i", str(f_next),
            "-filter_complex", filt, "-map", "[out]", "-frames:v", "1", str(out_png),
        ],
        check=True,
    )
    return {"cx": cx, "cy": cy, "cw": cw, "ch": ch}


def make_blink_sheet(
    f_prev: Path,
    f_cur: Path,
    f_next: Path,
    worst_tile: list[int],
    upper_tile: list[int],
    diff_gain: int,
    out_png: Path,
) -> None:
    panel_w, panel_h = 960, 540
    bar_h = 8
    wx = int(round(worst_tile[0] * panel_w / GRID_X))
    wy = int(round(worst_tile[1] * panel_h / GRID_Y)) + bar_h
    ux = int(round(upper_tile[0] * panel_w / GRID_X))
    uy = int(round(upper_tile[1] * panel_h / GRID_Y)) + bar_h
    bw = int(round(panel_w / GRID_X))
    bh = int(round(panel_h / GRID_Y))
    gain = f"clip(val*{diff_gain},0,255)"

    filt = (
        "[0:v]format=rgb24,split=2[p0_show][p0_avg];"
        "[1:v]format=rgb24,split=2[p1_show][p1_diff];"
        "[2:v]format=rgb24[p2_avg];"
        "[p0_avg][p2_avg]blend=all_mode=average[mid];"
        f"[p1_diff][mid]blend=all_mode=difference,lutrgb=r='{gain}':g='{gain}':b='{gain}'[res];"
        f"[p0_show]scale={panel_w}:{panel_h}:flags=bicubic,pad={panel_w}:{panel_h + bar_h}:0:{bar_h}:color=0x22c55e[s0];"
        f"[p1_show]scale={panel_w}:{panel_h}:flags=bicubic,pad={panel_w}:{panel_h + bar_h}:0:{bar_h}:color=0x3b82f6[s1];"
        f"[res]scale={panel_w}:{panel_h}:flags=bicubic,pad={panel_w}:{panel_h + bar_h}:0:{bar_h}:color=0xef4444,"
        f"drawbox=x={wx}:y={wy}:w={bw}:h={bh}:color=red@0.95:t=3,"
        f"drawbox=x={ux}:y={uy}:w={bw}:h={bh}:color=yellow@0.95:t=2[s2];"
        "[s0][s1][s2]hstack=inputs=3[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(f_prev), "-i", str(f_cur), "-i", str(f_next),
            "-filter_complex", filt, "-map", "[out]", "-frames:v", "1", str(out_png),
        ],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze consecutive-frame burst PNGs for temporal blinking.")
    ap.add_argument("shots_dir", type=Path, help="Run directory or visual-shots directory")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for blink sheets and report")
    ap.add_argument("--diff-gain", type=int, default=8, help="Amplification factor for blink residual (default: 8)")
    args = ap.parse_args()

    shots_dir = resolve_shots_dir(args.shots_dir)
    bursts = discover_bursts(shots_dir)
    if not bursts:
        print(f"error: no burst sequences (>=3 frames) found under {shots_dir}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for ckpt, frames in bursts.items():
        w, h = probe_image_size(frames[0])
        yavgs = [run_yavg(p) for p in frames]
        max_luma_jump = 0.0
        for i in range(1, len(yavgs)):
            if yavgs[i - 1] is not None and yavgs[i] is not None:
                max_luma_jump = max(max_luma_jump, abs(yavgs[i] - yavgs[i - 1]))

        adj_ssims: list[float] = []
        adj_psnrs: list[float] = []
        for i in range(1, len(frames)):
            s, p = run_ssim_psnr(frames[i - 1], frames[i])
            if s is not None:
                adj_ssims.append(s)
            if p is not None:
                adj_psnrs.append(p)

        blink = analyze_temporal_blink(frames)
        wk = blink["worst_blink_frame"]
        uk = blink["upper_worst_frame"]

        sheet_png = args.out / f"{ckpt}-blink-sheet.png"
        worst_zoom_png = args.out / f"{ckpt}-blink-triplet-zoom.png"
        upper_zoom_png = args.out / f"{ckpt}-upper-triplet-zoom.png"

        make_blink_sheet(
            frames[wk - 1], frames[wk], frames[wk + 1],
            blink["worst_blink_tile"], blink["upper_worst_tile"],
            args.diff_gain, sheet_png,
        )
        make_triplet_zoom(frames[wk - 1], frames[wk], frames[wk + 1], w, h, blink["worst_blink_tile"], worst_zoom_png)
        make_triplet_zoom(frames[uk - 1], frames[uk], frames[uk + 1], w, h, blink["upper_worst_tile"], upper_zoom_png)

        records.append({
            "checkpoint": ckpt,
            "frames": len(frames),
            "size": [w, h],
            "min_adj_ssim": round(min(adj_ssims), 5) if adj_ssims else None,
            "min_adj_psnr": round(min(adj_psnrs), 2) if adj_psnrs else None,
            "max_luma_jump": round(max_luma_jump, 2),
            "yavgs": yavgs,
            "blink": blink,
            "sheet_image": str(sheet_png),
            "worst_zoom_image": str(worst_zoom_png),
            "upper_zoom_image": str(upper_zoom_png),
        })

    report = {
        "shots_dir": str(shots_dir),
        "out_dir": str(args.out.resolve()),
        "diff_gain": args.diff_gain,
        "checkpoints": records,
    }
    (args.out / "blink-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        f"# Consecutive-Frame Blink Report — `{shots_dir.parent.name}`",
        "",
        "| Checkpoint | Frames | Min Adj SSIM | Max Luma Δ | Global Blink Δ | Worst Tile Blink Δ | Upper/Far-Scenery Blink Δ |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in records:
        b = r["blink"]
        md.append(
            f"| `{r['checkpoint']}` | {r['frames']} | {r['min_adj_ssim']:.4f} | {r['max_luma_jump']:.2f} "
            f"| {b['global_blink_mean']:.2f} | {b['worst_blink_tile_mean']:.2f} @ {tuple(b['worst_blink_tile'])} (f{b['worst_blink_frame']}) "
            f"| {b['upper_worst_mean']:.2f} @ {tuple(b['upper_worst_tile'])} (f{b['upper_worst_frame']}) |"
        )
    md.extend(["", "## Blink Sheets & 3-Frame Triplet Zooms (`b_{k-1} | b_k | b_{k+1}`)", ""])
    for r in records:
        md.append(
            f"- `{r['checkpoint']}`: [sheet]({r['sheet_image']}) | "
            f"[worst-zoom]({r['worst_zoom_image']}) | [upper-far-zoom]({r['upper_zoom_image']})"
        )
    md_path = args.out / "blink-report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
