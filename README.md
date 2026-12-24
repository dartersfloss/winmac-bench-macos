# winmac-bench-macos

Standalone macOS benchmark runner and Metal log scorer for WinMac.

This repository contains pure-Python (stdlib) helper scripts plus a small opt-in Metal capture header:

- `run-bench-mac.py` — launches a WinMac checkout with `WINMAC_MODS_DIR` pointing at your unzipped **VIrage** release (`tools/virage.dll` + `tracks/`), records live UTC `scenario.jsonl` phase timestamps, handles warm-cache checks and clean shutdown, optionally captures full-res visual checkpoints (`--visual-shots`), and scores the run.
- `score-bench-log.py` — slices WinMac's native Metal frame/CPU summaries against `scenario.jsonl` phase markers, reports warm/cold shader-cache status, and supports side-by-side `--compare` and `--json` output.
- `visual-shot.h` + `build-visual-bridge.py` — opt-in Metal 4 / Metal 3 full-resolution frame capture hook compiled into `<repo>/target/metal-*-visual` via a temporary stage (never modifies tracked files in your WinMac checkout; works even when the display is locked, asleep, or occluded).
- `compare-visuals.py` — compares matched checkpoint PNGs between Reference and Candidate runs using `ffmpeg` (SSIM, PSNR, signalstats luma, 8×8 worst-tile diff, `Ref | Cand | 6× Diff` contact sheets, 1:1 worst-tile zooms, optional `--baseline2` noise floor, optional `WINMAC_METAL_FRAME_LEVELS` parse, and pluggable `--judge none|gemini|omlx|auto`).
- `check-burst-flicker.py` — analyzes consecutive-frame burst captures (`--visual-burst 6 --visual-burst-stride 1`) with 2nd-order temporal blink residuals (`|b_k - avg(b_{k-1}, b_{k+1})|`) and 1:1 3-frame triplet zooms over upper/far scenery.

No game assets, executables, benchmark mod DLLs, or track files are included or redistributed here.

## Prerequisites

- macOS on Apple Silicon
- Python **3.11+** (uses stdlib `tomllib`)
- `ffmpeg` / `ffprobe` (optional; only required for `compare-visuals.py` and `check-burst-flicker.py`, e.g. `brew install ffmpeg`)
- A local **WinMac** checkout (already set up with `./setup.sh` and `tools/macos/repro-native.sh`)
- Your own unzipped **VIrage** Windows release archive (`virage-vX.Y.Z-win-x64.zip`)
  - **You never run `virage.exe` on macOS.** Unzip the standard Windows archive anywhere on your Mac — `run-bench-mac.py` reads `tracks/*.toml` directly and loads `tools/virage.dll` in-memory through WinMac's built-in `WINMAC_MODS_DIR` loader.
- Your own game executable path

## Quick Start

1. Clone this repository **outside** your `WinMac` checkout:

```bash
git clone https://github.com/dartersfloss/winmac-bench-macos.git
cd winmac-bench-macos
chmod +x run-bench-mac.py score-bench-log.py build-visual-bridge.py compare-visuals.py check-burst-flicker.py
```

2. Unzip the **VIrage** release zip (e.g., `~/Downloads/virage-v0.7.3-win-x64`, which contains `tools/virage.dll` and `tracks/` — a wrapper folder one level above it is also auto-detected).

3. Verify your resolved paths without launching (`--dry-run`):

```bash
./run-bench-mac.py \
  --bench-dir /path/to/virage-v0.7.3-win-x64 \
  --repo /path/to/WinMac \
  --game /path/to/game.exe \
  --track downtown \
  --console series-s \
  --rays 1 \
  --runtime rosetta \
  --dry-run
```

> **Runtime note:** Standard WinMac `./setup.sh` installs use `--runtime rosetta` (the default). Pass `--runtime arm64-crossarch` (or `arm64-fex`) only if you built native ARM64 Wine. Pass an optional `--cache-dir ./caches/downtown` when you want isolated shader caches per A/B arm; omit it to use WinMac's default cache.

4. Remove `--dry-run` to run the benchmark.

### What happens when you run it

- **First run (shader warmup):** If the shader cache is cold, the runner automatically performs a warmup pass so translated shaders are cached before scoring (slower on run 1; subsequent runs of a 60 s track like `downtown` take ~90 s total).
- **Automated flight & clean exit:** WinMac launches, VIrage flies the camera track automatically while writing `scenario.jsonl` checkpoints, and the runner cleanly stops WinMac + `wineserver` once `finish=session` fires.
- **Results & logs:** Outputs (`winmac.log`, `scenario.jsonl`, `phase-markers.json`, `run-meta.json`) are saved under `./runs/<timestamp>-<track>/` (override with `--log-root` or `BENCH_LOG_ROOT`), and the Metal FPS / frame-time summary is printed automatically at the end.

### Environment variable defaults

You can export paths once per shell instead of repeating flags:

| Env var | Flag | Purpose |
| --- | --- | --- |
| `BENCH_DIR` | `--bench-dir` | Unzipped VIrage folder containing `tools/virage.dll` and `tracks/` (1-level nested unzips also supported) |
| `WINMAC_REPO` | `--repo` | Local WinMac checkout path |
| `WINMAC_GAME` | `--game` | Path to the game executable |
| `BENCH_LOG_ROOT` | `--log-root` | Default parent directory for run outputs (default: `./runs`) |

Optional overrides `--mods-dir` and `--tracks-dir` let you point directly at custom mod DLL or `tracks/` locations (if `--mods-dir` contains other `.dll` files alongside the benchmark mod DLL, the runner stages a `run_dir/_mod/` symlink automatically so `WINMAC_MODS_DIR` loads only the benchmark mod).

### Common options

- `--track <alias|path>`: `downtown`, `abismo`, `coast`, `port`, `house`, `emerald`, `fast-drive`, `reference`, or any `.toml` track path
- `--runtime`: `rosetta` (default), `arm64-crossarch`, or `arm64-fex`
- `--console`: `series-s` (default) or `series-x`
- `--rays`: `0`, `1`, or `compute`
- `--fg`: `0` (default for clean A/B) or `1`
- `--set <preset>`: optional `WINMAC_SET` preset (e.g., `16gb`)
- `--fps-cap <N>`: convenience flag for `WINMAC_FRAME_RATE`
- `--env KEY=VAL`: repeatable extra environment override
- `--prewarm auto|always|off` / `--warmup auto|always|off` / `--allow-cold`
- `--visual-shots` / `--visual-capture auto|metal|screencapture` / `--visual-burst N` / `--visual-burst-stride N`: opt-in checkpoint PNG capture during measured passes (disabled by default for pure FPS benchmarks)

## Visual A/B & Temporal Blink Checks

Keep timed FPS runs clean (omit `--visual-shots`), then run dedicated visual verification passes when testing rendering or Metal bridge PRs (works with both `--runtime rosetta` and `--runtime arm64-crossarch`):

```bash
# 1. Capture 5 settled day + night checkpoints (Reference vs Candidate):
./run-bench-mac.py --track downtown --console series-x --rays 1 --fg 0 \
  --runtime rosetta --out-dir runs/ref --visual-shots

./run-bench-mac.py --track downtown --console series-x --rays 1 --fg 0 \
  --runtime rosetta --out-dir runs/cand --visual-shots \
  --env WINMAC_MTL4_CLAMP_BARRIER=1

# 2. Generate SSIM/PSNR, 8x8 worst-tile diffs, contact sheets, and 1:1 zooms:
./compare-visuals.py runs/ref runs/cand --out runs/compare --judge none

# Optional: automated Gemini vision judge (reads GEMINI_API_KEY env or ~/.config/winmac-visual/gemini.env)
# or local OpenAI-compatible omlx VLM (--judge omlx --omlx-url http://127.0.0.1:8000/v1):
./compare-visuals.py runs/ref runs/cand --out runs/compare --judge gemini

# 3. Check consecutive frames for inter-frame blinking (e.g. far trees/buildings):
./run-bench-mac.py --track downtown --console series-x --rays 1 --fg 0 \
  --runtime rosetta --out-dir runs/burst6 \
  --visual-shots --visual-capture metal --visual-burst 6 --visual-burst-stride 1

./check-burst-flicker.py runs/burst6 --out runs/blink-report
```

- **How Metal capture works:** `build-visual-bridge.py` stages a temporary copy of `<repo>/tools`, injects `visual-shot.h`, and compiles `<repo>/target/metal-arm64-visual` (or `metal-visual` for Rosetta). Your WinMac checkout stays `git status`-clean, and captures work even if your display locks or sleeps during remote runs. If `--visual-capture auto` cannot build the visual bridge, it falls back to `screencapture`.
- **Keep captured frames local:** Do not commit or upload game screenshots to public repositories.

## Scoring & Comparing Runs

```bash
# Score a single run directory:
./score-bench-log.py runs/<run-dir>

# Compare two runs side by side:
./score-bench-log.py --compare runs/<run-a> runs/<run-b>

# Machine-readable JSON output:
./score-bench-log.py --json runs/<run-dir>
```

Note: `presents.csv` is normally empty on native Metal (`WINMAC_GPU=metal`), so `score-bench-log.py` scores WinMac's `metal frame summary` and `metal cpu breakdown` windows inside each `phase=flight` → `finish=flyover` interval (skipping the first 5 s of each flight when at least 2 strict windows exist).

## Clean A/B Checklist

- Keep `--fg 0` so frame generation doesn't mask real GPU or frame-pacing deltas.
- Use a dedicated `--cache-dir` per build/flag arm when shader-cache keys differ; `--prewarm auto` and `--warmup auto` handle cold caches and retry once automatically.
- On MacBook Air/Pro, verify macOS Low Power Mode is off before measuring: `pmset -g | grep lowpowermode`.
- Close Chrome / Chromium browsers (Chrome, Arc, Brave, Edge, etc.) before measuring — an active Chromium `gpu-process` / renderer can contend with `WindowServer` / `CAMetalLayer nextDrawable` and inject `300–980 ms` `present_wait_ms` spikes (`run-bench-mac.py` prints a non-blocking pre-flight warning when one is detected).
- Interleave runs (`A, B, A, B`) with a consistent cooldown between arms (e.g., 25–45 s) to control thermal drift.
- Check the `cache: WARM` status line and `gpu_errors=0` / `skipped=` counts before trusting deltas.
- Keep `winmac-bench-macos` separate from any `WinMac` checkout or PRs.
