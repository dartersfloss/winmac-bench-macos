#!/usr/bin/env python3
"""Build a WinMac Metal bridge with the opt-in visual-shot.h capture hook.

Stages a temporary copy of <repo>/tools, injects visual-shot.h into the staged
metal-bridge.sh and mtl4-fx.h, builds <repo>/target/metal-*-visual, and deletes
the temporary stage. Never modifies any git-tracked file inside <repo>.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VISUAL_HEADER = HERE / "visual-shot.h"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def replace_once(text: str, anchor: str, replacement: str, label: str) -> str:
    count = text.count(anchor)
    if count != 1:
        raise RuntimeError(f"anchor mismatch for {label}: expected 1 occurrence, found {count}")
    return text.replace(anchor, replacement, 1)


def detect_cc(repo: Path, arch: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    if arch == "arm64":
        candidates: list[Path] = []
        env_dir = os.environ.get("WINMAC_LLVM_MINGW")
        if env_dir:
            candidates.append(Path(env_dir) / "bin" / "arm64ec-w64-mingw32-clang")
        candidates.extend([
            repo / "target" / "llvm-mingw" / "bin" / "arm64ec-w64-mingw32-clang",
            Path.home() / "Library/Caches/winmac-macos-arm64/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang",
        ])
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        found = shutil.which("arm64ec-w64-mingw32-clang")
        if found:
            return found
        raise FileNotFoundError(
            "arm64ec-w64-mingw32-clang not found; pass --cc or set WINMAC_LLVM_MINGW"
        )
    found = shutil.which("x86_64-w64-mingw32-gcc") or shutil.which("x86_64-w64-mingw32-clang")
    if found:
        return found
    raise FileNotFoundError("x86_64-w64-mingw32-gcc not found; pass --cc")


def default_fsr4_root() -> Path:
    env_root = os.environ.get("WINMAC_FSR4_ROOT")
    if env_root:
        return Path(env_root)
    return Path.home() / "Library/Application Support/fsr4-native-macos"


def compute_stamp(repo: Path, arch: str, fsr4: bool) -> dict[str, object]:
    tracked = [
        repo / "tools/macos/metal-bridge.sh",
        repo / "tools/metal/bridge/mtl4-fx.h",
        repo / "tools/metal/bridge/mtl4-cmd-state.h",
        repo / "tools/metal/bridge/mtl4-cmd-submit.h",
        VISUAL_HEADER,
    ]
    hashes: dict[str, str] = {}
    for p in tracked:
        if p.is_file():
            hashes[p.name] = sha256_file(p)
    return {
        "version": 1,
        "arch": arch,
        "fsr4": fsr4,
        "hashes": hashes,
    }


def stage_tools(repo: Path, stage_root: Path) -> Path:
    src_tools = repo / "tools"
    dst_tools = stage_root / "tools"
    dst_tools.mkdir(parents=True, exist_ok=True)

    for entry in src_tools.iterdir():
        if entry.name in ("macos", "metal"):
            continue
        os.symlink(entry, dst_tools / entry.name)

    # Mirror tools/macos copying only metal-bridge.sh
    dst_macos = dst_tools / "macos"
    dst_macos.mkdir()
    for entry in (src_tools / "macos").iterdir():
        if entry.name == "metal-bridge.sh":
            shutil.copy2(entry, dst_macos / entry.name)
        else:
            os.symlink(entry, dst_macos / entry.name)

    # Mirror tools/metal copying only bridge/mtl4-fx.h + adding visual-shot.h
    dst_metal = dst_tools / "metal"
    dst_metal.mkdir()
    for entry in (src_tools / "metal").iterdir():
        if entry.name == "bridge":
            continue
        os.symlink(entry, dst_metal / entry.name)

    dst_bridge = dst_metal / "bridge"
    dst_bridge.mkdir()
    for entry in (src_tools / "metal" / "bridge").iterdir():
        if entry.name == "mtl4-fx.h":
            shutil.copy2(entry, dst_bridge / entry.name)
        else:
            os.symlink(entry, dst_bridge / entry.name)
    shutil.copy2(VISUAL_HEADER, dst_bridge / "visual-shot.h")

    # Inject into staged tools/macos/metal-bridge.sh
    bridge_sh = dst_macos / "metal-bridge.sh"
    sh_text = bridge_sh.read_text(encoding="utf-8")
    sh_text = replace_once(
        sh_text,
        '#include "compute-capture.h"\n',
        '#include "compute-capture.h"\n#include "visual-shot.h"\n',
        "metal-bridge.sh include visual-shot.h",
    )
    sh_text = replace_once(
        sh_text,
        "        NSMutableArray<id<MTLAllocation>> *pres_defer_unres = defer_unresident_take();\n"
        "        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {\n",
        "        id<MTLTexture> vshot_tex = nil;\n"
        "        NSString *vshot_path = nil;\n"
        "        u64 vshot_frame = a->frame;\n"
        "        if (pipeline && (scaled || plane)) {\n"
        "            visual_shot_encode_m3(commands, fence, scaled ?: plane,\n"
        "                (filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline,\n"
        "                vshot_frame, &vshot_tex, &vshot_path);\n"
        "        }\n"
        "        NSMutableArray<id<MTLAllocation>> *pres_defer_unres = defer_unresident_take();\n"
        "        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {\n"
        "            visual_shot_finish(vshot_tex, vshot_path, vshot_frame, done.status == MTLCommandBufferStatusCompleted);\n",
        "metal-bridge.sh Metal 3 present capture",
    )
    bridge_sh.write_text(sh_text, encoding="utf-8")
    bridge_sh.chmod(0o755)

    # Inject into staged tools/metal/bridge/mtl4-fx.h
    mtl4_fx = dst_bridge / "mtl4-fx.h"
    fx_text = mtl4_fx.read_text(encoding="utf-8")
    fx_text = replace_once(
        fx_text,
        "    [renc endEncoding];\n\n    os_unfair_lock_lock(&residency_lock);\n",
        "    [renc endEncoding];\n"
        "    id<MTLTexture> vshot_tex = nil;\n"
        "    NSString *vshot_path = nil;\n"
        "    if (pipeline && (scaled || plane)) {\n"
        "        visual_shot_encode_mtl4(cb_r4, at_v, at_f, scaled ?: plane,\n"
        "            (filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline,\n"
        "            frame_id, real_retain, &real_unres, &vshot_tex, &vshot_path);\n"
        "    }\n\n"
        "    os_unfair_lock_lock(&residency_lock);\n",
        "mtl4-fx.h encode visual_shot_encode_mtl4",
    )
    fx_text = replace_once(
        fx_text,
        "    [ropts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {\n        (void)real_retain;\n",
        "    [ropts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {\n"
        "        (void)real_retain;\n"
        "        visual_shot_finish(vshot_tex, vshot_path, frame_id, fb.error == nil);\n",
        "mtl4-fx.h feedback visual_shot_finish",
    )
    mtl4_fx.write_text(fx_text, encoding="utf-8")
    return bridge_sh


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a WinMac Metal bridge with opt-in visual-shot.h capture.")
    ap.add_argument("--repo", type=Path, required=True, help="Path to WinMac repo/worktree")
    ap.add_argument("--out", type=Path, help="Output bridge directory (default: <repo>/target/metal-<arch>-visual)")
    ap.add_argument("--arch", choices=("arm64", "x86_64"), default="arm64")
    ap.add_argument("--cc", help="Windows cross-compiler path (auto-detected if omitted)")
    ap.add_argument("--fsr4", action="store_true", help="Enable WINMAC_BUILD_FSR4=1")
    ap.add_argument("--fsr4-root", type=Path, default=default_fsr4_root())
    ap.add_argument("--force", action="store_true", help="Rebuild even if stamp matches")
    args = ap.parse_args()

    repo = args.repo.resolve()
    if not (repo / "tools/macos/metal-bridge.sh").is_file():
        print(f"error: missing tools/macos/metal-bridge.sh in {repo}", file=sys.stderr)
        return 1
    if not VISUAL_HEADER.is_file():
        print(f"error: missing {VISUAL_HEADER}", file=sys.stderr)
        return 1

    if args.out is not None:
        out_dir = args.out.resolve()
    else:
        if args.arch == "arm64":
            name = "metal-arm64-fsr4-visual" if args.fsr4 else "metal-arm64-visual"
        else:
            name = "metal-fsr4-visual" if args.fsr4 else "metal-visual"
        out_dir = (repo / "target" / name).resolve()

    unix_sub = "aarch64-unix" if args.arch == "arm64" else "x86_64-unix"
    win_sub = "aarch64-windows" if args.arch == "arm64" else "x86_64-windows"
    so_path = out_dir / unix_sub / "winmac_metal.so"
    dll_path = out_dir / win_sub / "winmac_metal.dll"
    stamp_path = out_dir / ".visual-stamp.json"

    want_stamp = compute_stamp(repo, args.arch, args.fsr4)
    if not args.force and so_path.is_file() and dll_path.is_file() and stamp_path.is_file():
        try:
            have_stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            have_stamp = None
        if have_stamp == want_stamp:
            print(f"[visual-bridge] up to date: {out_dir}", file=sys.stderr)
            return 0

    cc = detect_cc(repo, args.arch, args.cc)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="winmac-visual-bridge-") as tmp:
        stage_root = Path(tmp)
        bridge_sh = stage_tools(repo, stage_root)

        env = os.environ.copy()
        env["WINMAC_BRIDGE_ARCH"] = args.arch
        if args.fsr4:
            env["WINMAC_BUILD_FSR4"] = "1"
            env["WINMAC_FSR4_ROOT"] = str(args.fsr4_root)

        print(f"[visual-bridge] building {out_dir} (arch={args.arch}, fsr4={args.fsr4})...", file=sys.stderr)
        proc = subprocess.run(
            ["sh", str(bridge_sh), str(out_dir), cc],
            cwd=str(stage_root),
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            print(f"[visual-bridge] build failed with rc={proc.returncode}", file=sys.stderr)
            return proc.returncode

    if not so_path.is_file() or not dll_path.is_file():
        print(f"[visual-bridge] error: missing expected outputs {so_path} / {dll_path}", file=sys.stderr)
        return 1

    if args.fsr4:
        (out_dir / "fsr4-root").write_text(f"{args.fsr4_root}\n", encoding="utf-8")

    stamp_path.write_text(json.dumps(want_stamp, indent=2) + "\n", encoding="utf-8")
    print(f"[visual-bridge] built successfully: {out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
