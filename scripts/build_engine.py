#!/usr/bin/env python3
"""Compile the native C Celeste Classic engine (`libreleste.so` / `libreleste.dll` / `libreleste.dylib`)."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc" / "releste_bridge.c"
CELESTE_C = ROOT / "assets" / "ccleste" / "celeste.c"
ENGINE_DIR = ROOT / "src" / "releste" / "engine"


def target_library_path() -> Path:
    sys_name = platform.system()
    if sys_name == "Windows":
        return ENGINE_DIR / "libreleste.dll"
    if sys_name == "Darwin":
        return ENGINE_DIR / "libreleste.dylib"
    return ENGINE_DIR / "libreleste.so"


def build() -> Path:
    if not CELESTE_C.exists():
        print("Celeste assets not found; running scripts/setup_assets.py first...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_assets.py")], check=True)

    out = target_library_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    is_win = platform.system() == "Windows"

    gcc_or_clang = shutil.which("gcc") or shutil.which("clang")
    cl_exe = shutil.which("cl") if is_win else None

    if gcc_or_clang:
        cmd = [
            gcc_or_clang,
            "-O3",
            "-shared",
            "-Wno-unused-function",
            "-Wno-unused-variable",
            "-Wno-sign-compare",
        ]
        if not is_win:
            cmd.append("-fPIC")
        cmd.extend([str(CSRC), "-o", str(out), "-lm"])
    elif cl_exe:
        cmd = [
            cl_exe,
            "/O2",
            "/LD",
            "/nologo",
            str(CSRC),
            f"/Fe:{out}",
        ]
    else:
        hint = (
            "Install MinGW-w64 (`winget install BrechtSanders.WinLibs.POSIX.UCRT`) or Visual Studio C++ Build Tools."
            if is_win
            else "Install build-essential (gcc/clang)."
        )
        raise RuntimeError(f"No C compiler found on PATH. {hint}")

    print("Compiling native Celeste engine:")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"[ok] Built {out.relative_to(ROOT)} ({out.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    build()
