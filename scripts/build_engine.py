#!/usr/bin/env python3
"""Compile the native C Celeste Classic engine (`libreleste.so`)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc" / "releste_bridge.c"
OUT = ROOT / "src" / "releste" / "engine" / "libreleste.so"
CELESTE_C = ROOT / "assets" / "ccleste" / "celeste.c"


def build() -> Path:
    if not CELESTE_C.exists():
        print("Celeste assets not found; running scripts/setup_assets.py first...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_assets.py")], check=True)

    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("No C compiler (gcc/clang) found on PATH. Install build-essential.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        cc,
        "-O3",
        "-shared",
        "-fPIC",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        "-Wno-sign-compare",
        str(CSRC),
        "-o",
        str(OUT),
        "-lm",
    ]
    print("Compiling native Celeste engine:")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"[ok] Built {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")
    return OUT


if __name__ == "__main__":
    build()
