#!/usr/bin/env python3
"""Download upstream Celeste Classic (PICO-8) source files for Releste.

Downloads:
1. lemon32767/ccleste (1:1 C port of PICO-8 Celeste Classic + authentic tilemap & sprites)
   used to compile the ultra-fast headless C engine (`libreleste.so`).
2. sherjilozair/celeste.lua (original PICO-8 Lua source gist) kept in
   `assets/reference/celeste.lua` for physics documentation and verification.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ASSETS: list[tuple[str, Path]] = [
    (
        "https://raw.githubusercontent.com/lemon32767/ccleste/master/celeste.c",
        ROOT / "assets" / "ccleste" / "celeste.c",
    ),
    (
        "https://raw.githubusercontent.com/lemon32767/ccleste/master/celeste.h",
        ROOT / "assets" / "ccleste" / "celeste.h",
    ),
    (
        "https://raw.githubusercontent.com/lemon32767/ccleste/master/tilemap.h",
        ROOT / "assets" / "ccleste" / "tilemap.h",
    ),
    (
        "https://raw.githubusercontent.com/lemon32767/ccleste/master/data/gfx.bmp",
        ROOT / "assets" / "ccleste" / "data" / "gfx.bmp",
    ),
    (
        "https://raw.githubusercontent.com/lemon32767/ccleste/master/data/font.bmp",
        ROOT / "assets" / "ccleste" / "data" / "font.bmp",
    ),
    (
        "https://gist.githubusercontent.com/sherjilozair/0663956e065e9588fd3ab5c36f77575c/raw/celeste.lua",
        ROOT / "assets" / "reference" / "celeste.lua",
    ),
]


def download_file(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()[:12]
        print(f"[ok]   {dest.relative_to(ROOT)} (cached, sha256:{digest})")
        return

    print(f"[get]  {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "Releste-Setup/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()[:12]
    print(f"[done] {dest.relative_to(ROOT)} ({len(data):,} bytes, sha256:{digest})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Celeste Classic PICO-8 assets.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    for url, dest in ASSETS:
        download_file(url, dest, force=args.force)

    print("\nAll Celeste Classic assets are ready.")


if __name__ == "__main__":
    main()
