#!/usr/bin/env bash
# Set up Releste on WSL2 (Ubuntu 24.04), CPU only.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v gcc >/dev/null 2>&1; then
  echo "gcc is missing. Install it with: sudo apt install build-essential"
  exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [[ ! -d .venv ]]; then
  uv venv .venv --python 3.12
fi

echo "Installing PyTorch (CPU) and Releste..."
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"

echo "Downloading the game and building the engine..."
.venv/bin/python scripts/setup_assets.py
.venv/bin/python scripts/build_engine.py

echo
echo "Done. Activate the environment with: source .venv/bin/activate"
