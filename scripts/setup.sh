#!/usr/bin/env bash
# Prepara Releste en WSL2 (Ubuntu 24.04), solo CPU.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v gcc >/dev/null 2>&1; then
  echo "Falta gcc. Instálalo con: sudo apt install build-essential"
  exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "Instalando uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [[ ! -d .venv ]]; then
  uv venv .venv --python 3.12
fi

echo "Instalando PyTorch (CPU) y Releste..."
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"

echo "Descargando el juego y compilando el motor..."
.venv/bin/python scripts/setup_assets.py
.venv/bin/python scripts/build_engine.py

echo
echo "Listo. Activa el entorno con: source .venv/bin/activate"
