#!/usr/bin/env bash
# Script de preparación todo-en-uno para Releste en Linux Ubuntu 24.04
# Uso:
#   ./scripts/setup_local.sh                # autodetección (rocm / cuda / cpu)
#   ./scripts/setup_local.sh --backend rocm # fuerza PyTorch ROCm 6.2 (AMD GPU)
#   ./scripts/setup_local.sh --backend cuda # fuerza PyTorch CUDA
#   ./scripts/setup_local.sh --backend cpu  # solo CPU (pruebas rápidas)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BACKEND="auto"
ROCM_CHANNEL="rocm6.2"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      BACKEND="$2"
      shift 2
      ;;
    --rocm-channel)
      ROCM_CHANNEL="$2"
      shift 2
      ;;
    *)
      echo "Argumento desconocido: $1"
      exit 1
      ;;
  esac
done

if [[ "$BACKEND" == "auto" ]]; then
  if [[ -e /dev/kfd ]]; then
    BACKEND="rocm"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    BACKEND="cuda"
  else
    BACKEND="cpu"
  fi
fi

echo "=========================================="
echo " Releste Setup — Backend: $BACKEND"
echo "=========================================="

# 1. Instalar uv si no está disponible
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/5] Instalando uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# 2. Crear entorno virtual Python 3.12
echo "[2/5] Creando entorno virtual .venv..."
uv venv .venv --python 3.12

# 3. Instalar PyTorch según acelerador
echo "[3/5] Instalando PyTorch ($BACKEND)..."
case "$BACKEND" in
  rocm)
    uv pip install --python .venv/bin/python torch torchvision --index-url "https://download.pytorch.org/whl/${ROCM_CHANNEL}"
    ;;
  cuda)
    uv pip install --python .venv/bin/python torch torchvision
    ;;
  cpu)
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    ;;
  *)
    echo "Backend no soportado: $BACKEND (usa rocm, cuda o cpu)"
    exit 1
    ;;
esac

echo "[4/5] Instalando Releste y dependencias..."
uv pip install --python .venv/bin/python -e ".[dev]"

# 5. Descargar assets de Celeste PICO-8 y compilar motor C
echo "[5/5] Descargando Celeste PICO-8 y compilando libreleste.so..."
.venv/bin/python scripts/setup_assets.py
.venv/bin/python scripts/build_engine.py

echo ""
echo "Verificando hardware detectado:"
.venv/bin/releste-info
echo ""
echo "Listo. Activa el entorno con: source .venv/bin/activate"
