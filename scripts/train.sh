#!/usr/bin/env bash
# Lanza entrenamiento en cualquier dispositivo (ROCm, CUDA/Colab o CPU)
# Uso:
#   ./scripts/train.sh rocm [run_name]
#   ./scripts/train.sh cuda [run_name]
#   ./scripts/train.sh cpu  [run_name]
#   ./scripts/train.sh smoke [run_name]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-auto}"
RUN_NAME="${2:-}"
shift $(( $# > 0 ? 1 : 0 ))
shift $(( $# > 0 ? 1 : 0 ))

if [[ "$MODE" == "auto" ]]; then
  if [[ -e /dev/kfd ]]; then MODE="rocm"
  elif command -v nvidia-smi >/dev/null 2>&1; then MODE="cuda"
  else MODE="cpu"
  fi
fi

case "$MODE" in
  rocm)  CFG="configs/local_rocm.yaml"; DEV="auto" ;;
  cuda)  CFG="configs/colab_l4_a100.yaml"; DEV="cuda" ;;
  t4)    CFG="configs/colab_t4.yaml"; DEV="cuda" ;;
  cpu)   CFG="configs/local_rocm.yaml"; DEV="cpu" ;;
  smoke) CFG="configs/smoke_test.yaml"; DEV="auto" ;;
  *)     echo "Uso: ./scripts/train.sh [auto|rocm|cuda|t4|cpu|smoke] [run_name] [flags extra]"; exit 1 ;;
esac

CMD=(.venv/bin/releste-train --config "$CFG" --device "$DEV")
[[ -n "$RUN_NAME" ]] && CMD+=(--run-name "$RUN_NAME")
CMD+=("$@")

exec "${CMD[@]}"
