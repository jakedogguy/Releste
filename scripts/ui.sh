#!/usr/bin/env bash
# Abre la interfaz web en vivo de Releste (http://localhost:8765)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

exec .venv/bin/releste-ui --root "$ROOT_DIR" "$@"
