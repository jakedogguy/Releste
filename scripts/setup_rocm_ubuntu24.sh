#!/usr/bin/env bash
# Diagnóstico y verificación de AMD ROCm en Ubuntu 24.04 LTS para Releste.
set -euo pipefail

echo "=== Diagnóstico ROCm para Releste (Ubuntu 24.04) ==="
echo "Usuario: $(whoami)"
echo "Grupos actuales: $(groups)"

if ! groups | grep -qE '\b(video|render)\b'; then
  echo ""
  echo "[AVISO] Tu usuario no pertenece a los grupos 'video' y/o 'render'."
  echo "Ejecuta una vez y reinicia sesión:"
  echo "  sudo usermod -aG render,video $USER"
fi

if [[ -e /dev/kfd ]]; then
  echo "[OK] /dev/kfd detectado (driver kernel amdgpu/ROCm activo)."
else
  echo "[AVISO] No se encontró /dev/kfd."
  echo "Si estás en tu host físico Ubuntu 24.04 con GPU AMD, instala amdgpu-dkms + ROCm:"
  echo "  https://rocm.docs.amd.com/projects/install-on-linux/en/latest/"
fi

if command -v rocminfo >/dev/null 2>&1; then
  echo ""
  echo "Agentes GPU detectados por rocminfo:"
  rocminfo | grep -E "Name:|Marketing Name:" | head -n 12 || true
fi

if [[ -x ".venv/bin/python" ]]; then
  echo ""
  echo "Prueba de tensor PyTorch en GPU:"
  .venv/bin/python - <<'EOF'
import os, torch
print("torch:", torch.__version__, "| hip:", torch.version.hip)
print("cuda.is_available (ROCm/HIP):", torch.cuda.is_available())
print("HSA_OVERRIDE_GFX_VERSION:", os.environ.get("HSA_OVERRIDE_GFX_VERSION", "(no definida)"))
if torch.cuda.is_available():
    x = torch.randn(512, 512, device="cuda")
    y = (x @ x.T).mean().item()
    print(f"[OK] Matmul en {torch.cuda.get_device_name(0)} -> mean={y:.4f}")
EOF
fi
