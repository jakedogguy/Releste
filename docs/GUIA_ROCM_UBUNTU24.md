# Guía de AMD ROCm en Ubuntu 24.04 LTS para Releste

PyTorch para AMD ROCm expone la GPU mediante la API HIP bajo el mismo nombre de dispositivo `cuda` (`torch.cuda.is_available() == True` y `torch.version.hip != None`). **Releste detecta automáticamente si estás en ROCm, CUDA o CPU**.

---

## 1. Requisitos del sistema (Ubuntu 24.04 Noble)

1. **Driver kernel `amdgpu` + ROCm**:
   Sigue el repositorio oficial de AMD para Ubuntu 24.04 (`noble`) o instala el paquete `amdgpu-install`:
   ```bash
   sudo apt update
   sudo apt install -y wget gnupg2 build-essential pciutils
   # Añade tu usuario a los grupos video y render (IMPRESCINDIBLE para /dev/kfd)
   sudo usermod -aG render,video $USER
   ```
   > Después de ejecutar `usermod`, **cierra sesión y vuelve a iniciar** (o reinicia) para que los grupos surtan efecto.

2. Verifica que `/dev/kfd` existe y que tu GPU aparece:
   ```bash
   ls -la /dev/kfd /dev/dri
   lspci | grep -iE "vga|3d|amd"
   ```

### Nota si ejecutas Ubuntu 24.04 dentro de WSL2 (Windows)
Si corres Ubuntu 24.04 en **WSL2** (kernel `microsoft-standard-WSL2`), Linux no expone `/dev/kfd` de forma nativa sino `/dev/dxg`. Para usar tu GPU AMD con PyTorch ROCm en WSL2:
1. Instala en Windows el **AMD Software: Adrenalin Edition con soporte WSL2 ROCm** (compatible con RX 7000 / Radeon PRO W7000 / Ryzen AI).
2. Dentro de Ubuntu 24.04 WSL2 instala el paquete oficial `amdgpu-install` para WSL (`--usecase=wsl,rocm`) y las wheels de PyTorch ROCm para WSL de AMD.
3. Si tu gráfica AMD no tiene soporte oficial de ROCm en WSL2 (por ejemplo algunas RX 6000 en Windows), la mejor opción es instalar Ubuntu 24.04 en dual-boot nativo para ROCm o entrenar en Google Colab con los 200 créditos y analizar/reproducir en local.

---

## 2. Instalación del entorno Releste con PyTorch ROCm

Desde la raíz del repositorio:
```bash
./scripts/setup_local.sh --backend rocm
# Si usas ROCm 6.3 en vez de 6.2:
# ./scripts/setup_local.sh --backend rocm --rocm-channel rocm6.3
```

Comprueba el estado con nuestro script de diagnóstico:
```bash
./scripts/setup_rocm_ubuntu24.sh
```

---

## 3. Variable `HSA_OVERRIDE_GFX_VERSION` (GPUs Radeon de consumo)

Algunas gráficas Radeon de consumo (serie RX 6000 / RX 7000) funcionan de maravilla en PyTorch ROCm especificando su arquitectura GFX compatible antes de lanzar el entrenamiento:

| Familia de GPU AMD | Arquitectura | Valor habitual de `HSA_OVERRIDE_GFX_VERSION` |
|---|---|---|
| RX 6800 / 6800 XT / 6900 XT / 6950 XT | RDNA2 (`gfx1030`) | `10.3.0` |
| RX 6700 XT / 6750 XT | RDNA2 (`gfx1031`) | `10.3.0` |
| RX 6600 / 6600 XT / 6650 XT | RDNA2 (`gfx1032`) | `10.3.0` |
| RX 7900 XT / 7900 XTX / 7900 GRE | RDNA3 (`gfx1100`) | *(soportada de forma nativa)* |
| RX 7700 XT / 7800 XT | RDNA3 (`gfx1101`) | `11.0.0` (si falla sin ella) |
| RX 7600 / 7600 XT | RDNA3 (`gfx1102`) | `11.0.0` |

Ejemplo de lanzamiento con override:
```bash
source .venv/bin/activate
HSA_OVERRIDE_GFX_VERSION=10.3.0 releste-train --config configs/local_rocm.yaml --run-name rocm_01
```

---

## 4. Consejos de rendimiento en local (16 núcleos + ROCm)

- Usa `n_envs: 12` (o `14`) en `configs/local_rocm.yaml`: deja 2–4 hilos libres para el proceso principal de PyTorch y el sistema operativo.
- Dado que nuestra red neuronal (`RelesteFeaturesExtractor`) es ligera (~200K parámetros) y el motor C corre en CPU, mantén `batch_size >= 512` para saturar bien los kernels HIP de tu GPU AMD.
- Puedes reanudar en cualquier momento un checkpoint entrenado en Google Colab:
  ```bash
  releste-train --config configs/local_rocm.yaml --resume checkpoints_colab/latest.zip --run-name rocm_resume_colab
  ```
