# Releste

RL (PPO) para **Celeste Classic (PICO-8)** con motor nativo en C (>700k fps/core), telemetría `.csv`, gráficas automáticas e interfaz web en vivo.

## 1. Preparar entorno

### Windows (PowerShell — AMD RX 6600 DirectML / NVIDIA CUDA / CPU)
> Requiere un compilador C (`winget install BrechtSanders.WinLibs.POSIX.UCRT` o Visual Studio Build Tools).
```powershell
git clone https://github.com/jakedogguy/Releste.git
cd Releste
.\scripts\setup_windows.ps1 -Backend directml   # AMD RX 6600 / DirectX 12
# o -Backend cuda | -Backend cpu
```

### Linux Ubuntu 24.04 (AMD ROCm nativo / CUDA / CPU)
```bash
git clone https://github.com/jakedogguy/Releste.git
cd Releste
./scripts/setup_local.sh --backend rocm   # o --backend cuda | --backend cpu
```

### Google Colab (200 créditos)
Abre [`notebooks/releste_colab.ipynb`](notebooks/releste_colab.ipynb) en Colab (GPU **L4** recomendada), monta Drive y ejecuta las celdas.

## 2. Entrenar

```powershell
# Windows PowerShell
.\scripts\train.ps1 smoke
.\scripts\train.ps1 directml rx6600_run_01
.\scripts\train.ps1 directml rx6600_cont --resume runs\<run>\checkpoints\latest.zip
```

```bash
# Linux (ROCm / CUDA / CPU)
./scripts/train.sh smoke
./scripts/train.sh rocm rocm_run_01
HSA_OVERRIDE_GFX_VERSION=10.3.0 ./scripts/train.sh rocm rocm_rx6600   # RX 6600 en Linux ROCm
./scripts/train.sh rocm rocm_cont --resume runs/<run>/checkpoints/latest.zip
```

## 3. Ver al agente jugar en vivo (Interfaz UI)

```powershell
.\scripts\ui.ps1   # Windows  -> http://localhost:8765
```
```bash
./scripts/ui.sh    # Linux    -> http://localhost:8765
```

## 4. Diagnóstico, gráficas y replays

```bash
releste-info                                                  # Verificar GPU/DirectML/ROCm/CUDA
releste-plot runs/<run_a> runs/<run_b>                        # Gráficas o comparativa
releste-eval --model runs/<run>/checkpoints/best_model.zip --mode full_run --save-gif best.gif
releste-replay runs/<run>/replays/<archivo>.replay.json --out intento.gif
```

## Documentación

- [Arquitectura](docs/ARQUITECTURA.md) · [Guía ROCm Ubuntu 24.04 / WSL2](docs/GUIA_ROCM_UBUNTU24.md) · [Guía 200 créditos Colab](docs/GUIA_COLAB_CREDITOS.md)
