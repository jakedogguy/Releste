# Releste

RL (PPO) para **Celeste Classic (PICO-8)** con motor nativo en C (>700k fps/core), telemetría `.csv`, gráficas automáticas e interfaz web en vivo.

## 1. Preparar entorno (cualquier dispositivo)

```bash
git clone https://github.com/jakedogguy/Releste.git
cd Releste

# Autodetección (ROCm / CUDA / CPU)
./scripts/setup_local.sh

# O elige backend explícito:
./scripts/setup_local.sh --backend rocm   # AMD ROCm (Ubuntu 24.04)
./scripts/setup_local.sh --backend cuda   # NVIDIA CUDA
./scripts/setup_local.sh --backend cpu    # Solo CPU
```

## 2. Entrenar

```bash
# Prueba rápida (~30s)
./scripts/train.sh smoke

# AMD ROCm en local (Ubuntu 24.04)
./scripts/train.sh rocm mi_run_rocm
# (Si tu GPU Radeon requiere override GFX, ej. RX 6000:)
HSA_OVERRIDE_GFX_VERSION=10.3.0 ./scripts/train.sh rocm mi_run_rocm

# NVIDIA CUDA
./scripts/train.sh cuda mi_run_cuda

# CPU
./scripts/train.sh cpu mi_run_cpu

# Reanudar un entrenamiento desde cualquier checkpoint (ej. traído de Colab o ROCm)
./scripts/train.sh rocm mi_run_continuado --resume runs/<run>/checkpoints/latest.zip
```

### Google Colab (200 créditos)
Abre [`notebooks/releste_colab.ipynb`](notebooks/releste_colab.ipynb) en Colab (GPU **L4** recomendada), monta Drive y ejecuta las celdas. Guarda checkpoints, `.csv`, gráficas y GIFs automáticamente en Drive.

## 3. Ver al agente jugar en vivo (Interfaz UI)

```bash
./scripts/ui.sh
# Abre http://localhost:8765 en tu navegador (funciona en Ubuntu, WSL2 y SSH)
```

Muestra en directo al agente intentando pasarse el juego (100m → 3000m Summit), intentos, muertes, salas completadas, fresas, mando PICO-8, gráfica de evolución y replays guardados. Además **auto-recarga** el checkpoint mientras entrenas en otra terminal.

## 4. Gráficas, evaluación y replays

```bash
source .venv/bin/activate
releste-info                                                  # Verificar GPU/ROCm/CUDA
releste-plot runs/<run_a> runs/<run_b>                        # Gráficas o comparativa ROCm vs Colab
releste-eval --model runs/<run>/checkpoints/best_model.zip --mode full_run --save-gif best.gif
releste-replay runs/<run>/replays/<archivo>.replay.json --out intento.gif
```

## Documentación

- [Arquitectura técnica](docs/ARQUITECTURA.md) · [Guía ROCm Ubuntu 24.04 / WSL2](docs/GUIA_ROCM_UBUNTU24.md) · [Guía 200 créditos Colab](docs/GUIA_COLAB_CREDITOS.md)
