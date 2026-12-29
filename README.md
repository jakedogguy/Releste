# Releste — Reinforcement Learning para Celeste Classic (PICO-8)

**Releste** es un proyecto de aprendizaje por refuerzo (Reinforcement Learning) en Python para entrenar agentes capaces de jugar y hacer *speedrun* de **Celeste Classic (versión PICO-8)** desde 100m hasta la cima (3000m / Summit), diseñado desde cero para entrenar de forma intercambiable en:

1. **PC local con Ubuntu 24.04 + GPU AMD ROCm** (entrenamiento ilimitado y pruebas locales).
2. **Google Colab con créditos de cómputo (200 créditos del plan Google AI)** en GPU **T4 / L4 / A100** con sincronización automática a Google Drive.

---

## Por qué esta arquitectura (Recomendación técnica)

El gist oficial en formato `.lua` (`sherjilozair/celeste.lua`) contiene **solo la lógica del juego**, pero **no incluye** las secciones binarias del cartucho PICO-8 (`__map__` con los 30 niveles, `__gff__` con los flags de colisión/hielo ni `__gfx__` con los sprites). Además, emular Lua o capturar pantalla en tiempo real es demasiado lento para RL.

La mejor solución técnica que implementa **Releste** es:
- **Motor nativo en C (`csrc/releste_bridge.c` + `lemon32767/ccleste`)**: traducción fiel 1:1 del código Lua original de PICO-8 a C puro con físicas exactas, los 30 niveles (`tilemap.h`) y sprites auténticos (`gfx.bmp`), compilado como librería compartida (`libreleste.so`) sin dependencias de SDL/X11.
  - Rendimiento medido: **>700,000 frames/segundo por núcleo** (varios millones de frames/s en paralelo).
  - Conservamos también el gist original `assets/reference/celeste.lua` como referencia de físicas.
- **Observación semántica híbrida (CNN ligera + MLP)** en vez de píxeles RGB brutos:
  - `grid (6, 16, 16)`: canales exactos extraídos de memoria (sólidos, hielo, pinchos, muelles/globos/plataformas, fresas/llaves/cofres/bandera, posición del jugador).
  - `vec (24,)`: cinemática exacta (posición, velocidad, `djump`, `dash_time`, `grace`/coyote time, `jbuffer`, contacto con paredes/suelo, nivel).
  - Resultado: convergencia **10x–50x más rápida** que un CNN sobre RGB 128×128 y compatible con PPO en ROCm y Colab.
- **Currículum automático (100m → 3000m)**: desbloquea el siguiente nivel cuando la tasa de superación supera el 70%, mezclando 70% nivel frontera + 30% repaso de salas anteriores para evitar olvido catastrófico.
- **Telemetría en `.csv`, récords y gráficas automáticas**:
  - `training_metrics.csv`: evolución episodio a episodio.
  - `best_attempts.csv`: Top-K mejores intentos (altitud, salas completadas, frames, tiempo, recompensa y ruta al replay determinista `.replay.json`).
  - `level_summary.csv`: tasa de éxito y mejor tiempo por cada sala.
  - Gráficas automáticas `.png` + **replays animados `.gif`** del mejor intento en pixel-art PICO-8 auténtico.

---

## Estructura del repositorio

```text
Releste/
├── configs/
│   ├── local_rocm.yaml          # Preset Ubuntu 24.04 + AMD ROCm
│   ├── colab_t4.yaml            # Preset económico Colab T4
│   ├── colab_l4_a100.yaml       # Preset alto rendimiento Colab L4/A100
│   └── smoke_test.yaml          # Verificación rápida (<30s)
├── csrc/
│   └── releste_bridge.c         # Puente C de alto rendimiento + renderer 128x128 headless
├── docs/
│   ├── ARQUITECTURA.md          # Diseño técnico, observaciones, acciones y recompensas
│   ├── GUIA_ROCM_UBUNTU24.md    # Instalación y ajuste de AMD ROCm en Ubuntu 24.04
│   ├── GUIA_COLAB_CREDITOS.md   # Estrategia para exprimir los 200 créditos de Colab
│   └── figures/                 # Gráficas y capturas de ejemplo
├── notebooks/
│   └── releste_colab.ipynb      # Notebook listo para abrir en Google Colab
├── results/                     # Resúmenes .csv ligeros listos para versionar
├── scripts/
│   ├── setup_local.sh           # Instalación completa local (uv + PyTorch + motor C)
│   ├── setup_rocm_ubuntu24.sh   # Diagnóstico de GPU AMD ROCm
│   ├── setup_assets.py          # Descarga ccleste + celeste.lua gist
│   └── build_engine.py          # Compila src/releste/engine/libreleste.so
├── src/releste/
│   ├── engine/                  # Wrapper ctypes de libreleste.so
│   ├── env/                     # Entorno Gymnasium, acciones, recompensas, currículum
│   ├── tracking/                # Logger CSV, leaderboard de mejores intentos y replays
│   ├── training/                # PPO, extractor CNN+MLP, autodetección ROCm/CUDA/CPU
│   ├── viewer/                  # Cuaderno de escalada: servidor local y página web
│   ├── visualization/           # Gráficas matplotlib y renderizador GIF
│   └── cli.py                   # Comandos releste-train/eval/plot/replay/info
└── tests/
    ├── test_releste.py          # Motor, entorno, currículum, CSV y gráficas
    └── test_viewer.py           # Cuaderno de escalada
```

---

## Inicio rápido (Local Ubuntu 24.04 + ROCm)

```bash
# 1. Preparación automática (instala uv, .venv, PyTorch ROCm/CPU, assets de Celeste y compila el motor C)
chmod +x scripts/setup_local.sh scripts/setup_rocm_ubuntu24.sh
./scripts/setup_local.sh --backend rocm   # o --backend cpu para probar sin GPU

# 2. Activar entorno y comprobar hardware
source .venv/bin/activate
releste-info

# 3. Prueba rápida de verificación (~15-30s)
releste-train --config configs/smoke_test.yaml --run-name smoke_check --mirror-results results/smoke_check

# 4. Entrenamiento real en local con ROCm
releste-train --config configs/local_rocm.yaml --run-name rocm_run_01

# 5. Verlo mientras entrena (en otra terminal)
releste-watch
```

---

## Ver cómo progresa: el cuaderno de escalada

![El cuaderno de escalada siguiendo un entrenamiento](docs/figures/cuaderno.png)

`releste-watch` abre una página en tu navegador que se actualiza sola mientras el agente entrena:

- **La montaña**: las 30 salas sobre la ruta. En rojo, hasta dónde ha llegado. Pulsa una sala para verla de cerca.
- **La sala**: sus mejores intentos, reproducidos con el motor real del juego, y al lado la altura a la que llegaron los últimos 40. Si se amontonan en una línea, ahí es donde se atasca.
- **Todos los intentos**: altura, salas superadas o recompensa a lo largo del entrenamiento.
- **Lo que ha ido pasando**: primeras veces, salas abiertas y récords de tiempo.

Sin argumentos busca en `runs/` y `results/`. También acepta un run o una carpeta de runs, por ejemplo la que Colab sincroniza en Drive: `releste-watch ruta/a/RelesteRuns`. Solo lee archivos, así que puedes abrirlo y cerrarlo sin afectar al entrenamiento. Las grabaciones necesitan el motor compilado; el resto funciona sin él.

---

## Inicio rápido (Google Colab — 200 créditos)

1. Sube o abre [`notebooks/releste_colab.ipynb`](notebooks/releste_colab.ipynb) en Google Colab.
2. Selecciona acelerador **L4** (mejor relación rendimiento/créditos para este modelo) o **T4** para pruebas.
3. Ejecuta las celdas en orden: el notebook monta Google Drive, compila el motor C en <2s y sincroniza checkpoints, `.csv`, gráficas y GIFs automáticamente.
4. Para continuar un entrenamiento de Colab en tu PC local (o al revés):
   ```bash
   releste-train --config configs/local_rocm.yaml --resume /ruta/al/latest.zip --run-name rocm_continued
   ```

---

## Comandos disponibles (CLI)

| Comando | Descripción |
|---|---|
| `releste-info` | Muestra el acelerador detectado (ROCm/HIP, CUDA o CPU), VRAM y versión de PyTorch. |
| `releste-train --config <yaml>` | Lanza entrenamiento PPO con registro CSV, checkpoints, gráficas y GIF del mejor intento. |
| `releste-watch [runs]` | Abre el cuaderno de escalada: sigue el entrenamiento en directo desde el navegador (`--port`, `--host`, `--no-open`). |
| `releste-eval --model <zip> --level 0 --mode full_run --save-gif out.gif` | Evalúa un modelo guardado y genera GIF del mejor intento. |
| `releste-plot runs/run_a runs/run_b` | Regenera gráficas de un run o compara varios runs (ej. ROCm vs Colab) en un solo gráfico. |
| `releste-replay <archivo.replay.json> --out demo.gif` | Reconstruye un intento guardado frame a frame en GIF pixel-art PICO-8. |

---

## Documentación detallada

- [Arquitectura técnica y diseño del entorno RL](docs/ARQUITECTURA.md)
- [Guía de AMD ROCm en Ubuntu 24.04 LTS](docs/GUIA_ROCM_UBUNTU24.md)
- [Guía de optimización de los 200 créditos de Google Colab](docs/GUIA_COLAB_CREDITOS.md)

## Créditos y licencias

- Código de Releste bajo licencia MIT.
- Celeste Classic (PICO-8) creado por Matt Thorson & Noel Berry; port C de referencia por `lemon32767/ccleste` y gist Lua de referencia por `sherjilozair`. Los archivos del juego no se redistribuyen en el repositorio y se descargan localmente mediante `scripts/setup_assets.py`.
