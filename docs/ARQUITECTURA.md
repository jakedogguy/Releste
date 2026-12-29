# Arquitectura Técnica de Releste

## 1. Elección del motor de simulación

Al entrenar Reinforcement Learning en plataformas de precisión como **Celeste Classic (PICO-8)**, el cuello de botella habitual no es la GPU sino la velocidad del simulador:

| Alternativa | Velocidad típica | Ventajas | Inconvenientes |
|---|---|---|---|
| Emulador PICO-8 real + captura de pantalla | 30–120 fps | Visual idéntico | Invendible para millones de steps; requiere display/GUI |
| Intérprete Lua (`lupa`/Python) sobre el gist `.lua` | 500–2,000 fps | Usa el `.lua` directo | El gist `.lua` **no trae mapas ni flags**; overhead de Python/Lua |
| **Motor nativo C (`ccleste` + `releste_bridge.c`)** | **>700,000 fps / core** | **Físicas PICO-8 exactas, 30 niveles, headless, 0 GUI, save/load state, renderer RGB en C** | Requiere compilar con `gcc` (tarda <0.5s) |

Por eso Releste compila `csrc/releste_bridge.c` incluyendo sin modificar `assets/ccleste/celeste.c` y `tilemap.h`, y guarda `assets/reference/celeste.lua` como referencia legible del código PICO-8 original.

---

## 2. Espacio de observación (`Dict`)

En lugar de alimentar una CNN pesada con imágenes RGB de 128×128 (que obliga a la red a aprender desde cero qué es un pincho, una pared de hielo o un muelle), extraemos una representación semántica compacta directamente de la memoria C:

- **`grid` (`float32`, forma `6 × 16 × 16`)**:
  - Canal 0: Terreno sólido, bloques que caen (`fall_floor`), paredes falsas y plataformas móviles.
  - Canal 1: Bloques de hielo (sin wall-jump y resbaladizos).
  - Canal 2: Pinchos (tiles 17, 27, 43, 59).
  - Canal 3: Objetos de ayuda activos (muelles, globos disponibles, plataformas).
  - Canal 4: Objetivos y coleccionables (fresas, llaves, cofres, bandera de la cima).
  - Canal 5: Posición actual de Madeline.
- **`vec` (`float32`, forma `24`)**:
  - Posición `(x, y)` normalizada, velocidades `(spd_x, spd_y)`, vector de dash `(dash_target_x, dash_target_y)`, cargas de dash (`djump`, `max_djump`), `dash_time`, coyote time (`grace`), `jbuffer`, orientación (`facing`), sensores de contacto (`on_ground`, `wall_left`, `wall_right`), `has_key`, nivel normalizado, progreso vertical máximo en la sala, fracción de tiempo restante, contador de estancamiento y última acción ejecutada.

---

## 3. Espacio de acciones (`Discrete(18)`)

Usar `MultiBinary(6)` desperdicia exploración en combinaciones contradictorias (`LEFT+RIGHT`, `UP+DOWN`). `Discrete(18)` agrupa todas las combinaciones útiles de Celeste PICO-8:
- Movimiento base y salto: `NOOP`, `LEFT`, `RIGHT`, `JUMP`, `LEFT+JUMP`, `RIGHT+JUMP`.
- Dash en 8 direcciones: `DASH_U`, `DASH_UR`, `DASH_R`, `DASH_DR`, `DASH_D`, `DASH_DL`, `DASH_L`, `DASH_UL`.
- Combos avanzados (`JUMP+DASH` para técnicas rápidas): `JUMP+DASH_U`, `JUMP+DASH_UR`, `JUMP+DASH_UL`, `JUMP+DASH_R`.

---

## 4. Diseño de recompensas (anti reward-hacking)

Definido de forma declarativa en los ficheros `configs/*.yaml`:
- **Progreso vertical con marca máxima (*high-water mark*)**: solo premia cuando Madeline supera su mejor altura histórica `best_y_in_room`, evitando que el agente suba y baje en bucle para farmear recompensa.
- **Exploración de celdas 8×8**: bonificación pequeña por cada celda nueva visitada en la sala (clave en niveles horizontales o con llaves).
- **Clear de sala + bonus de velocidad**: `+15.0` al superar una sala más hasta `+5.0` proporcional al tiempo ahorrado.
- **Coleccionables**: `+3.0` por fresa o llave; `+50.0` al alcanzar la cima (3000m / Summit).
- **Penalizaciones**: `-1.5` por muerte, `-0.005` por paso y `-0.01` por estancamiento prolongado en la misma celda.

---

## 5. Red neuronal y algoritmo (PPO)

`RelesteFeaturesExtractor` combina:
1. CNN compacta de 3 capas (`6 -> 32 -> 64 -> 64`) sobre la rejilla `16×16` → 160 features.
2. MLP de 2 capas (`24 -> 64 -> 64`) sobre la cinemática.
3. Fusión lineal a 256 dimensiones conectada a las cabezas de política (`pi`) y valor (`vf`) de **PPO (Stable-Baselines3)**.

El modelo pesa menos de ~2 MB por checkpoint (`.zip`), lo que hace rapidísimo sincronizar entre **Google Drive (Colab)** y tu **PC Ubuntu 24.04 (ROCm)**.

---

## 6. Telemetría CSV y reproducibilidad

Cada ejecución en `runs/<run_id>/` genera:
- `run_meta.json`: hardware detectado, versión de PyTorch/ROCm/CUDA y copia exacta del YAML.
- `csv/training_metrics.csv`: histórico completo por episodio.
- `csv/best_attempts.csv`: ranking Top-K de los mejores intentos con semilla y archivo de replay.
- `csv/level_summary.csv`: métricas agregadas por sala (intentos, clears, tasa de éxito, mejor tiempo).
- `replays/*.replay.json`: secuencia exacta de máscaras de botones por frame (100% determinista).
- `plots/*.png` y `plots/best_attempt_replay.gif`: gráficas de progreso y replay animado.
