# Estrategia para Exprimir los 200 Créditos de Google Colab

Con el plan de Google AI que incluye **200 unidades de cómputo (créditos) al mes**, es clave elegir bien la GPU y evitar perder progreso por desconexiones.

---

## 1. Comparativa de consumo aproximado en Releste

> *Los consumos exactos de Colab varían dinámicamente según demanda, pero esta relación te sirve como referencia práctica.*

| GPU en Colab | Consumo aprox. / hora | Ideal en Releste para... |
|---|---|---|
| **T4** (16 GB VRAM) | ~1.5 – 2.0 créditos/h | Probar hiperparámetros, recompensas y primeros niveles (100m–1500m). **~100h disponibles** con 200 créditos. |
| **L4** (24 GB VRAM) | ~4.5 – 5.5 créditos/h | **Punto dulce (Recomendado)** para entrenamiento serio con `colab_l4_a100.yaml`: muy rápida en PPO + CPU High-RAM para 16 entornos en paralelo. **~35–40h** con 200 créditos. |
| **A100** (40/80 GB VRAM) | ~11 – 13 créditos/h | Solo si aumentas mucho el tamaño de la red (`pi_arch: [512, 512]`) o `batch_size >= 2048`; con nuestra red ligera la L4 rinde casi igual por menos de la mitad de créditos. |

---

## 2. Flujo híbrido recomendado (Colab + tu GPU AMD ROCm local)

1. **Desarrollo y pruebas locales (0 créditos)**:
   Ajusta recompensas, observaciones y código en tu PC con Ubuntu 24.04 + ROCm usando `configs/smoke_test.yaml` y `configs/local_rocm.yaml`.
2. **Sube tus cambios a GitHub** (`git push`).
3. **Sesiones intensivas en Colab (GPU L4)**:
   Abre `notebooks/releste_colab.ipynb`, activa `--sync-dir /content/drive/MyDrive/RelesteRuns` y entrena bloques de **5M–10M timesteps**.
   - Releste guarda `checkpoints/latest.zip`, `checkpoints/best_model.zip`, todos los `.csv` y las gráficas en Google Drive automáticamente cada `checkpoint_freq` pasos.
   - **Importante**: cierra/desconecta el runtime de Colab en cuanto termine el bloque para no quemar créditos en reposo.
4. **Comparativa y refinamiento en local**:
   Descarga el directorio de Drive (o solo `latest.zip` + `csv/`) a `runs/` en tu PC y compara ambos backends:
   ```bash
   releste-plot runs/rocm_run_01 runs/colab_curriculum_v1 --out docs/figures/rocm_vs_colab.png
   ```

---

## 3. Reglas de oro para no desperdiciar créditos

- **Nunca depures errores de código en A100/L4**: verifica siempre con `pytest` y `configs/smoke_test.yaml` en local primero.
- **Activa siempre `--sync-dir`** apuntando a Google Drive: los checkpoints de Releste pesan <2 MB y la copia tarda <1 segundo.
- **Usa `n_envs: 16` solo en runtimes High-RAM / múltiples vCPUs**; en T4 estándar (2 vCPUs) `n_envs: 8` es más eficiente y evita contención de contexto.
