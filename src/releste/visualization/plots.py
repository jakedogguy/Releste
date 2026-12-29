"""Automated progress chart generation from Releste CSV telemetry."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#334155",
            "grid.alpha": 0.6,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def generate_all_plots(run_dir: Path, out_dir: Path | None = None) -> list[Path]:
    """Generate progress charts from a run's CSV files."""
    _apply_style()
    csv_dir = run_dir / "csv"
    plots_dir = out_dir or (run_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    metrics_csv = csv_dir / "training_metrics.csv"
    best_csv = csv_dir / "best_attempts.csv"
    level_csv = csv_dir / "level_summary.csv"

    if metrics_csv.exists():
        df = pd.read_csv(metrics_csv)
        if not df.empty:
            window = max(5, min(50, len(df) // 10 or 5))

            # 1. Learning curve (Reward + rolling band + curriculum promotions)
            fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
            ax.scatter(df["step"], df["reward"], s=10, alpha=0.25, color="#38bdf8", label="Episodio")
            roll_mean = df["reward"].rolling(window, min_periods=1).mean()
            roll_std = df["reward"].rolling(window, min_periods=1).std().fillna(0.0)
            ax.plot(df["step"], roll_mean, color="#f43f5e", lw=2.2, label=f"Media móvil ({window} eps)")
            ax.fill_between(
                df["step"],
                roll_mean - roll_std,
                roll_mean + roll_std,
                color="#f43f5e",
                alpha=0.15,
            )
            # Mark curriculum promotions
            cur_diff = df["curriculum_level"].diff().fillna(0)
            for _, row in df[cur_diff > 0].iterrows():
                ax.axvline(row["step"], color="#facc15", linestyle="--", alpha=0.7, lw=1.2)
                ax.text(
                    row["step"],
                    ax.get_ylim()[1],
                    f" {(int(row['curriculum_level']) + 1) * 100}m",
                    color="#facc15",
                    fontsize=8,
                    va="top",
                )
            ax.set_title("Releste — Curva de Aprendizaje (Recompensa por Episodio)")
            ax.set_xlabel("Timesteps de entrenamiento")
            ax.set_ylabel("Recompensa total del episodio")
            ax.grid(True)
            ax.legend(facecolor="#0f172a", edgecolor="#475569")
            p1 = plots_dir / "01_learning_curve.png"
            fig.tight_layout()
            fig.savefig(p1)
            plt.close(fig)
            generated.append(p1)

            # 2. Altitude & Clear Rate progression
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, dpi=140)
            alt_roll = df["altitude_m"].rolling(window, min_periods=1).mean()
            alt_max = df["altitude_m"].cummax()
            ax1.plot(df["step"], alt_roll, color="#34d399", lw=2.0, label="Altitud media móvil (m)")
            ax1.plot(df["step"], alt_max, color="#fbbf24", lw=1.8, linestyle="--", label="Récord acumulado (m)")
            ax1.set_title("Releste — Progreso de Altitud y Tasa de Superación")
            ax1.set_ylabel("Altitud alcanzada (m)")
            ax1.grid(True)
            ax1.legend(facecolor="#0f172a", edgecolor="#475569")

            clear_roll = df["success"].rolling(window, min_periods=1).mean() * 100.0
            ax2.plot(df["step"], clear_roll, color="#a78bfa", lw=2.2, label=f"Tasa de clear ({window} eps)")
            ax2.fill_between(df["step"], 0, clear_roll, color="#a78bfa", alpha=0.18)
            ax2.set_xlabel("Timesteps de entrenamiento")
            ax2.set_ylabel("Tasa de éxito (%)")
            ax2.set_ylim(-2, 105)
            ax2.grid(True)
            ax2.legend(facecolor="#0f172a", edgecolor="#475569")
            p2 = plots_dir / "02_altitude_and_clears.png"
            fig.tight_layout()
            fig.savefig(p2)
            plt.close(fig)
            generated.append(p2)

    # 3. Per-level mastery dashboard
    if level_csv.exists():
        ldf = pd.read_csv(level_csv)
        if not ldf.empty:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=140)
            labels = ldf["level_name"].astype(str)
            rates = ldf["clear_rate"] * 100.0
            colors = ["#22c55e" if r >= 70 else "#f59e0b" if r >= 30 else "#ef4444" for r in rates]
            ax1.barh(labels, rates, color=colors)
            ax1.set_xlim(0, 105)
            ax1.set_xlabel("Tasa de superación (%)")
            ax1.set_title("Dominio por Nivel")
            ax1.grid(True, axis="x")

            ax2.barh(labels, ldf["best_reward"], color="#38bdf8")
            ax2.set_xlabel("Mejor recompensa")
            ax2.set_title("Mejor Puntuación por Nivel")
            ax2.grid(True, axis="x")

            p3 = plots_dir / "03_level_mastery.png"
            fig.tight_layout()
            fig.savefig(p3)
            plt.close(fig)
            generated.append(p3)

    # 4. Top-10 Best Attempts chart
    if best_csv.exists():
        bdf = pd.read_csv(best_csv).head(10)
        if not bdf.empty:
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=140)
            x = np.arange(len(bdf))
            bars = ax.bar(
                x,
                bdf["altitude_m"],
                color=["#fbbf24" if s else "#38bdf8" for s in bdf["success"]],
            )
            ax.set_xticks(x)
            ax.set_xticklabels(
                [f"#{int(r.rank)}\n{r.level_name}\n({r.time_s:.1f}s)" for r in bdf.itertuples()],
                fontsize=8,
            )
            ax.set_ylabel("Altitud máxima (m)")
            ax.set_title("Releste — Top 10 Mejores Intentos (Dorado = Sala Completada)")
            ax.grid(True, axis="y")
            for bar, row in zip(bars, bdf.itertuples()):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 2,
                    f"{row.altitude_m:.0f}m\nR:{row.reward:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#f8fafc",
                )
            p4 = plots_dir / "04_best_attempts.png"
            fig.tight_layout()
            fig.savefig(p4)
            plt.close(fig)
            generated.append(p4)

    return generated


def plot_run_comparison(run_dirs: list[Path], out_path: Path) -> Path:
    """Overlay reward & altitude curves from multiple runs (e.g., Colab vs Local ROCm)."""
    _apply_style()
    palette = ["#38bdf8", "#f43f5e", "#34d399", "#fbbf24", "#a78bfa"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, dpi=140)

    for idx, rdir in enumerate(run_dirs):
        mcsv = rdir / "csv" / "training_metrics.csv"
        if not mcsv.exists():
            continue
        df = pd.read_csv(mcsv)
        if df.empty:
            continue
        c = palette[idx % len(palette)]
        w = max(5, min(50, len(df) // 10 or 5))
        ax1.plot(df["step"], df["reward"].rolling(w, min_periods=1).mean(), color=c, lw=2, label=rdir.name)
        ax2.plot(df["step"], df["altitude_m"].cummax(), color=c, lw=2, label=rdir.name)

    ax1.set_title("Comparativa de Entrenamientos — Releste (ROCm vs Colab)")
    ax1.set_ylabel("Recompensa media móvil")
    ax1.grid(True)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569")

    ax2.set_xlabel("Timesteps")
    ax2.set_ylabel("Récord de altitud (m)")
    ax2.grid(True)
    ax2.legend(facecolor="#0f172a", edgecolor="#475569")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
