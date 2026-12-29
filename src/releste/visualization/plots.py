"""Automated progress chart generation from Releste CSV telemetry."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

# Same paper and inks as the viewer page (viewer/static/style.css).
PAPER, INK, SOFT, FAINT, ROCK = "#edf1f6", "#1d2b53", "#56597c", "#a9b4cb", "#cbd7e8"
RED, BLUE = "#c8234f", "#1f6fb5"
FONTS = Path(__file__).resolve().parent.parent / "viewer" / "static" / "fonts"


def _apply_style() -> None:
    for font in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": "Shantell Sans Light",
            "font.size": 10.5,
            "path.sketch": (0.8, 90, 2),
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "axes.edgecolor": FAINT,
            "axes.labelcolor": SOFT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.axisbelow": True,
            "text.color": INK,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "ytick.left": False,
            "grid.color": FAINT,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.7,
            "axes.titlesize": 14,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 14,
            "legend.frameon": False,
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
            ax.scatter(df["step"], df["reward"], s=10, alpha=0.35, color=BLUE, linewidths=0, label="Un intento")
            roll_mean = df["reward"].rolling(window, min_periods=1).mean()
            ax.plot(df["step"], roll_mean, color=RED, lw=2.4, label=f"Media de {window} intentos")
            # Mark curriculum promotions
            cur_diff = df["curriculum_level"].diff().fillna(0)
            for _, row in df[cur_diff > 0].iterrows():
                ax.axvline(row["step"], color=SOFT, linestyle="--", lw=1.1)
                ax.text(
                    row["step"],
                    ax.get_ylim()[1],
                    f" {(int(row['curriculum_level']) + 1) * 100}m",
                    color=SOFT,
                    fontsize=8,
                    va="top",
                )
            ax.set_title("Cuánta recompensa consigue en cada intento")
            ax.set_xlabel("Pasos de entrenamiento")
            ax.set_ylabel("Recompensa")
            ax.grid(True, axis="y")
            ax.legend()
            p1 = plots_dir / "01_learning_curve.png"
            fig.tight_layout()
            fig.savefig(p1)
            plt.close(fig)
            generated.append(p1)

            # 2. Altitude & Clear Rate progression
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, dpi=140)
            alt_roll = df["altitude_m"].rolling(window, min_periods=1).mean()
            alt_max = df["altitude_m"].cummax()
            ax1.plot(df["step"], alt_roll, color=RED, lw=2.4, label=f"Media de {window} intentos")
            ax1.plot(df["step"], alt_max, color=INK, lw=1.6, linestyle="--", label="Récord")
            ax1.set_title("Hasta dónde sube")
            ax1.set_ylabel("Altura (m)")
            ax1.grid(True, axis="y")
            ax1.legend()

            clear_roll = df["success"].rolling(window, min_periods=1).mean() * 100.0
            ax2.plot(df["step"], clear_roll, color=RED, lw=2.4)
            ax2.fill_between(df["step"], 0, clear_roll, color=ROCK, alpha=0.7)
            ax2.set_xlabel("Pasos de entrenamiento")
            ax2.set_ylabel("Intentos (%)")
            ax2.set_title(f"Cuántos de los últimos {window} superan la sala")
            ax2.set_ylim(0, 105)
            ax2.grid(True, axis="y")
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
            bars = ax1.barh(labels, rates, height=0.6, color=RED)
            ax1.bar_label(bars, fmt=lambda v: "0 %" if v == 0 else "< 1 %" if v < 1 else f"{v:.0f} %", padding=5)
            ax1.set_xlim(0, 112)
            ax1.set_xlabel("Intentos que la superan (%)")
            ax1.set_title("Cuántas veces supera cada sala")
            ax1.grid(True, axis="x")

            ax2.barh(labels, ldf["best_reward"], height=0.6, color=ROCK)
            ax2.set_xlabel("Mejor recompensa")
            ax2.set_title("Su mejor recompensa en cada una")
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
                width=0.62,
                color=[RED if s else ROCK for s in bdf["success"]],
            )
            ax.set_xticks(x)
            ax.set_xticklabels(
                [f"#{int(r.rank)}\n{r.level_name}\n({r.time_s:.1f}s)" for r in bdf.itertuples()],
                fontsize=8,
            )
            ax.set_ylabel("Altura (m)")
            ax.set_title("Los diez mejores intentos (en rojo, los que superan la sala)")
            ax.grid(True, axis="y")
            for bar, row in zip(bars, bdf.itertuples()):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 2,
                    f"{row.altitude_m:.0f} m",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=INK,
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
    palette = [RED, BLUE, "#0b7a4f", "#a8641a", "#7a4fa3"]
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

    ax1.set_title("Recompensa media de cada entrenamiento")
    ax1.set_ylabel("Recompensa")
    ax1.grid(True, axis="y")
    ax1.legend()

    ax2.set_xlabel("Pasos de entrenamiento")
    ax2.set_ylabel("Récord de altura (m)")
    ax2.grid(True, axis="y")
    ax2.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
