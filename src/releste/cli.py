"""Command-line interface for Releste."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from releste.training.device import detect_hardware
from releste.training.trainer import evaluate, train
from releste.ui.server import run_ui_server
from releste.visualization.plots import generate_all_plots, plot_run_comparison
from releste.visualization.replay import render_replay_gif

console = Console()


def main_info() -> None:
    hw = detect_hardware()
    table = Table(title="Releste — Hardware & Backend Diagnostics")
    table.add_column("Property", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")
    for k, v in hw.to_dict().items():
        table.add_row(k, str(v))
    console.print(table)


def main_train() -> None:
    parser = argparse.ArgumentParser(description="Train a Releste PPO agent on Celeste PICO-8.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--run-name", type=str, default=None, help="Custom run folder name.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .zip to resume from.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cuda", "rocm", "directml", "cpu"],
        help="Override compute device.",
    )
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps.")
    parser.add_argument(
        "--sync-dir",
        type=Path,
        default=None,
        help="External backup dir (e.g. /content/drive/MyDrive/RelesteRuns).",
    )
    parser.add_argument(
        "--mirror-results",
        type=Path,
        default=None,
        help="Optional directory to mirror summary CSVs (e.g. results/latest).",
    )
    args = parser.parse_args()
    train(
        config_path=args.config,
        run_name=args.run_name,
        resume_path=args.resume,
        device_override=args.device,
        total_timesteps_override=args.timesteps,
        sync_dir=args.sync_dir,
        mirror_results_dir=args.mirror_results,
    )


def main_eval() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Releste checkpoint.")
    parser.add_argument("--model", type=Path, required=True, help="Path to model .zip checkpoint.")
    parser.add_argument("--level", type=int, default=0, help="Start level index (0..29).")
    parser.add_argument("--episodes", type=int, default=10, help="Evaluation episodes.")
    parser.add_argument(
        "--mode",
        type=str,
        default="single_room",
        choices=["single_room", "full_run"],
        help="Evaluation mode.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-gif", type=Path, default=None, help="Save best episode as GIF.")
    args = parser.parse_args()
    res = evaluate(
        model_path=args.model,
        level_idx=args.level,
        episodes=args.episodes,
        mode=args.mode,
        device_override=args.device,
        save_best_gif=args.save_gif,
    )
    console.print_json(json.dumps(res, indent=2))


def main_plot() -> None:
    parser = argparse.ArgumentParser(description="Generate or compare Releste progress charts.")
    parser.add_argument("runs", type=Path, nargs="+", help="One or more run directories.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory or PNG path.")
    args = parser.parse_args()

    if len(args.runs) == 1:
        paths = generate_all_plots(args.runs[0], out_dir=args.out)
        for p in paths:
            console.print(f"[green]Generated[/green] {p}")
    else:
        out_png = args.out or Path("results/compare_runs.png")
        p = plot_run_comparison(args.runs, out_png)
        console.print(f"[green]Generated comparison chart[/green] {p}")


def main_replay() -> None:
    parser = argparse.ArgumentParser(description="Render a saved .replay.json file to GIF.")
    parser.add_argument("replay_json", type=Path, help="Path to .replay.json file.")
    parser.add_argument("--out", type=Path, required=True, help="Output .gif path.")
    parser.add_argument("--scale", type=int, default=3, help="Integer pixel-art upscale factor.")
    parser.add_argument("--fps", type=int, default=30, help="Playback FPS (native PICO-8 is 30).")
    args = parser.parse_args()
    out = render_replay_gif(args.replay_json, args.out, scale=args.scale, fps=args.fps)
    console.print(f"[green]Saved replay GIF:[/green] {out}")


def main_ui() -> None:
    parser = argparse.ArgumentParser(description="Launch the Releste live viewer web UI.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port.")
    parser.add_argument("--model", type=Path, default=None, help="Initial checkpoint .zip to load.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "rocm", "directml", "cpu"],
        help="Inference device.",
    )
    parser.add_argument(
        "--no-auto-reload",
        action="store_true",
        help="Disable automatic checkpoint reload while training.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project root for discovering runs/checkpoints/replays.",
    )
    args = parser.parse_args()
    run_ui_server(
        project_root=args.root.resolve(),
        host=args.host,
        port=args.port,
        initial_model=args.model,
        device=args.device,
        auto_reload=not args.no_auto_reload,
    )
