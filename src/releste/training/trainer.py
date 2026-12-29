"""PPO training & evaluation orchestrator for Releste (ROCm, CUDA/Colab, and CPU)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from releste.engine.c_engine import LEVEL_NAMES
from releste.env.celeste_env import CelestePico8Env, EnvConfig
from releste.env.curriculum import CurriculumManager
from releste.env.rewards import RewardConfig
from releste.tracking.recorder import RelesteMetricsTracker
from releste.training.device import select_device
from releste.training.policy import RelesteFeaturesExtractor
from releste.visualization.plots import generate_all_plots
from releste.visualization.replay import render_replay_gif


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _make_env_fn(env_cfg: EnvConfig, seed: int, rank: int):
    def _init() -> CelestePico8Env:
        return CelestePico8Env(config=env_cfg, seed=seed + rank * 1009)

    return _init


def build_env_config(cfg: dict[str, Any]) -> EnvConfig:
    ec = cfg.get("env", {})
    rc = cfg.get("rewards", {})
    reward_cfg = RewardConfig(**{k: v for k, v in rc.items() if hasattr(RewardConfig, k)})
    return EnvConfig(
        mode=str(ec.get("mode", "curriculum")),
        start_level=int(ec.get("start_level", 0)),
        max_level=int(ec.get("max_level", 29)),
        frame_skip=int(ec.get("frame_skip", 2)),
        max_steps_per_room=int(ec.get("max_steps_per_room", 450)),
        terminate_on_death=bool(ec.get("terminate_on_death", True)),
        record_inputs=bool(ec.get("record_inputs", True)),
        frontier_prob=float(ec.get("frontier_prob", 0.70)),
        reward=reward_cfg,
    )


class RelesteCallback(BaseCallback):
    """Handles CSV logging, Top-K best attempt replays, curriculum advancement,
    checkpointing, periodic plot updates, and optional external sync (e.g. Google Drive).
    """

    def __init__(
        self,
        tracker: RelesteMetricsTracker,
        curriculum: CurriculumManager | None,
        run_dir: Path,
        checkpoint_freq: int = 50_000,
        plot_freq: int = 50_000,
        sync_dir: Path | None = None,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.tracker = tracker
        self.curriculum = curriculum
        self.run_dir = run_dir
        self.ckpt_dir = run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_freq = checkpoint_freq
        self.plot_freq = plot_freq
        self.sync_dir = sync_dir
        self._last_ckpt_step = 0
        self._last_plot_step = 0
        self._best_score: tuple[int, int, float, int, float] | None = None

    def _sync_to_external(self) -> None:
        if self.sync_dir is None:
            return
        target = self.sync_dir / self.run_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for sub in ("csv", "plots", "checkpoints", "replays"):
            src = self.run_dir / sub
            if src.exists():
                shutil.copytree(src, target / sub, dirs_exist_ok=True)
        meta = self.run_dir / "run_meta.json"
        if meta.exists():
            shutil.copy2(meta, target / meta.name)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            summary = info.get("episode_summary")
            if summary is None:
                continue

            is_record = self.tracker.log_episode(self.num_timesteps, summary)

            # Curriculum check
            if self.curriculum is not None:
                advanced = self.curriculum.record(
                    level_idx=int(summary["start_level"]),
                    cleared=bool(summary["success"]),
                    global_step=self.num_timesteps,
                )
                if advanced:
                    new_lvl = self.curriculum.current_frontier
                    self.training_env.env_method("set_curriculum_level", new_lvl)
                    if self.verbose:
                        print(
                            f"Sala de {LEVEL_NAMES.get(new_lvl - 1, new_lvl)} dominada. "
                            f"Se abre la de {LEVEL_NAMES.get(new_lvl, new_lvl)} "
                            f"(intento {self.tracker.attempts}, paso {self.num_timesteps})."
                        )

            # Save best model checkpoint whenever overall best record improves
            if is_record and self.tracker.best_overall is not None:
                key = self.tracker.best_overall.sort_key()
                if self._best_score is None or key > self._best_score:
                    self._best_score = key
                    self.model.save(self.ckpt_dir / "best_model")

        # Periodic checkpoints & CSV flush
        if self.num_timesteps - self._last_ckpt_step >= self.checkpoint_freq:
            self._last_ckpt_step = self.num_timesteps
            self.tracker.flush_summaries()
            self.model.save(self.ckpt_dir / "latest")
            self.model.save(self.ckpt_dir / f"step_{self.num_timesteps}")
            self._sync_to_external()

        # Periodic plots
        if self.num_timesteps - self._last_plot_step >= self.plot_freq:
            self._last_plot_step = self.num_timesteps
            self.tracker.flush_summaries()
            generate_all_plots(self.run_dir)

        return True

    def _on_training_end(self) -> None:
        self.tracker.flush_summaries()
        self.model.save(self.ckpt_dir / "latest")
        self.model.save(self.ckpt_dir / "final")
        generate_all_plots(self.run_dir)

        # Render GIF of the single best attempt if available
        best = self.tracker.best_overall
        if best is not None and best.replay_file:
            replay_path = self.run_dir / best.replay_file
            if replay_path.exists():
                gif_path = self.run_dir / "plots" / "best_attempt_replay.gif"
                render_replay_gif(replay_path, gif_path, scale=3, fps=30)

        self._sync_to_external()


def train(
    config_path: Path,
    run_name: str | None = None,
    resume_path: Path | None = None,
    device_override: str | None = None,
    total_timesteps_override: int | None = None,
    sync_dir: Path | None = None,
    mirror_results_dir: Path | None = None,
) -> Path:
    """Run a full PPO training session configured via YAML."""
    cfg = load_config(config_path)
    tcfg = cfg.get("training", {})
    ppo_cfg = cfg.get("ppo", {})
    cur_cfg = cfg.get("curriculum", {})

    device_req = device_override or str(tcfg.get("device", "auto"))
    torch_device, hw = select_device(device_req)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = run_name or f"{cfg.get('experiment_name', 'releste')}_{hw.backend}_{timestamp}"
    runs_root = Path(tcfg.get("runs_dir", "runs"))
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save exact config & hardware metadata for reproducibility
    meta = {
        "run_id": run_id,
        "config_path": str(config_path),
        "resume_path": str(resume_path) if resume_path else None,
        "hardware": hw.to_dict(),
        "config": cfg,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    env_cfg = build_env_config(cfg)
    n_envs = int(tcfg.get("n_envs", 8))
    seed = int(tcfg.get("seed", 42))
    total_timesteps = int(total_timesteps_override or tcfg.get("total_timesteps", 500_000))

    env_fns = [_make_env_fn(env_cfg, seed=seed, rank=i) for i in range(n_envs)]
    use_subproc = bool(tcfg.get("use_subproc", n_envs > 1))
    vec_env = SubprocVecEnv(env_fns) if use_subproc else DummyVecEnv(env_fns)

    curriculum = None
    if env_cfg.mode == "curriculum":
        curriculum = CurriculumManager(
            start_level=env_cfg.start_level,
            max_level=env_cfg.max_level,
            window_size=int(cur_cfg.get("window_size", 25)),
            advance_threshold=float(cur_cfg.get("advance_threshold", 0.70)),
            min_episodes_per_level=int(cur_cfg.get("min_episodes_per_level", 15)),
            frontier_prob=env_cfg.frontier_prob,
        )

    tracker = RelesteMetricsTracker(
        run_dir=run_dir,
        run_id=run_id,
        top_k=int(tcfg.get("top_k_attempts", 25)),
        results_mirror_dir=mirror_results_dir,
    )

    policy_kwargs = {
        "features_extractor_class": RelesteFeaturesExtractor,
        "features_extractor_kwargs": {"features_dim": int(ppo_cfg.get("features_dim", 256))},
        "net_arch": {
            "pi": list(ppo_cfg.get("pi_arch", [128, 128])),
            "vf": list(ppo_cfg.get("vf_arch", [128, 128])),
        },
    }

    where = "la CPU" if hw.backend == "cpu" else f"{hw.gpu_name} ({hw.backend.upper()})"
    if resume_path is not None:
        print(f"Retomando la subida desde {resume_path} en {where}.")
        model = PPO.load(str(resume_path), env=vec_env, device=torch_device)
    else:
        print(
            f"Empieza la subida '{run_id}': {total_timesteps} pasos con {n_envs} escaladores "
            f"a la vez en {where}."
        )
        model = PPO(
            policy="MultiInputPolicy",
            env=vec_env,
            learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
            n_steps=int(ppo_cfg.get("n_steps", 512)),
            batch_size=int(ppo_cfg.get("batch_size", 256)),
            n_epochs=int(ppo_cfg.get("n_epochs", 6)),
            gamma=float(ppo_cfg.get("gamma", 0.99)),
            gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
            clip_range=float(ppo_cfg.get("clip_range", 0.2)),
            ent_coef=float(ppo_cfg.get("ent_coef", 0.015)),
            vf_coef=float(ppo_cfg.get("vf_coef", 0.5)),
            max_grad_norm=float(ppo_cfg.get("max_grad_norm", 0.5)),
            policy_kwargs=policy_kwargs,
            verbose=int(tcfg.get("verbose", 1)),
            seed=seed,
            device=torch_device,
        )

    # Resuming keeps counting from the checkpoint; the viewer needs the final figure.
    meta["target_timesteps"] = total_timesteps + (model.num_timesteps if resume_path else 0)
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Para verla en el navegador, en otra terminal: releste-watch {run_dir}\n")

    cb = RelesteCallback(
        tracker=tracker,
        curriculum=curriculum,
        run_dir=run_dir,
        checkpoint_freq=int(tcfg.get("checkpoint_freq", 50_000)),
        plot_freq=int(tcfg.get("plot_freq", 50_000)),
        sync_dir=sync_dir,
        verbose=int(tcfg.get("verbose", 1)),
    )

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=cb,
            reset_num_timesteps=(resume_path is None),
            progress_bar=False,
        )
    finally:
        vec_env.close()

    print(f"\nSubida terminada tras {tracker.attempts} intentos. Todo está en {run_dir}")
    if tracker.best_overall is not None:
        b = tracker.best_overall
        result = "la superó" if b.success else f"llegó a {b.altitude_m:.0f} m"
        print(
            f"Mejor intento: el {b.episode}, en la sala de {b.level_name}; {result} "
            f"en {b.time_s:.1f} s (recompensa {b.reward:.1f})."
        )
    return run_dir


def evaluate(
    model_path: Path,
    level_idx: int = 0,
    episodes: int = 10,
    mode: str = "single_room",
    device_override: str = "auto",
    save_best_gif: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained checkpoint deterministically and optionally render its best replay."""
    torch_device, _ = select_device(device_override)
    env_cfg = EnvConfig(mode=mode, start_level=level_idx, record_inputs=True)
    env = CelestePico8Env(config=env_cfg, seed=12345)
    model = PPO.load(str(model_path), device=torch_device)

    results: list[dict[str, Any]] = []
    best_summary: dict[str, Any] | None = None

    for ep in range(episodes):
        obs, _ = env.reset(seed=1000 + ep, options={"level_idx": level_idx})
        done = False
        info: dict[str, Any] = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        summary = info["episode_summary"]
        results.append(summary)
        if best_summary is None or (
            summary["rooms_cleared"],
            summary["max_altitude_m"],
            summary["reward"],
        ) > (
            best_summary["rooms_cleared"],
            best_summary["max_altitude_m"],
            best_summary["reward"],
        ):
            best_summary = summary

    env.close()

    if save_best_gif and best_summary and best_summary.get("inputs"):
        tmp_replay = save_best_gif.with_suffix(".replay.json")
        tmp_replay.write_text(json.dumps(best_summary), encoding="utf-8")
        render_replay_gif(tmp_replay, save_best_gif, scale=3, fps=30)

    clear_rate = float(np.mean([1.0 if r["success"] else 0.0 for r in results]))
    return {
        "level_idx": level_idx,
        "level_name": LEVEL_NAMES.get(level_idx, f"L{level_idx}"),
        "episodes": episodes,
        "clear_rate": round(clear_rate, 4),
        "mean_reward": round(float(np.mean([r["reward"] for r in results])), 3),
        "max_altitude_m": round(float(np.max([r["max_altitude_m"] for r in results])), 2),
        "best_time_s": min((r["time_s"] for r in results if r["success"]), default=None),
    }
