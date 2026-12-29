"""End-to-end tests for Releste C engine, Gymnasium env, curriculum, CSV tracking, plots & replays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from releste.engine.c_engine import BTN_JUMP, BTN_RIGHT, CelesteCEngine
from releste.env.celeste_env import CelestePico8Env, EnvConfig
from releste.env.curriculum import CurriculumManager
from releste.tracking.recorder import RelesteMetricsTracker
from releste.training.trainer import restore_curriculum, train
from releste.visualization.plots import generate_all_plots
from releste.visualization.replay import render_replay_gif, render_room_snapshot


def test_c_engine_loads_all_levels_and_renders() -> None:
    eng = CelesteCEngine()
    for lvl in (0, 4, 12, 21, 22, 29, 30):
        assert eng.load_room(lvl, seed=42)
        st = eng.get_state()
        assert st.level_idx == lvl
        assert st.player_alive
        if lvl >= 22:
            assert st.max_djump == 2
        else:
            assert st.max_djump == 1

    grid = eng.get_semantic_grid()
    assert grid.shape == (6, 16, 16)
    assert grid.dtype == np.float32

    rgb = eng.render_rgb()
    assert rgb.shape == (128, 128, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.sum()) > 0


def test_c_engine_save_load_state_determinism() -> None:
    eng = CelesteCEngine()
    eng.load_room(0, seed=123)
    snap = eng.save_state()

    for _ in range(20):
        eng.step(BTN_RIGHT | BTN_JUMP, frame_skip=2)
    st_after = eng.get_state()

    eng.load_state(snap)
    for _ in range(20):
        eng.step(BTN_RIGHT | BTN_JUMP, frame_skip=2)
    st_replay = eng.get_state()

    assert st_after.player_x == st_replay.player_x
    assert st_after.player_y == st_replay.player_y
    assert st_after.spd_x == st_replay.spd_x
    assert st_after.spd_y == st_replay.spd_y


def test_gymnasium_env_compliance() -> None:
    env = CelestePico8Env(
        config=EnvConfig(mode="single_room", start_level=0, max_steps_per_room=60),
        render_mode="rgb_array",
        seed=7,
    )
    check_env(env, skip_render_check=False)
    obs, info = env.reset(seed=7)
    assert obs["grid"].shape == (6, 16, 16)
    assert obs["vec"].shape == (24,)
    assert info["level_idx"] == 0

    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward)
        done = terminated or truncated
    assert "episode_summary" in info
    env.close()


def test_curriculum_promotion() -> None:
    cur = CurriculumManager(start_level=0, max_level=5, window_size=10, advance_threshold=0.7, min_episodes_per_level=5)
    assert cur.current_frontier == 0
    for i in range(4):
        assert not cur.record(0, True, global_step=i * 100)
    assert cur.record(0, True, global_step=500)
    assert cur.current_frontier == 1


def test_tracker_csv_plots_and_replay(tmp_path: Path) -> None:
    run_dir = tmp_path / "test_run"
    tracker = RelesteMetricsTracker(run_dir=run_dir, run_id="test_run", top_k=5)

    for ep in range(1, 12):
        summary = {
            "start_level": 0,
            "end_level": 1 if ep % 3 == 0 else 0,
            "episode_seed": 42 + ep,
            "reward": float(ep * 1.5),
            "steps": 40,
            "frames": 80,
            "time_s": round(80 / 30.0, 3),
            "max_altitude_m": 100.0 if ep % 3 == 0 else 40.0 + ep * 3.0,
            "rooms_cleared": 1 if ep % 3 == 0 else 0,
            "deaths": 0 if ep % 3 == 0 else 1,
            "berries": 0,
            "success": ep % 3 == 0,
            "curriculum_level": 0 if ep < 8 else 1,
            "inputs": [BTN_RIGHT] * 20 + [BTN_RIGHT | BTN_JUMP] * 10,
        }
        tracker.log_episode(ep * 100, summary)

    tracker.flush_summaries()

    metrics_df = pd.read_csv(run_dir / "csv" / "training_metrics.csv")
    best_df = pd.read_csv(run_dir / "csv" / "best_attempts.csv")
    lvl_df = pd.read_csv(run_dir / "csv" / "level_summary.csv")

    assert len(metrics_df) == 11
    assert len(best_df) == 5
    assert int(best_df.iloc[0]["rooms_cleared"]) == 1
    assert len(lvl_df) == 1

    plots = generate_all_plots(run_dir)
    assert len(plots) == 4
    for p in plots:
        assert p.exists() and p.stat().st_size > 1000

    best_replay = run_dir / str(best_df.iloc[0]["replay_file"])
    gif_out = run_dir / "plots" / "best.gif"
    render_replay_gif(best_replay, gif_out, scale=2, fps=30)
    assert gif_out.exists() and gif_out.stat().st_size > 1000

    snap_out = run_dir / "plots" / "room0.png"
    render_room_snapshot(0, snap_out, scale=2)
    assert snap_out.exists() and snap_out.stat().st_size > 1000


def test_restore_curriculum_ignores_abandoned_branch(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "csv").mkdir(parents=True)
    header = "step,start_level,success,curriculum_level\n"
    first = [(i * 10, 0, 1, 0) for i in range(1, 6)] + [(60, 1, 0, 1), (500, 1, 1, 7)]
    second = [(70, 1, 1, 1), (80, 1, 0, 1)]  # resumed from step 60
    rows = "".join(",".join(map(str, r)) + "\n" for r in first + second)
    (run / "csv" / "training_metrics.csv").write_text(header + rows, encoding="utf-8")

    def frontier_at(step: int) -> CurriculumManager:
        cur = CurriculumManager(window_size=5, min_episodes_per_level=5)
        assert restore_curriculum(cur, run / "checkpoints" / "latest.zip", step)
        return cur

    assert frontier_at(40).current_frontier == 0
    cur = frontier_at(80)
    assert cur.current_frontier == 1
    assert list(cur.history[1]) == [0, 1, 0]
    assert not restore_curriculum(CurriculumManager(), tmp_path / "x" / "y" / "z.zip", 80)


def test_resume_continues_the_same_run(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"""
env: {{mode: curriculum, max_steps_per_room: 40}}
training: {{n_envs: 1, use_subproc: false, total_timesteps: 256, runs_dir: {tmp_path.as_posix()}, verbose: 0}}
ppo: {{n_steps: 128, batch_size: 64, n_epochs: 1}}
""",
        encoding="utf-8",
    )
    run = train(cfg, run_name="r")
    metrics = run / "csv" / "training_metrics.csv"
    before = pd.read_csv(metrics)
    # Pretend it had already opened the 400m room, with a record nobody will beat here.
    before["curriculum_level"] = 3
    before.loc[0, ["success", "rooms_cleared", "altitude_m"]] = [1, 1, 100.0]
    before.to_csv(metrics, index=False)
    best = pd.read_csv(run / "csv" / "best_attempts.csv")
    best.loc[0, ["success", "rooms_cleared", "altitude_m"]] = [True, 9, 900.0]
    best.to_csv(run / "csv" / "best_attempts.csv", index=False)
    best_model = (run / "checkpoints" / "best_model.zip").stat().st_mtime_ns

    train(cfg, run_name="r", resume_path=run / "checkpoints" / "latest.zip")
    after = pd.read_csv(metrics)
    new = after.iloc[len(before) :]
    assert len(new) > 0
    assert (new["curriculum_level"] == 3).all()
    assert new["episode"].tolist() == list(range(len(before) + 1, len(after) + 1))
    assert new["step"].min() > before["step"].max()
    assert new["wall_time_s"].min() >= before["wall_time_s"].max()
    assert pd.read_csv(run / "csv" / "level_summary.csv")["attempts"].sum() == len(after)
    assert pd.read_csv(run / "csv" / "best_attempts.csv")["altitude_m"].max() == 900.0
    assert (run / "checkpoints" / "best_model.zip").stat().st_mtime_ns == best_model
