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


def test_live_ui_session_and_controls(tmp_path: Path) -> None:
    import time

    from releste.ui.server import LiveSession

    session = LiveSession(project_root=tmp_path, initial_model=None, device="cpu", auto_reload=False)
    try:
        # Let background simulation advance several frames
        time.sleep(0.25)
        snap = session.get_snapshot()
        assert snap["seq"] > 0
        assert len(snap["frame_b64"]) > 100
        assert snap["attempt"] >= 1
        assert snap["level_name"] == "100m"

        # Test pause, step, mode switch, and continuous climb toggle
        s2 = session.update_control({"paused": True, "continuous_climb": True, "start_level": 1})
        assert s2["paused"] is True
        assert s2["continuous_climb"] is True
        assert s2["level_idx"] == 1

        seq_before = s2["seq"]
        s3 = session.update_control({"action": "step_once"})
        assert s3["seq"] > seq_before
    finally:
        session.stop()
