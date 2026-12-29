"""Tests for the `releste-watch` viewer: CSV follower, attempt simulator and HTTP server."""

from __future__ import annotations

import gzip
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from releste.env.celeste_env import CelestePico8Env, EnvConfig
from releste.tracking.recorder import RelesteMetricsTracker
from releste.viewer.run_reader import MAX_BUCKETS, MAX_POINTS, RunReader
from releste.viewer.server import make_server
from releste.viewer.simulator import Simulator

SAMPLE = Path(__file__).resolve().parent.parent / "results" / "smoke_baseline"


def _summary(altitude: float, *, level: int = 0, frontier: int = 0, frames: int = 80) -> dict:
    cleared = altitude >= (level + 1) * 100
    return {
        "start_level": level,
        "end_level": level + int(cleared),
        "episode_seed": 7,
        "reward": altitude / 10,
        "steps": frames // 2,
        "frames": frames,
        "time_s": round(frames / 30, 3),
        "max_altitude_m": altitude,
        "rooms_cleared": int(cleared),
        "deaths": int(not cleared),
        "berries": 0,
        "success": cleared,
        "curriculum_level": frontier,
        "inputs": [2] * frames,
    }


def _tracker(run_dir: Path) -> RelesteMetricsTracker:
    return RelesteMetricsTracker(run_dir=run_dir, run_id=run_dir.name, top_k=3)


def test_reader_follows_a_growing_run(tmp_path: Path) -> None:
    run = tmp_path / "subida"
    tracker = _tracker(run)
    reader = RunReader(run)
    assert reader.state()["attempts"] == 0

    tracker.log_episode(100, _summary(40))
    tracker.log_episode(200, _summary(30))
    tracker.log_episode(300, _summary(100))
    with tracker.metrics_path.open("a", encoding="utf-8") as f:
        f.write("400,4,1.0")  # row still being written
    state = reader.state()
    assert state["attempts"] == 3
    room = state["rooms"][0]
    assert (room["attempts"], room["clears"]) == (3, 1)
    # Only attempts that improved on the previous best, newest first, each with its replay.
    assert [r["attempt"] for r in room["records"]] == [3, 1]

    with tracker.metrics_path.open("a", encoding="utf-8") as f:
        f.write(",50,1,0,150,0,5,40,80,2.667,1,0,0,1\n")
    state = reader.state()
    assert state["attempts"] == 4
    assert state["frontier"] == 1
    kinds = {n["kind"] for n in state["notes"]}
    assert {"first_clear", "opened"} <= kinds


def test_reader_handles_resumed_run(tmp_path: Path) -> None:
    run = tmp_path / "subida"
    first = _tracker(run)
    for altitude in (40, 50, 60):
        first.log_episode(100, _summary(altitude))
    second = _tracker(run)
    second.log_episode(200, _summary(70, frames=90))  # overwrites the replay of episode 1

    state = RunReader(run).state()
    assert state["attempts"] == 4
    assert "resumed" in {n["kind"] for n in state["notes"]}
    assert [r["attempt"] for r in state["rooms"][0]["records"]] == [4, 3, 2]


def test_reader_stays_small_on_long_runs(tmp_path: Path) -> None:
    metrics = tmp_path / "training_metrics.csv"
    header = (SAMPLE / "training_metrics.csv").read_text(encoding="utf-8").splitlines()[0]
    rows = [f"{i},{i},{i},1,0,0,{i % 90},0,1,1,2,0.1,1,0,0,0" for i in range(1, 5001)]
    metrics.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    state = RunReader(tmp_path).state()
    assert state["attempts"] == 5000
    assert len(state["series"]) <= MAX_BUCKETS
    assert state["series"][-1][0] == 5000
    assert len(state["points"]) <= MAX_POINTS


def test_simulator_reproduces_the_recorded_attempt() -> None:
    env = CelestePico8Env(config=EnvConfig(mode="single_room"), seed=3)
    env.reset(seed=3)
    env.action_space.seed(3)
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(int(env.action_space.sample()))
        done = terminated or truncated
    summary = info["episode_summary"]

    result = Simulator().attempt("x", summary)
    frames = gzip.decompress(result["frames"])
    assert len(frames) == len(result["path"]) * 128 * 128 // 2
    top = min(p[2] for p in result["path"] if p) - 4
    assert summary["max_altitude_m"] == pytest.approx((128 - top) / 1.28, abs=1.0)


def test_server_serves_page_data_and_nothing_else(tmp_path: Path) -> None:
    run = tmp_path / "subida"
    _tracker(run).log_episode(100, _summary(40))
    server = make_server([tmp_path], port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path: str) -> bytes:
        with urllib.request.urlopen(base + path) as res:
            return res.read()

    try:
        assert b"<title>Releste</title>" in get("/")
        state = json.loads(get("/api/state"))
        replay = state["run"]["rooms"][0]["records"][0]["replay"]
        path = json.loads(get(f"/api/path?run={state['current']}&replay={replay}"))
        assert path[0][0] == 0
        for bad in ("/../server.py", "/%2e%2e/server.py", "/api/path?replay=../../x", "/api/room?level=99"):
            with pytest.raises(urllib.error.HTTPError) as err:
                get(bad)
            assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
