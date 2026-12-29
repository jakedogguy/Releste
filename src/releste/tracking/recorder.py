"""Structured CSV telemetry, best-attempts leaderboard, and replay saver."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from releste.engine.c_engine import LEVEL_NAMES

METRICS_COLUMNS = [
    "step",
    "episode",
    "wall_time_s",
    "fps",
    "start_level",
    "end_level",
    "altitude_m",
    "rooms_cleared",
    "reward",
    "steps",
    "frames",
    "time_s",
    "deaths",
    "berries",
    "success",
    "curriculum_level",
]

BEST_ATTEMPTS_COLUMNS = [
    "rank",
    "timestamp_utc",
    "run_id",
    "step",
    "episode",
    "start_level",
    "level_name",
    "end_level",
    "altitude_m",
    "rooms_cleared",
    "frames",
    "time_s",
    "reward",
    "deaths",
    "berries",
    "success",
    "episode_seed",
    "replay_file",
]

LEVEL_SUMMARY_COLUMNS = [
    "level_idx",
    "level_name",
    "attempts",
    "clears",
    "clear_rate",
    "best_frames",
    "best_time_s",
    "best_altitude_m",
    "best_reward",
    "mean_reward",
]


@dataclass
class AttemptRecord:
    timestamp_utc: str
    run_id: str
    step: int
    episode: int
    start_level: int
    level_name: str
    end_level: int
    altitude_m: float
    rooms_cleared: int
    frames: int
    time_s: float
    reward: float
    deaths: int
    berries: int
    success: bool
    episode_seed: int
    replay_file: str

    def sort_key(self) -> tuple[int, int, float, int, float]:
        """Higher is better: clears -> success -> altitude -> faster frames -> higher reward."""
        return (
            self.rooms_cleared,
            1 if self.success else 0,
            round(self.altitude_m, 2),
            -self.frames if self.success else 0,
            round(self.reward, 3),
        )


class RelesteMetricsTracker:
    """Logs episode metrics to CSV, maintains Top-K best attempts, and saves TAS replays."""

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        top_k: int = 25,
        results_mirror_dir: Path | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.top_k = top_k
        self.results_mirror_dir = results_mirror_dir

        self.csv_dir = run_dir / "csv"
        self.replays_dir = run_dir / "replays"
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        self.replays_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_path = self.csv_dir / "training_metrics.csv"
        self.best_attempts_path = self.csv_dir / "best_attempts.csv"
        self.level_summary_path = self.csv_dir / "level_summary.csv"

        self._start_time = time.perf_counter()
        self._episode_count = 0
        self._best_attempts: list[AttemptRecord] = []
        self._best_per_level: dict[int, AttemptRecord] = {}
        self._level_stats: dict[int, dict[str, Any]] = {}

        if not self.metrics_path.exists():
            with self.metrics_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(METRICS_COLUMNS)

    def _save_replay(self, filename: str, summary: dict[str, Any]) -> str:
        replay_path = self.replays_dir / filename
        payload = {
            "run_id": self.run_id,
            "start_level": summary["start_level"],
            "end_level": summary["end_level"],
            "episode_seed": summary["episode_seed"],
            "frames": summary["frames"],
            "time_s": summary["time_s"],
            "altitude_m": summary["max_altitude_m"],
            "rooms_cleared": summary["rooms_cleared"],
            "reward": summary["reward"],
            "inputs": summary.get("inputs", []),
        }
        replay_path.write_text(json.dumps(payload), encoding="utf-8")
        return replay_path.relative_to(self.run_dir).as_posix()

    def restore(self) -> None:
        """Pick up the counters, level stats and records of a run that is being resumed."""
        with self.metrics_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    record = self._record_from_row(row)
                    wall_s = float(row["wall_time_s"])
                except (KeyError, TypeError, ValueError):
                    continue
                self._episode_count = max(self._episode_count, record.episode)
                self._start_time = time.perf_counter() - wall_s
                self._add_to_level(
                    record.start_level,
                    record.altitude_m,
                    record.reward,
                    record.frames,
                    record.success,
                )
                best = self._best_per_level.get(record.start_level)
                if best is None or record.sort_key() > best.sort_key():
                    self._best_per_level[record.start_level] = record

        if self.best_attempts_path.exists():
            with self.best_attempts_path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    record = self._record_from_row(row)
                    record.timestamp_utc = row["timestamp_utc"]
                    record.episode_seed = int(row["episode_seed"])
                    record.replay_file = row["replay_file"]
                    self._best_attempts.append(record)
            self._best_attempts.sort(key=lambda r: r.sort_key(), reverse=True)
            self._best_attempts = self._best_attempts[: self.top_k]

    def _record_from_row(self, row: dict[str, str]) -> AttemptRecord:
        level = int(row["start_level"])
        return AttemptRecord(
            timestamp_utc="",
            run_id=self.run_id,
            step=int(row["step"]),
            episode=int(row["episode"]),
            start_level=level,
            level_name=LEVEL_NAMES.get(level, f"L{level}"),
            end_level=int(row["end_level"]),
            altitude_m=float(row["altitude_m"]),
            rooms_cleared=int(row["rooms_cleared"]),
            frames=int(row["frames"]),
            time_s=float(row["time_s"]),
            reward=float(row["reward"]),
            deaths=int(row["deaths"]),
            berries=int(row["berries"]),
            success=row["success"] in ("1", "True"),
            episode_seed=0,
            replay_file="",
        )

    def _add_to_level(
        self, level: int, altitude_m: float, reward: float, frames: int, success: bool
    ) -> None:
        st = self._level_stats.setdefault(
            level,
            {
                "attempts": 0,
                "clears": 0,
                "best_frames": None,
                "best_altitude_m": 0.0,
                "best_reward": float("-inf"),
                "reward_sum": 0.0,
            },
        )
        st["attempts"] += 1
        st["reward_sum"] += reward
        st["best_altitude_m"] = max(st["best_altitude_m"], altitude_m)
        st["best_reward"] = max(st["best_reward"], reward)
        if success:
            st["clears"] += 1
            if st["best_frames"] is None or frames < st["best_frames"]:
                st["best_frames"] = frames

    def log_episode(self, global_step: int, summary: dict[str, Any]) -> bool:
        """Record a completed episode; returns True if it entered Top-K or set a level record."""
        self._episode_count += 1
        wall_s = max(1e-6, time.perf_counter() - self._start_time)
        fps = global_step / wall_s

        start_lvl = int(summary["start_level"])
        end_lvl = int(summary["end_level"])
        altitude_m = float(summary["max_altitude_m"])
        rooms_cleared = int(summary["rooms_cleared"])
        reward = float(summary["reward"])
        steps = int(summary["steps"])
        frames = int(summary["frames"])
        time_s = float(summary["time_s"])
        deaths = int(summary["deaths"])
        berries = int(summary["berries"])
        success = bool(summary["success"])
        curriculum_level = int(summary["curriculum_level"])

        # 1. Append to training_metrics.csv
        with self.metrics_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    global_step,
                    self._episode_count,
                    round(wall_s, 2),
                    round(fps, 1),
                    start_lvl,
                    end_lvl,
                    round(altitude_m, 2),
                    rooms_cleared,
                    round(reward, 4),
                    steps,
                    frames,
                    round(time_s, 3),
                    deaths,
                    berries,
                    int(success),
                    curriculum_level,
                ]
            )

        # 2. Update per-level aggregates
        self._add_to_level(start_lvl, altitude_m, reward, frames, success)

        # 3. Check if this episode qualifies as a new best attempt
        candidate = AttemptRecord(
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            run_id=self.run_id,
            step=global_step,
            episode=self._episode_count,
            start_level=start_lvl,
            level_name=LEVEL_NAMES.get(start_lvl, f"L{start_lvl}"),
            end_level=end_lvl,
            altitude_m=round(altitude_m, 2),
            rooms_cleared=rooms_cleared,
            frames=frames,
            time_s=round(time_s, 3),
            reward=round(reward, 4),
            deaths=deaths,
            berries=berries,
            success=success,
            episode_seed=int(summary["episode_seed"]),
            replay_file="",
        )

        is_level_record = (
            start_lvl not in self._best_per_level
            or candidate.sort_key() > self._best_per_level[start_lvl].sort_key()
        )
        enters_top_k = (
            len(self._best_attempts) < self.top_k
            or candidate.sort_key() > self._best_attempts[-1].sort_key()
        )

        is_new_record = False
        if is_level_record or enters_top_k:
            is_new_record = True
            if summary.get("inputs"):
                tag = f"L{start_lvl:02d}_ep{self._episode_count:06d}_{'clear' if success else 'try'}.replay.json"
                candidate.replay_file = self._save_replay(tag, summary)
            if is_level_record:
                self._best_per_level[start_lvl] = candidate
            if enters_top_k:
                self._best_attempts.append(candidate)
                self._best_attempts.sort(key=lambda r: r.sort_key(), reverse=True)
                self._best_attempts = self._best_attempts[: self.top_k]

        return is_new_record

    def flush_summaries(self) -> None:
        """Write best_attempts.csv and level_summary.csv (and mirror to results/ if enabled)."""
        # Write best_attempts.csv
        with self.best_attempts_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(BEST_ATTEMPTS_COLUMNS)
            for rank, rec in enumerate(self._best_attempts, start=1):
                d = asdict(rec)
                writer.writerow([rank] + [d[col] for col in BEST_ATTEMPTS_COLUMNS[1:]])

        # Write level_summary.csv
        with self.level_summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(LEVEL_SUMMARY_COLUMNS)
            for lvl in sorted(self._level_stats.keys()):
                st = self._level_stats[lvl]
                attempts = st["attempts"]
                clears = st["clears"]
                best_f = st["best_frames"]
                writer.writerow(
                    [
                        lvl,
                        LEVEL_NAMES.get(lvl, f"L{lvl}"),
                        attempts,
                        clears,
                        round(clears / max(1, attempts), 4),
                        best_f if best_f is not None else "",
                        round(best_f / 30.0, 3) if best_f is not None else "",
                        round(st["best_altitude_m"], 2),
                        round(st["best_reward"], 4),
                        round(st["reward_sum"] / max(1, attempts), 4),
                    ]
                )

        if self.results_mirror_dir is not None:
            self.results_mirror_dir.mkdir(parents=True, exist_ok=True)
            for src in (self.metrics_path, self.best_attempts_path, self.level_summary_path):
                if src.exists():
                    (self.results_mirror_dir / src.name).write_bytes(src.read_bytes())

    @property
    def attempts(self) -> int:
        return self._episode_count

    @property
    def best_overall(self) -> AttemptRecord | None:
        return self._best_attempts[0] if self._best_attempts else None
