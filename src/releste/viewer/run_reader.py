"""Incremental reader that turns a run's CSV telemetry into what the viewer page shows.

Only needs the standard library, so a run can be followed from a machine without PyTorch.
"""

from __future__ import annotations

import csv
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

MAX_BUCKETS = 240
MAX_POINTS = 900
RECENT_PER_ROOM = 40
SHOWN_RECORDS = 6
LIVE_AFTER_S = 90.0


class _Room:
    def __init__(self, window: int) -> None:
        self.attempts = 0
        self.clears = 0
        self.best_time: float | None = None
        self.best_height = 0.0
        self.window: deque[int] = deque(maxlen=window)
        self.recent: deque[tuple[float, int]] = deque(maxlen=RECENT_PER_ROOM)
        self.records: list[dict[str, Any]] = []
        self.best_key: tuple | None = None
        self.noted_height = 0.0
        self.noted_time = 0.0


class RunReader:
    """Follows one run directory (or a `results/` folder holding only the CSVs)."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        nested = run_dir / "csv" / "training_metrics.csv"
        self.metrics = nested if nested.exists() else run_dir / "training_metrics.csv"
        self._replay_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}
        self._meta_mtime = -1.0
        self.meta: dict[str, Any] = {}
        self._reset()

    @staticmethod
    def is_run(path: Path) -> bool:
        return (path / "csv" / "training_metrics.csv").exists() or (
            path / "training_metrics.csv"
        ).exists()

    def _reset(self) -> None:
        self._offset = 0
        self._header: list[str] = []
        self.count = 0
        self.last: dict[str, float] = {}
        self.record_altitude = 0.0
        self.frontier = 0
        self.wall_before = 0.0
        self.rooms: dict[int, _Room] = {}
        self.notes: list[dict[str, Any]] = []
        # Both series halve their resolution when full: cost stays flat on long runs.
        self.bucket_size = 1
        self.buckets: list[list[float]] = []
        self.stride = 1
        self.points: list[list[float]] = []
        self.pace: deque[tuple[float, float]] = deque(maxlen=400)

    def _reload_meta(self) -> None:
        path = self.run_dir / "run_meta.json"
        try:
            mtime = path.stat().st_mtime
            if mtime != self._meta_mtime:
                self.meta = json.loads(path.read_text(encoding="utf-8"))
                self._meta_mtime = mtime
        except (OSError, ValueError):
            pass

    def _curriculum(self) -> dict[str, Any] | None:
        cfg = self.meta.get("config", {})
        if cfg.get("env", {}).get("mode", "curriculum") != "curriculum" or not cfg:
            return None
        cur = cfg.get("curriculum", {})
        return {
            "window": int(cur.get("window_size", 25)),
            "threshold": float(cur.get("advance_threshold", 0.70)),
            "min": int(cur.get("min_episodes_per_level", 15)),
        }

    # ---- Reading ----
    def refresh(self) -> None:
        """Consume the rows appended since last time, leaving half-written lines for later."""
        self._reload_meta()
        try:
            size = self.metrics.stat().st_size
        except OSError:
            return
        if size < self._offset:
            self._reset()
        if size == self._offset:
            return
        with self.metrics.open("rb") as f:
            f.seek(self._offset)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1
        self._offset += end
        for row in csv.reader(chunk[:end].decode("utf-8").splitlines()):
            if not self._header:
                self._header = row
                continue
            try:
                self._add({k: float(v) for k, v in zip(self._header, row, strict=True)})
            except ValueError:
                continue

    def _note(self, kind: str, row: dict[str, float], **extra: Any) -> None:
        self.notes.append(
            {
                "kind": kind,
                "attempt": self.count,
                "level": int(row["start_level"]),
                "wall": self.wall_before + row["wall_time_s"],
                **extra,
            }
        )

    def _add(self, row: dict[str, float]) -> None:
        # Resuming goes back to the checkpoint's step; older runs also restarted their counters.
        last = self.last
        if last and (row["step"] < last["step"] or row["episode"] <= last["episode"]):
            if row["wall_time_s"] < last["wall_time_s"]:
                self.wall_before += last["wall_time_s"]
            self.pace.clear()
            self._note("resumed", row)
        self.count += 1
        level = int(row["start_level"])
        cleared = row["success"] > 0
        height = min(100.0, max(0.0, row["altitude_m"] - level * 100.0))
        cur = self._curriculum()
        room = self.rooms.setdefault(level, _Room(cur["window"] if cur else 25))

        room.attempts += 1
        room.window.append(int(cleared))
        room.recent.append((round(height, 1), int(cleared)))
        room.best_height = max(room.best_height, height)

        if cleared:
            room.clears += 1
            if room.clears == 1:
                self._note("first_clear", row, time=row["time_s"], tries=room.attempts)
                room.noted_time = row["time_s"]
            elif row["time_s"] <= room.noted_time * 0.8:
                self._note("faster", row, time=row["time_s"], before=room.noted_time)
                room.noted_time = row["time_s"]
            if room.best_time is None or row["time_s"] < room.best_time:
                room.best_time = row["time_s"]
        elif not room.clears and height >= room.noted_height + 15:
            self._note("higher", row, altitude=row["altitude_m"])
            room.noted_height = height

        # Same ordering as AttemptRecord.sort_key: every record here has a saved replay.
        key = (
            row["rooms_cleared"],
            int(cleared),
            round(row["altitude_m"], 2),
            -row["frames"] if cleared else 0,
            round(row["reward"], 3),
        )
        if room.best_key is None or key > room.best_key:
            room.best_key = key
            tag = "clear" if cleared else "try"
            room.records.append(
                {
                    "attempt": self.count,
                    "altitude": row["altitude_m"],
                    "time": row["time_s"],
                    "reward": row["reward"],
                    "cleared": cleared,
                    "frames": int(row["frames"]),
                    "replay": f"L{level:02d}_ep{int(row['episode']):06d}_{tag}",
                }
            )

        frontier = int(row["curriculum_level"])
        if self.last and frontier > self.frontier:
            self._note("opened", {**row, "start_level": frontier})
        self.frontier = frontier
        self.record_altitude = max(self.record_altitude, row["altitude_m"])
        self.pace.append((row["step"], row["wall_time_s"]))
        self.last = row
        self._add_to_series(row, cleared)

    def _add_to_series(self, row: dict[str, float], cleared: bool) -> None:
        if not self.buckets or self.buckets[-1][0] >= self.bucket_size:
            if len(self.buckets) >= MAX_BUCKETS:
                self.bucket_size *= 2
                self.buckets = [
                    [a[0] + b[0], a[1] + b[1], max(a[2], b[2]), a[3] + b[3], a[4] + b[4]]
                    for a, b in zip(self.buckets[::2], self.buckets[1::2], strict=True)
                ]
            self.buckets.append([0, 0.0, 0.0, 0, 0.0])
        b = self.buckets[-1]
        b[0] += 1
        b[1] += row["altitude_m"]
        b[2] = self.record_altitude
        b[3] += int(cleared)
        b[4] += row["reward"]

        if (self.count - 1) % self.stride == 0:
            self.points.append(
                [
                    self.count,
                    round(row["altitude_m"], 1),
                    round(row["reward"], 2),
                    int(cleared),
                    int(row["start_level"]),
                    round(row["time_s"], 1),
                ]
            )
            if len(self.points) > MAX_POINTS:
                self.stride *= 2
                self.points = self.points[::2]

    # ---- Replays ----
    def load_replay(self, name: str) -> dict[str, Any] | None:
        path = self.run_dir / "replays" / f"{name}.replay.json"
        try:
            mtime = path.stat().st_mtime
            cached = self._replay_cache.get(name)
            if cached and cached[0] == mtime:
                return cached[1]
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        self._replay_cache[name] = (mtime, data)
        return data

    def _has_replay(self, rec: dict[str, Any]) -> bool:
        """A resumed run can overwrite an old replay file, so check it is the same attempt."""
        data = self.load_replay(rec["replay"])
        return bool(
            data
            and data.get("inputs")
            and int(data["frames"]) == rec["frames"]
            and abs(float(data["reward"]) - rec["reward"]) < 0.001
        )

    # ---- Output ----
    def _status(self) -> tuple[str, float]:
        try:
            mtime = self.metrics.stat().st_mtime
        except OSError:
            return "waiting", 0.0
        idle = max(0.0, time.time() - mtime)
        if not self.meta:
            return "archived", idle
        try:
            if (self.run_dir / "checkpoints" / "final.zip").stat().st_mtime >= mtime:
                return "finished", idle
        except OSError:
            pass
        return ("live" if idle < LIVE_AFTER_S else "stopped"), idle

    def state(self) -> dict[str, Any]:
        self.refresh()
        status, idle = self._status()
        cur = self._curriculum()

        rate = 0.0
        if len(self.pace) > 1:
            (s0, w0), (s1, w1) = self.pace[0], self.pace[-1]
            rate = (s1 - s0) / max(0.001, w1 - w0)
        step = self.last.get("step", 0.0)
        target = self.meta.get("target_timesteps")
        left = (target - step) / rate if target and rate > 0 and status == "live" else None

        rooms = []
        for level, r in sorted(self.rooms.items()):
            records = [x for x in r.records[-SHOWN_RECORDS:] if self._has_replay(x)]
            rooms.append(
                {
                    "level": level,
                    "attempts": r.attempts,
                    "clears": r.clears,
                    "bestTime": r.best_time,
                    "bestHeight": round(r.best_height, 1),
                    "window": len(r.window),
                    "windowClears": sum(r.window),
                    "recent": list(r.recent),
                    "records": records[::-1],
                }
            )

        series = []
        x = 0
        for n, alt, record, clears, reward in self.buckets:
            x += n
            series.append(
                [x, round(alt / n, 1), round(record, 1), round(clears / n, 3), round(reward / n, 2)]
            )
        return {
            "name": self.meta.get("run_id") or self.run_dir.name,
            "status": status,
            "idle": idle,
            "attempts": self.count,
            "step": int(step),
            "target": target,
            "secondsLeft": left,
            "wall": self.wall_before + self.last.get("wall_time_s", 0.0),
            "stepsPerSecond": round(rate),
            "record": round(self.record_altitude, 1),
            "frontier": self.frontier,
            "curriculum": cur,
            "rooms": rooms,
            "series": series,
            "bucketSize": self.bucket_size,
            "points": self.points,
            "notes": self.notes[-60:][::-1],
        }
