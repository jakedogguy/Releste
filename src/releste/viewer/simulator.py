"""Re-plays saved attempts on the C engine and packs the frames for the browser."""

from __future__ import annotations

import gzip
import threading
from collections import OrderedDict
from typing import Any

MAX_FRAMES = 3600
TAIL_FRAMES = 14
CACHE_SIZE = 32

PICO8_RGB = [
    (0, 0, 0), (29, 43, 83), (126, 37, 83), (0, 135, 81),
    (171, 82, 54), (95, 87, 79), (194, 195, 199), (255, 241, 232),
    (255, 0, 77), (255, 163, 0), (255, 236, 39), (0, 228, 54),
    (41, 173, 255), (131, 118, 156), (255, 119, 168), (255, 204, 170),
]  # fmt: skip


class Simulator:
    """The engine keeps its state in C globals, so every use goes through one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: OrderedDict[Any, dict[str, Any]] = OrderedDict()
        self._engine: Any = None
        try:
            import numpy as np

            from releste.engine.c_engine import CelesteCEngine

            self._np = np
            self._engine = CelesteCEngine()
            keys = np.array([(r << 16) | (g << 8) | b for r, g, b in PICO8_RGB])
            self._order = np.argsort(keys).astype(np.uint8)
            self._keys = np.sort(keys)
        except (ImportError, OSError):
            # Not compiled, or compiled for another system: the page works without footage.
            self._engine = None

    @property
    def available(self) -> bool:
        return self._engine is not None

    def _grab(self) -> bytes:
        """Current screen as 4-bit PICO-8 colours, two pixels per byte."""
        np = self._np
        rgb = self._engine.render_rgb().astype(np.int64)
        packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        idx = self._order[np.searchsorted(self._keys, packed)].reshape(-1)
        return ((idx[::2] << 4) | idx[1::2]).astype(np.uint8).tobytes()

    def _remember(self, key: Any, value: dict[str, Any]) -> dict[str, Any]:
        self._cache[key] = value
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return value

    def room(self, level: int) -> bytes:
        with self._lock:
            key = ("room", level)
            if key in self._cache:
                return self._cache[key]["frames"]
            self._engine.load_room(level)
            return self._remember(key, {"frames": gzip.compress(self._grab())})["frames"]

    def attempt(self, key: Any, replay: dict[str, Any]) -> dict[str, Any]:
        """Return gzipped `frames` and the `path` as [level, x, y] (or None) per frame."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            eng = self._engine
            level = int(replay["start_level"])
            eng.load_room(level, seed=int(replay["episode_seed"]))
            frames: list[bytes] = []
            path: list[list[int] | None] = []

            def capture() -> Any:
                st = eng.get_state()
                frames.append(self._grab())
                path.append(
                    [st.level_idx, round(st.player_x) + 4, round(st.player_y) + 4]
                    if st.player_alive
                    else None
                )
                return st

            capture()
            for mask in replay["inputs"][:MAX_FRAMES]:
                eng.step(int(mask), frame_skip=1)
                st = capture()
                if st.level_idx != level:
                    level = st.level_idx
                    # The environment skips the spawn animation without recording inputs.
                    for _ in range(90):
                        if st.player_alive:
                            break
                        eng.step(0, frame_skip=1)
                        st = capture()
            for _ in range(TAIL_FRAMES):
                if eng.get_state().player_alive:
                    break
                eng.step(0, frame_skip=1)
                capture()
            return self._remember(
                key, {"frames": gzip.compress(b"".join(frames), 5), "path": path}
            )
