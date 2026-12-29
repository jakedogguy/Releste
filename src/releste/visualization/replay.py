"""Deterministic replay renderer for Celeste Classic (GIF & PNG snapshots)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from releste.engine.c_engine import CelesteCEngine


def render_room_snapshot(level_idx: int, out_png: Path, scale: int = 3, seed: int = 42) -> Path:
    """Render a crisp upscaled PNG screenshot of any PICO-8 Celeste room (0..30)."""
    eng = CelesteCEngine()
    eng.load_room(level_idx, seed=seed)
    rgb = eng.render_rgb()
    img = Image.fromarray(rgb, mode="RGB").resize(
        (128 * scale, 128 * scale), resample=Image.Resampling.NEAREST
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def render_replay_gif(
    replay_json: Path,
    out_gif: Path,
    scale: int = 3,
    fps: int = 30,
    max_frames: int = 600,
) -> Path:
    """Re-simulate a saved `.replay.json` attempt and export a crisp pixel-art GIF."""
    data = json.loads(replay_json.read_text(encoding="utf-8"))
    start_level = int(data["start_level"])
    seed = int(data["episode_seed"])
    inputs: list[int] = [int(m) for m in data.get("inputs", [])][:max_frames]

    eng = CelesteCEngine()
    eng.load_room(start_level, seed=seed)

    frames: list[Image.Image] = []
    size = (128 * scale, 128 * scale)

    def _capture() -> None:
        rgb = eng.render_rgb()
        frames.append(Image.fromarray(rgb, mode="RGB").resize(size, resample=Image.Resampling.NEAREST))

    _capture()
    prev_level = start_level
    for mask in inputs:
        eng.step(mask, frame_skip=1)
        _capture()
        st = eng.get_state()
        if st.level_idx > prev_level:
            prev_level = st.level_idx
            # Capture a few frames of the transition
            for _ in range(15):
                eng.step(0, frame_skip=1)
                _capture()
                if eng.get_state().player_alive:
                    break

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(1000 / fps))
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return out_gif
