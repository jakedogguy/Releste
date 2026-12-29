"""Configurable reward shaping for Celeste Classic RL."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardConfig:
    """Tunable reward shaping terms designed to avoid reward hacking."""

    room_clear_bonus: float = 15.0
    speed_bonus_scale: float = 5.0
    summit_bonus: float = 50.0
    height_progress_weight: float = 0.08  # per pixel of new best y (high-water mark)
    exploration_cell_bonus: float = 0.08  # per newly visited 8x8 tile cell
    fruit_bonus: float = 3.0
    key_bonus: float = 3.0
    death_penalty: float = -1.5
    step_penalty: float = -0.005
    stall_penalty: float = -0.01
    stall_threshold_steps: int = 45
