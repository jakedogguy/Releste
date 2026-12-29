"""Discrete action space mappings for Celeste Classic (PICO-8)."""

from __future__ import annotations

from typing import Final

from releste.engine.c_engine import (
    BTN_DASH,
    BTN_DOWN,
    BTN_JUMP,
    BTN_LEFT,
    BTN_RIGHT,
    BTN_UP,
)

# 18 carefully selected discrete actions covering all valid movement, jump,
# 8-way dash, and jump+dash tech without contradictory Left+Right / Up+Down combos.
ACTION_SPECS: Final[tuple[tuple[str, int], ...]] = (
    ("NOOP", 0),
    ("LEFT", BTN_LEFT),
    ("RIGHT", BTN_RIGHT),
    ("JUMP", BTN_JUMP),
    ("LEFT+JUMP", BTN_LEFT | BTN_JUMP),
    ("RIGHT+JUMP", BTN_RIGHT | BTN_JUMP),
    ("DASH_U", BTN_DASH | BTN_UP),
    ("DASH_UR", BTN_DASH | BTN_UP | BTN_RIGHT),
    ("DASH_R", BTN_DASH | BTN_RIGHT),
    ("DASH_DR", BTN_DASH | BTN_DOWN | BTN_RIGHT),
    ("DASH_D", BTN_DASH | BTN_DOWN),
    ("DASH_DL", BTN_DASH | BTN_DOWN | BTN_LEFT),
    ("DASH_L", BTN_DASH | BTN_LEFT),
    ("DASH_UL", BTN_DASH | BTN_UP | BTN_LEFT),
    ("JUMP+DASH_U", BTN_JUMP | BTN_DASH | BTN_UP),
    ("JUMP+DASH_UR", BTN_JUMP | BTN_DASH | BTN_UP | BTN_RIGHT),
    ("JUMP+DASH_UL", BTN_JUMP | BTN_DASH | BTN_UP | BTN_LEFT),
    ("JUMP+DASH_R", BTN_JUMP | BTN_DASH | BTN_RIGHT),
)

ACTION_NAMES: Final[tuple[str, ...]] = tuple(name for name, _ in ACTION_SPECS)
ACTION_MASKS: Final[tuple[int, ...]] = tuple(mask for _, mask in ACTION_SPECS)


def mask_to_str(mask: int) -> str:
    """Convert a 6-bit PICO-8 button mask to human-readable notation."""
    parts: list[str] = []
    if mask & BTN_LEFT:
        parts.append("L")
    if mask & BTN_RIGHT:
        parts.append("R")
    if mask & BTN_UP:
        parts.append("U")
    if mask & BTN_DOWN:
        parts.append("D")
    if mask & BTN_JUMP:
        parts.append("J")
    if mask & BTN_DASH:
        parts.append("X")
    return "+".join(parts) if parts else "."
