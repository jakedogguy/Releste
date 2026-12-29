"""Curriculum learning manager for progressive 100m -> 3000m mastery."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class CurriculumManager:
    """Auto-advances unlocked Celeste rooms as the agent masters each stage."""

    start_level: int = 0
    max_level: int = 29
    window_size: int = 25
    advance_threshold: float = 0.70
    min_episodes_per_level: int = 15
    frontier_prob: float = 0.70

    current_frontier: int = field(init=False)
    history: dict[int, deque[int]] = field(default_factory=lambda: defaultdict(deque), init=False)
    promotions: list[tuple[int, int, float]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.current_frontier = self.start_level

    def record(self, level_idx: int, cleared: bool, global_step: int = 0) -> bool:
        """Record an episode outcome; returns True if curriculum advanced."""
        buf = self.history[level_idx]
        buf.append(1 if cleared else 0)
        while len(buf) > self.window_size:
            buf.popleft()

        if (
            level_idx == self.current_frontier
            and self.current_frontier < self.max_level
            and len(buf) >= self.min_episodes_per_level
        ):
            rate = sum(buf) / len(buf)
            if rate >= self.advance_threshold:
                self.current_frontier += 1
                self.promotions.append((global_step, self.current_frontier, rate))
                return True
        return False

    def level_success_rate(self, level_idx: int) -> float:
        buf = self.history.get(level_idx)
        if not buf:
            return 0.0
        return sum(buf) / len(buf)
