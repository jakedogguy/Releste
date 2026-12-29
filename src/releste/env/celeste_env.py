"""Gymnasium environment wrapping the high-speed C Celeste Classic engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from releste.engine.c_engine import (
    BTN_DASH,
    BTN_DOWN,
    BTN_JUMP,
    BTN_LEFT,
    BTN_RIGHT,
    BTN_UP,
    CelesteCEngine,
    CelesteState,
)
from releste.env.actions import ACTION_MASKS
from releste.env.rewards import RewardConfig


@dataclass
class EnvConfig:
    """Configuration for CelestePico8Env."""

    mode: str = "curriculum"  # "single_room" | "curriculum" | "full_run"
    start_level: int = 0
    max_level: int = 29
    frame_skip: int = 2
    max_steps_per_room: int = 450  # at frame_skip=2 -> 900 frames (~30s at 30fps)
    terminate_on_death: bool = True
    record_inputs: bool = True
    frontier_prob: float = 0.70
    reward: RewardConfig = field(default_factory=RewardConfig)


class CelestePico8Env(gym.Env):
    """Fast Gymnasium environment for PICO-8 Celeste Classic.

    Observation space (`spaces.Dict`):
      - `grid`: `(6, 16, 16)` float32 semantic room channels
        [solid, ice, spikes, helpful_objects, goals/collectibles, player]
      - `vec`: `(24,)` float32 normalized player kinematics & room state

    Action space:
      - `spaces.Discrete(18)` mapped to valid 6-bit PICO-8 button masks
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        config: EnvConfig | None = None,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self._engine = CelesteCEngine()
        self._rng = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(len(ACTION_MASKS))
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(low=0.0, high=1.0, shape=(6, 16, 16), dtype=np.float32),
                "vec": spaces.Box(low=-5.0, high=5.0, shape=(24,), dtype=np.float32),
            }
        )

        # Curriculum & episode state
        self._curriculum_frontier: int = self.cfg.start_level
        self._episode_start_level: int = self.cfg.start_level
        self._current_level: int = self.cfg.start_level
        self._episode_steps: int = 0
        self._room_steps: int = 0
        self._episode_frames: int = 0
        self._rooms_cleared: int = 0
        self._episode_deaths: int = 0
        self._episode_berries: int = 0
        self._episode_reward: float = 0.0
        self._best_y_in_room: float = 128.0
        self._max_altitude_m: float = 0.0
        self._visited_cells: set[tuple[int, int]] = set()
        self._last_cell: tuple[int, int] = (-1, -1)
        self._stall_counter: int = 0
        self._prev_mask: int = 0
        self._prev_has_key: bool = False
        self._prev_fruit_count: int = 0
        self._prev_deaths: int = 0
        self._episode_seed: int = 42
        self._recorded_inputs: list[int] = []

    # ---- Curriculum hooks (usable via SubprocVecEnv.env_method) ----
    def set_curriculum_level(self, frontier_level: int) -> None:
        self._curriculum_frontier = max(
            self.cfg.start_level, min(self.cfg.max_level, int(frontier_level))
        )

    def get_curriculum_level(self) -> int:
        return self._curriculum_frontier

    def _select_start_level(self, options: dict[str, Any] | None) -> int:
        if options and "level_idx" in options:
            return int(options["level_idx"])
        if self.cfg.mode == "single_room":
            return self.cfg.start_level
        if self.cfg.mode == "full_run":
            return self.cfg.start_level
        # curriculum mode: sample frontier room with prob frontier_prob, else review earlier rooms
        if self._curriculum_frontier <= self.cfg.start_level:
            return self.cfg.start_level
        if float(self._rng.random()) < self.cfg.frontier_prob:
            return self._curriculum_frontier
        return int(self._rng.integers(self.cfg.start_level, self._curriculum_frontier))

    def _build_obs(self, st: CelesteState) -> dict[str, np.ndarray]:
        grid = self._engine.get_semantic_grid()
        vec = np.array(
            [
                (st.player_x - 64.0) / 64.0,
                (st.player_y - 64.0) / 64.0,
                np.clip(st.spd_x / 4.0, -5.0, 5.0),
                np.clip(st.spd_y / 4.0, -5.0, 5.0),
                np.clip(st.dash_target_x / 5.0, -5.0, 5.0),
                np.clip(st.dash_target_y / 5.0, -5.0, 5.0),
                float(st.djump) / 2.0,
                float(st.max_djump) / 2.0,
                float(st.dash_time) / 4.0,
                float(st.grace) / 6.0,
                float(st.jbuffer) / 4.0,
                float(st.facing),
                1.0 if st.on_ground else 0.0,
                1.0 if st.wall_left else 0.0,
                1.0 if st.wall_right else 0.0,
                1.0 if st.has_key else 0.0,
                float(st.level_idx) / 30.0,
                (128.0 - self._best_y_in_room) / 128.0,
                min(1.0, self._room_steps / max(1, self.cfg.max_steps_per_room)),
                min(1.0, self._stall_counter / max(1, self.cfg.reward.stall_threshold_steps)),
                float((self._prev_mask & BTN_RIGHT) != 0) - float((self._prev_mask & BTN_LEFT) != 0),
                float((self._prev_mask & BTN_DOWN) != 0) - float((self._prev_mask & BTN_UP) != 0),
                1.0 if (self._prev_mask & BTN_JUMP) else 0.0,
                1.0 if (self._prev_mask & BTN_DASH) else 0.0,
            ],
            dtype=np.float32,
        )
        return {"grid": grid, "vec": vec}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._episode_start_level = self._select_start_level(options)
        self._episode_seed = int(self._rng.integers(1, 2**31 - 1))
        self._engine.load_room(self._episode_start_level, seed=self._episode_seed)

        st = self._engine.get_state()
        self._current_level = st.level_idx
        self._episode_steps = 0
        self._room_steps = 0
        self._episode_frames = 0
        self._rooms_cleared = 0
        self._episode_deaths = 0
        self._episode_berries = 0
        self._episode_reward = 0.0
        self._best_y_in_room = float(st.player_y)
        self._max_altitude_m = st.altitude_m
        self._visited_cells = {(int(st.player_x // 8), int(st.player_y // 8))}
        self._last_cell = (int(st.player_x // 8), int(st.player_y // 8))
        self._stall_counter = 0
        self._prev_mask = 0
        self._prev_has_key = st.has_key
        self._prev_fruit_count = st.got_fruit_count
        self._prev_deaths = st.deaths
        self._recorded_inputs = []

        obs = self._build_obs(st)
        info = {
            "level_idx": st.level_idx,
            "start_level": self._episode_start_level,
            "episode_seed": self._episode_seed,
            "altitude_m": st.altitude_m,
        }
        return obs, info

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        mask = ACTION_MASKS[int(action)]
        frames_taken = self._engine.step(mask, frame_skip=self.cfg.frame_skip)
        if self.cfg.record_inputs:
            self._recorded_inputs.extend([mask] * frames_taken)

        st = self._engine.get_state()
        self._episode_steps += 1
        self._room_steps += 1
        self._episode_frames += frames_taken
        self._prev_mask = mask

        rcfg = self.cfg.reward
        reward = rcfg.step_penalty
        terminated = False
        truncated = False
        cleared_room = False
        died = False

        # 1. Check death event
        if st.deaths > self._prev_deaths or st.will_restart:
            died = True
            self._episode_deaths += 1
            self._prev_deaths = st.deaths
            reward += rcfg.death_penalty
            if self.cfg.terminate_on_death:
                terminated = True
            else:
                self._engine.wait_for_spawn(90)
                st = self._engine.get_state()
                self._prev_deaths = st.deaths

        # 2. Check room transition (level cleared!)
        if not terminated and st.level_idx > self._current_level:
            cleared_room = True
            self._rooms_cleared += 1
            time_frac = 1.0 - min(1.0, self._room_steps / max(1, self.cfg.max_steps_per_room))
            reward += rcfg.room_clear_bonus + rcfg.speed_bonus_scale * time_frac
            self._max_altitude_m = max(self._max_altitude_m, float(st.level_idx * 100.0))

            if st.level_idx >= 30:
                reward += rcfg.summit_bonus
                terminated = True
            elif self.cfg.mode in ("single_room", "curriculum"):
                terminated = True
            else:
                # full_run: continue seamlessly into the next room!
                self._current_level = st.level_idx
                self._engine.wait_for_spawn(90)
                st = self._engine.get_state()
                self._room_steps = 0
                self._best_y_in_room = float(st.player_y)
                self._visited_cells = {(int(st.player_x // 8), int(st.player_y // 8))}
                self._stall_counter = 0

        # 3. Collectibles & key rewards
        if st.got_fruit_count > self._prev_fruit_count:
            gained = st.got_fruit_count - self._prev_fruit_count
            self._episode_berries += gained
            self._prev_fruit_count = st.got_fruit_count
            reward += rcfg.fruit_bonus * gained

        if st.has_key and not self._prev_has_key:
            self._prev_has_key = True
            reward += rcfg.key_bonus

        # 4. Dense progress & exploration shaping (only while alive in room)
        if not terminated and st.player_alive:
            if st.player_y < self._best_y_in_room:
                dy = self._best_y_in_room - st.player_y
                reward += dy * rcfg.height_progress_weight
                self._best_y_in_room = float(st.player_y)

            self._max_altitude_m = max(self._max_altitude_m, st.altitude_m)

            cell = (int(st.player_x // 8), int(st.player_y // 8))
            if cell not in self._visited_cells:
                self._visited_cells.add(cell)
                reward += rcfg.exploration_cell_bonus

            if cell == self._last_cell:
                self._stall_counter += 1
                if self._stall_counter >= rcfg.stall_threshold_steps:
                    reward += rcfg.stall_penalty
            else:
                self._last_cell = cell
                self._stall_counter = 0

        # 5. Room timeout truncation
        if not terminated and self._room_steps >= self.cfg.max_steps_per_room:
            truncated = True

        self._episode_reward += reward
        obs = self._build_obs(st)

        info: dict[str, Any] = {
            "level_idx": st.level_idx,
            "start_level": self._episode_start_level,
            "altitude_m": st.altitude_m,
            "max_altitude_m": self._max_altitude_m,
            "rooms_cleared": self._rooms_cleared,
            "cleared_room": cleared_room,
            "died": died,
            "deaths": self._episode_deaths,
            "berries": self._episode_berries,
            "episode_frames": self._episode_frames,
            "curriculum_frontier": self._curriculum_frontier,
        }

        if terminated or truncated:
            info["episode_summary"] = {
                "start_level": self._episode_start_level,
                "end_level": st.level_idx,
                "episode_seed": self._episode_seed,
                "reward": float(self._episode_reward),
                "steps": self._episode_steps,
                "frames": self._episode_frames,
                "time_s": round(self._episode_frames / 30.0, 3),
                "max_altitude_m": round(self._max_altitude_m, 2),
                "rooms_cleared": self._rooms_cleared,
                "deaths": self._episode_deaths,
                "berries": self._episode_berries,
                "success": bool(self._rooms_cleared > 0),
                "curriculum_level": self._curriculum_frontier,
                "inputs": list(self._recorded_inputs) if self.cfg.record_inputs else [],
            }

        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return self._engine.render_rgb()
        return None
