"""Python ctypes wrapper around the native C Celeste Classic engine (`libreleste.so`)."""

from __future__ import annotations

import ctypes
import platform
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

# PICO-8 button bitmask flags
BTN_LEFT: Final[int] = 1 << 0
BTN_RIGHT: Final[int] = 1 << 1
BTN_UP: Final[int] = 1 << 2
BTN_DOWN: Final[int] = 1 << 3
BTN_JUMP: Final[int] = 1 << 4
BTN_DASH: Final[int] = 1 << 5

LEVEL_NAMES: Final[dict[int, str]] = {
    **{i: f"{(i + 1) * 100}m" for i in range(30)},
    30: "SUMMIT",
}


class _CRelesteState(ctypes.Structure):
    _fields_ = [
        ("player_x", ctypes.c_float),
        ("player_y", ctypes.c_float),
        ("spd_x", ctypes.c_float),
        ("spd_y", ctypes.c_float),
        ("rem_x", ctypes.c_float),
        ("rem_y", ctypes.c_float),
        ("dash_target_x", ctypes.c_float),
        ("dash_target_y", ctypes.c_float),
        ("djump", ctypes.c_int32),
        ("max_djump", ctypes.c_int32),
        ("dash_time", ctypes.c_int32),
        ("grace", ctypes.c_int32),
        ("jbuffer", ctypes.c_int32),
        ("facing", ctypes.c_int32),
        ("on_ground", ctypes.c_int32),
        ("wall_left", ctypes.c_int32),
        ("wall_right", ctypes.c_int32),
        ("player_alive", ctypes.c_int32),
        ("player_spawning", ctypes.c_int32),
        ("room_x", ctypes.c_int32),
        ("room_y", ctypes.c_int32),
        ("level_idx", ctypes.c_int32),
        ("deaths", ctypes.c_int32),
        ("got_fruit_count", ctypes.c_int32),
        ("has_key", ctypes.c_int32),
        ("has_dashed", ctypes.c_int32),
        ("will_restart", ctypes.c_int32),
        ("frames", ctypes.c_int32),
        ("freeze", ctypes.c_int32),
        ("num_active_objs", ctypes.c_int32),
    ]


@dataclass(slots=True)
class CelesteState:
    player_x: float
    player_y: float
    spd_x: float
    spd_y: float
    rem_x: float
    rem_y: float
    dash_target_x: float
    dash_target_y: float
    djump: int
    max_djump: int
    dash_time: int
    grace: int
    jbuffer: int
    facing: int
    on_ground: bool
    wall_left: bool
    wall_right: bool
    player_alive: bool
    player_spawning: bool
    room_x: int
    room_y: int
    level_idx: int
    deaths: int
    got_fruit_count: int
    has_key: bool
    has_dashed: bool
    will_restart: bool
    frames: int
    freeze: int
    num_active_objs: int

    @property
    def altitude_m(self) -> float:
        """Continuous altitude in meters across the 3000m climb."""
        # Inside a room, y goes from ~120 (bottom) up to 0 (top exit).
        clamped_y = max(0.0, min(128.0, self.player_y))
        room_progress = (128.0 - clamped_y) / 128.0
        return (self.level_idx + room_progress) * 100.0


def _parse_pico8_gfx_bmp(bmp_path: Path) -> np.ndarray:
    """Parse ccleste's 128x64 4-bit indexed BMP spritesheet into (64, 128) uint8 indices."""
    data = bmp_path.read_bytes()
    pixel_offset = struct.unpack_from("<I", data, 10)[0]
    width, height, _planes, bpp = struct.unpack_from("<iiHH", data, 18)
    if bpp != 4 or width != 128 or abs(height) != 64:
        raise ValueError(f"Unexpected gfx.bmp format: {width}x{height} {bpp}bpp")

    # Map BMP palette entries to PICO-8 0..15 indices by nearest RGB match
    p8_palette = np.array(
        [
            [0, 0, 0],
            [29, 43, 83],
            [126, 37, 83],
            [0, 135, 81],
            [171, 82, 54],
            [95, 87, 79],
            [194, 195, 199],
            [255, 241, 232],
            [255, 0, 77],
            [255, 163, 0],
            [255, 236, 39],
            [0, 228, 54],
            [41, 173, 255],
            [131, 118, 156],
            [255, 119, 168],
            [255, 204, 170],
        ],
        dtype=np.int32,
    )
    dib_size = struct.unpack_from("<I", data, 14)[0]
    pal_offset = 14 + dib_size
    bmp_to_p8 = np.arange(16, dtype=np.uint8)
    if pal_offset + 64 <= pixel_offset:
        for i in range(16):
            b, g, r, _ = struct.unpack_from("<BBBB", data, pal_offset + i * 4)
            dists = np.sum((p8_palette - np.array([r, g, b])) ** 2, axis=1)
            bmp_to_p8[i] = int(np.argmin(dists))

    row_stride = ((width * 4 + 31) // 32) * 4
    out = np.zeros((64, 128), dtype=np.uint8)
    bottom_up = height > 0
    for row in range(64):
        src_row = (63 - row) if bottom_up else row
        row_start = pixel_offset + src_row * row_stride
        row_bytes = data[row_start : row_start + 64]
        for col_byte, val in enumerate(row_bytes):
            hi = (val >> 4) & 0x0F
            lo = val & 0x0F
            out[row, col_byte * 2] = bmp_to_p8[hi]
            out[row, col_byte * 2 + 1] = bmp_to_p8[lo]
    return out


class CelesteCEngine:
    """High-speed headless C engine for Celeste Classic (PICO-8).

    Note: The underlying `ccleste` C library stores game state in module-level globals.
    For multi-env RL training, use `SubprocVecEnv` (separate process per env) or
    save/load snapshots via `save_state()` / `load_state()`.
    """

    def __init__(self, lib_path: Path | None = None, gfx_bmp_path: Path | None = None) -> None:
        pkg_dir = Path(__file__).resolve().parent
        repo_root = pkg_dir.parent.parent.parent
        sys_name = platform.system()
        lib_name = (
            "libreleste.dll"
            if sys_name == "Windows"
            else ("libreleste.dylib" if sys_name == "Darwin" else "libreleste.so")
        )
        self.lib_path = lib_path or (pkg_dir / lib_name)
        if not self.lib_path.exists():
            raise FileNotFoundError(
                f"Native engine not found at {self.lib_path}. "
                "Run `python scripts/build_engine.py` to compile it."
            )

        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind_signatures()

        self._c_state = _CRelesteState()
        self._grid_buf = np.zeros((6, 16, 16), dtype=np.float32)
        self._rgb_buf = np.zeros((128, 128, 3), dtype=np.uint8)

        # Load sprite sheet if available for authentic PICO-8 RGB replay rendering
        bmp = gfx_bmp_path or (repo_root / "assets" / "ccleste" / "data" / "gfx.bmp")
        if bmp.exists():
            gfx_indices = np.ascontiguousarray(_parse_pico8_gfx_bmp(bmp), dtype=np.uint8)
            self._lib.releste_load_gfx(gfx_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    def _bind_signatures(self) -> None:
        lib = self._lib
        lib.releste_load_gfx.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        lib.releste_load_gfx.restype = None

        lib.releste_init.argtypes = [ctypes.c_uint32]
        lib.releste_init.restype = None

        lib.releste_load_room.argtypes = [ctypes.c_int, ctypes.c_uint32]
        lib.releste_load_room.restype = ctypes.c_int

        lib.releste_step.argtypes = [ctypes.c_uint8, ctypes.c_int]
        lib.releste_step.restype = ctypes.c_int

        lib.releste_wait_for_spawn.argtypes = [ctypes.c_int]
        lib.releste_wait_for_spawn.restype = ctypes.c_int

        lib.releste_get_state.argtypes = [ctypes.POINTER(_CRelesteState)]
        lib.releste_get_state.restype = None

        lib.releste_get_semantic_grid.argtypes = [ctypes.POINTER(ctypes.c_float)]
        lib.releste_get_semantic_grid.restype = None

        lib.releste_render_rgb.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        lib.releste_render_rgb.restype = None

        lib.releste_state_size.argtypes = []
        lib.releste_state_size.restype = ctypes.c_size_t

        lib.releste_save_state.argtypes = [ctypes.c_void_p]
        lib.releste_save_state.restype = None

        lib.releste_load_state.argtypes = [ctypes.c_void_p]
        lib.releste_load_state.restype = None

    def load_room(self, level_idx: int = 0, seed: int = 42) -> bool:
        return bool(self._lib.releste_load_room(int(level_idx), int(seed) & 0xFFFFFFFF))

    def step(self, buttons_mask: int, frame_skip: int = 1) -> int:
        return int(self._lib.releste_step(int(buttons_mask) & 0x3F, int(frame_skip)))

    def wait_for_spawn(self, max_frames: int = 90) -> bool:
        return bool(self._lib.releste_wait_for_spawn(int(max_frames)))

    def get_state(self) -> CelesteState:
        self._lib.releste_get_state(ctypes.byref(self._c_state))
        s = self._c_state
        return CelesteState(
            player_x=float(s.player_x),
            player_y=float(s.player_y),
            spd_x=float(s.spd_x),
            spd_y=float(s.spd_y),
            rem_x=float(s.rem_x),
            rem_y=float(s.rem_y),
            dash_target_x=float(s.dash_target_x),
            dash_target_y=float(s.dash_target_y),
            djump=int(s.djump),
            max_djump=int(s.max_djump),
            dash_time=int(s.dash_time),
            grace=int(s.grace),
            jbuffer=int(s.jbuffer),
            facing=int(s.facing),
            on_ground=bool(s.on_ground),
            wall_left=bool(s.wall_left),
            wall_right=bool(s.wall_right),
            player_alive=bool(s.player_alive),
            player_spawning=bool(s.player_spawning),
            room_x=int(s.room_x),
            room_y=int(s.room_y),
            level_idx=int(s.level_idx),
            deaths=int(s.deaths),
            got_fruit_count=int(s.got_fruit_count),
            has_key=bool(s.has_key),
            has_dashed=bool(s.has_dashed),
            will_restart=bool(s.will_restart),
            frames=int(s.frames),
            freeze=int(s.freeze),
            num_active_objs=int(s.num_active_objs),
        )

    def get_semantic_grid(self) -> np.ndarray:
        self._lib.releste_get_semantic_grid(
            self._grid_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return self._grid_buf.copy()

    def render_rgb(self) -> np.ndarray:
        self._lib.releste_render_rgb(
            self._rgb_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
        return self._rgb_buf.copy()

    def save_state(self) -> bytes:
        size = int(self._lib.releste_state_size())
        buf = ctypes.create_string_buffer(size)
        self._lib.releste_save_state(buf)
        return buf.raw

    def load_state(self, snapshot: bytes) -> None:
        buf = ctypes.create_string_buffer(snapshot, len(snapshot))
        self._lib.releste_load_state(buf)
