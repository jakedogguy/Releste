"""Live interactive web viewer server for watching Releste agents play Celeste Classic."""

from __future__ import annotations

import base64
import io
import json
import logging
import threading
import time
import zipfile
from collections import deque
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from stable_baselines3 import PPO

from releste.engine.c_engine import LEVEL_NAMES, CelesteCEngine
from releste.env.actions import ACTION_MASKS, ACTION_NAMES, mask_to_str
from releste.env.celeste_env import CelestePico8Env, EnvConfig
from releste.training.device import select_device

UI_HTML_PATH = Path(__file__).resolve().parent / "index.html"
logger = logging.getLogger(__name__)


@dataclass
class LiveAttemptSummary:
    attempt: int
    start_level: str
    end_level: str
    max_altitude_m: float
    rooms_cleared: int
    deaths: int
    berries: int
    reward: float
    time_s: float
    outcome: str  # "SUMMIT" | "CLEAR" | "DEATH" | "TIMEOUT"


def _rgb_to_png_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def discover_checkpoints(search_root: Path) -> list[dict[str, Any]]:
    """Find all saved PPO `.zip` checkpoints sorted by newest first."""
    found: list[Path] = []
    for base in (search_root / "runs", search_root / "checkpoints"):
        if base.exists():
            found.extend(base.rglob("*.zip"))
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    items: list[dict[str, Any]] = []
    for p in found:
        try:
            rel = str(p.relative_to(search_root))
        except ValueError:
            rel = str(p)
        items.append(
            {
                "path": str(p),
                "label": rel,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "mtime": int(p.stat().st_mtime),
            }
        )
    return items


def discover_replays(search_root: Path) -> list[dict[str, Any]]:
    """Find all saved `.replay.json` files sorted by altitude/reward."""
    found: list[Path] = []
    runs_dir = search_root / "runs"
    if runs_dir.exists():
        found.extend(runs_dir.rglob("*.replay.json"))
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    items: list[dict[str, Any]] = []
    for p in found[:60]:
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
            rel = str(p.relative_to(search_root))
            items.append(
                {
                    "path": str(p),
                    "label": rel,
                    "start_level": int(meta.get("start_level", 0)),
                    "level_name": LEVEL_NAMES.get(int(meta.get("start_level", 0)), "100m"),
                    "altitude_m": round(float(meta.get("altitude_m", meta.get("max_altitude_m", 0.0))), 1),
                    "rooms_cleared": int(meta.get("rooms_cleared", 0)),
                    "time_s": round(float(meta.get("time_s", 0.0)), 2),
                    "reward": round(float(meta.get("reward", 0.0)), 2),
                }
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.debug("Skipping unreadable replay %s: %s", p, exc)
            continue
    return items


class LiveSession:
    """Thread-safe real-time simulation & telemetry engine backing the web UI."""

    def __init__(
        self,
        project_root: Path,
        initial_model: Path | None = None,
        device: str = "auto",
        auto_reload: bool = True,
    ) -> None:
        self.project_root = project_root
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._device_str, self._hw = select_device(device)

        # Playback & environment config
        self.paused: bool = False
        self.speed: float = 1.0  # 0.5, 1.0, 2.0, 4.0, 0.0 (=MAX)
        self.mode: str = "full_run"  # "full_run" | "single_room" | "replay"
        self.continuous_climb: bool = False  # if True, dying respawns in-room until Summit
        self.start_level: int = 0
        self.deterministic: bool = False
        self.auto_reload: bool = auto_reload

        # Model state
        self._model: PPO | None = None
        self._model_path: Path | None = None
        self._model_mtime: float = 0.0
        self._last_reload_check: float = 0.0

        # Active env & replay state
        self._env: CelestePico8Env | None = None
        self._obs: dict[str, np.ndarray] | None = None
        self._replay_engine: CelesteCEngine | None = None
        self._replay_inputs: list[int] = []
        self._replay_cursor: int = 0
        self._replay_meta: dict[str, Any] = {}

        # Live counters
        self.attempt: int = 1
        self.deaths_total: int = 0
        self.deaths_attempt: int = 0
        self.rooms_cleared_attempt: int = 0
        self.total_rooms_cleared: int = 0
        self.summits_completed: int = 0
        self.best_altitude_m: float = 0.0
        self.best_rooms_cleared: int = 0
        self.best_reward: float = float("-inf")
        self.current_level_idx: int = 0
        self.current_altitude_m: float = 0.0
        self.current_reward: float = 0.0
        self.current_berries: int = 0
        self.current_djump: int = 1
        self.current_max_djump: int = 1
        self.current_has_key: bool = False
        self.current_frames: int = 0
        self.current_mask: int = 0
        self.current_action_name: str = "NOOP"
        self.status_banner: str = "Listo para probar"
        self.game_completed: bool = False
        self.actual_fps: float = 0.0

        self.attempt_history: deque[dict[str, Any]] = deque(maxlen=50)
        self._latest_payload: dict[str, Any] = {}
        self._frame_seq: int = 0

        # Pick initial model (explicit or newest available checkpoint)
        if initial_model is not None and initial_model.exists():
            self.load_model(initial_model)
        else:
            ckpts = discover_checkpoints(self.project_root)
            if ckpts:
                self.load_model(Path(ckpts[0]["path"]))

        self._rebuild_env()
        self._thread = threading.Thread(target=self._run_loop, name="releste-ui-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=2.0)

    def _rebuild_env(self) -> None:
        with self._lock:
            if self._env is not None:
                self._env.close()
            env_mode = "single_room" if self.mode == "single_room" else "full_run"
            max_steps = 1200 if self.continuous_climb else 450
            cfg = EnvConfig(
                mode=env_mode,
                start_level=self.start_level,
                max_level=30,
                frame_skip=2,
                max_steps_per_room=max_steps,
                terminate_on_death=not self.continuous_climb,
                record_inputs=False,
            )
            self._env = CelestePico8Env(config=cfg, render_mode="rgb_array", seed=int(time.time()) % 100000)
            self._reset_attempt(increment_attempt=False)

    def _reset_attempt(self, increment_attempt: bool = True) -> None:
        if increment_attempt:
            self.attempt += 1
        assert self._env is not None
        self._obs, info = self._env.reset(options={"level_idx": self.start_level})
        self.deaths_attempt = 0
        self.rooms_cleared_attempt = 0
        self.current_level_idx = int(info.get("level_idx", self.start_level))
        self.current_altitude_m = float(info.get("altitude_m", self.start_level * 100.0))
        self.current_reward = 0.0
        self.current_berries = 0
        self.current_frames = 0
        self.current_mask = 0
        self.current_action_name = "NOOP"
        self.game_completed = False
        st = self._env._engine.get_state()
        self.current_djump = st.djump
        self.current_max_djump = st.max_djump
        self.current_has_key = st.has_key
        self._publish_frame(self._env.render())

    def load_model(self, path: Path | None) -> dict[str, Any]:
        with self._lock:
            if path is None or str(path) == "" or str(path) == "random":
                self._model = None
                self._model_path = None
                self._model_mtime = 0.0
                self.status_banner = "Política aleatoria (sin modelo cargado)"
                return {"ok": True, "model": "random"}
            if not path.exists():
                return {"ok": False, "error": f"Checkpoint no encontrado: {path}"}
            self._model = PPO.load(str(path), device=self._device_str)
            self._model_path = path
            self._model_mtime = path.stat().st_mtime
            self.status_banner = f"Modelo cargado: {path.name}"
            return {"ok": True, "model": str(path)}

    def start_replay(self, replay_path: Path) -> dict[str, Any]:
        with self._lock:
            if not replay_path.exists():
                return {"ok": False, "error": f"Replay no encontrado: {replay_path}"}
            data = json.loads(replay_path.read_text(encoding="utf-8"))
            self.mode = "replay"
            self.paused = False
            self._replay_meta = data
            self._replay_inputs = [int(m) for m in data.get("inputs", [])]
            self._replay_cursor = 0
            self._replay_engine = CelesteCEngine()
            self._replay_engine.load_room(
                int(data.get("start_level", 0)),
                seed=int(data.get("episode_seed", 42)),
            )
            self.status_banner = f"Reproduciendo replay: {replay_path.name}"
            self._publish_frame(self._replay_engine.render_rgb())
            return {"ok": True, "frames": len(self._replay_inputs)}

    def update_control(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            needs_rebuild = False
            if "paused" in body:
                self.paused = bool(body["paused"])
            if "speed" in body:
                self.speed = float(body["speed"])
            if "deterministic" in body:
                self.deterministic = bool(body["deterministic"])
            if "auto_reload" in body:
                self.auto_reload = bool(body["auto_reload"])
            if "continuous_climb" in body:
                new_val = bool(body["continuous_climb"])
                if new_val != self.continuous_climb:
                    self.continuous_climb = new_val
                    needs_rebuild = True
            if "mode" in body and body["mode"] in ("full_run", "single_room") and self.mode != body["mode"]:
                self.mode = str(body["mode"])
                needs_rebuild = True
            if "start_level" in body:
                lvl = max(0, min(30, int(body["start_level"])))
                if lvl != self.start_level:
                    self.start_level = lvl
                    needs_rebuild = True
            if body.get("action") == "reset_stats":
                self.attempt = 1
                self.deaths_total = 0
                self.total_rooms_cleared = 0
                self.summits_completed = 0
                self.best_altitude_m = 0.0
                self.best_rooms_cleared = 0
                self.best_reward = float("-inf")
                self.attempt_history.clear()
                needs_rebuild = True
            elif body.get("action") == "reset_attempt":
                if self.mode == "replay" and self._replay_engine is not None:
                    self._replay_cursor = 0
                    self._replay_engine.load_room(
                        int(self._replay_meta.get("start_level", 0)),
                        seed=int(self._replay_meta.get("episode_seed", 42)),
                    )
                else:
                    self._reset_attempt(increment_attempt=True)
            elif body.get("action") == "step_once":
                self.paused = True
                self._tick_once()

            if needs_rebuild and self.mode != "replay":
                self._rebuild_env()

            return self.get_snapshot()

    def _maybe_auto_reload_model(self) -> None:
        if not self.auto_reload or self._model_path is None:
            return
        now = time.perf_counter()
        if now - self._last_reload_check < 4.0:
            return
        self._last_reload_check = now
        if self._model_path.exists():
            mtime = self._model_path.stat().st_mtime
            if mtime > self._model_mtime:
                try:
                    self._model = PPO.load(str(self._model_path), device=self._device_str)
                    self._model_mtime = mtime
                    self.status_banner = f"Checkpoint actualizado automáticamente ({self._model_path.name})"
                except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
                    logger.debug("Deferred checkpoint reload: %s", exc)

    def _publish_frame(self, rgb: np.ndarray | None) -> None:
        if rgb is None:
            return
        self._frame_seq += 1
        model_label = "random"
        if self._model_path is not None:
            try:
                model_label = str(self._model_path.relative_to(self.project_root))
            except ValueError:
                model_label = self._model_path.name

        self._latest_payload = {
            "seq": self._frame_seq,
            "frame_b64": _rgb_to_png_b64(rgb),
            "paused": self.paused,
            "speed": self.speed,
            "mode": self.mode,
            "continuous_climb": self.continuous_climb,
            "start_level": self.start_level,
            "deterministic": self.deterministic,
            "auto_reload": self.auto_reload,
            "model_label": model_label,
            "backend": self._hw.backend,
            "gpu_name": self._hw.gpu_name,
            "attempt": self.attempt,
            "level_idx": self.current_level_idx,
            "level_name": LEVEL_NAMES.get(self.current_level_idx, f"L{self.current_level_idx}"),
            "altitude_m": round(self.current_altitude_m, 1),
            "best_altitude_m": round(self.best_altitude_m, 1),
            "rooms_cleared": self.rooms_cleared_attempt,
            "best_rooms_cleared": self.best_rooms_cleared,
            "total_rooms_cleared": self.total_rooms_cleared,
            "summits_completed": self.summits_completed,
            "deaths_attempt": self.deaths_attempt,
            "deaths_total": self.deaths_total,
            "berries": self.current_berries,
            "djump": self.current_djump,
            "max_djump": self.current_max_djump,
            "has_key": self.current_has_key,
            "reward": round(self.current_reward, 2),
            "best_reward": round(self.best_reward, 2) if self.best_reward > -1e8 else 0.0,
            "time_s": round(self.current_frames / 30.0, 2),
            "buttons_mask": self.current_mask,
            "buttons_str": mask_to_str(self.current_mask),
            "action_name": self.current_action_name,
            "status_banner": self.status_banner,
            "game_completed": self.game_completed,
            "fps": round(self.actual_fps, 1),
            "history": list(self.attempt_history),
        }

    def _tick_replay(self) -> None:
        if self._replay_engine is None:
            return
        if self._replay_cursor >= len(self._replay_inputs):
            # Loop replay cleanly after brief pause
            self._replay_cursor = 0
            self._replay_engine.load_room(
                int(self._replay_meta.get("start_level", 0)),
                seed=int(self._replay_meta.get("episode_seed", 42)),
            )
        mask = self._replay_inputs[self._replay_cursor] if self._replay_inputs else 0
        self._replay_cursor += 1
        self._replay_engine.step(mask, frame_skip=1)
        st = self._replay_engine.get_state()
        self.current_level_idx = st.level_idx
        self.current_altitude_m = st.altitude_m
        self.current_djump = st.djump
        self.current_max_djump = st.max_djump
        self.current_has_key = st.has_key
        self.current_berries = st.got_fruit_count
        self.current_frames = self._replay_cursor
        self.current_mask = mask
        self.current_action_name = f"REPLAY ({mask_to_str(mask)})"
        self._publish_frame(self._replay_engine.render_rgb())

    def _tick_live_env(self) -> None:
        assert self._env is not None and self._obs is not None
        self._maybe_auto_reload_model()

        if self._model is not None:
            action_arr, _ = self._model.predict(self._obs, deterministic=self.deterministic)
            action = int(action_arr)
        else:
            action = int(self._env.action_space.sample())

        self.current_mask = ACTION_MASKS[action]
        self.current_action_name = ACTION_NAMES[action]

        obs, reward, terminated, truncated, info = self._env.step(action)
        self._obs = obs
        self.current_reward += float(reward)
        self.current_level_idx = int(info["level_idx"])
        self.current_altitude_m = float(info["altitude_m"])
        self.current_berries = int(info["berries"])
        self.current_frames = int(info["episode_frames"])
        self.rooms_cleared_attempt = int(info["rooms_cleared"])

        st = self._env._engine.get_state()
        self.current_djump = st.djump
        self.current_max_djump = st.max_djump
        self.current_has_key = st.has_key

        if info.get("died"):
            self.deaths_attempt += 1
            self.deaths_total += 1
            self.status_banner = f"Muerte #{self.deaths_total} en {LEVEL_NAMES.get(self.current_level_idx, '')}"
        elif info.get("cleared_room"):
            self.total_rooms_cleared += 1
            lvl_name = LEVEL_NAMES.get(self.current_level_idx, f"L{self.current_level_idx}")
            if self.current_level_idx >= 30:
                self.summits_completed += 1
                self.game_completed = True
                self.status_banner = "¡CIMA ALCANZADA (3000m SUMMIT)! ¡Juego completado!"
            else:
                self.status_banner = f"¡Sala superada! Avanzando a {lvl_name}"

        self.best_altitude_m = max(self.best_altitude_m, float(info["max_altitude_m"]))
        self.best_rooms_cleared = max(self.best_rooms_cleared, self.rooms_cleared_attempt)
        self.best_reward = max(self.best_reward, self.current_reward)

        self._publish_frame(self._env.render())

        if terminated or truncated:
            summary = info.get("episode_summary", {})
            if self.current_level_idx >= 30:
                outcome = "SUMMIT"
            elif int(summary.get("rooms_cleared", 0)) > 0:
                outcome = "CLEAR"
            elif truncated:
                outcome = "TIMEOUT"
            else:
                outcome = "DEATH"

            rec = LiveAttemptSummary(
                attempt=self.attempt,
                start_level=LEVEL_NAMES.get(int(summary.get("start_level", self.start_level)), "100m"),
                end_level=LEVEL_NAMES.get(int(summary.get("end_level", self.current_level_idx)), "100m"),
                max_altitude_m=round(float(summary.get("max_altitude_m", self.current_altitude_m)), 1),
                rooms_cleared=int(summary.get("rooms_cleared", self.rooms_cleared_attempt)),
                deaths=int(summary.get("deaths", self.deaths_attempt)),
                berries=int(summary.get("berries", self.current_berries)),
                reward=round(float(summary.get("reward", self.current_reward)), 2),
                time_s=round(float(summary.get("time_s", self.current_frames / 30.0)), 2),
                outcome=outcome,
            )
            self.attempt_history.appendleft(asdict(rec))
            self._reset_attempt(increment_attempt=True)

    def _tick_once(self) -> None:
        if self.mode == "replay":
            self._tick_replay()
        else:
            self._tick_live_env()

    def _run_loop(self) -> None:
        last_t = time.perf_counter()
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                paused = self.paused
                speed = self.speed
                mode = self.mode
                if not paused:
                    self._tick_once()
                    dt_fps = max(1e-4, time.perf_counter() - last_t)
                    self.actual_fps = 0.85 * self.actual_fps + 0.15 * (1.0 / dt_fps)
                    last_t = time.perf_counter()

            if paused:
                time.sleep(0.05)
                continue

            # Native PICO-8 is 30fps; live env uses frame_skip=2 (15 env steps/s = 1x real time)
            base_hz = 30.0 if mode == "replay" else 15.0
            if speed > 0:
                target_dt = 1.0 / (base_hz * speed)
                elapsed = time.perf_counter() - t0
                if target_dt > elapsed:
                    time.sleep(target_dt - elapsed)
            else:
                # MAX speed: yield slightly so SSE clients stay responsive
                time.sleep(0.004)

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_payload)


def run_ui_server(
    project_root: Path,
    host: str = "0.0.0.0",
    port: int = 8765,
    initial_model: Path | None = None,
    device: str = "auto",
    auto_reload: bool = True,
) -> None:
    """Start the Releste Live Viewer HTTP/SSE server."""
    session = LiveSession(
        project_root=project_root,
        initial_model=initial_model,
        device=device,
        auto_reload=auto_reload,
    )
    html_bytes = UI_HTML_PATH.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return  # keep console clean

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if parsed.path == "/api/status":
                self._send_json(session.get_snapshot())
                return

            if parsed.path == "/api/models":
                self._send_json({"models": discover_checkpoints(project_root)})
                return

            if parsed.path == "/api/replays":
                self._send_json({"replays": discover_replays(project_root)})
                return

            if parsed.path == "/api/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        snap = session.get_snapshot()
                        seq = snap.get("seq", 0)
                        if seq != last_seq:
                            last_seq = seq
                            msg = f"data: {json.dumps(snap)}\n\n".encode()
                            self.wfile.write(msg)
                            self.wfile.flush()
                        time.sleep(0.025)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"ok": False, "error": "Invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/control":
                self._send_json(session.update_control(body))
                return

            if parsed.path == "/api/load_model":
                raw_path = body.get("path", "")
                p = None if raw_path in ("", "random", None) else Path(raw_path)
                self._send_json(session.load_model(p))
                return

            if parsed.path == "/api/play_replay":
                raw_path = body.get("path", "")
                self._send_json(session.start_replay(Path(raw_path)))
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    display_host = "localhost" if host == "0.0.0.0" else host
    print(f"\n[Releste UI] Servidor en vivo activo en: http://{display_host}:{port}")
    print("[Releste UI] Pulsa Ctrl+C para detener.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Releste UI] Cerrando servidor...")
    finally:
        session.stop()
        server.server_close()
