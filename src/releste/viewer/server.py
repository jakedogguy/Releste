"""`releste-watch`: serves the viewer page and its data from this computer."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from releste.viewer.run_reader import RunReader
from releste.viewer.simulator import Simulator

STATIC = Path(__file__).resolve().parent / "static"
REPLAY_NAME = re.compile(r"L\d{2}_ep\d{6,}_(clear|try)")


class Library:
    """Finds runs under the given folders and keeps one reader open for each one viewed."""

    def __init__(self, roots: list[Path]) -> None:
        self.roots = [r.resolve() for r in roots]
        self.lock = threading.Lock()
        self._readers: dict[Path, RunReader] = {}

    def runs(self) -> list[Path]:
        found: dict[Path, float] = {}
        for root in self.roots:
            candidates = [root] if RunReader.is_run(root) else []
            if not candidates and root.is_dir():
                candidates = [p for p in root.iterdir() if p.is_dir() and RunReader.is_run(p)]
            for path in candidates:
                found[path] = RunReader(path).metrics.stat().st_mtime
        return sorted(found, key=lambda p: found[p], reverse=True)

    def reader(self, run_id: str | None) -> RunReader | None:
        runs = self.runs()
        path = next((p for p in runs if _run_id(p) == run_id), None)
        if path is None:
            if run_id or not runs:
                return None
            path = runs[0]
        return self._readers.setdefault(path, RunReader(path))


def _run_id(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


class Handler(BaseHTTPRequestHandler):
    library: Library
    simulator: Simulator

    def log_message(self, *args: Any) -> None:
        pass

    def _send(
        self, body: bytes, kind: str, status: int = 200, gzipped: bool = False, cache: str = "no-store"
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if gzipped:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200) -> None:
        self._send(json.dumps(data).encode(), "application/json", status)

    def do_GET(self) -> None:
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _route(self) -> None:
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        path = unquote(url.path)
        if path == "/api/state":
            return self._state(query)
        if path == "/api/room":
            return self._room(query)
        if path in ("/api/frames", "/api/path"):
            return self._attempt(path, query)
        return self._static(path)

    def _state(self, query: dict[str, str]) -> None:
        lib = self.library
        with lib.lock:
            runs = [{"id": _run_id(p), "name": p.name} for p in lib.runs()]
            reader = lib.reader(query.get("run"))
            run = reader.state() if reader else None
        current = _run_id(reader.run_dir) if reader else None
        self._json(
            {"runs": runs, "current": current, "footage": self.simulator.available, "run": run}
        )

    def _room(self, query: dict[str, str]) -> None:
        level = query.get("level", "")
        if not self.simulator.available or not level.isdecimal() or int(level) > 30:
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        return self._send(
            self.simulator.room(int(level)), "application/octet-stream", gzipped=True
        )

    def _attempt(self, path: str, query: dict[str, str]) -> None:
        name = query.get("replay", "")
        replay = None
        if self.simulator.available and REPLAY_NAME.fullmatch(name):
            with self.library.lock:
                reader = self.library.reader(query.get("run"))
                replay = reader.load_replay(name) if reader else None
        if replay is None:
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        key = (query.get("run"), name, replay["episode_seed"], len(replay["inputs"]))
        result = self.simulator.attempt(key, replay)
        if path == "/api/path":
            return self._json(result["path"])
        return self._send(result["frames"], "application/octet-stream", gzipped=True)

    def _static(self, path: str) -> None:
        file = (STATIC / (path.lstrip("/") or "index.html")).resolve()
        if not file.is_relative_to(STATIC) or not file.is_file():
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        kind = {".js": "text/javascript", ".woff2": "font/woff2"}.get(
            file.suffix, mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        )
        if kind.startswith("text/"):
            kind += "; charset=utf-8"
        cache = "max-age=86400" if file.suffix == ".woff2" else "no-cache"
        return self._send(file.read_bytes(), kind, cache=cache)


def make_server(roots: list[Path], host: str = "127.0.0.1", port: int = 8420) -> ThreadingHTTPServer:
    handler = type(
        "BoundHandler", (Handler,), {"library": Library(roots), "simulator": Simulator()}
    )
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sigue un entrenamiento desde el navegador.")
    parser.add_argument(
        "runs",
        type=Path,
        nargs="*",
        default=[Path("runs"), Path("results")],
        help="Un run concreto o carpetas que contengan runs (por defecto: runs/ y results/).",
    )
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument(
        "--host", default="127.0.0.1", help="Usa 0.0.0.0 para verlo desde otro equipo de tu red."
    )
    parser.add_argument("--no-open", action="store_true", help="No abrir el navegador.")
    args = parser.parse_args()

    try:
        server = make_server(args.runs, args.host, args.port)
    except OSError as err:
        parser.exit(1, f"No se puede usar el puerto {args.port} ({err.strerror}). Prueba con --port.\n")
    url = f"http://localhost:{server.server_address[1]}"
    print(f"Cuaderno abierto en {url}  (Ctrl+C para cerrarlo)")
    if not server.RequestHandlerClass.simulator.available:
        print("Sin imágenes del juego: compila el motor con `python scripts/build_engine.py`.")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
