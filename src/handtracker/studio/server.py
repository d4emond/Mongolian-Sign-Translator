"""Local HTTP server for the studio page. Standard library only.

The camera loop publishes an annotated JPEG and a JSON state per frame into `Hub`. The server
streams them to the page as MJPEG and Server-Sent Events, answers dictionary lookups and puts
page actions (record, clear, train, ...) on a queue that the camera loop drains.

The server binds to 127.0.0.1. Every request must carry the Host the server was started on
(blocks DNS rebinding) and every data endpoint needs the per-run token embedded in the page
(blocks other websites from reading the camera or posting actions).
"""

from __future__ import annotations

import hmac
import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .. import lexicon as lex
from ..mnsl import Dictionary

log = logging.getLogger(__name__)

STATIC = {
    "/static/app.js": "application/javascript; charset=utf-8",
    "/static/style.css": "text/css; charset=utf-8",
}
BOUNDARY = "studioframe"
SSE_INTERVAL_S = 1 / 15
MAX_BODY = 16 * 1024
ACTIONS = {
    "clear",
    "undo",
    "mirror",
    "record",
    "add_word",
    "train",
    "dictionary_update",
    "select",
    "pick",
    "auto_add",
    "left_handed",
    "scope",
    "practice_start",
    "practice_next",
    "practice_prev",
    "practice_stop",
}


class Hub:
    """Latest frame and state, shared between the camera loop and request threads."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.actions: queue.Queue[dict[str, Any]] = queue.Queue()
        self.closed = threading.Event()
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._frame_id = 0
        self._state: dict[str, Any] = {}
        self._state_id = 0
        self.dictionary: Dictionary | None = None
        self.tracks: Path = lex.TRACKS  # cached tracking of the dictionary videos, for the skeleton

    # -- producer side (camera loop) --

    def publish(self, jpeg: bytes | None, state: dict[str, Any]) -> None:
        with self._cond:
            if jpeg is not None:
                self._jpeg = jpeg
                self._frame_id += 1
            self._state = state
            self._state_id += 1
            self._cond.notify_all()

    def close(self) -> None:
        self.closed.set()
        with self._cond:
            self._cond.notify_all()

    # -- consumer side (request threads) --

    def next_frame(self, after: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id != after or self.closed.is_set(), timeout)
            return self._frame_id, self._jpeg

    def next_state(self, after: int, timeout: float = 15.0) -> tuple[int, dict[str, Any]]:
        with self._cond:
            self._cond.wait_for(lambda: self._state_id != after or self.closed.is_set(), timeout)
            return self._state_id, self._state

    @property
    def state(self) -> dict[str, Any]:
        with self._cond:
            return self._state


def _static_text(name: str) -> str:
    return resources.files("handtracker.studio").joinpath("static").joinpath(name).read_text(encoding="utf-8")


def make_handler(hub: Hub, allowed_hosts: set[str]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "MSLStudio"
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            log.debug("%s %s", self.address_string(), format % args)

        # -- checks --

        def _host_ok(self) -> bool:
            if self.headers.get("Host", "") not in allowed_hosts:
                self._send(HTTPStatus.FORBIDDEN, b"Unknown host", "text/plain")
                return False
            return True

        def _token_ok(self, query: dict[str, list[str]]) -> bool:
            given = self.headers.get("X-Studio-Token") or (query.get("token") or [""])[0]
            if not hmac.compare_digest(given.encode(), hub.token.encode()):
                self._send(HTTPStatus.FORBIDDEN, b"Missing or wrong token", "text/plain")
                return False
            return True

        # -- responses --

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json")

        # -- routing --

        def do_GET(self) -> None:
            if not self._host_ok():
                return
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if url.path in ("/", "/index.html"):
                page = _static_text("index.html").replace("__STUDIO_TOKEN__", hub.token)
                self._send(HTTPStatus.OK, page.encode(), "text/html; charset=utf-8")
                return
            if url.path in STATIC:
                body = _static_text(url.path.rsplit("/", 1)[1]).encode()
                self._send(HTTPStatus.OK, body, STATIC[url.path])
                return
            if url.path == "/favicon.ico":
                self._send(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
                return
            if not self._token_ok(query):
                return
            routes: dict[str, Callable[[dict[str, list[str]]], None]] = {
                "/stream.mjpg": self._stream,
                "/events": self._events,
                "/api/state": lambda _q: self._json(hub.state),
                "/api/translate": self._translate,
                "/api/search": self._search,
                "/api/topics": self._topics,
                "/api/pose": self._pose,
            }
            route = routes.get(url.path)
            if route is None:
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                return
            route(query)

        def do_POST(self) -> None:
            if not self._host_ok() or not self._token_ok({}):
                return
            if urlsplit(self.path).path != "/api/action":
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                return
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json({"error": "JSON body required"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                self._json({"error": "bad body size"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                action = json.loads(self.rfile.read(length))
            except ValueError:
                self._json({"error": "invalid JSON"}, HTTPStatus.BAD_REQUEST)
                return
            if not isinstance(action, dict) or action.get("action") not in ACTIONS:
                self._json({"error": "unknown action"}, HTTPStatus.BAD_REQUEST)
                return
            clean = {k: v for k, v in action.items() if isinstance(v, (str, bool, int)) or v is None}
            hub.actions.put(clean)
            self._json({"ok": True}, HTTPStatus.ACCEPTED)

        # -- endpoints --

        def _translate(self, query: dict[str, list[str]]) -> None:
            text = (query.get("text") or [""])[0][:500]
            if hub.dictionary is None:
                self._json({"error": "dictionary not ready"}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            self._json({"segments": [s.to_json() for s in hub.dictionary.translate(text)]})

        def _search(self, query: dict[str, list[str]]) -> None:
            text = (query.get("q") or [""])[0][:80]
            if hub.dictionary is None:
                self._json({"error": "dictionary not ready"}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            self._json({"items": [vars(item) for item in hub.dictionary.search(text, 20)]})

        def _pose(self, query: dict[str, list[str]]) -> None:
            raw_id = (query.get("id") or [""])[0]
            if not raw_id.isdigit():
                self._json({"error": "id required"}, HTTPStatus.BAD_REQUEST)
                return
            pose = sign_pose(hub.tracks, int(raw_id))
            if pose is None:
                self._json({"error": "no tracking for this sign"}, HTTPStatus.NOT_FOUND)
                return
            self._json(pose)

        def _topics(self, _query: dict[str, list[str]]) -> None:
            """Dictionary topics with how many signs each holds, in the dictionary's order."""
            if hub.dictionary is None:
                self._json({"error": "dictionary not ready"}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            counts: dict[str, int] = {}
            for entry in hub.dictionary.entries:
                for topic in entry.topics:
                    counts[topic] = counts.get(topic, 0) + 1

            def order(name: str) -> list[int]:
                head = name.split(" ", 1)[0].rstrip(".")
                return [int(p) for p in head.split(".") if p.isdigit()] or [999]

            topics = [{"name": n, "count": c} for n, c in sorted(counts.items(), key=lambda kv: order(kv[0]))]
            self._json({"topics": topics})

        def _stream(self, _query: dict[str, list[str]]) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            frame_id = -1
            try:
                while not hub.closed.is_set():
                    new_id, jpeg = hub.next_frame(frame_id)
                    if jpeg is None or new_id == frame_id:
                        continue
                    frame_id = new_id
                    head = f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                    self.wfile.write(head.encode() + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        def _events(self, _query: dict[str, list[str]]) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            state_id = -1
            try:
                while not hub.closed.is_set():
                    new_id, state = hub.next_state(state_id)
                    if new_id == state_id:
                        self.wfile.write(b": ping\n\n")
                    else:
                        state_id = new_id
                        data = json.dumps(state, ensure_ascii=False)
                        self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(SSE_INTERVAL_S)
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(hub: Hub, port: int = 8765, host: str = "127.0.0.1") -> StudioServer:
    server = StudioServer((host, port), BaseHTTPRequestHandler)
    bound = server.server_address[1]
    allowed = {f"127.0.0.1:{bound}", f"localhost:{bound}"}
    server.RequestHandlerClass = make_handler(hub, allowed)
    return server


POSE_LEAD = 3  # frames kept before the first frame with a hand (the sign ends on its last hand frame)


def sign_pose(tracks: Path, entry_id: int) -> dict[str, Any] | None:
    """The tracked motion of one dictionary sign, trimmed to the signing, for the skeleton view.

    Each frame: face box [x, y, width] or null, both hands as 21 [x, y] image points or null,
    and the body as 33 [x, y, visibility] points or null. Coordinates are 0..1 of the frame.
    """
    cached = lex.load_track(tracks / f"{int(entry_id)}.npz")
    if cached is None:
        return None
    track, aspect, fps = cached
    hands = (track[:, 4] > 0.5) | (track[:, 4 + lex.RAW_SLOT] > 0.5)
    active = np.flatnonzero(hands)
    if not len(active):
        return None
    start, stop = max(0, active[0] - POSE_LEAD), active[-1] + 1

    def r(values: np.ndarray) -> list[Any]:
        return np.round(values, 4).tolist()  # type: ignore[no-any-return]

    frames = []
    for row in track[start:stop]:
        face = r(row[1:4]) if row[0] > 0.5 else None
        slots = []
        for slot in range(2):
            base = 4 + slot * lex.RAW_SLOT
            slots.append(r(row[base + 1 : base + 64].reshape(21, 3)[:, :2]) if row[base] > 0.5 else None)
        body = r(row[lex.RAW_BODY + 1 :].reshape(33, 3)) if row[lex.RAW_BODY] > 0.5 else None
        frames.append({"face": face, "hands": slots, "body": body})
    return {"id": int(entry_id), "fps": fps, "aspect": aspect, "frames": frames}
