import hashlib
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest


class OnlineCatalogServer:
    """A stand-in for the online catalog of external models: a local HTTP server that serves `index.json` and
    `providers/<name>`, and records the headers of every request."""

    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, bytes, dict[str, str]]] = {}
        self.requests: list[tuple[str, dict[str, str]]] = []
        self._entries: dict[str, dict[str, Any]] = {}
        # Off: the body is delimited by closing the connection, so its size is only known by reading it.
        self.send_length = True
        # Seconds between pieces of 100 bytes of an answer: a server that drips its answer.
        self.drip: float | None = None
        # Seconds between header lines of an answer whose headers never end.
        self.header_drip: float | None = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                outer.requests.append((self.path, dict(self.headers)))
                status, body, headers = outer.routes.get(self.path, (404, b"not found", {}))
                if outer.header_drip is not None:
                    # A status line and headers that never end: one header line every so often.
                    try:
                        self.wfile.write(b"HTTP/1.0 200 OK\r\n")
                        for _ in range(500):
                            self.wfile.write(b"X-Pad: 1\r\n")
                            self.wfile.flush()
                            time.sleep(outer.header_drip)
                    except OSError:
                        pass  # the client gave up
                    return
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                if outer.send_length:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    if outer.drip is None:
                        self.wfile.write(body)
                    else:
                        for start in range(0, len(body), 100):
                            self.wfile.write(body[start : start + 100])
                            self.wfile.flush()
                            time.sleep(outer.drip)
                except OSError:
                    pass  # the client gave up

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    @staticmethod
    def doc(provider_id: str, models: tuple[str, ...] = ("m1",), revision: int = 1, **provider: Any) -> dict[str, Any]:
        """A provider file that the loader accepts."""
        return {
            "schema_version": 1,
            "revision": revision,
            "provider": {
                "id": provider_id,
                "name": provider_id.title(),
                "protocol": "openai_images",
                "base_url": "https://api.example.test",
                **provider,
            },
            "models": [
                {
                    "provider_model_id": model_id,
                    "name": model_id,
                    "description": "d",
                    "capabilities": {"modes": ["txt2img"]},
                }
                for model_id in models
            ],
        }

    def serve(self, path: str, body: bytes, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self.routes[path] = (status, body, headers or {})

    def add_file(self, name: str, doc: dict[str, Any] | bytes, **index_fields: Any) -> dict[str, Any]:
        """Serve a file and list it in the index. `index_fields` override what the index says about it."""
        data = doc if isinstance(doc, bytes) else json.dumps(doc, indent=2).encode("utf-8")
        try:
            parsed = json.loads(data)
        except (ValueError, RecursionError):  # a file that is not valid JSON on purpose
            parsed = {}
        entry = {
            "name": name,
            "revision": parsed.get("revision", 1),
            "schema_version": parsed.get("schema_version", 1),
            "sha256": hashlib.sha256(data).hexdigest(),
            **index_fields,
        }
        self.serve(f"/providers/{name}", data)
        self._entries[name] = entry
        self.publish_index()
        return entry

    def drop_file(self, name: str) -> None:
        """Take a file out of the index (it stays downloadable)."""
        self._entries.pop(name, None)
        self.publish_index()

    def publish_index(self, **fields: Any) -> None:
        index = {"index_version": 1, "files": list(self._entries.values()), **fields}
        self.serve("/index.json", json.dumps(index).encode("utf-8"))


@pytest.fixture
def online_catalog() -> Iterator[OnlineCatalogServer]:
    server = OnlineCatalogServer()
    yield server
    server.close()
