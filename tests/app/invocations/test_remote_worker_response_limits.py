"""Response-size regressions for the existing Remote Worker HTTP client."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from urllib.error import HTTPError

import pytest

from invokeai.app.invocations.remote_worker import remote_client as client_module
from invokeai.app.services.config import config_default
from invokeai.app.services.config.config_default import InvokeAIAppConfig


@pytest.fixture
def client(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/redirect":
                # An accepted redirect must not download its unused body.
                self.send_response(302)
                self.send_header("Location", "/exact")
                self.send_header("Content-Length", "99999999")
                self.end_headers()
                return
            payload = b"12345" if self.path == "/exact" else b"123456"
            self.send_response(200)
            if self.path == "/chunked":
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"3\r\n123\r\n3\r\n456\r\n0\r\n\r\n")
                return
            if self.path != "/unknown":
                self.send_header("Content-Length", "5" if self.path == "/exact" else "6")
            self.end_headers()
            try:
                self.wfile.write(payload[:2] if self.path == "/truncated" else payload)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    config = InvokeAIAppConfig(remote_workers_enabled=True, remote_worker_allowed_urls=[base])
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    monkeypatch.setattr(client_module, "_JSON_RESPONSE_LIMIT", 5)
    monkeypatch.setattr(client_module, "_RESPONSE_CHUNK", 2)
    try:
        yield client_module.RemoteInvokeClient(client_module.RemoteConfig.from_url(base))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_exact_limit_and_same_origin_redirect(client):
    assert client._request_raw("GET", "/exact") == b"12345"
    assert client._request_raw("GET", "/redirect") == b"12345"


@pytest.mark.parametrize("path", ["/declared", "/unknown", "/chunked"])
def test_oversized_responses_are_rejected(client, path):
    with pytest.raises(client_module.RemoteInvokeError, match="size limit"):
        client._request_raw("GET", path)


def test_truncated_response_is_rejected(client, monkeypatch):
    monkeypatch.setattr(client_module, "_JSON_RESPONSE_LIMIT", 10)
    with pytest.raises(client_module.RemoteInvokeError, match="incomplete response"):
        client._request_raw("GET", "/truncated")


@pytest.mark.parametrize(
    ("path", "limit"),
    [
        ("/api/v1/images/i/test.png/full", client_module._IMAGE_RESPONSE_LIMIT),
        ("/api/v1/videos/i/test.mp4/full", client_module._VIDEO_RESPONSE_LIMIT),
        ("/api/v1/videos/i/test.mp4/metadata", client_module._JSON_RESPONSE_LIMIT),
        ("/api/v1/auth/status", client_module._JSON_RESPONSE_LIMIT),
    ],
)
def test_response_limits_follow_endpoint_not_response_headers(path, limit):
    assert client_module._response_limit(path) == limit


def test_error_detail_is_bounded_and_response_closed(monkeypatch):
    monkeypatch.setattr(client_module, "_ERROR_RESPONSE_LIMIT", 4)
    body = BytesIO(b"123456789")
    error = HTTPError("http://example.test", 403, "Forbidden", {}, body)
    assert client_module._read_error_detail(error) == "1234"
    assert body.closed


@pytest.mark.parametrize("path", ["/exact", "/redirect"])
def test_streamed_response_exact_limit(client, tmp_path, path):
    destination = tmp_path / "download.mp4"

    client._request_raw("GET", path, response_path=destination)

    assert destination.read_bytes() == b"12345"


@pytest.mark.parametrize("path", ["/declared", "/unknown", "/chunked"])
def test_streamed_response_enforces_size_limit(client, tmp_path, path):
    destination = tmp_path / "download.mp4"

    with pytest.raises(client_module.RemoteInvokeError, match="size limit"):
        client._request_raw("GET", path, response_path=destination)

    if destination.exists():
        assert destination.stat().st_size <= 5


def test_streamed_response_rejects_truncated_body(client, monkeypatch, tmp_path):
    monkeypatch.setattr(client_module, "_JSON_RESPONSE_LIMIT", 10)
    destination = tmp_path / "download.mp4"

    with pytest.raises(client_module.RemoteInvokeError, match="incomplete response"):
        client._request_raw("GET", "/truncated", response_path=destination)
