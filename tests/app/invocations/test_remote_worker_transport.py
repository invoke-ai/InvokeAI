import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig, RemoteInvokeClient, RemoteInvokeError
from invokeai.app.services.config import config_default
from invokeai.app.services.config.config_default import InvokeAIAppConfig


@pytest.fixture
def worker_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            requests.append((self.path, self.headers.get("Host"), self.headers.get("Authorization")))
            if self.path == "/Invoke/redirect":
                self.send_response(302)
                self.send_header("Location", "/outside")
                self.end_headers()
                return
            if self.path == "/Invoke/within":
                self.send_response(302)
                self.send_header("Location", "/Invoke/target")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server.server_port, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _config(monkeypatch, urls, pins=None):
    config = InvokeAIAppConfig(
        remote_workers_enabled=True, remote_worker_allowed_urls=urls, remote_worker_hostname_addresses=pins or {}
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)


def test_unapproved_destination_never_resolves_or_connects(monkeypatch):
    _config(monkeypatch, [])

    def unexpected(*args, **kwargs):
        pytest.fail("Unapproved destination must not reach network")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket, "socket", unexpected)
    client = RemoteInvokeClient(RemoteConfig.from_url("http://127.0.0.1:9090"))
    with pytest.raises(RemoteInvokeError, match="not authorized"):
        client._request_raw("GET", "/api/v1/auth/status")


def test_approved_literal_ignores_ambient_proxy_and_checks_base_path(monkeypatch, worker_server):
    port, seen = worker_server
    base = f"http://127.0.0.1:{port}/Invoke"
    _config(monkeypatch, [base])
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    client = RemoteInvokeClient(RemoteConfig.from_url(base))
    client._token = "test-token"
    assert client._request_raw("GET", "/within") == b"ok"
    assert [path for path, _, _ in seen] == ["/Invoke/within", "/Invoke/target"]
    assert all(token == "Bearer test-token" for _, _, token in seen)
    with pytest.raises(RemoteInvokeError, match="approved base path"):
        client._request_raw("GET", "/redirect")
    assert [path for path, _, _ in seen] == ["/Invoke/within", "/Invoke/target", "/Invoke/redirect"]


def test_hostname_connects_only_to_pinned_answer_and_keeps_host(monkeypatch, worker_server):
    port, seen = worker_server
    base = f"http://worker.example:{port}"
    _config(monkeypatch, [base], {"worker.example": ["127.0.0.1"]})
    original = socket.getaddrinfo
    lookups = []

    def resolve(host, *args, **kwargs):
        if host == "worker.example":
            lookups.append(host)
            return original("127.0.0.1", *args, **kwargs)
        return original(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    client = RemoteInvokeClient(RemoteConfig.from_url(base))
    assert client._request_raw("GET", "/target") == b"ok"
    assert lookups == ["worker.example"]
    assert seen == [("/target", f"worker.example:{port}", None)]


def test_mixed_dns_answers_rejected_before_connecting(monkeypatch, worker_server):
    port, seen = worker_server
    base = f"http://worker.example:{port}"
    _config(monkeypatch, [base], {"worker.example": ["127.0.0.1"]})
    original = socket.getaddrinfo

    def resolve(host, *args, **kwargs):
        if host == "worker.example":
            return original("127.0.0.1", *args, **kwargs) + original("127.0.0.2", *args, **kwargs)
        return original(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    client = RemoteInvokeClient(RemoteConfig.from_url(base))
    with pytest.raises(RemoteInvokeError, match="not authorized"):
        client._request_raw("GET", "/target")
    assert not seen
