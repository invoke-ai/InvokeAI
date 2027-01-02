import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig, RemoteInvokeClient, RemoteInvokeError
from invokeai.app.services.config import config_default
from invokeai.app.services.config.config_default import InvokeAIAppConfig


def _configure_test_tls(server, tmp_path, monkeypatch):
    # Public test-only certificate and key.
    # Valid for loopback TLS tests until January 2050.
    certificate = """-----BEGIN CERTIFICATE-----
MIIB6TCCAY6gAwIBAgIURHRwMMNzXOOuox1Rzlue9ywFOZowCgYIKoZIzj0EAwIw
KzEpMCcGA1UEAwwgSW52b2tlQUkgUmVtb3RlIFdvcmtlciBURVNUIE9OTFkwIBcN
MjAwMTAxMDAwMDAwWhgPMjA1MDAxMDEwMDAwMDBaMCsxKTAnBgNVBAMMIEludm9r
ZUFJIFJlbW90ZSBXb3JrZXIgVEVTVCBPTkxZMFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEf8IcEGzVhdb935AJIB/VDnm0APikmsCkSk4Bz7yZqenQSWSqWn3EB/5u
ziYeiOCwOVR659Gl14sy5T3ZfZUFHKOBjTCBijAPBgNVHREECDAGhwR/AAABMBIG
A1UdEwEB/wQIMAYBAf8CAQAwDgYDVR0PAQH/BAQDAgGGMBMGA1UdJQQMMAoGCCsG
AQUFBwMBMB0GA1UdDgQWBBQlmypQXLC4p6TywXgWxoEz41o15jAfBgNVHSMEGDAW
gBQlmypQXLC4p6TywXgWxoEz41o15jAKBggqhkjOPQQDAgNJADBGAiEAnU3zgOvJ
jBZOZuZN5fVbqL/ddky65rySWf2c6pKIk54CIQC8XB+JJ5V4h2s6i9tyTOx32AvH
/9LFiltC+EFcW3Ob1A==
-----END CERTIFICATE-----
"""

    private_key = """-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQg6UD3kDvYmPZWEW1f
AnJnHVRGALHxr0VsdCPzWcjcQ1uhRANCAAR/whwQbNWF1v3fkAkgH9UOebQA+KSa
wKRKTgHPvJmp6dBJZKpafcQH/m7OJh6I4LA5VHrn0aXXizLlPdl9lQUc
-----END PRIVATE KEY-----
"""

    cert_path = tmp_path / "worker-cert.pem"
    key_path = tmp_path / "worker-key.pem"

    cert_path.write_text(certificate, encoding="ascii")
    key_path.write_text(private_key, encoding="ascii")

    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(str(cert_path), str(key_path))

    server.socket = server_context.wrap_socket(server.socket, server_side=True)

    client_context = ssl.create_default_context(cafile=str(cert_path))

    monkeypatch.setattr(
        ssl,
        "_create_default_https_context",
        lambda *args, **kwargs: client_context,
    )


@pytest.fixture
def worker_server(request, tmp_path, monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            requests.append((self.path, self.headers.get("Host"), self.headers.get("Authorization")))
            if self.path in {
                "/slow-body",
                "/slow-chunked",
                "/slow-headers",
            }:
                try:
                    if self.path == "/slow-headers":
                        self.wfile.write(b"HTTP/1.1 200 OK\r\n")

                        for index in range(20):
                            self.wfile.write(f"X-Test-{index}: value\r\n".encode())
                            self.wfile.flush()
                            time.sleep(0.075)

                        self.wfile.write(b"Content-Length: 2\r\n\r\nok")
                        self.wfile.flush()
                        return

                    self.send_response(200)

                    if self.path == "/slow-chunked":
                        self.send_header("Transfer-Encoding", "chunked")
                    else:
                        self.send_header("Content-Length", "20")

                    self.end_headers()

                    for _ in range(20):
                        if self.path == "/slow-chunked":
                            self.wfile.write(b"1\r\nx\r\n")
                        else:
                            self.wfile.write(b"x")

                        self.wfile.flush()
                        time.sleep(0.075)

                    if self.path == "/slow-chunked":
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()

                except OSError:
                    # Expected when the client aborts the request.
                    pass

                return

            if self.path in {
                "/slow-error",
                "/api/v1/videos/i/test.mp4/full",
            }:
                self.send_response(403 if self.path == "/slow-error" else 200)
                self.send_header("Content-Length", "20")
                self.end_headers()

                try:
                    for _ in range(20):
                        self.wfile.write(b"x")
                        self.wfile.flush()
                        time.sleep(0.075)
                except OSError:
                    pass

                return

            if self.path.startswith("/deadline-redirect/"):
                step = int(self.path.rsplit("/", 1)[-1])
                time.sleep(0.35)

                try:
                    if step < 4:
                        self.send_response(302)
                        self.send_header(
                            "Location",
                            f"/deadline-redirect/{step + 1}",
                        )
                        self.end_headers()
                    else:
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b"ok")
                except OSError:
                    pass

                return

            if self.path == "/ordinary-error":
                payload = b'{"detail":"Invalid request"}'
                self.send_response(422)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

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

    if getattr(request, "param", False):
        _configure_test_tls(server, tmp_path, monkeypatch)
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


@pytest.mark.parametrize(
    "path",
    ["/slow-body", "/slow-chunked", "/slow-headers"],
)
def test_slow_response_exceeds_request_deadline(monkeypatch, worker_server, path):
    port, _ = worker_server
    base = f"http://127.0.0.1:{port}"

    _config(monkeypatch, [base])

    client = RemoteInvokeClient(
        RemoteConfig.from_url(base),
        request_timeout_seconds=0.5,
    )

    started = time.monotonic()

    with pytest.raises(RemoteInvokeError, match="deadline"):
        client._request_raw("GET", path)

    assert time.monotonic() - started < 1.25


@pytest.mark.parametrize(
    "path",
    ["/slow-error", "/deadline-redirect/0"],
)
def test_deadline_covers_errors_and_redirects(monkeypatch, worker_server, path):
    port, _ = worker_server
    base = f"http://127.0.0.1:{port}"
    _config(monkeypatch, [base])

    client = RemoteInvokeClient(
        RemoteConfig.from_url(base),
        request_timeout_seconds=0.5,
    )

    started = time.monotonic()

    with pytest.raises(RemoteInvokeError, match="deadline"):
        client._request_raw("GET", path)

    assert time.monotonic() - started < 1.25


def test_deadline_preserves_http_error(monkeypatch, worker_server):
    from urllib.error import HTTPError

    port, _ = worker_server
    base = f"http://127.0.0.1:{port}"
    _config(monkeypatch, [base])

    client = RemoteInvokeClient(RemoteConfig.from_url(base))

    with pytest.raises(HTTPError) as caught:
        client._request_raw("GET", "/ordinary-error")

    with caught.value as error:
        assert error.code == 422
        assert error.read() == b'{"detail":"Invalid request"}'


def test_media_request_has_extended_deadline(monkeypatch, worker_server):
    from invokeai.app.invocations.remote_worker import remote_client

    port, _ = worker_server
    base = f"http://127.0.0.1:{port}"
    _config(monkeypatch, [base])

    monkeypatch.setattr(
        remote_client,
        "_MEDIA_REQUEST_DEADLINE_SECONDS",
        3.0,
    )

    client = RemoteInvokeClient(
        RemoteConfig.from_url(base),
        request_timeout_seconds=0.5,
    )

    started = time.monotonic()

    result = client._request_raw("GET", "/api/v1/videos/i/test.mp4/full")

    assert result == b"x" * 20
    assert time.monotonic() - started > 0.5


@pytest.mark.parametrize("worker_server", [True], indirect=True)
@pytest.mark.parametrize("path", ["/slow-body", "/slow-headers"])
def test_https_request_deadline(monkeypatch, worker_server, path):
    port, _ = worker_server
    base = f"https://127.0.0.1:{port}"
    _config(monkeypatch, [base])

    client = RemoteInvokeClient(
        RemoteConfig.from_url(base),
        request_timeout_seconds=0.5,
    )

    # Verify that ordinary trusted HTTPS requests work.
    assert client._request_raw("GET", "/target") == b"ok"

    started = time.monotonic()

    with pytest.raises(RemoteInvokeError, match="deadline"):
        client._request_raw("GET", path)

    assert time.monotonic() - started < 1.25


@pytest.mark.parametrize("worker_server", [True], indirect=True)
def test_https_deadline_preserves_certificate_validation(monkeypatch, worker_server):
    port, _ = worker_server
    base = f"https://127.0.0.1:{port}"
    _config(monkeypatch, [base])

    # Remove trust in the temporary test certificate.
    monkeypatch.setattr(
        ssl,
        "_create_default_https_context",
        ssl.create_default_context,
    )

    client = RemoteInvokeClient(
        RemoteConfig.from_url(base),
        request_timeout_seconds=3.0,
    )

    with pytest.raises(
        RemoteInvokeError,
        match="(?i)certificate.verify.failed",
    ):
        client._request_raw("GET", "/target")


def test_deadline_releases_resources_after_success():
    from invokeai.app.util.remote_worker_transport import RequestDeadline

    left, right = socket.socketpair()

    with left, right:
        with RequestDeadline(3.0) as deadline:
            deadline.attach(left)
            duplicate = deadline._socket
            assert duplicate is not None

        assert duplicate.fileno() == -1
        assert deadline._socket is None
        assert not deadline._timer.is_alive()

        # Releasing the duplicate must not damage the original.
        left.settimeout(1.0)
        right.sendall(b"ok")
        assert left.recv(2) == b"ok"


def test_deadline_releases_resources_after_timeout():
    from invokeai.app.util.remote_worker_transport import RequestDeadline

    left, right = socket.socketpair()

    with left, right:
        with pytest.raises(TimeoutError, match="deadline"):
            with RequestDeadline(0.25) as deadline:
                deadline.attach(left)
                duplicate = deadline._socket
                assert duplicate is not None

                deadline._timer.join(timeout=2.0)
                assert not deadline._timer.is_alive()

        assert duplicate.fileno() == -1
        assert deadline._socket is None
        assert not deadline._timer.is_alive()

        right.settimeout(1.0)
        assert right.recv(1) == b""
