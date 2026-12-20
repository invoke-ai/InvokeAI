import io
import json
import ssl
import urllib.request
from email.message import Message
from urllib.response import addinfourl

import pytest

from invokeai.app.invocations.remote_worker import credential_vault
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteConfig,
    RemoteInvokeClient,
    RemoteInvokeError,
)


@pytest.fixture
def approved_worker(monkeypatch):
    from invokeai.app.services.config import config_default
    from invokeai.app.services.config.config_default import InvokeAIAppConfig

    config = InvokeAIAppConfig(
        remote_workers_enabled=True,
        remote_worker_allowed_urls=["https://worker"],
        remote_worker_hostname_addresses={"worker": ["192.168.1.100"]},
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)


def test_single_user_worker_does_not_require_credentials(monkeypatch):
    def unexpected_credentials(*args):
        pytest.fail("Single-user worker should not load credentials")

    monkeypatch.setattr(credential_vault, "get_saved_credentials", unexpected_credentials)

    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker"))

    monkeypatch.setattr(
        client,
        "_request_raw",
        lambda *args, **kwargs: b'{"multiuser_enabled": false}',
    )

    client._ensure_auth_mode()

    assert client._auth_checked
    assert not client._multiuser
    assert "Authorization" not in client._headers()


@pytest.mark.parametrize("user_id", ["alice", "bob"])
def test_multiuser_worker_uses_owner_credentials(monkeypatch, user_id):
    def saved_credentials(owner, url):
        assert owner == user_id
        assert url == "https://worker"
        return {
            "email": f"{owner}@example.com",
            "password": f"test-password-{owner}",
            "remember_me": True,
        }

    monkeypatch.setattr(credential_vault, "get_saved_credentials", saved_credentials)

    def request(method, path, **kwargs):
        if path == "/api/v1/auth/status":
            return b'{"multiuser_enabled": true, "setup_required": false}'

        assert path == "/api/v1/auth/login"
        assert kwargs["include_auth"] is False

        payload = json.loads(kwargs["body"])

        assert payload["email"] == f"{user_id}@example.com"
        assert payload["password"] == f"test-password-{user_id}"

        return b'{"token": "test-token"}'

    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id=user_id))

    monkeypatch.setattr(client, "_request_raw", request)

    client._ensure_auth_mode()

    assert client._headers()["Authorization"] == "Bearer test-token"


def test_multiuser_worker_requires_saved_credentials(monkeypatch):
    monkeypatch.setattr(credential_vault, "get_saved_credentials", lambda *args: None)

    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id="alice"))

    monkeypatch.setattr(
        client,
        "_request_raw",
        lambda *args, **kwargs: b'{"multiuser_enabled": true}',
    )

    with pytest.raises(RemoteInvokeError, match="requires login"):
        client._ensure_auth_mode()

    assert "Authorization" not in client._headers()


def test_legacy_environment_token_is_ignored(monkeypatch):
    monkeypatch.setenv("INVOKE_REMOTE_API_KEY", "legacy-test-token")

    client = RemoteInvokeClient(RemoteConfig.from_url("https://worker", user_id="alice"))

    assert "Authorization" not in client._headers()


def test_https_request_uses_default_certificate_verification(monkeypatch, approved_worker):
    def https_open(handler, request):
        assert request.full_url == "https://worker/api/v1/auth/status"
        context = handler._context
        if context is not None:
            assert context.verify_mode == ssl.CERT_REQUIRED
            assert context.check_hostname
        else:
            context = ssl._create_default_https_context()
            assert context.verify_mode == ssl.CERT_REQUIRED
            assert context.check_hostname
        response = addinfourl(io.BytesIO(b'{"multiuser_enabled": false}'), Message(), request.full_url, 200)
        response.msg = "OK"
        return response

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    monkeypatch.setenv("no_proxy", "*")
    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id="alice"))

    client._ensure_auth_mode()

    assert client._auth_checked


def test_auth_setup_required_is_rechecked_before_login(monkeypatch):
    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id="alice"))
    monkeypatch.setattr(
        credential_vault,
        "get_saved_credentials",
        lambda *args: {"email": "alice@example.com", "password": "test-password"},
    )
    setup_required = True
    calls = []

    def request(method, path, **kwargs):
        calls.append(path)
        if path == "/api/v1/auth/status":
            return json.dumps({"multiuser_enabled": True, "setup_required": setup_required}).encode()
        assert path == "/api/v1/auth/login"
        assert not setup_required
        return b'{"token": "test-token"}'

    monkeypatch.setattr(client, "_request_raw", request)
    for _ in range(2):
        with pytest.raises(RemoteInvokeError, match="initial admin setup"):
            client._ensure_auth_mode()
    setup_required = False
    client._ensure_auth_mode()
    assert calls == ["/api/v1/auth/status"] * 3 + ["/api/v1/auth/login"]
    assert client._headers()["Authorization"] == "Bearer test-token"


@pytest.mark.parametrize(
    ("location", "allowed"),
    [
        ("/api/v1/target", True),
        ("https://worker:443/api/v1/target", True),
        ("https://other-worker/api/v1/target", False),
        ("https://worker:444/api/v1/target", False),
        ("http://worker/api/v1/target", False),
    ],
)
def test_authenticated_redirect_stays_on_worker_origin(monkeypatch, approved_worker, location, allowed):
    seen = []

    def https_open(handler, request):
        seen.append((request.full_url, request.get_header("Authorization")))
        headers = Message()
        if request.full_url.endswith("/start"):
            headers["Location"] = location
            response = addinfourl(io.BytesIO(b""), headers, request.full_url, 302)
            response.msg = "Found"
        else:
            response = addinfourl(io.BytesIO(b"ok"), headers, request.full_url, 200)
            response.msg = "OK"
        return response

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", https_open)
    monkeypatch.setenv("no_proxy", "*")
    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker"))
    client._token = "test-token"
    if allowed:
        assert client._request_raw("GET", "/start") == b"ok"
        assert len(seen) == 2
        assert seen[1][1] == "Bearer test-token"
    else:
        with pytest.raises(RemoteInvokeError, match="redirected to a different or invalid origin"):
            client._request_raw("GET", "/start")
        assert seen == [("https://worker/start", "Bearer test-token")]


def test_streamed_video_preserves_authentication_retry(monkeypatch, approved_worker, tmp_path):
    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id="alice"))
    client._auth_checked = True
    client._multiuser = True
    client._token = "expired-token"

    destination = tmp_path / "video.mp4"
    seen = []

    def https_open(handler, request):
        token = request.get_header("Authorization")
        seen.append(token)

        if token == "Bearer expired-token":
            response = addinfourl(
                io.BytesIO(b"Unauthorized"),
                Message(),
                request.full_url,
                401,
            )
            response.msg = "Unauthorized"
        else:
            assert token == "Bearer renewed-token"
            response = addinfourl(
                io.BytesIO(b"complete video"),
                Message(),
                request.full_url,
                200,
            )
            response.msg = "OK"

        return response

    def login():
        client._token = "renewed-token"

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    monkeypatch.setattr(client, "_login", login)

    client.download_video("test.mp4", destination)

    assert destination.read_bytes() == b"complete video"
    assert seen == [
        "Bearer expired-token",
        "Bearer renewed-token",
    ]


def test_conflicting_credentials_report_login_required(monkeypatch):
    from invokeai.app.api.routers.remote_workers import _probe_remote_worker

    users = {
        "alice": {
            "http://WORKER": {
                "email": "alice@example.com",
                "password": "first-password",
                "remember_me": True,
            },
            "http://worker:80": {
                "email": "alice@example.com",
                "password": "second-password",
                "remember_me": True,
            },
        },
    }

    monkeypatch.setattr(credential_vault, "_read", lambda: users)

    calls = []

    def request(_client, method, path, **kwargs):
        calls.append((method, path))
        assert method == "GET"
        assert path == "/api/v1/auth/status"
        return b'{"multiuser_enabled": true}'

    monkeypatch.setattr(RemoteInvokeClient, "_request_raw", request)

    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker", user_id="alice"))

    with pytest.raises(
        RemoteInvokeError,
        match="requires login.*Conflicting saved Remote Worker credentials",
    ) as error:
        client._ensure_auth_mode()

    assert "Save the correct credentials again" in str(error.value)
    assert "first-password" not in str(error.value)
    assert "second-password" not in str(error.value)
    assert "Authorization" not in client._headers()
    assert client._credentials is None

    availability = _probe_remote_worker("alice", "http://worker")

    assert availability.status == "login_required"
    assert calls == [("GET", "/api/v1/auth/status")] * 2
    assert len(users["alice"]) == 2
