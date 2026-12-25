import io
import json
import ssl
import urllib.error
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


@pytest.mark.parametrize("revoked_during", ["auth_status", "credential_read", "token_refresh"])
def test_owner_revocation_blocks_login_at_password_boundary(monkeypatch, revoked_during):
    from unittest.mock import Mock

    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id="alice"))
    active = True

    def authorize():
        if not active:
            raise RemoteInvokeError("owner revoked")

    def credentials(*_args):
        nonlocal active
        if revoked_during == "credential_read":
            active = False
        return {"email": "alice@example.test", "password": "secret"}

    def request(method, path, **_kwargs):
        nonlocal active
        if path == "/api/v1/auth/status":
            if revoked_during == "auth_status":
                active = False
            return b'{"multiuser_enabled": true}'
        pytest.fail(f"Revoked owner attempted {method} {path}")

    client.authorize_login = authorize
    load = Mock(side_effect=credentials)
    monkeypatch.setattr(credential_vault, "get_saved_credentials", load)
    monkeypatch.setattr(client, "_request_raw", request)
    if revoked_during == "token_refresh":
        client._auth_checked = True
        client._multiuser = True
        active = False

    with pytest.raises(RemoteInvokeError, match="owner revoked"):
        client._ensure_auth_mode()
    assert not client._token
    assert load.call_count == (1 if revoked_during == "credential_read" else 0)


@pytest.mark.parametrize("change", ["remove", "replace"])
def test_token_refresh_uses_current_saved_credentials(monkeypatch, tmp_path, change):
    # Keep the real account-scoped vault; only the external worker is simulated.
    monkeypatch.setattr(credential_vault, "_vault_path", lambda: tmp_path / "credentials.enc")
    url = "https://worker"
    credential_vault.save_credentials("alice", url, "alice@example.com", "first-password")
    credential_vault.save_credentials("bob", url, "bob@example.com", "other-password")
    client = RemoteInvokeClient(RemoteConfig(base_url=url, user_id="alice"))
    login_payloads = []
    request_tokens = []

    def request(method, path, **kwargs):
        if path == "/api/v1/auth/status":
            return b'{"multiuser_enabled": true}'
        if path == "/api/v1/auth/login":
            login_payloads.append(json.loads(kwargs["body"]))
            return json.dumps({"token": f"token-{len(login_payloads)}"}).encode()
        assert method == "GET"
        assert path == "/api/v1/queue/default/i/7"
        request_tokens.append(client._headers()["Authorization"])
        if len(request_tokens) == 1:
            if change == "remove":
                credential_vault.delete_credentials("alice", url)
            else:
                credential_vault.save_credentials("alice", url, "alice@example.com", "replacement-password", False)
            raise urllib.error.HTTPError(url + path, 401, "Unauthorized", None, io.BytesIO(b"expired"))
        return b'{"item_id": 7, "queue_id": "default"}'

    monkeypatch.setattr(client, "_request_raw", request)
    first_login = {"email": "alice@example.com", "password": "first-password", "remember_me": True}
    if change == "remove":
        with pytest.raises(RemoteInvokeError, match="requires login"):
            client.get_item(7)
        assert login_payloads == [first_login]
        assert request_tokens == ["Bearer token-1"]
        assert "Authorization" not in client._headers()
    else:
        assert client.get_item(7) == {"item_id": 7, "queue_id": "default"}
        assert login_payloads == [
            first_login,
            {"email": "alice@example.com", "password": "replacement-password", "remember_me": False},
        ]
        assert request_tokens == ["Bearer token-1", "Bearer token-2"]
    assert credential_vault.get_saved_credentials("bob", url)["password"] == "other-password"


def test_removing_credentials_does_not_prevent_cancel_with_existing_token(monkeypatch, tmp_path):
    monkeypatch.setattr(credential_vault, "_vault_path", lambda: tmp_path / "credentials.enc")
    url = "https://worker"
    credential_vault.save_credentials("alice", url, "alice@example.com", "first-password")
    client = RemoteInvokeClient(RemoteConfig(base_url=url, user_id="alice"))
    calls = []

    def request(method, path, **kwargs):
        calls.append((method, path))
        if path == "/api/v1/auth/status":
            return b'{"multiuser_enabled": true}'
        if path == "/api/v1/auth/login":
            assert json.loads(kwargs["body"])["password"] == "first-password"
            return b'{"token": "existing-token"}'
        assert client._headers()["Authorization"] == "Bearer existing-token"
        return b'{"item_id": 7, "status": "canceled"}'

    monkeypatch.setattr(client, "_request_raw", request)
    client._ensure_auth_mode()
    credential_vault.delete_credentials("alice", url)

    assert client.cancel_queue_item(7)["status"] == "canceled"
    assert calls == [
        ("GET", "/api/v1/auth/status"),
        ("POST", "/api/v1/auth/login"),
        ("PUT", "/api/v1/queue/default/i/7/cancel"),
    ]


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


def test_noncanonical_saved_credentials_report_login_required(monkeypatch):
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
        match="requires login",
    ) as error:
        client._ensure_auth_mode()

    assert "enter this worker's email and password" in str(error.value)
    assert "first-password" not in str(error.value)
    assert "second-password" not in str(error.value)
    assert "Authorization" not in client._headers()

    from types import SimpleNamespace

    monkeypatch.setattr(
        "invokeai.app.api.routers.remote_workers.get_config",
        lambda: SimpleNamespace(multiuser=False),
    )
    availability = _probe_remote_worker(SimpleNamespace(user_id="alice"), "http://worker")

    assert availability.status == "login_required"
    assert calls == [("GET", "/api/v1/auth/status")] * 2
    assert len(users["alice"]) == 2
