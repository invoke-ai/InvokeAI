import io
import json
import urllib.request

import pytest

from invokeai.app.invocations.remote_worker import credential_vault
from invokeai.app.invocations.remote_worker.remote_client import (
    RemoteConfig,
    RemoteInvokeClient,
    RemoteInvokeError,
)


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


def test_https_request_uses_default_certificate_verification(monkeypatch):
    def urlopen(request, **kwargs):
        assert request.full_url == "https://worker/api/v1/auth/status"
        assert kwargs.get("context") is None
        return io.BytesIO(b'{"multiuser_enabled": false}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    client = RemoteInvokeClient(RemoteConfig(base_url="https://worker", user_id="alice"))

    client._ensure_auth_mode()

    assert client._auth_checked
