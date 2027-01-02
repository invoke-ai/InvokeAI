"""Remote Worker authorization with the existing real login/token fixtures."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.routers import remote_workers as api
from invokeai.app.invocations.remote_worker import credential_vault, diffusers_transfer, remote_client
from invokeai.app.services.invoker import Invoker
from tests.app.routers.conftest import _auth

PREFIX = "/api/v1/remote_workers"
WORKER = "http://192.168.1.10:9090"
CREDENTIALS = {"url": WORKER, "email": "worker@example.test", "password": "test-worker-secret"}
ADMIN_ROUTES = [
    ("POST", "/models/transfer", {"kind": "file"}, "start_directory_install"),
    ("GET", "/diffusers/install/7", None, "get_directory_install_job"),
    ("DELETE", "/diffusers/install/7", None, "cancel_directory_install_job"),
]
USER_ROUTES = [
    ("GET", "/settings", None),
    ("PUT", "/settings", {"enabled": True}),
    ("GET", f"/status?url={WORKER}", None),
    ("GET", "/capacity", None),
    ("GET", f"/credentials?url={WORKER}", None),
    ("PUT", "/credentials", CREDENTIALS),
    ("DELETE", f"/credentials?url={WORKER}", None),
    ("GET", "/models/key/layout", None),
]


@pytest.fixture
def remote_api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enable_multiuser: Any, mock_invoker: Invoker):
    config = mock_invoker.services.configuration
    monkeypatch.setattr(config, "remote_workers_enabled", True)
    monkeypatch.setattr(config, "remote_worker_auto_transfer_enabled", True)
    monkeypatch.setattr(config, "remote_worker_allowed_urls", [WORKER])
    monkeypatch.setattr(api, "get_config", lambda: config)
    monkeypatch.setattr(api, "ApiDependencies", SimpleNamespace(invoker=mock_invoker))
    monkeypatch.setattr(credential_vault, "_vault_path", lambda: tmp_path / "credentials.enc")
    monkeypatch.setattr(api, "_status_probes", api._StatusProbeBudget())
    return config


def _request(client: TestClient, method: str, path: str, body: dict | None, token: str | None = None):
    return client.request(method, PREFIX + path, json=body, headers=_auth(token) if token else {})


@pytest.mark.parametrize("method,path,body", USER_ROUTES + [route[:3] for route in ADMIN_ROUTES])
def test_remote_worker_routes_require_login(remote_api, setup_jwt_secret, client, method, path, body):
    response = _request(client, method, path, body)
    assert response.status_code == 401, response.text


@pytest.mark.parametrize("method,path,body,handler", ADMIN_ROUTES)
def test_regular_user_cannot_manage_transfers(
    remote_api, monkeypatch, client, user1_token, method, path, body, handler
):
    effect = Mock(return_value={"id": 7, "status": "waiting"})
    monkeypatch.setattr(diffusers_transfer, handler, effect)
    response = _request(client, method, path, body, user1_token)
    assert response.status_code == 403, response.text
    effect.assert_not_called()


@pytest.mark.parametrize("method,path,body,handler", ADMIN_ROUTES)
def test_admin_can_manage_transfers(remote_api, monkeypatch, client, admin_token, method, path, body, handler):
    effect = Mock(return_value={"id": 7, "status": "waiting"})
    monkeypatch.setattr(diffusers_transfer, handler, effect)
    response = _request(client, method, path, body, admin_token)
    assert response.status_code == 200, response.text
    assert response.json() == {"id": 7, "status": "waiting"}
    effect.assert_called_once()


def test_worker_settings_and_credentials_are_account_scoped(remote_api, client, user1_token, user2_token):
    alice = _auth(user1_token)
    bob = _auth(user2_token)
    settings = PREFIX + "/settings"
    credentials = PREFIX + "/credentials"
    query = {"url": WORKER}
    response = client.put(settings, headers=alice, json={"enabled": True, "workerUrls": WORKER})
    assert response.status_code == 200, response.text
    response = client.put(credentials, headers=alice, json=CREDENTIALS)
    assert response.status_code == 200, response.text
    assert response.json() == {"saved": True, "email": CREDENTIALS["email"]}
    response = client.get(settings, headers=bob)
    assert response.status_code == 200, response.text
    assert response.json()["enabled"] is False
    assert response.json()["workerUrls"] == ""
    response = client.get(credentials, headers=bob, params=query)
    assert response.status_code == 200, response.text
    assert response.json() == {"saved": False, "email": None}
    assert client.put(settings, headers=bob, json={"enabled": False}).status_code == 200
    assert client.delete(credentials, headers=bob, params=query).status_code == 200
    response = client.get(credentials, headers=alice, params=query)
    assert response.status_code == 200, response.text
    assert response.json() == {"saved": True, "email": CREDENTIALS["email"]}
    response = client.get(settings, headers=alice)
    assert response.status_code == 200, response.text
    assert response.json()["enabled"] is True
    assert response.json()["workerUrls"] == WORKER


@pytest.mark.parametrize("operation", ["settings", "credentials", "remove"])
@pytest.mark.parametrize("revocation", ["deleted", "deactivated", "password_reset"])
def test_previously_authenticated_request_cannot_mutate_revoked_account_vault(
    remote_api, mock_invoker, tmp_path, monkeypatch, client, user1_token, user2_token, operation, revocation
):
    from fastapi import HTTPException

    from invokeai.app.services.auth.token_service import verify_token
    from invokeai.app.services.users.users_common import UserUpdateRequest

    owner = verify_token(user1_token)
    other = verify_token(user2_token)
    assert owner is not None and other is not None
    path = credential_vault.vault_path_for_root(tmp_path)
    monkeypatch.setattr(credential_vault, "_vault_path", lambda: path)
    monkeypatch.setattr(mock_invoker.services.users, "_remote_worker_root", tmp_path)
    for token in (user1_token, user2_token):
        assert client.put(PREFIX + "/credentials", headers=_auth(token), json=CREDENTIALS).status_code == 200
        assert client.put(PREFIX + "/settings", headers=_auth(token), json={"enabled": True}).status_code == 200
    users = mock_invoker.services.users
    if revocation == "deleted":
        users.delete(owner.user_id)
        assert owner.user_id not in credential_vault._read()
    elif revocation == "deactivated":
        users.update(owner.user_id, UserUpdateRequest(is_active=False))
    else:
        users.update(owner.user_id, UserUpdateRequest(password="ReplacementPass123"))
    retained = credential_vault._read()
    assert other.user_id in retained
    if revocation != "deleted":
        assert owner.user_id in retained

    # Simulate the dependency having authenticated the request before revocation.
    with pytest.raises(HTTPException) as error:
        if operation == "settings":
            api.put_remote_worker_settings(owner, api.RemoteWorkersSettings(enabled=True))
        elif operation == "credentials":
            api.put_remote_worker_credentials(owner, api.RemoteWorkerCredentialRequest(**CREDENTIALS))
        else:
            api.remove_remote_worker_credentials(owner, WORKER)
    assert error.value.status_code == 401
    assert credential_vault._read() == retained


@pytest.mark.parametrize("revocation", ["deleted", "deactivated", "password_reset"])
@pytest.mark.parametrize("timing", ["before_probe", "auth_status", "cached"])
def test_status_probe_refuses_revoked_authenticated_request(
    remote_api, mock_invoker, monkeypatch, client, user1_token, revocation, timing
):
    from fastapi import HTTPException

    from invokeai.app.services.auth.token_service import verify_token
    from invokeai.app.services.users.users_common import UserUpdateRequest

    owner = verify_token(user1_token)
    assert owner is not None
    assert client.put(PREFIX + "/credentials", headers=_auth(user1_token), json=CREDENTIALS).status_code == 200
    users = mock_invoker.services.users
    calls = []

    def revoke():
        if revocation == "deleted":
            users.delete(owner.user_id)
        elif revocation == "deactivated":
            users.update(owner.user_id, UserUpdateRequest(is_active=False))
        else:
            users.update(owner.user_id, UserUpdateRequest(password="ReplacementPass123"))

    def request(_client, method, path, **_kwargs):
        calls.append((method, path))
        if path == "/api/v1/auth/status":
            if timing == "auth_status":
                revoke()
            return b'{"multiuser_enabled": true}'
        assert timing == "cached", "Revoked primary account attempted remote authentication or execution"
        if path == "/api/v1/auth/login":
            return b'{"token": "worker-token"}'
        assert path == "/api/v1/queue/default/current"
        return b"null"

    monkeypatch.setattr(remote_client.RemoteInvokeClient, "_request_raw", request)
    if timing == "cached":
        assert api.get_remote_worker_status(owner, WORKER).status == "online"
        assert len(calls) == 3
        calls.clear()
    if timing != "auth_status":
        revoke()

    with pytest.raises(HTTPException) as error:
        api.get_remote_worker_status(owner, WORKER)
    assert error.value.status_code == 401
    assert calls == ([("GET", "/api/v1/auth/status")] if timing == "auth_status" else [])


def test_worker_settings_storage_limit_returns_422(remote_api, client, user1_token):
    headers = _auth(user1_token)
    endpoint = PREFIX + "/settings"

    assert client.put(endpoint, headers=headers, json={"enabled": True}).status_code == 200

    original = credential_vault._vault_path().read_bytes()

    response = client.put(
        endpoint,
        headers=headers,
        json={"workerNames": {f"http://worker-{index}": "Worker" for index in range(129)}},
    )

    assert response.status_code == 422
    assert "limit" in response.json()["detail"]
    assert credential_vault._vault_path().read_bytes() == original

    response = client.get(endpoint, headers=headers)
    assert response.status_code == 200
    assert response.json()["enabled"] is True


def test_worker_credential_storage_limit_returns_422(remote_api, monkeypatch, client, user1_token):
    second_worker = "http://192.168.1.11:9090"

    monkeypatch.setattr(
        remote_api,
        "remote_worker_allowed_urls",
        [WORKER, second_worker],
    )

    monkeypatch.setattr(credential_vault, "_MAX_SAVED_CREDENTIALS", 1)

    headers = _auth(user1_token)
    endpoint = PREFIX + "/credentials"

    assert client.put(endpoint, headers=headers, json=CREDENTIALS).status_code == 200

    original = credential_vault._vault_path().read_bytes()

    response = client.put(
        endpoint,
        headers=headers,
        json={**CREDENTIALS, "url": second_worker},
    )

    assert response.status_code == 422
    assert "limit" in response.json()["detail"]
    assert credential_vault._vault_path().read_bytes() == original
