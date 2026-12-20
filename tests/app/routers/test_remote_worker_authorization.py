"""Remote Worker authorization with the existing real login/token fixtures."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from invokeai.app.api.routers import remote_workers as api
from invokeai.app.invocations.remote_worker import credential_vault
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
    monkeypatch.setattr(api, handler, effect)
    response = _request(client, method, path, body, user1_token)
    assert response.status_code == 403, response.text
    effect.assert_not_called()


@pytest.mark.parametrize("method,path,body,handler", ADMIN_ROUTES)
def test_admin_can_manage_transfers(remote_api, monkeypatch, client, admin_token, method, path, body, handler):
    effect = Mock(return_value={"id": 7, "status": "waiting"})
    monkeypatch.setattr(api, handler, effect)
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
