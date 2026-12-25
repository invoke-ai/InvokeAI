"""Administrator master switch at the HTTP API boundary."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from invokeai.app.api.routers import remote_workers as api
from invokeai.app.invocations.remote_worker import credential_vault, diffusers_transfer, model_transfer, remote_client
from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig
from invokeai.app.util.remote_worker_security import RemoteWorkersDisabledError, require_remote_workers_enabled


@pytest.mark.parametrize("multiuser", [True, False])
@pytest.mark.parametrize("mode", ["restricted", "trusted_lan"])
def test_master_switch_defaults_to_disabled(multiuser, mode):
    config = DefaultInvokeAIAppConfig(multiuser=multiuser, remote_worker_security_mode=mode)
    assert config.remote_workers_enabled is False
    with pytest.raises(RemoteWorkersDisabledError, match="disabled by the administrator"):
        require_remote_workers_enabled(config)
    config.remote_workers_enabled = True
    require_remote_workers_enabled(config)


def test_missing_or_non_boolean_switch_fails_closed():
    for config in (
        SimpleNamespace(),
        SimpleNamespace(remote_workers_enabled="true"),
        SimpleNamespace(remote_workers_enabled=1),
    ):
        with pytest.raises(RemoteWorkersDisabledError):
            require_remote_workers_enabled(config)


@pytest.fixture
def remote_api(monkeypatch):
    config = DefaultInvokeAIAppConfig(remote_workers_enabled=False)
    monkeypatch.setattr(api, "get_config", lambda: config)
    app = FastAPI()
    app.include_router(api.remote_workers_router, prefix="/api")

    # Replace only the user/admin authentication dependencies in this isolated
    # API test. The feature gate itself remains a real FastAPI dependency.
    def current_user():
        return SimpleNamespace(user_id="alice", is_admin=True)

    for route in api.remote_workers_router.routes:
        if isinstance(route, APIRoute):
            for dependency in route.dependant.dependencies:
                if dependency.call is not api._require_remote_workers_api_enabled:
                    app.dependency_overrides[dependency.call] = current_user
    with TestClient(app) as client:
        yield config, client


ROUTES = [
    ("GET", "/settings", None),
    ("PUT", "/settings", {"enabled": True}),
    ("GET", "/status?url=http%3A%2F%2F192.168.1.10%3A9090", None),
    ("GET", "/capacity", None),
    ("GET", "/credentials?url=http%3A%2F%2F192.168.1.10%3A9090", None),
    ("PUT", "/credentials", {"url": "http://192.168.1.10:9090", "email": "test@example.test", "password": "test"}),
    ("DELETE", "/credentials?url=http%3A%2F%2F192.168.1.10%3A9090", None),
    ("GET", "/models/key/layout", None),
    ("POST", "/models/transfer", {"kind": "file"}),
    ("GET", "/diffusers/install/123", None),
    ("DELETE", "/diffusers/install/123", None),
]


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_disabled_api_rejects_requests_before_side_effects(remote_api, monkeypatch, method, path, body):
    config, client = remote_api
    config.remote_worker_security_mode = "trusted_lan"
    effects = []
    for module, name in (
        (credential_vault, "get_saved_settings"),
        (credential_vault, "save_settings"),
        (credential_vault, "get_saved_credentials"),
        (credential_vault, "save_credentials"),
        (credential_vault, "delete_credentials"),
        (remote_client, "RemoteInvokeClient"),
        (diffusers_transfer, "start_directory_install"),
        (diffusers_transfer, "get_directory_install_job"),
        (diffusers_transfer, "cancel_directory_install_job"),
        (model_transfer, "model_layout_signature"),
    ):
        effect = Mock(side_effect=AssertionError(f"Disabled API reached {name}"))
        monkeypatch.setattr(module, name, effect)
        effects.append(effect)
    response = client.request(method, "/api/v1/remote_workers" + path, **({"json": body} if body is not None else {}))
    assert response.status_code == 403
    assert response.json()["detail"] == {
        "code": "remote_workers_disabled",
        "message": "Remote Workers are disabled by the administrator.",
    }
    assert all(not effect.called for effect in effects)


def test_explicit_enable_allows_api_access(remote_api, monkeypatch):
    config, client = remote_api
    config.remote_workers_enabled = True
    get_settings = Mock(return_value=None)
    monkeypatch.setattr(credential_vault, "get_saved_settings", get_settings)
    response = client.get("/api/v1/remote_workers/settings")
    assert response.status_code == 200
    assert response.json()["enabled"] is False  # User toggle remains independent.
    get_settings.assert_called_once_with("alice")


def test_switch_is_documented_in_api_schema(remote_api):
    _, client = remote_api
    schema = client.get("/openapi.json").json()
    for path, methods in schema["paths"].items():
        if path.startswith("/api/v1/remote_workers/"):
            for operation in methods.values():
                assert "403" in operation["responses"]


@pytest.mark.parametrize("path, body", [("/models/transfer", {"kind": "file"})])
def test_transfer_submission_requires_separate_admin_enable(remote_api, monkeypatch, path, body):
    config, client = remote_api
    config.remote_workers_enabled = True
    config.remote_worker_security_mode = "trusted_lan"
    assert config.remote_worker_auto_transfer_enabled is False
    start = Mock(side_effect=AssertionError("Unexpected transfer start"))
    monkeypatch.setattr(diffusers_transfer, "start_directory_install", start)
    response = client.post("/api/v1/remote_workers" + path, json=body)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "remote_worker_model_transfers_disabled"
    start.assert_not_called()


def test_transfer_switch_keeps_existing_job_poll_and_cancel_available(remote_api, monkeypatch):
    config, client = remote_api
    config.remote_workers_enabled = True
    job = {"id": 7, "status": "cancelled"}
    poll = Mock(return_value=job)
    cancel = Mock(return_value=job)
    monkeypatch.setattr(diffusers_transfer, "get_directory_install_job", poll)
    monkeypatch.setattr(diffusers_transfer, "cancel_directory_install_job", cancel)
    for method in ("GET", "DELETE"):
        response = client.request(method, "/api/v1/remote_workers/diffusers/install/7")
        assert response.status_code == 200
        assert response.json() == job
    poll.assert_called_once_with(7)
    cancel.assert_called_once_with(7)


def test_transfer_endpoints_preserve_large_handles_and_reject_stale_ids(remote_api, remote_receiver_job_registry):
    config, client = remote_api
    config.remote_workers_enabled = True
    with diffusers_transfer._JOB_LOCK:
        job_id = diffusers_transfer._reserve_job_id_locked()
        job = {"id": job_id, "status": "waiting"}
        event = threading.Event()
        diffusers_transfer._JOBS[job_id] = job
        diffusers_transfer._CANCEL_EVENTS[job_id] = event
        diffusers_transfer._ACTIVE_HASHES["hash"] = job_id
    assert job_id > 2**53
    path = "/api/v1/remote_workers/diffusers/install/"
    # A legacy ID and a handle from a different namespace are both stale.
    for stale in (1, job_id ^ (1 << 32)):
        for method in ("GET", "DELETE"):
            response = client.request(method, f"{path}{stale}")
            assert response.status_code == 404
        assert not event.is_set()
    response = client.get(f"{path}{job_id}")
    assert response.status_code == 200
    assert response.json() == job
    response = client.delete(f"{path}{job_id}")
    assert response.status_code == 200
    assert response.json()["id"] == job_id
    assert event.is_set()


@pytest.mark.parametrize("allowed", [False, True])
def test_settings_expose_admin_transfer_permission_without_overwriting_preference(remote_api, monkeypatch, allowed):
    config, client = remote_api
    config.remote_workers_enabled = True
    config.remote_worker_auto_transfer_enabled = allowed
    saved = {"enabled": True, "autoTransferMissingModels": not allowed, "adminAutoTransferEnabled": not allowed}
    monkeypatch.setattr(credential_vault, "get_saved_settings", Mock(return_value=saved))
    response = client.get("/api/v1/remote_workers/settings")
    assert response.status_code == 200
    assert response.json()["adminAutoTransferEnabled"] is allowed
    assert response.json()["autoTransferMissingModels"] is not allowed


def test_settings_write_cannot_change_or_persist_admin_transfer_permission(remote_api, monkeypatch):
    config, client = remote_api
    config.remote_workers_enabled = True
    config.remote_worker_auto_transfer_enabled = False
    save = Mock()
    monkeypatch.setattr(credential_vault, "save_settings", save)
    response = client.put(
        "/api/v1/remote_workers/settings",
        json={
            "enabled": True,
            "autoTransferMissingModels": True,
            "adminAutoTransferEnabled": True,
        },
    )
    assert response.status_code == 200
    assert "adminAutoTransferEnabled" not in response.json()
    assert config.remote_worker_auto_transfer_enabled is False
    save.assert_called_once()
    user_id, preferences = save.call_args.args
    assert user_id == "alice"
    assert preferences["autoTransferMissingModels"] is True
    assert "adminAutoTransferEnabled" not in preferences
    assert "admin_auto_transfer_enabled" not in preferences
    monkeypatch.setattr(credential_vault, "get_saved_settings", Mock(return_value=preferences))
    assert client.get("/api/v1/remote_workers/settings").json()["adminAutoTransferEnabled"] is False
