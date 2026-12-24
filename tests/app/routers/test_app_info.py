from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from httpx import Response

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers import app_info
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.config.config_default import (
    InvokeAIAppConfig,
    load_and_migrate_config,
    load_config_from_root,
    load_external_api_keys,
)
from invokeai.app.services.external_generation.external_generation_common import ExternalProviderStatus
from invokeai.app.services.image_files.image_subfolder_strategy import DateStrategy, create_subfolder_strategy
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.errors import LockTimeoutError
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    config = load_config_from_root(tmp_path)
    monkeypatch.setattr(app_info, "get_config", lambda: config)
    return TestClient(app)


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


def _non_admin_user() -> Mock:
    """An active, non-admin user record.

    Authorization is derived from the database record on every request, so the
    stubbed user must carry concrete field values — a bare ``Mock`` fails
    ``TokenData`` validation.
    """
    return Mock(user_id="user-1", email="user@example.com", is_admin=False, is_active=True, token_epoch=0)


@pytest.mark.parametrize(
    ("setting", "visible"), [("", True), ("show_donation_link: true", True), ("show_donation_link: false", False)]
)
def test_frontend_config_exposes_only_presentation_settings_to_signed_in_users(
    setting: str,
    visible: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    mock_invoker: Invoker,
    enable_multiuser: Any,
) -> None:
    config_path = tmp_path / "invokeai.yaml"
    config_path.write_text(
        f"schema_version: 4.0.2\nmultiuser: true\nexternal_openai_api_key: private-test-key\n{setting}\n"
    )
    config = load_and_migrate_config(config_path)
    monkeypatch.setattr(app_info, "get_config", lambda: config)

    assert client.get("/api/v1/app/frontend_config").status_code == 401

    monkeypatch.setattr(
        "invokeai.app.api.auth_dependencies.verify_token",
        lambda _: TokenData(user_id="user-1", email="user@example.com", is_admin=False),
    )
    monkeypatch.setattr(mock_invoker.services.users, "get", Mock(return_value=_non_admin_user()))
    # Non-admin users read menu presentation without gaining access to the runtime config.
    headers = {"Authorization": "Bearer non-admin-token"}
    assert client.get("/api/v1/app/runtime_config", headers=headers).status_code == 403
    response = client.get("/api/v1/app/frontend_config", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"show_donation_link": visible}


def _patch_database_cleaner(mock_invoker: Invoker, monkeypatch: Any) -> Mock:
    database = mock_invoker.services.database
    clean = Mock()
    monkeypatch.setattr(database, "clean", clean)
    return clean


def _authenticate_vacuum_user(monkeypatch: Any, mock_invoker: Invoker, is_admin: bool) -> None:
    monkeypatch.setattr(mock_invoker.services.configuration, "multiuser", True)
    monkeypatch.setattr(
        "invokeai.app.api.auth_dependencies.verify_token",
        lambda _: TokenData(user_id="user-1", email="user@example.com", is_admin=not is_admin),
    )
    monkeypatch.setattr(
        mock_invoker.services.users,
        "get",
        Mock(
            return_value=Mock(
                user_id="user-1", email="user@example.com", is_admin=is_admin, is_active=True, token_epoch=0
            )
        ),
    )


def _patch_vacuum_dependencies(monkeypatch: Any, mock_invoker: Invoker) -> None:
    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr("invokeai.app.api.routers.app_info.ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)


def test_vacuum_database_openapi_contract() -> None:
    operation = app.openapi()["paths"]["/api/v1/app/database/vacuum"]["post"]

    assert operation["operationId"] == "vacuum_database"
    assert operation["security"] == [{"HTTPBearer": []}]
    assert {"204", "401", "403", "500"}.issubset(operation["responses"])
    assert "content" not in operation["responses"]["204"]


def test_vacuum_database_allows_multiuser_admin(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    clean = _patch_database_cleaner(mock_invoker, monkeypatch)
    _patch_vacuum_dependencies(monkeypatch, mock_invoker)
    _authenticate_vacuum_user(monkeypatch, mock_invoker, is_admin=True)

    response = client.post("/api/v1/app/database/vacuum", headers={"Authorization": "Bearer admin-token"})

    assert response.status_code == 204
    assert response.content == b""
    clean.assert_called_once_with()


def test_vacuum_database_uses_single_user_admin_fallback(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    clean = _patch_database_cleaner(mock_invoker, monkeypatch)
    _patch_vacuum_dependencies(monkeypatch, mock_invoker)
    monkeypatch.setattr(mock_invoker.services.configuration, "multiuser", False)

    response = client.post("/api/v1/app/database/vacuum")

    assert response.status_code == 204
    assert response.content == b""
    clean.assert_called_once_with()


def test_vacuum_database_rejects_non_admin_without_cleaning(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    clean = _patch_database_cleaner(mock_invoker, monkeypatch)
    _patch_vacuum_dependencies(monkeypatch, mock_invoker)
    _authenticate_vacuum_user(monkeypatch, mock_invoker, is_admin=False)

    response = client.post("/api/v1/app/database/vacuum", headers={"Authorization": "Bearer user-token"})

    assert response.status_code == 403
    assert response.json()["detail"] == "Admin privileges required"
    clean.assert_not_called()


def test_vacuum_database_rejects_unauthenticated_multiuser_request(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    clean = _patch_database_cleaner(mock_invoker, monkeypatch)
    _patch_vacuum_dependencies(monkeypatch, mock_invoker)
    monkeypatch.setattr(mock_invoker.services.configuration, "multiuser", True)

    response = client.post("/api/v1/app/database/vacuum")

    assert response.status_code == 401
    clean.assert_not_called()


def test_vacuum_database_sanitizes_clean_failure(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    clean = _patch_database_cleaner(mock_invoker, monkeypatch)
    clean.side_effect = RuntimeError("sensitive sqlite path")
    _patch_vacuum_dependencies(monkeypatch, mock_invoker)
    monkeypatch.setattr(mock_invoker.services.configuration, "multiuser", False)

    response = client.post("/api/v1/app/database/vacuum")

    assert response.status_code == 500
    assert response.json() == {"detail": "Database vacuum failed"}
    assert "sensitive sqlite path" not in response.text
    clean.assert_called_once_with()


def test_get_external_provider_statuses(monkeypatch: Any, mock_invoker: Invoker, client: TestClient) -> None:
    statuses = {
        "gemini": ExternalProviderStatus(provider_id="gemini", configured=True, message=None),
        "openai": ExternalProviderStatus(provider_id="openai", configured=False, message="Missing key"),
    }

    monkeypatch.setattr("invokeai.app.api.routers.app_info.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    config = mock_invoker.services.configuration
    monkeypatch.setattr(config, "external_minimax_api_key", None)
    monkeypatch.setattr(config, "external_minimax_base_url", None)
    monkeypatch.setattr(app_info, "get_config", lambda: config)
    monkeypatch.setattr(mock_invoker.services.external_generation, "get_provider_statuses", lambda: statuses)

    response = client.get("/api/v1/app/external_providers/status")

    assert response.status_code == 200
    payload = sorted(response.json(), key=lambda item: item["provider_id"])
    assert payload == [
        {"provider_id": "gemini", "configured": True, "message": None},
        {"provider_id": "minimax", "configured": False, "message": None, "region": "global"},
        {"provider_id": "openai", "configured": False, "message": "Missing key"},
    ]


@pytest.fixture
def minimax_config(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, client: TestClient) -> InvokeAIAppConfig:
    mock_deps = MockApiDependencies(mock_invoker)
    monkeypatch.setattr(app_info, "ApiDependencies", mock_deps)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", mock_deps)
    models = Mock()
    models.store.search_by_attr.return_value = []
    monkeypatch.setattr(mock_invoker.services, "model_manager", models)
    return app_info.get_config()


def test_minimax_credentials_are_private_and_shared_across_regions(
    minimax_config: InvokeAIAppConfig, client: TestClient
) -> None:
    config = minimax_config
    endpoint = "/api/v1/app/external_providers/config/minimax"
    key = "test-only-minimax-key"
    saved = client.post(endpoint, json={"api_key": key, "base_url": "https://api.minimax.cn/"})
    assert saved.status_code == 200
    assert saved.json()["api_key_configured"]
    assert key not in saved.text
    assert key not in config.config_file_path.read_text()
    assert load_external_api_keys(config.api_keys_file_path)["external_minimax_api_key"] == key
    runtime = client.get("/api/v1/app/runtime_config").json()["config"]
    assert runtime["external_minimax_api_key"] == app_info.REDACTED_SECRET

    def status() -> dict[str, Any]:
        return _get_provider_config(client.get("/api/v1/app/external_providers/status").json(), "minimax")

    assert status() == {"provider_id": "minimax", "configured": True, "message": None, "region": "cn"}
    # A custom endpoint used for image generation cannot receive video credentials or
    # disclose its host to ordinary signed-in users through the public status response.
    assert (
        client.post(
            endpoint, json={"api_key": "image-gateway-key", "base_url": "https://private-image-gateway.test"}
        ).status_code
        == 200
    )
    assert config.minimax_credentials() == ("image-gateway-key", "https://private-image-gateway.test")
    assert status() == {"provider_id": "minimax", "configured": True, "message": None, "region": None}
    assert client.delete(endpoint).status_code == 200
    assert status() == {"provider_id": "minimax", "configured": False, "message": None, "region": "global"}
    assert "external_minimax_api_key" not in load_external_api_keys(config.api_keys_file_path)


@pytest.mark.parametrize(
    ("old_url", "same_destination", "new_url"),
    [
        ("", "https://api.minimax.io/", "https://api.minimax.cn"),
        ("https://api.minimax.cn/", "https://api.minimax.cn", ""),
        ("https://private.test/a/", "https://private.test/a", "https://private.test/b"),
    ],
)
def test_minimax_endpoint_change_cannot_rebind_an_existing_key(
    minimax_config: InvokeAIAppConfig, client: TestClient, old_url: str, same_destination: str, new_url: str
) -> None:
    endpoint = "/api/v1/app/external_providers/config/minimax"
    key = "endpoint-specific-key"
    assert client.post(endpoint, json={"api_key": key, "base_url": old_url}).status_code == 200
    assert client.post(endpoint, json={"base_url": same_destination}).status_code == 200
    key = "rotated-key-for-same-endpoint"
    assert client.post(endpoint, json={"api_key": key}).status_code == 200
    persisted = minimax_config.api_keys_file_path.read_bytes()
    config_yaml = minimax_config.config_file_path.read_bytes()

    refused = client.post(endpoint, json={"base_url": new_url})
    assert refused.status_code == 409
    assert key not in refused.text
    assert minimax_config.minimax_credentials() == (key, same_destination)
    assert minimax_config.api_keys_file_path.read_bytes() == persisted
    assert minimax_config.config_file_path.read_bytes() == config_yaml

    assert client.post(endpoint, json={"api_key": "", "base_url": new_url}).status_code == 200
    assert minimax_config.minimax_credentials() == (None, new_url or None)
    assert "external_minimax_api_key" not in load_external_api_keys(minimax_config.api_keys_file_path)


@pytest.mark.parametrize(
    ("partial_update", "required_field"),
    [({"base_url": "https://api.minimax.io"}, "API key"), ({"api_key": "rotated-key"}, "base_url")],
)
def test_minimax_partial_update_checks_both_credential_pairs_with_a_runtime_override(
    minimax_config: InvokeAIAppConfig, client: TestClient, partial_update: dict[str, str], required_field: str
) -> None:
    endpoint = "/api/v1/app/external_providers/config/minimax"
    assert (
        client.post(endpoint, json={"api_key": "stored-key", "base_url": "https://api.minimax.cn"}).status_code == 200
    )
    # The effective environment uses Global while api_keys.yaml retains its China key.
    minimax_config.update_config({"external_minimax_api_key": "runtime-key", "external_minimax_base_url": None})
    persisted = minimax_config.api_keys_file_path.read_bytes()
    config_yaml = minimax_config.config_file_path.read_bytes()
    refused = client.post(endpoint, json=partial_update)
    assert refused.status_code == 409
    assert required_field in refused.json()["detail"]
    assert minimax_config.minimax_credentials() == ("runtime-key", None)
    assert minimax_config.api_keys_file_path.read_bytes() == persisted
    assert minimax_config.config_file_path.read_bytes() == config_yaml

    explicit = {"api_key": "rotated-key", "base_url": "https://api.minimax.io"}
    assert client.post(endpoint, json=explicit).status_code == 200
    assert minimax_config.minimax_credentials() == (explicit["api_key"], explicit["base_url"])
    saved = load_external_api_keys(minimax_config.api_keys_file_path)
    assert (
        saved["external_minimax_api_key"],
        saved["external_minimax_base_url"],
    ) == minimax_config.minimax_credentials()


@pytest.mark.parametrize(
    ("provider_id", "starter_sources"),
    [
        ("openai", None),
        ("minimax", ["external://minimax/MiniMax-H3-Image", "external://minimax/MiniMax-H3-Image-Highspeed"]),
    ],
)
def test_external_provider_config_update_and_reset(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, provider_id: str, starter_sources: list[str] | None
) -> None:
    mock_store = Mock()
    mock_store.search_by_attr.return_value = []
    mock_install = Mock()
    mock_model_manager = Mock()
    mock_model_manager.store = mock_store
    mock_model_manager.install = mock_install
    mock_invoker.services.model_manager = mock_model_manager
    monkeypatch.setattr("invokeai.app.api.routers.app_info.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    for reset_provider in ("gemini", provider_id):
        response = client.delete(f"/api/v1/app/external_providers/config/{reset_provider}")
        assert response.status_code == 200

    response = client.get("/api/v1/app/external_providers/config")
    assert response.status_code == 200
    payload = response.json()
    provider_config = _get_provider_config(payload, provider_id)
    assert provider_config["api_key_configured"] is False
    assert provider_config["base_url"] is None

    response = client.post(
        f"/api/v1/app/external_providers/config/{provider_id}",
        json={"api_key": "provider-key", "base_url": "https://api.provider.test"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["api_key_configured"] is True
    assert payload["base_url"] == "https://api.provider.test"

    response = client.get("/api/v1/app/external_providers/config")
    assert response.status_code == 200
    payload = response.json()
    provider_config = _get_provider_config(payload, provider_id)
    assert provider_config["api_key_configured"] is True
    assert provider_config["base_url"] == "https://api.provider.test"

    if starter_sources is not None:
        assert [call.args[0] for call in mock_install.heuristic_import.call_args_list] == starter_sources

    api_key_field = f"external_{provider_id}_api_key"
    base_url_field = f"external_{provider_id}_base_url"
    runtime_response = client.get("/api/v1/app/runtime_config")
    assert runtime_response.status_code == 200
    assert runtime_response.json()["config"][api_key_field] == app_info.REDACTED_SECRET

    config_path = app_info.get_config().config_file_path
    api_keys_path = app_info.get_config().api_keys_file_path
    file_config = load_and_migrate_config(config_path)
    assert getattr(file_config, api_key_field) is None
    assert getattr(file_config, base_url_field) is None
    assert api_key_field not in config_path.read_text()
    assert base_url_field not in config_path.read_text()
    api_keys = load_external_api_keys(api_keys_path)
    assert api_keys[api_key_field] == "provider-key"
    assert api_keys[base_url_field] == "https://api.provider.test"

    response = client.delete(f"/api/v1/app/external_providers/config/{provider_id}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["api_key_configured"] is False
    assert payload["base_url"] is None

    file_config = load_and_migrate_config(config_path)
    api_keys = load_external_api_keys(api_keys_path)
    assert getattr(file_config, api_key_field) is None
    assert getattr(file_config, base_url_field) is None
    assert api_key_field not in config_path.read_text()
    assert api_key_field not in api_keys
    assert base_url_field not in api_keys


def test_reset_external_provider_config_removes_provider_models(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    openai_model = ExternalApiModelConfig(
        key="openai_model",
        name="OpenAI Model",
        provider_id="openai",
        provider_model_id="gpt-image-1",
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )
    gemini_model = ExternalApiModelConfig(
        key="gemini_model",
        name="Gemini Model",
        provider_id="gemini",
        provider_model_id="gemini-2.5-flash-image",
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )
    mock_store = Mock()
    mock_store.search_by_attr.return_value = [openai_model, gemini_model]
    mock_install = Mock()
    mock_model_manager = Mock()
    mock_model_manager.store = mock_store
    mock_model_manager.install = mock_install
    mock_invoker.services.model_manager = mock_model_manager

    monkeypatch.setattr("invokeai.app.api.routers.app_info.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.delete("/api/v1/app/external_providers/config/openai")

    assert response.status_code == 200
    mock_store.search_by_attr.assert_called_once_with(
        base_model=BaseModelType.External,
        model_type=ModelType.ExternalImageGenerator,
    )
    mock_install.delete.assert_called_once_with("openai_model")


def test_set_external_provider_config_clears_provider_models_when_api_key_removed(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    openai_model = ExternalApiModelConfig(
        key="openai_model",
        name="OpenAI Model",
        provider_id="openai",
        provider_model_id="gpt-image-1",
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )
    mock_store = Mock()
    mock_store.search_by_attr.return_value = [openai_model]
    mock_install = Mock()
    mock_model_manager = Mock()
    mock_model_manager.store = mock_store
    mock_model_manager.install = mock_install
    mock_invoker.services.model_manager = mock_model_manager

    monkeypatch.setattr("invokeai.app.api.routers.app_info.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.post("/api/v1/app/external_providers/config/openai", json={"api_key": " "})

    assert response.status_code == 200
    mock_store.search_by_attr.assert_called_once_with(
        base_model=BaseModelType.External,
        model_type=ModelType.ExternalImageGenerator,
    )
    mock_install.delete.assert_called_once_with("openai_model")


def test_update_runtime_config_persists_image_subfolder_strategy(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.patch("/api/v1/app/runtime_config", json={"image_subfolder_strategy": "date"})

    assert response.status_code == 200
    assert response.json()["config"]["image_subfolder_strategy"] == "date"

    config_path = app_info.get_config().config_file_path
    file_config = load_and_migrate_config(config_path)
    assert file_config.image_subfolder_strategy == "date"
    assert "image_subfolder_strategy: date" in config_path.read_text()
    assert app_info.get_config().image_subfolder_strategy == "date"
    assert isinstance(create_subfolder_strategy(app_info.get_config().image_subfolder_strategy), DateStrategy)


def test_update_runtime_config_rejects_null_image_subfolder_strategy(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.patch("/api/v1/app/runtime_config", json={"image_subfolder_strategy": None})

    assert response.status_code == 422


def test_update_runtime_config_image_subfolder_strategy_schema() -> None:
    app.openapi_schema = None
    property_schema = app.openapi()["components"]["schemas"]["UpdateAppGenerationSettingsRequest"]["properties"][
        "image_subfolder_strategy"
    ]

    assert property_schema == {
        "description": "Strategy for organizing images into subfolders.",
        "enum": ["flat", "date", "type", "hash"],
        "title": "Image Subfolder Strategy",
        "type": "string",
    }


def test_update_runtime_config_persists_generation_devices(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    # The route verifies the requested devices exist before persisting; simulate a 2-GPU box.
    monkeypatch.setattr(app_info.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(app_info.torch.cuda, "device_count", lambda: 2)

    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": ["cuda:0", "cuda:1"]})

    assert response.status_code == 200
    assert response.json()["config"]["generation_devices"] == ["cuda:0", "cuda:1"]

    config_path = app_info.get_config().config_file_path
    file_config = load_and_migrate_config(config_path)
    assert file_config.generation_devices == ["cuda:0", "cuda:1"]
    assert app_info.get_config().generation_devices == ["cuda:0", "cuda:1"]

    # "auto" round-trips back to the default.
    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": "auto"})
    assert response.status_code == 200
    assert response.json()["config"]["generation_devices"] == "auto"
    assert app_info.get_config().generation_devices == "auto"


@pytest.mark.parametrize("file_multiuser", [None, True, False])
def test_saving_generation_settings_preserves_the_authentication_choice_in_yaml(
    file_multiuser: bool | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_invoker: Invoker,
    client: TestClient,
) -> None:
    config_path = tmp_path / "invokeai.yaml"
    settings: dict[str, str | bool] = {"schema_version": "4.0.3"}
    if file_multiuser is not None:
        settings["multiuser"] = file_multiuser
    config_path.write_text(yaml.safe_dump(settings))
    monkeypatch.setenv("INVOKEAI_MULTIUSER", "false")
    runtime_config = load_config_from_root(tmp_path)
    monkeypatch.setattr(mock_invoker.services, "configuration", runtime_config)
    monkeypatch.setattr(app_info, "get_config", lambda: runtime_config)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.patch("/api/v1/app/runtime_config", json={"max_queue_history": 12})

    assert response.status_code == 200
    assert response.json()["config"]["multiuser"] is False
    file_choice = file_multiuser is not False
    assert yaml.safe_load(config_path.read_text()) == {**settings, "multiuser": file_choice, "max_queue_history": 12}
    monkeypatch.delenv("INVOKEAI_MULTIUSER")
    assert load_config_from_root(tmp_path).multiuser is file_choice


def test_update_runtime_config_rejects_invalid_generation_device(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": ["gpu0"]})

    assert response.status_code == 422


def test_update_runtime_config_rejects_null_generation_devices(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": None})

    assert response.status_code == 422


def test_update_runtime_config_rejects_empty_generation_devices(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    """An empty list is rejected by InvokeAIAppConfig validation at startup; the route must reject
    it up front with a 422 (not a 500) and without touching the config."""
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    devices_before = app_info.get_config().generation_devices

    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": []})

    assert response.status_code == 422
    assert app_info.get_config().generation_devices == devices_before


def test_update_runtime_config_rejects_unavailable_generation_device(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    """A syntactically valid but nonexistent device (e.g. 'cuda:99' on a 2-GPU box) must be
    rejected with a 422 before anything is persisted — otherwise the config file fails on the
    next startup."""
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr(app_info.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(app_info.torch.cuda, "device_count", lambda: 2)
    devices_before = app_info.get_config().generation_devices

    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": ["cuda:99"]})

    assert response.status_code == 422
    assert "cuda:99" in response.json()["detail"]
    assert app_info.get_config().generation_devices == devices_before

    # No CUDA at all: any cuda device is rejected.
    monkeypatch.setattr(app_info.torch.cuda, "is_available", lambda: False)
    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": ["cuda:0"]})

    assert response.status_code == 422
    assert app_info.get_config().generation_devices == devices_before


def test_update_runtime_config_rejects_unavailable_mps_device(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    """'mps' passes the string-pattern validator, but on a system without MPS (e.g. Linux, or an
    unsupported macOS build) it must be rejected with a 422 before anything is persisted — same as
    a nonexistent CUDA device."""
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr(app_info.torch.backends.mps, "is_available", lambda: False)
    devices_before = app_info.get_config().generation_devices

    response = client.patch("/api/v1/app/runtime_config", json={"generation_devices": ["mps"]})

    assert response.status_code == 422
    assert "MPS is not available" in response.json()["detail"]
    assert app_info.get_config().generation_devices == devices_before


def test_get_generation_device_options_lists_devices(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr(app_info.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(app_info.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(app_info.torch.cuda, "get_device_name", lambda index: f"GPU {index}")

    response = client.get("/api/v1/app/generation_device_options")

    assert response.status_code == 200
    assert response.json() == [
        {"device": "cuda:0", "name": "GPU 0"},
        {"device": "cuda:1", "name": "GPU 1"},
    ]


def test_update_runtime_config_reads_and_writes_yaml_under_config_lock(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, tmp_path: Path
) -> None:
    config = load_config_from_root(tmp_path)
    config.write_file(config.config_file_path)
    monkeypatch.setattr(app_info, "get_config", lambda: config)
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))

    config = app_info.get_config()
    config.write_file(config.config_file_path)

    class TrackingLock:
        is_locked = False
        load_seen = False
        write_seen = False

        def __enter__(self) -> None:
            self.is_locked = True

        def __exit__(self, *_: Any) -> None:
            self.is_locked = False

    tracking_lock = TrackingLock()
    original_load_and_migrate_config = app_info.load_and_migrate_config
    original_write_file = app_info.InvokeAIAppConfig.write_file

    def load_and_migrate_config_with_lock_assertion(config_path: Path) -> Any:
        assert tracking_lock.is_locked
        tracking_lock.load_seen = True
        return original_load_and_migrate_config(config_path)

    def write_file_with_lock_assertion(
        config: app_info.InvokeAIAppConfig, dest_path: Path, as_example: bool = False
    ) -> None:
        assert tracking_lock.is_locked
        tracking_lock.write_seen = True
        return original_write_file(config, dest_path, as_example)

    monkeypatch.setattr(app_info, "EXTERNAL_PROVIDER_CONFIG_LOCK", tracking_lock)
    monkeypatch.setattr(app_info, "load_and_migrate_config", load_and_migrate_config_with_lock_assertion)
    monkeypatch.setattr(app_info.InvokeAIAppConfig, "write_file", write_file_with_lock_assertion)

    response = client.patch("/api/v1/app/runtime_config", json={"max_queue_history": 10})

    assert response.status_code == 200
    assert tracking_lock.load_seen
    assert tracking_lock.write_seen


def test_update_runtime_config_rejects_non_admin_users(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr(mock_invoker.services.configuration, "multiuser", True)
    monkeypatch.setattr(
        "invokeai.app.api.auth_dependencies.verify_token",
        lambda _: TokenData(user_id="user-1", email="user@example.com", is_admin=False),
    )
    monkeypatch.setattr(mock_invoker.services.users, "get", Mock(return_value=_non_admin_user()))

    response = client.patch(
        "/api/v1/app/runtime_config",
        json={"image_subfolder_strategy": "date"},
        headers={"Authorization": "Bearer non-admin-token"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Admin privileges required"


@pytest.mark.parametrize("provider_id", ["alibabacloud", "gemini", "minimax", "openai", "seedream"])
def test_set_external_provider_config_rejects_non_admin_users(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, provider_id: str
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr(mock_invoker.services.configuration, "multiuser", True)
    monkeypatch.setattr(
        "invokeai.app.api.auth_dependencies.verify_token",
        lambda _: TokenData(user_id="user-1", email="user@example.com", is_admin=False),
    )
    monkeypatch.setattr(mock_invoker.services.users, "get", Mock(return_value=_non_admin_user()))

    response = client.post(
        f"/api/v1/app/external_providers/config/{provider_id}",
        json={"api_key": "non-admin-attempt"},
        headers={"Authorization": "Bearer non-admin-token"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Admin privileges required"


@pytest.mark.parametrize("provider_id", ["alibabacloud", "gemini", "minimax", "openai", "seedream"])
def test_reset_external_provider_config_rejects_non_admin_users(
    monkeypatch: Any, mock_invoker: Invoker, client: TestClient, provider_id: str
) -> None:
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr(mock_invoker.services.configuration, "multiuser", True)
    monkeypatch.setattr(
        "invokeai.app.api.auth_dependencies.verify_token",
        lambda _: TokenData(user_id="user-1", email="user@example.com", is_admin=False),
    )
    monkeypatch.setattr(mock_invoker.services.users, "get", Mock(return_value=_non_admin_user()))

    response = client.delete(
        f"/api/v1/app/external_providers/config/{provider_id}",
        headers={"Authorization": "Bearer non-admin-token"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Admin privileges required"


def _get_provider_config(payload: list[dict[str, Any]], provider_id: str) -> dict[str, Any]:
    return next(item for item in payload if item["provider_id"] == provider_id)


def _busy() -> None:
    raise LockTimeoutError("lock wait timeout exceeded")


def _busy_behind_a_routes_own_error() -> None:
    # As many routes do: every exception becomes an answer of their own.
    try:
        _busy()
    except Exception:
        raise HTTPException(status_code=404, detail="Board not found")


def _request_error_route(route: Callable[[], None]) -> Response:
    # The production app's frontend mount can intercept any routes added after startup.
    test_app = FastAPI(exception_handlers=app.exception_handlers)
    test_app.add_api_route("/api/v1/test/error", route)
    with TestClient(test_app) as client:
        return client.get("/api/v1/test/error")


@pytest.mark.parametrize("route", [_busy, _busy_behind_a_routes_own_error])
def test_a_busy_database_answers_503_with_a_retry_hint(route: Callable[[], None]) -> None:
    response = _request_error_route(route)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json() == {"detail": "The database is busy; try again"}


def test_a_routes_own_error_is_answered_as_it_is() -> None:
    def missing() -> None:
        raise HTTPException(status_code=404, detail="Board not found")

    response = _request_error_route(missing)

    assert response.status_code == 404
    assert response.json() == {"detail": "Board not found"}
