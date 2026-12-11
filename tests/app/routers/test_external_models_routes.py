"""The admin routes of the external models folder and of provider credentials."""

import json
import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import yaml
from fastapi.testclient import TestClient

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers import app_info
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.config.external_api_keys import ExternalProviderCredentials
from invokeai.app.services.external_generation.external_catalog_folder import load_external_catalog
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.invoker import Invoker

LOGGER = logging.getLogger("test")


@pytest.fixture(autouse=True, scope="module")
def client(invokeai_root_dir: Path) -> TestClient:
    os.environ["INVOKEAI_ROOT"] = invokeai_root_dir.as_posix()
    return TestClient(app)


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


def _provider_file(provider_id: str, models: tuple[str, ...] = ("m1",), **provider: Any) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "provider": {
                "id": provider_id,
                "name": provider_id.title(),
                "description": f"About {provider_id}.",
                "protocol": "openai_images",
                "base_url": "https://api.example.test",
                **provider,
            },
            "models": [
                {
                    "provider_model_id": model_id,
                    "name": model_id,
                    "description": "d",
                    "capabilities": {"modes": ["txt2img"]},
                }
                for model_id in models
            ],
        }
    )


@pytest.fixture
def bundled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "bundled"
    directory.mkdir()
    (directory / "alpha.json").write_text(_provider_file("alpha", ("a1", "a2")), encoding="utf-8")
    (directory / "local.json").write_text(_provider_file("local", ("l1",), auth="none"), encoding="utf-8")
    monkeypatch.setattr(app_info, "BUNDLED_CATALOG_DIR", directory)
    return directory


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> InvokeAIAppConfig:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    config._root.mkdir()
    monkeypatch.setattr(app_info, "get_config", lambda: config)
    return config


@pytest.fixture
def invoker(
    mock_invoker: Invoker, bundled: Path, config: InvokeAIAppConfig, monkeypatch: pytest.MonkeyPatch
) -> Invoker:
    catalog = load_external_catalog(config, LOGGER, bundled)
    mock_invoker.services.external_generation = ExternalGenerationService(
        catalog.build_providers(config, LOGGER), LOGGER, catalog=catalog
    )
    model_manager = MagicMock()
    model_manager.store.search_by_attr.return_value = []
    mock_invoker.services.model_manager = model_manager
    mock_invoker.services.logger = LOGGER
    monkeypatch.setattr("invokeai.app.api.routers.app_info.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr("invokeai.app.api.auth_dependencies.ApiDependencies", MockApiDependencies(mock_invoker))
    return mock_invoker


def _queued(invoker: Invoker) -> list[str]:
    return [call.args[0] for call in invoker.services.model_manager.install.heuristic_import.call_args_list]


def test_the_key_cards_are_the_providers_of_the_catalog(client: TestClient, invoker: Invoker) -> None:
    payload = client.get("/api/v1/app/external_providers/config").json()

    assert sorted(payload, key=lambda item: item["provider_id"]) == [
        {
            "provider_id": "alpha",
            "name": "Alpha",
            "description": "About alpha.",
            "requires_api_key": True,
            "api_key_configured": False,
            "base_url": None,
            "base_url_error": None,
            "default_base_url": "https://api.example.test",
        },
        {
            "provider_id": "local",
            "name": "Local",
            "description": "About local.",
            "requires_api_key": False,
            "api_key_configured": False,
            "base_url": None,
            "base_url_error": None,
            "default_base_url": "https://api.example.test",
        },
    ]


def test_a_key_can_be_set_for_any_provider_of_the_catalog_and_queues_its_models(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig
) -> None:
    response = client.post("/api/v1/app/external_providers/config/alpha", json={"api_key": " alpha-key "})

    assert response.status_code == 200
    assert response.json()["api_key_configured"] is True
    assert yaml.safe_load((config.api_keys_file_path).read_text()) == {
        "external_providers": {"alpha": {"api_key": "alpha-key", "base_url": None}}
    }
    assert sorted(_queued(invoker)) == ["external://alpha/a1", "external://alpha/a2"]
    statuses = {
        item["provider_id"]: item["configured"] for item in client.get("/api/v1/app/external_providers/status").json()
    }
    assert statuses == {"alpha": True, "local": True}
    assert "alpha-key" not in response.text


def test_models_the_admin_deleted_on_purpose_are_not_queued_when_the_key_is_set(
    client: TestClient, invoker: Invoker
) -> None:
    invoker.services.external_generation.dismissals.add({"external://alpha/a1"})

    client.post("/api/v1/app/external_providers/config/alpha", json={"api_key": "k"})

    assert _queued(invoker) == ["external://alpha/a2"]


def test_a_provider_that_is_not_in_the_catalog_is_not_found(client: TestClient, invoker: Invoker) -> None:
    assert client.post("/api/v1/app/external_providers/config/nobody", json={"api_key": "k"}).status_code == 404
    assert client.delete("/api/v1/app/external_providers/config/nobody").status_code == 404


def test_a_provider_that_needs_no_key_takes_no_key_but_a_base_url(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig
) -> None:
    refused = client.post("/api/v1/app/external_providers/config/local", json={"api_key": "k"})
    accepted = client.post("/api/v1/app/external_providers/config/local", json={"base_url": "http://localhost:11434"})

    assert refused.status_code == 400
    assert "needs no API key" in refused.json()["detail"]
    assert accepted.status_code == 200 and accepted.json()["base_url"] == "http://localhost:11434"
    assert yaml.safe_load(config.api_keys_file_path.read_text()) == {
        "external_providers": {"local": {"api_key": None, "base_url": "http://localhost:11434"}}
    }


def test_resetting_a_provider_that_needs_no_key_keeps_its_models(client: TestClient, invoker: Invoker) -> None:
    assert client.delete("/api/v1/app/external_providers/config/local").status_code == 200

    invoker.services.model_manager.store.search_by_attr.assert_not_called()


@pytest.mark.parametrize(
    "base_url", ["http://api.example.test", "https://u:p@api.example.test", "https://x.test/?k=1", "nope"]
)
def test_a_base_url_that_is_not_allowed_is_refused_with_the_reason_and_nothing_is_saved(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, base_url: str
) -> None:
    response = client.post("/api/v1/app/external_providers/config/alpha", json={"api_key": "k", "base_url": base_url})

    assert response.status_code == 400
    assert response.json()["detail"]
    assert not config.api_keys_file_path.exists()
    assert ApiDependencies is not None and _queued(invoker) == []


def test_the_runtime_config_masks_the_keys_of_every_provider(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig
) -> None:
    config.external_providers = {
        "alpha": ExternalProviderCredentials(api_key="alpha-secret", base_url="https://x.test"),
        "other": ExternalProviderCredentials(base_url="https://y.test"),
    }
    config.external_gemini_api_key = "gemini-secret"

    response = client.get("/api/v1/app/runtime_config")

    assert response.status_code == 200
    assert "alpha-secret" not in response.text and "gemini-secret" not in response.text
    providers = response.json()["config"]["external_providers"]
    assert providers["alpha"] == {"api_key": app_info.REDACTED_SECRET, "base_url": "https://x.test"}
    assert providers["other"] == {"api_key": None, "base_url": "https://y.test"}
    assert config.external_providers["alpha"].api_key == "alpha-secret"


def test_the_catalog_status_lists_files_errors_and_models(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path
) -> None:
    folder = config.external_models_path
    (bundled / "third.json").write_text(_provider_file("third"), encoding="utf-8")
    load_external_catalog(config, LOGGER, bundled)
    (folder / "third.json").unlink()
    (folder / "local.json").write_text(_provider_file("local", ("l1", "l2"), auth="none"), encoding="utf-8")
    (folder / "alpha-meine.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider_id": "alpha",
                "models": [
                    {
                        "provider_model_id": "a1",
                        "name": "Mine",
                        "description": "d",
                        "capabilities": {"modes": ["txt2img"]},
                    },
                    {"provider_model_id": "broken", "name": "Broken"},
                    {"provider_model_id": "future", "name": "Future", "min_invoke_version": "99.0.0"},
                ],
            }
        ),
        encoding="utf-8",
    )
    catalog = load_external_catalog(config, LOGGER, bundled)
    invoker.services.external_generation.reload(catalog, {})

    payload = client.get("/api/v1/app/external_models/catalog").json()

    files = {item["name"]: item for item in payload["files"]}
    assert {name: (item["kind"], item["update_available"]) for name, item in files.items()} == {
        "alpha.json": ("official", False),
        "alpha-meine.json": ("user", False),
        "local.json": ("official_modified", False),
        "third.json": ("official_removed", False),
    }
    assert files["alpha.json"]["errors"] == []
    assert sorted(error["location"] for error in files["alpha-meine.json"]["errors"]) == [
        "models[1].capabilities",
        "models[1].description",
    ]
    models = {(m["provider_id"], m["provider_model_id"], m["file"]): m for m in payload["models"]}
    assert models[("alpha", "a1", "alpha.json")]["overridden_by"] == "alpha-meine.json"
    assert models[("alpha", "a1", "alpha-meine.json")]["overridden_by"] is None
    assert models[("alpha", "future", "alpha-meine.json")]["required_version"] == "99.0.0"
    assert ("alpha", "broken", "alpha-meine.json") not in models


def test_restoring_an_official_file_overwrites_the_edit_and_reloads_at_once(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path
) -> None:
    folder = config.external_models_path
    (folder / "alpha.json").write_text("{ broken", encoding="utf-8")
    invoker.services.external_generation.reload(load_external_catalog(config, LOGGER, bundled), {})
    assert "alpha" not in invoker.services.external_generation.catalog.providers
    client.post("/api/v1/app/external_providers/config/local", json={"base_url": "http://localhost:1"})

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert response.status_code == 200
    kinds = {item["name"]: (item["kind"], item["errors"]) for item in response.json()["files"]}
    assert kinds["alpha.json"] == ("official", [])
    assert (folder / "alpha.json").read_bytes() == (bundled / "alpha.json").read_bytes()
    service = invoker.services.external_generation
    assert set(service.catalog.providers) == {"alpha", "local"}
    assert set(service.get_provider_statuses()) == {"alpha", "local"}


def test_restoring_brings_back_a_deleted_official_file(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path
) -> None:
    (config.external_models_path / "local.json").unlink()

    response = client.post("/api/v1/app/external_models/catalog/files/local.json/restore")

    assert response.status_code == 200, response.text
    assert (config.external_models_path / "local.json").exists()
    assert "local" in invoker.services.external_generation.catalog.providers


@pytest.mark.parametrize("name", ["nothing.json", "alpha-meine.json"])
def test_only_files_that_invoke_ships_can_be_restored(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, name: str
) -> None:
    (config.external_models_path / "alpha-meine.json").write_text("{}", encoding="utf-8")

    response = client.post(f"/api/v1/app/external_models/catalog/files/{name}/restore")

    assert response.status_code == 404


def test_the_catalog_routes_are_for_admins(
    client: TestClient, invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(invoker.services.configuration, "multiuser", True)
    monkeypatch.setattr(
        "invokeai.app.api.auth_dependencies.verify_token",
        lambda _: TokenData(user_id="user-1", email="user@example.com", is_admin=False),
    )
    monkeypatch.setattr(
        invoker.services.users,
        "get",
        Mock(return_value=Mock(user_id="user-1", email="u@example.com", is_admin=False, is_active=True, token_epoch=0)),
    )
    headers = {"Authorization": "Bearer t"}

    assert client.get("/api/v1/app/external_models/catalog", headers=headers).status_code == 403
    assert (
        client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore", headers=headers).status_code == 403
    )


def test_a_stored_base_url_that_breaks_the_rule_is_reported_on_the_key_card_and_refused_in_generation(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig
) -> None:
    config.external_providers = {
        "alpha": ExternalProviderCredentials(api_key="k", base_url="http://user:secret@api.example.test/v1?x=1")
    }

    payload = {item["provider_id"]: item for item in client.get("/api/v1/app/external_providers/config").json()}

    assert payload["alpha"]["base_url_error"] and "secret" not in payload["alpha"]["base_url_error"]
    assert payload["local"]["base_url_error"] is None


def test_a_private_http_base_url_is_accepted_for_the_override_and_a_public_one_is_refused(
    client: TestClient, invoker: Invoker
) -> None:
    ok = client.post("/api/v1/app/external_providers/config/local", json={"base_url": "http://gpu-box.lan:8080/v1"})
    refused = client.post("/api/v1/app/external_providers/config/local", json={"base_url": "http://example.com"})

    assert ok.status_code == 200 and ok.json()["base_url_error"] is None
    assert refused.status_code == 400 and "private network" in refused.json()["detail"]


def test_a_restore_that_cannot_write_answers_409_and_reloads_nothing(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(*_: Any, **__: Any) -> None:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(app_info, "restore_official_file", locked)
    # A hand edit made since startup must wait for the next start.
    (config.external_models_path / "local.json").unlink()
    before = invoker.services.external_generation.catalog

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert response.status_code == 409
    assert "alpha.json" in response.json()["detail"] and "Access is denied" in response.json()["detail"]
    assert invoker.services.external_generation.catalog is before
    assert "local" in before.providers


def test_a_restore_while_the_folder_is_unusable_answers_with_the_folder_error(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path
) -> None:
    import shutil

    shutil.rmtree(config.external_models_path)
    config.external_models_path.write_text("a file", encoding="utf-8")
    invoker.services.external_generation.reload(load_external_catalog(config, LOGGER, bundled), {})

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert response.status_code == 409
    assert "external models folder" in response.json()["detail"] and "read-only" in response.json()["detail"]
    assert "program" not in response.json()["detail"]


def test_the_catalog_status_reports_an_unusable_folder(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path
) -> None:
    import shutil

    shutil.rmtree(config.external_models_path)
    config.external_models_path.write_text("a file", encoding="utf-8")
    invoker.services.external_generation.reload(load_external_catalog(config, LOGGER, bundled), {})

    payload = client.get("/api/v1/app/external_models/catalog").json()

    assert "read-only" in payload["folder_error"]
    assert {m["provider_id"] for m in payload["models"]} == {"alpha", "local"}
