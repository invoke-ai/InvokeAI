"""The admin routes of the external models folder and of provider credentials."""

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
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
from invokeai.app.services.external_generation import external_catalog_folder as folder_module
from invokeai.app.services.external_generation import external_catalog_online as online_module
from invokeai.app.services.external_generation.external_catalog_folder import load_external_catalog
from invokeai.app.services.external_generation.external_catalog_online import CATALOG_OPERATION_LOCK
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.invoker import Invoker
from tests.app.conftest import OnlineCatalogServer

LOGGER = logging.getLogger("test")


@pytest.fixture(autouse=True, scope="module")
def client(invokeai_root_dir: Path) -> TestClient:
    os.environ["INVOKEAI_ROOT"] = invokeai_root_dir.as_posix()
    return TestClient(app)


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


def _provider_file(provider_id: str, models: tuple[str, ...] = ("m1",), revision: int = 1, **provider: Any) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "revision": revision,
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
            "requires_base_url": False,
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
            "requires_base_url": False,
        },
    ]


@pytest.fixture
def per_customer_provider(bundled: Path) -> None:
    data = json.loads(_provider_file("tenant", ("t1",)))
    data["schema_version"] = 2
    del data["provider"]["base_url"]
    (bundled / "tenant.json").write_text(json.dumps(data), encoding="utf-8")


def test_a_provider_without_a_default_base_url_asks_the_admin_for_one(
    client: TestClient, per_customer_provider: None, invoker: Invoker, config: InvokeAIAppConfig
) -> None:
    def tenant() -> dict[str, Any]:
        payload = client.get("/api/v1/app/external_providers/config").json()
        return next(item for item in payload if item["provider_id"] == "tenant")

    assert tenant()["default_base_url"] is None
    assert tenant()["requires_base_url"] is True

    response = client.post(
        "/api/v1/app/external_providers/config/tenant", json={"base_url": "https://res.services.example"}
    )

    assert response.status_code == 200
    assert response.json()["base_url"] == "https://res.services.example"
    assert response.json()["requires_base_url"] is True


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
    invoker.services.model_manager.store.search_by_attr.return_value = [SimpleNamespace(provider_id="local", key="l")]

    assert client.delete("/api/v1/app/external_providers/config/local").status_code == 200

    invoker.services.model_manager.install.delete.assert_not_called()


def test_the_models_of_a_provider_without_a_default_follow_its_base_url(
    client: TestClient, per_customer_provider: None, invoker: Invoker
) -> None:
    url = "/api/v1/app/external_providers/config/tenant"
    invoker.services.model_manager.store.search_by_attr.return_value = [SimpleNamespace(provider_id="tenant", key="t")]

    assert client.post(url, json={"api_key": "k"}).status_code == 200
    assert _queued(invoker) == []
    invoker.services.model_manager.install.delete.reset_mock()

    assert client.post(url, json={"base_url": "https://res.services.example"}).status_code == 200
    assert _queued(invoker) == ["external://tenant/t1"]
    invoker.services.model_manager.install.delete.assert_not_called()

    assert client.post(url, json={"base_url": ""}).status_code == 200
    invoker.services.model_manager.install.delete.assert_called_once_with("t")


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
    kinds = {item["name"]: (item["kind"], item["errors"]) for item in response.json()["status"]["files"]}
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
    assert client.post("/api/v1/app/external_models/catalog/check", headers=headers).status_code == 403
    assert client.post("/api/v1/app/external_models/catalog/update", json={}, headers=headers).status_code == 403
    assert (
        client.post("/api/v1/app/external_models/catalog/files/alpha.json/remove", headers=headers).status_code == 403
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
    real = folder_module.write_atomically

    def locked(path: Path, data: bytes) -> None:
        if path.name == "alpha.json":
            raise PermissionError(13, "Access is denied")
        real(path, data)

    monkeypatch.setattr(folder_module, "write_atomically", locked)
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


# --- the online catalog ----------------------------------------------------------------------------------------------


@pytest.fixture
def online(online_catalog: OnlineCatalogServer, config: InvokeAIAppConfig) -> OnlineCatalogServer:
    config.external_models_catalog_url = online_catalog.url
    return online_catalog


def _statuses(payload: dict[str, Any]) -> dict[str, str]:
    return {item["name"]: item["status"] for item in payload["files"]}


def test_a_check_reads_the_online_index_and_the_status_keeps_it_without_the_network(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    online.add_file("alpha.json", online.doc("alpha", ("a1", "a2", "a3"), revision=2))
    online.add_file("beta.json", online.doc("beta"))
    assert client.get("/api/v1/app/external_models/catalog").json()["online_checked_at"] is None

    response = client.post("/api/v1/app/external_models/catalog/check")
    online.close()
    later = client.get("/api/v1/app/external_models/catalog").json()

    assert response.status_code == 200 and response.json() == later
    assert later["online_error"] is None and later["online_checked_at"] is not None
    assert _statuses(later) == {
        "alpha.json": "update_available",
        "beta.json": "new",
        "local.json": "current",
    }
    alpha = next(item for item in later["files"] if item["name"] == "alpha.json")
    assert (alpha["kind"], alpha["local_revision"], alpha["online_revision"], alpha["update_available"]) == (
        "official",
        1,
        2,
        True,
    )
    beta = next(item for item in later["files"] if item["name"] == "beta.json")
    assert (beta["kind"], beta["local_revision"], beta["online_revision"]) == ("online", None, 1)


def test_a_check_that_fails_is_an_answer_with_the_error_not_an_http_error(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    online.serve("/index.json", b"nope", 503)

    response = client.post("/api/v1/app/external_models/catalog/check")

    assert response.status_code == 200
    assert "HTTP 503" in response.json()["online_error"] and response.json()["online_checked_at"] is None


def test_an_update_applies_the_files_reloads_the_catalog_and_queues_the_new_models_of_configured_providers(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    client.post("/api/v1/app/external_providers/config/alpha", json={"api_key": "k"})
    invoker.services.model_manager.install.heuristic_import.reset_mock()
    invoker.services.external_generation.dismissals.add({"external://alpha/a4"})
    online.add_file("alpha.json", online.doc("alpha", ("a1", "a2", "a3", "a4"), revision=2))
    client.post("/api/v1/app/external_models/catalog/check")
    before = invoker.services.external_generation.catalog
    assert before.get_model("alpha", "a3") is None

    response = client.post("/api/v1/app/external_models/catalog/update", json={})

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["results"] == [
        {"name": "alpha.json", "outcome": "updated", "message": "revision 2", "revision": 2, "replaced_revision": None}
    ]
    assert _statuses(payload["status"])["alpha.json"] == "current"
    after = invoker.services.external_generation.catalog
    assert after is not before and after.get_model("alpha", "a3") is not None
    # a4 is a model the admin deleted on purpose: not queued again. a3 is new.
    assert "external://alpha/a3" in _queued(invoker) and "external://alpha/a4" not in _queued(invoker)


def test_an_update_without_a_check_is_refused(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    response = client.post("/api/v1/app/external_models/catalog/update", json={"files": ["gamma.json"]})

    assert response.status_code == 409 and "Check" in response.json()["detail"]


def test_an_invalid_file_is_reported_and_neither_blocks_the_others_nor_reloads_for_nothing(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    online.add_file("alpha.json", online.doc("alpha2", revision=2))  # another provider than the file had
    client.post("/api/v1/app/external_models/catalog/check")
    before = invoker.services.external_generation.catalog

    payload = client.post("/api/v1/app/external_models/catalog/update", json={"files": ["alpha.json"]}).json()

    assert [(r["name"], r["outcome"]) for r in payload["results"]] == [("alpha.json", "failed")]
    assert invoker.services.external_generation.catalog is before
    assert json.loads((config.external_models_path / "alpha.json").read_text(encoding="utf-8"))["revision"] == 1


def test_an_edited_file_is_only_overwritten_when_the_request_says_so(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    (config.external_models_path / "alpha.json").write_text(_provider_file("alpha", ("a1",)), encoding="utf-8")
    online.add_file("alpha.json", online.doc("alpha", ("a1", "a2"), revision=2))
    client.post("/api/v1/app/external_models/catalog/check")

    first = client.post("/api/v1/app/external_models/catalog/update", json={"files": ["alpha.json"]}).json()
    second = client.post(
        "/api/v1/app/external_models/catalog/update",
        json={"files": ["alpha.json"], "overwrite_modified": ["alpha.json"]},
    ).json()

    assert first["results"][0]["outcome"] == "skipped"
    assert second["results"][0]["outcome"] == "updated"
    assert _statuses(second["status"])["alpha.json"] == "current"


def test_a_new_file_is_added_by_name_and_removed_when_the_catalog_drops_it(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    online.add_file("gamma.json", online.doc("gamma"))
    client.post("/api/v1/app/external_models/catalog/check")

    added = client.post("/api/v1/app/external_models/catalog/update", json={"files": ["gamma.json"]}).json()
    assert added["results"][0]["outcome"] == "added"
    assert "gamma" in invoker.services.external_generation.catalog.providers
    assert any(item["provider_id"] == "gamma" for item in client.get("/api/v1/app/external_providers/config").json())

    # Still listed: not removable.
    assert client.post("/api/v1/app/external_models/catalog/files/gamma.json/remove").status_code == 409
    online.drop_file("gamma.json")
    client.post("/api/v1/app/external_models/catalog/check")
    assert _statuses(client.get("/api/v1/app/external_models/catalog").json())["gamma.json"] == "removed_online"

    removed = client.post("/api/v1/app/external_models/catalog/files/gamma.json/remove")

    assert removed.status_code == 200 and "gamma.json" not in _statuses(removed.json())
    assert not (config.external_models_path / "gamma.json").exists()
    assert "gamma" not in invoker.services.external_generation.catalog.providers


def test_only_files_from_the_online_catalog_can_be_removed_and_only_after_a_check(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    assert client.post("/api/v1/app/external_models/catalog/files/gamma.json/remove").status_code == 409
    online.publish_index()
    client.post("/api/v1/app/external_models/catalog/check")

    for name in ("alpha.json", "nothing.json"):
        assert client.post(f"/api/v1/app/external_models/catalog/files/{name}/remove").status_code == 404
    assert "alpha" in invoker.services.external_generation.catalog.providers


def test_a_second_catalog_operation_is_refused_while_one_runs_but_a_check_is_not(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    online.add_file("alpha.json", online.doc("alpha", ("a1", "a2", "a3"), revision=2))
    client.post("/api/v1/app/external_models/catalog/check")
    before = invoker.services.external_generation.catalog

    with CATALOG_OPERATION_LOCK:
        answers = [
            client.post("/api/v1/app/external_models/catalog/update", json={}),
            client.post("/api/v1/app/external_models/catalog/files/gamma.json/remove"),
            client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore"),
        ]
        check = client.post("/api/v1/app/external_models/catalog/check")

    assert [answer.status_code for answer in answers] == [409] * 3
    assert all("running" in answer.json()["detail"] for answer in answers)
    assert check.status_code == 200 and check.json()["online_checked_at"] is not None
    assert invoker.services.external_generation.catalog is before
    # The lock is released again, also after a request that failed.
    assert client.post("/api/v1/app/external_models/catalog/update", json={}).status_code == 200
    assert not CATALOG_OPERATION_LOCK.locked()


def test_the_lock_is_released_when_an_operation_raises(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    response = client.post("/api/v1/app/external_models/catalog/update", json={"files": ["gamma.json"]})

    assert response.status_code == 409  # no check yet
    assert not CATALOG_OPERATION_LOCK.locked()


def test_an_update_the_new_invoke_ships_is_applied_without_a_check_and_the_status_says_where_it_comes_from(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig, bundled: Path
) -> None:
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("a1", "a2", "a3"), revision=2), encoding="utf-8")
    (config.external_models_path / "local.json").write_text(
        _provider_file("local", ("l1", "l2"), auth="none"), encoding="utf-8"
    )  # edited
    before = client.get("/api/v1/app/external_models/catalog").json()
    rows = {item["name"]: (item["status"], item["update_source"]) for item in before["files"]}
    assert rows == {"alpha.json": ("update_available", "bundled"), "local.json": ("modified", None)}

    response = client.post("/api/v1/app/external_models/catalog/update", json={})

    assert response.status_code == 200, response.text
    assert [(r["name"], r["outcome"]) for r in response.json()["results"]] == [("alpha.json", "updated")]
    assert invoker.services.external_generation.catalog.get_model("alpha", "a3") is not None
    assert online.requests == []


def test_a_failed_check_reports_when_it_ran_and_when_the_last_one_succeeded(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    online.add_file("alpha.json", online.doc("alpha", revision=2))
    good = client.post("/api/v1/app/external_models/catalog/check").json()
    online.serve("/index.json", b"x", 503)

    failed = client.post("/api/v1/app/external_models/catalog/check").json()

    assert failed["online_checked_at"] == good["online_checked_at"]
    assert failed["online_attempted_at"] > good["online_attempted_at"] and "HTTP 503" in failed["online_error"]
    assert _statuses(failed)["alpha.json"] == "update_available"  # the last good index is kept


def test_a_catalog_that_serves_nonsense_is_an_error_of_the_check_never_a_500(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    online.serve("/index.json", b"[" * 200_000 + b"]" * 200_000)

    response = client.post("/api/v1/app/external_models/catalog/check")

    assert response.status_code == 200 and "not valid JSON" in response.json()["online_error"]


def test_a_bad_index_entry_is_listed_with_its_reason_and_the_other_files_work(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    online.add_file("alpha.json", online.doc("alpha", revision=2))
    online.add_file("gamma.json", online.doc("gamma"), min_invoke_version="latest")

    payload = client.post("/api/v1/app/external_models/catalog/check").json()

    files = {item["name"]: item for item in payload["files"]}
    assert (files["alpha.json"]["status"], files["gamma.json"]["status"]) == ("update_available", "broken")
    assert files["gamma.json"]["errors"][0]["location"] == "index.json"
    assert "min_invoke_version" in files["gamma.json"]["errors"][0]["message"]


def test_a_new_file_is_refused_when_its_provider_has_a_stored_key(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    config.external_providers = {"acme": ExternalProviderCredentials(api_key="k")}
    online.add_file("acme.json", online.doc("acme"))
    client.post("/api/v1/app/external_models/catalog/check")

    payload = client.post("/api/v1/app/external_models/catalog/update", json={"files": ["acme.json"]}).json()

    assert payload["results"][0]["outcome"] == "failed" and "stored" in payload["results"][0]["message"]
    assert not (config.external_models_path / "acme.json").exists()


def test_the_catalog_is_reloaded_even_when_an_update_fails_half_way(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig, bundled: Path
) -> None:
    def writes_then_fails(*_: Any, **__: Any) -> None:
        (bundled / "alpha.json").write_text(_provider_file("alpha", ("a1", "a2", "a3"), revision=2), encoding="utf-8")
        (config.external_models_path / "alpha.json").write_bytes((bundled / "alpha.json").read_bytes())
        raise RuntimeError("boom")

    before = invoker.services.external_generation.catalog
    online.add_file("alpha.json", online.doc("alpha", revision=2))
    client.post("/api/v1/app/external_models/catalog/check")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app_info, "apply_catalog_updates", writes_then_fails)
        with pytest.raises(RuntimeError):
            client.post("/api/v1/app/external_models/catalog/update", json={})

    assert invoker.services.external_generation.catalog is not before
    assert invoker.services.external_generation.catalog.get_model("alpha", "a3") is not None
    assert not CATALOG_OPERATION_LOCK.locked()


def test_a_bad_index_entry_of_a_file_in_the_folder_shows_its_reason_and_is_not_current(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    online.add_file("alpha.json", online.doc("alpha", revision=2), min_invoke_version="latest")

    payload = client.post("/api/v1/app/external_models/catalog/check").json()

    alpha = next(item for item in payload["files"] if item["name"] == "alpha.json")
    assert (alpha["status"], alpha["online_revision"], alpha["update_available"]) == ("broken", None, False)
    assert [e["location"] for e in alpha["errors"]] == ["index.json"]
    assert payload["online_error"].startswith("1 index entry refused: alpha.json (min_invoke_version: ")
    assert payload["online_checked_at"] is not None  # the check itself succeeded


# --- restore and remove follow the update rules, and say what happened ------------------------------------------------


def _updated_online_then_deleted(client: TestClient, online: OnlineCatalogServer, config: InvokeAIAppConfig) -> None:
    online.add_file("alpha.json", online.doc("alpha", ("a1", "a2", "online"), revision=2))
    client.post("/api/v1/app/external_models/catalog/check")
    assert client.post("/api/v1/app/external_models/catalog/update", json={}).status_code == 200
    (config.external_models_path / "alpha.json").unlink()


def test_restoring_a_deleted_file_brings_back_the_online_revision_it_was_at_not_an_older_shipped_one(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    _updated_online_then_deleted(client, online, config)

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert response.status_code == 200, response.text
    restored = json.loads((config.external_models_path / "alpha.json").read_text(encoding="utf-8"))
    assert restored["revision"] == 2
    assert invoker.services.external_generation.catalog.get_model("alpha", "online") is not None


def test_restoring_is_refused_with_the_advice_to_check_when_only_an_older_shipped_file_is_at_hand(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    _updated_online_then_deleted(client, online, config)
    (config.external_models_path / ".invoke-online-index.json").unlink()
    before = invoker.services.external_generation.catalog

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert response.status_code == 409 and "online catalog" in response.json()["detail"]
    assert not (config.external_models_path / "alpha.json").exists()
    assert invoker.services.external_generation.catalog is before


def test_restoring_works_offline_when_the_shipped_file_is_as_new_as_the_one_that_was_installed(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig, bundled: Path
) -> None:
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("a1", "a2", "a3"), revision=2), encoding="utf-8")
    assert client.post("/api/v1/app/external_models/catalog/update", json={}).status_code == 200
    (config.external_models_path / "alpha.json").unlink()
    online.close()

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert response.status_code == 200, response.text
    assert invoker.services.external_generation.catalog.get_model("alpha", "a3") is not None


def _fail_manifest_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(*_: Any) -> None:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(folder_module, "_write_manifest", locked)


def test_a_restore_whose_manifest_cannot_be_written_still_reports_the_restored_file_and_reloads(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (config.external_models_path / "alpha.json").write_text("{ broken", encoding="utf-8")
    invoker.services.external_generation.reload(load_external_catalog(config, LOGGER, bundled), {})
    assert "alpha" not in invoker.services.external_generation.catalog.providers
    _fail_manifest_writes(monkeypatch)

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert response.status_code == 200, response.text
    assert (config.external_models_path / "alpha.json").read_bytes() == (bundled / "alpha.json").read_bytes()
    assert "alpha" in invoker.services.external_generation.catalog.providers


def test_a_removal_whose_manifest_cannot_be_written_changes_nothing_and_says_so(
    client: TestClient,
    invoker: Invoker,
    online: OnlineCatalogServer,
    config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    online.add_file("gamma.json", online.doc("gamma"))
    client.post("/api/v1/app/external_models/catalog/check")
    client.post("/api/v1/app/external_models/catalog/update", json={"files": ["gamma.json"]})
    online.drop_file("gamma.json")
    client.post("/api/v1/app/external_models/catalog/check")
    before = invoker.services.external_generation.catalog
    _fail_manifest_writes(monkeypatch)

    response = client.post("/api/v1/app/external_models/catalog/files/gamma.json/remove")

    assert response.status_code == 409
    assert "Could not remove" in response.json()["detail"] and "Access is denied" in response.json()["detail"]
    assert (config.external_models_path / "gamma.json").is_file()
    assert invoker.services.external_generation.catalog is before and "gamma" in before.providers


def test_a_check_answers_with_its_result_when_the_folder_cannot_store_it(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read_only(*_: Any) -> None:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(online_module, "write_online_cache", read_only)
    online.add_file("alpha.json", online.doc("alpha", revision=2))

    response = client.post("/api/v1/app/external_models/catalog/check")

    payload = response.json()
    assert response.status_code == 200 and payload["online_checked_at"] is not None and payload["online_error"] is None
    assert _statuses(payload)["alpha.json"] == "update_available"


def test_a_failed_check_on_a_read_only_folder_still_reports_its_error(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        online_module, "write_online_cache", lambda *_: (_ for _ in ()).throw(PermissionError(13, "no"))
    )
    online.serve("/index.json", b"nope", 503)

    payload = client.post("/api/v1/app/external_models/catalog/check").json()

    assert "HTTP 503" in payload["online_error"] and payload["online_attempted_at"] is not None


def test_the_status_names_the_revision_each_action_installs(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer
) -> None:
    online.add_file("alpha.json", online.doc("alpha", revision=2))
    online.add_file("beta.json", online.doc("beta"))

    files = {f["name"]: f for f in client.post("/api/v1/app/external_models/catalog/check").json()["files"]}

    assert (files["alpha.json"]["local_revision"], files["alpha.json"]["update_revision"]) == (1, 2)
    assert files["beta.json"]["update_revision"] == 1  # a new file
    assert files["local.json"]["update_revision"] is None


def test_an_update_and_a_restore_stop_before_any_write_when_the_manifest_cannot_be_read(
    client: TestClient, invoker: Invoker, config: InvokeAIAppConfig, bundled: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("a1", "a2", "a3"), revision=2), encoding="utf-8")
    manifest = config.external_models_path / folder_module.MANIFEST_NAME
    before = manifest.read_bytes()
    real = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **k: (_ for _ in ()).throw(PermissionError(13, "Access is denied"))
        if self.name == folder_module.MANIFEST_NAME
        else real(self, *a, **k),
    )

    update = client.post("/api/v1/app/external_models/catalog/update", json={})
    restore = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert update.status_code == 409 and restore.status_code == 409
    assert "cannot read .invoke-manifest.json" in update.json()["detail"]
    assert "cannot read .invoke-manifest.json" in restore.json()["detail"]
    assert manifest.read_bytes() == before
    assert json.loads((config.external_models_path / "alpha.json").read_text(encoding="utf-8"))["revision"] == 1


# --- an older shipped file replaces the installed revision only on an explicit opt-in ---------------------------------------------


def _online_revision_needs_a_newer_invoke(online: OnlineCatalogServer, client: TestClient) -> None:
    online.add_file("alpha.json", online.doc("alpha", ("a1", "a2", "newer"), revision=3), min_invoke_version="99.0.0")
    assert client.post("/api/v1/app/external_models/catalog/check").status_code == 200


def test_a_restore_that_would_install_an_older_revision_is_refused_with_both_revisions_and_needs_the_opt_in(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    _updated_online_then_deleted(client, online, config)
    _online_revision_needs_a_newer_invoke(online, client)
    before = invoker.services.external_generation.catalog
    listed = next(
        f for f in client.get("/api/v1/app/external_models/catalog").json()["files"] if f["name"] == "alpha.json"
    )

    refused = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    assert (listed["status"], listed["restore_revision"], listed["installed_revision"]) == ("removed", 1, 2)
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert (detail["code"], detail["installed_revision"], detail["available_revision"]) == ("older_revision_only", 2, 1)
    assert not (config.external_models_path / "alpha.json").exists()
    assert invoker.services.external_generation.catalog is before

    restored = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore?allow_older=true")

    assert restored.status_code == 200, restored.text
    [outcome] = restored.json()["results"]
    assert (outcome["outcome"], outcome["revision"], outcome["replaced_revision"]) == ("added", 1, 2)
    assert json.loads((config.external_models_path / "alpha.json").read_text(encoding="utf-8"))["revision"] == 1
    assert invoker.services.external_generation.catalog.get_model("alpha", "online") is None


def test_an_edited_file_whose_only_update_needs_a_newer_invoke_is_restored_through_the_opt_in(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    _updated_online_then_deleted(client, online, config)
    (config.external_models_path / "alpha.json").write_text(
        _provider_file("alpha", ("mine",), revision=2), encoding="utf-8"
    )
    _online_revision_needs_a_newer_invoke(online, client)

    refused = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")
    restored = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore?allow_older=true")

    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "older_revision_only"
    assert restored.status_code == 200, restored.text
    assert restored.json()["results"][0]["replaced_revision"] == 2
    assert json.loads((config.external_models_path / "alpha.json").read_text(encoding="utf-8"))["revision"] == 1


def test_a_restore_returns_the_outcome_of_its_file_and_names_no_older_revision_when_none_was_installed(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    _updated_online_then_deleted(client, online, config)

    response = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")

    [outcome] = response.json()["results"]
    assert (outcome["name"], outcome["outcome"], outcome["revision"], outcome["replaced_revision"]) == (
        "alpha.json",
        "added",
        2,
        None,
    )


def test_a_restore_whose_newer_online_file_cannot_be_used_gets_the_structured_refusal_and_then_the_opt_in(
    client: TestClient, invoker: Invoker, online: OnlineCatalogServer, config: InvokeAIAppConfig
) -> None:
    _updated_online_then_deleted(client, online, config)
    online.add_file("alpha.json", online.doc("alpha", ("a1", "a2", "three"), revision=3))
    client.post("/api/v1/app/external_models/catalog/check")
    online.serve("/providers/alpha.json", b'{"other": true}')  # the catalog changed since the check

    refused = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore")
    restored = client.post("/api/v1/app/external_models/catalog/files/alpha.json/restore?allow_older=true")

    detail = refused.json()["detail"]
    assert refused.status_code == 409 and (detail["code"], detail["installed_revision"]) == ("older_revision_only", 2)
    assert "could not be used" in detail["message"]
    assert restored.status_code == 200 and restored.json()["results"][0]["replaced_revision"] == 2
