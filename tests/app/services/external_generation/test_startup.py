import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.external_generation.startup import sync_configured_external_starter_models
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from tests.fixtures.external_catalog import CATALOG


def _build_installed_model(source: str) -> ExternalApiModelConfig:
    provider_id, provider_model_id = source.removeprefix("external://").split("/", 1)
    return ExternalApiModelConfig(
        key=f"{provider_id}-{provider_model_id}",
        name=provider_model_id,
        source=source,
        provider_id=provider_id,
        provider_model_id=provider_model_id,
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )


def test_sync_configured_external_starter_models_queues_missing_models_for_configured_providers() -> None:
    model_manager = MagicMock()
    model_manager.store.search_by_attr.return_value = [
        _build_installed_model("external://openai/gpt-image-1"),
    ]
    logger = MagicMock()

    queued_sources = sync_configured_external_starter_models(
        catalog=CATALOG,
        configured_provider_ids={"gemini", "openai"},
        model_manager=model_manager,
        logger=logger,
        dismissed=set(),
    )

    assert "external://openai/gpt-image-1" not in queued_sources
    assert "external://gemini/gemini-2.5-flash-image" in queued_sources
    assert "external://gemini/gemini-3.1-flash-image-preview" in queued_sources
    assert "external://gemini/gemini-3-pro-image-preview" in queued_sources

    install_calls = [call.args[0] for call in model_manager.install.heuristic_import.call_args_list]
    assert "external://openai/gpt-image-1" not in install_calls
    assert "external://gemini/gemini-2.5-flash-image" in install_calls
    assert "external://gemini/gemini-3.1-flash-image-preview" in install_calls
    assert "external://gemini/gemini-3-pro-image-preview" in install_calls


def test_sync_configured_external_starter_models_skips_when_no_provider_is_configured() -> None:
    model_manager = MagicMock()
    logger = MagicMock()

    queued_sources = sync_configured_external_starter_models(
        catalog=CATALOG,
        configured_provider_ids=set(),
        model_manager=model_manager,
        logger=logger,
        dismissed=set(),
    )

    assert queued_sources == []
    model_manager.store.search_by_attr.assert_not_called()
    model_manager.install.heuristic_import.assert_not_called()


def test_sync_queues_the_usable_models_of_the_catalog_it_is_given(tmp_path: Path) -> None:
    models = [
        {"provider_model_id": "usable", "name": "Usable", "description": "d", "capabilities": {"modes": ["txt2img"]}},
        {"provider_model_id": "future", "name": "Future", "min_invoke_version": "99.0.0"},
        {"provider_model_id": "broken", "name": "Broken", "description": "d", "capabilities": {"modes": ["nope"]}},
    ]
    (tmp_path / "openai.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": {"id": "openai", "name": "OpenAI", "protocol": "openai_images", "base_url": "https://x"},
                "models": models,
            }
        )
    )
    catalog = ExternalCatalog.load(tmp_path, logging.getLogger("test"), "7.1.0")
    model_manager = MagicMock()
    model_manager.store.search_by_attr.return_value = []

    queued_sources = sync_configured_external_starter_models(
        catalog=catalog,
        configured_provider_ids={"openai", "gemini"},
        model_manager=model_manager,
        logger=MagicMock(),
        dismissed=set(),
    )

    assert queued_sources == ["external://openai/usable"]


def test_sync_skips_models_the_admin_deleted_on_purpose() -> None:
    model_manager = MagicMock()
    model_manager.store.search_by_attr.return_value = []

    queued_sources = sync_configured_external_starter_models(
        catalog=CATALOG,
        configured_provider_ids={"gemini"},
        model_manager=model_manager,
        logger=MagicMock(),
        dismissed={"external://gemini/gemini-2.5-flash-image"},
    )

    assert "external://gemini/gemini-2.5-flash-image" not in queued_sources
    assert "external://gemini/gemini-3-pro-image-preview" in queued_sources


def test_sync_treats_a_record_with_the_same_ids_as_installed_whatever_its_source() -> None:
    aliased = _build_installed_model("external://openai/my-alias").model_copy(
        update={"provider_id": "openai", "provider_model_id": "gpt-image-1"}
    )
    model_manager = MagicMock()
    model_manager.store.search_by_attr.return_value = [aliased]

    queued_sources = sync_configured_external_starter_models(
        catalog=CATALOG,
        configured_provider_ids={"openai"},
        model_manager=model_manager,
        logger=MagicMock(),
        dismissed=set(),
    )

    assert "external://openai/gpt-image-1" not in queued_sources
    assert "external://openai/gpt-image-2" in queued_sources
