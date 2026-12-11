"""The bundled external model catalog, and providers built from it the way the app builds them."""

import json
import logging
import tempfile
from logging import Logger
from pathlib import Path

from pydantic import BaseModel

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog import BUNDLED_CATALOG_DIR, ExternalCatalog
from invokeai.app.services.external_generation.protocols import ExternalProtocol
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelOption
from invokeai.backend.model_manager.starter_models import StarterModel

CATALOG = ExternalCatalog.load(BUNDLED_CATALOG_DIR, logging.getLogger("test"))
CATALOG_STARTERS: list[StarterModel] = CATALOG.starter_models()


def build_provider(provider_id: str, config: InvokeAIAppConfig, logger: Logger) -> ExternalProtocol:
    provider = CATALOG.build_providers(config, logger)[provider_id]
    assert isinstance(provider, ExternalProtocol)
    return provider


def catalog_profile(provider_id: str, provider_model_id: str) -> BaseModel | None:
    """The protocol profile the service attaches to a request for this model."""
    entry = CATALOG.get_model(provider_id, provider_model_id)
    return entry.profile if entry is not None else None


def catalog_options(provider_id: str, provider_model_id: str) -> tuple[ExternalModelOption, ...]:
    """The options the service attaches to a request for this model."""
    entry = CATALOG.get_model(provider_id, provider_model_id)
    return entry.options if entry is not None else ()


def catalog_starter(source: str) -> StarterModel:
    return next(starter for starter in CATALOG_STARTERS if starter.source == source)


def catalog_for(model: ExternalApiModelConfig) -> ExternalCatalog:
    """A catalog whose only entry defines `model`: same provider and model IDs, its capabilities and default settings.
    The bundled catalog's options and protocol profile for the same IDs, if it has them, are kept."""
    entry = {
        "provider_model_id": model.provider_model_id,
        "name": model.name,
        "description": "test model",
        "capabilities": model.capabilities.model_dump(mode="json", exclude_defaults=True),
    }
    if model.default_settings is not None:
        entry["default_settings"] = model.default_settings.model_dump(mode="json", exclude_none=True)
    bundled = CATALOG.get_model(model.provider_id, model.provider_model_id)
    if bundled is not None:
        entry["options"] = [option.model_dump(mode="json", exclude_none=True) for option in bundled.options]
        if bundled.profile is not None:
            entry["protocol_profile"] = bundled.profile.model_dump(mode="json")
    bundled_provider = CATALOG.providers.get(model.provider_id)
    document = {
        "schema_version": 1,
        "provider": {
            "id": model.provider_id,
            "name": model.provider_id,
            "protocol": bundled_provider.protocol if bundled_provider else "openai_images",
            "base_url": "https://api.example.test",
        },
        "models": [entry],
    }
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / f"{model.provider_id}.json").write_text(json.dumps(document), encoding="utf-8")
        return ExternalCatalog.load(Path(directory), logging.getLogger("test"))
