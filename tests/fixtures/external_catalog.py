"""The bundled external model catalog, and providers built from it the way the app builds them."""

import logging
from logging import Logger

from pydantic import BaseModel

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.external_generation.protocols import ExternalProtocol
from invokeai.backend.model_manager.configs.external_api import ExternalModelOption
from invokeai.backend.model_manager.starter_models import StarterModel

CATALOG = ExternalCatalog.load_bundled(logging.getLogger("test"))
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
