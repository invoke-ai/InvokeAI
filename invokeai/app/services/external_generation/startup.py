from logging import Logger
from typing import TYPE_CHECKING

from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.model_records.model_records_base import ModelRecordChanges
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType

if TYPE_CHECKING:
    from invokeai.app.services.model_manager.model_manager_base import ModelManagerServiceBase


def sync_configured_external_starter_models(
    catalog: ExternalCatalog,
    configured_provider_ids: set[str],
    model_manager: "ModelManagerServiceBase",
    logger: Logger,
) -> list[str]:
    """Queue the catalog's models that are not installed yet, for configured providers."""

    if not configured_provider_ids:
        return []

    installed_sources = {
        model.source
        for model in model_manager.store.search_by_attr(
            base_model=BaseModelType.External,
            model_type=ModelType.ExternalImageGenerator,
        )
        if isinstance(model, ExternalApiModelConfig) and model.source
    }

    queued_sources: list[str] = []
    for model in catalog.models:
        if model.provider_id not in configured_provider_ids:
            continue
        starter_model = model.to_starter_model()

        if starter_model.source in installed_sources:
            continue

        model_manager.install.heuristic_import(
            starter_model.source,
            config=ModelRecordChanges(
                name=starter_model.name,
                base=starter_model.base,
                type=starter_model.type,
                description=starter_model.description,
                format=starter_model.format,
                capabilities=starter_model.capabilities,
                default_settings=starter_model.default_settings,
            ),
        )
        queued_sources.append(starter_model.source)
        logger.info("Queued external starter model sync for %s", starter_model.source)

    return queued_sources
