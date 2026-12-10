from collections.abc import Set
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
    dismissed: Set[str],
) -> list[str]:
    """Queue the catalog's models that are not installed yet, for configured providers.

    A model counts as installed when a record has its provider and model IDs, or its source: the same entry by either
    reading. Sources in `dismissed` are models the admin deleted on purpose; they are not queued again.
    """

    if not configured_provider_ids:
        return []

    installed = [
        model
        for model in model_manager.store.search_by_attr(
            base_model=BaseModelType.External,
            model_type=ModelType.ExternalImageGenerator,
        )
        if isinstance(model, ExternalApiModelConfig)
    ]
    installed_sources = {model.source for model in installed if model.source}
    installed_ids = {(model.provider_id, model.provider_model_id) for model in installed}

    queued_sources: list[str] = []
    for model in catalog.models:
        if model.provider_id not in configured_provider_ids:
            continue
        starter_model = model.to_starter_model()

        if starter_model.source in installed_sources or (model.provider_id, model.provider_model_id) in installed_ids:
            continue
        if starter_model.source in dismissed:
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
