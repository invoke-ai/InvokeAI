import re
from enum import Enum
from importlib.metadata import distributions
from threading import Lock
from typing import Any, Literal, Union

import torch
from fastapi import Body, HTTPException, Path
from fastapi.routing import APIRouter
from pydantic import BaseModel, Field, field_validator, model_validator

from invokeai.app.api.auth_dependencies import AdminUserOrDefault, CurrentUserOrDefault
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.config.config_default import (
    EXTERNAL_PROVIDER_CONFIG_FIELDS,
    IMAGE_SUBFOLDER_STRATEGY,
    DefaultInvokeAIAppConfig,
    InvokeAIAppConfig,
    get_config,
    load_and_migrate_config,
)
from invokeai.app.services.external_generation.credentials import (
    CONFIG_FILES_LOCK,
    UNCHANGED,
    base_url_problem,
    get_credentials,
    save_credentials,
)
from invokeai.app.services.external_generation.external_catalog import (
    BUNDLED_CATALOG_DIR,
    CatalogLoadError,
    ExternalCatalog,
)
from invokeai.app.services.external_generation.external_catalog_folder import (
    CatalogFileKind,
    catalog_file_states,
    load_external_catalog,
    restore_official_file,
)
from invokeai.app.services.external_generation.external_catalog_schema import CatalogProvider, validate_base_url
from invokeai.app.services.external_generation.external_generation_common import ExternalProviderStatus
from invokeai.app.services.external_generation.startup import sync_configured_external_starter_models
from invokeai.app.services.invocation_cache.invocation_cache_common import InvocationCacheStatus
from invokeai.app.services.model_records.model_records_base import UnknownModelException
from invokeai.app.services.shared.database.startup import redacted_database_url
from invokeai.backend.image_util.infill_methods.patchmatch import PatchMatch
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import logging
from invokeai.version import __version__


class LogLevel(int, Enum):
    NotSet = logging.NOTSET
    Debug = logging.DEBUG
    Info = logging.INFO
    Warning = logging.WARNING
    Error = logging.ERROR
    Critical = logging.CRITICAL


app_router = APIRouter(prefix="/v1/app", tags=["app"])


class AppVersion(BaseModel):
    """App Version Response"""

    version: str = Field(description="App version")


class FrontendConfig(BaseModel):
    """Presentation settings any signed-in user may read; never include private runtime configuration here."""

    show_donation_link: bool = Field(description="Whether to show the Donate to InvokeAI menu link")


@app_router.get("/frontend_config", operation_id="get_frontend_config", response_model=FrontendConfig)
def get_frontend_config(current_user: CurrentUserOrDefault) -> FrontendConfig:
    return FrontendConfig(show_donation_link=get_config().show_donation_link)


@app_router.get("/version", operation_id="app_version", status_code=200, response_model=AppVersion)
def get_version() -> AppVersion:
    return AppVersion(version=__version__)


@app_router.get("/app_deps", operation_id="get_app_deps", status_code=200, response_model=dict[str, str])
def get_app_deps(current_user: CurrentUserOrDefault) -> dict[str, str]:
    deps: dict[str, str] = {dist.metadata["Name"]: dist.version for dist in distributions()}
    try:
        cuda = getattr(getattr(torch, "version", None), "cuda", None) or "N/A"  # pyright: ignore[reportAttributeAccessIssue]
    except Exception:
        cuda = "N/A"

    deps["CUDA"] = cuda

    sorted_deps = dict(sorted(deps.items(), key=lambda item: item[0].lower()))

    return sorted_deps


@app_router.get("/patchmatch_status", operation_id="get_patchmatch_status", status_code=200, response_model=bool)
def get_patchmatch_status(current_user: CurrentUserOrDefault) -> bool:
    return PatchMatch.patchmatch_available()


@app_router.post(
    "/database/vacuum",
    operation_id="vacuum_database",
    status_code=204,
    responses={
        401: {"description": "Authentication required"},
        403: {"description": "Admin privileges required"},
        500: {"description": "Database vacuum failed"},
    },
)
def vacuum_database(_: AdminUserOrDefault) -> None:
    try:
        ApiDependencies.invoker.services.database.clean()
    except Exception as e:
        raise HTTPException(status_code=500, detail="Database vacuum failed") from e


class InvokeAIAppConfigWithSetFields(BaseModel):
    """InvokeAI App Config with model fields set"""

    set_fields: set[str] = Field(description="The set fields")
    config: InvokeAIAppConfig = Field(description="The InvokeAI App Config")


class ExternalProviderStatusModel(BaseModel):
    provider_id: str = Field(description="The external provider identifier")
    configured: bool = Field(description="Whether credentials are configured for the provider")
    message: str | None = Field(default=None, description="Optional provider status detail")


class ExternalProviderConfigUpdate(BaseModel):
    api_key: str | None = Field(
        default=None, description="API key for the external provider; an empty string removes it"
    )
    base_url: str | None = Field(
        default=None,
        description="Base URL override for the provider; an empty string removes it. An absolute https:// URL "
        "without query, fragment or credentials "
        "(http:// only for hosts on this machine or a private network: localhost, loopback, private and link-local "
        "addresses, names without a dot, and names ending in .lan, .local, .internal or .home.arpa).",
    )


class ExternalProviderConfigModel(BaseModel):
    provider_id: str = Field(description="The external provider identifier")
    name: str = Field(description="Display name of the provider, from its catalog file")
    description: str | None = Field(default=None, description="One line about the provider, from its catalog file")
    requires_api_key: bool = Field(
        description="Whether the provider needs an API key. A provider that needs none counts as configured."
    )
    api_key_configured: bool = Field(description="Whether an API key is configured")
    base_url: str | None = Field(default=None, description="Optional base URL override")
    base_url_error: str | None = Field(
        default=None,
        description="Why the stored base URL override cannot be used, when it breaks the base-URL rule (for example a "
        "value from an earlier release, the environment or a hand-edited file). Requests to the provider are refused "
        "while it is set. The reason never repeats the URL.",
    )
    default_base_url: str = Field(description="The base URL used when there is no override")


class ExternalCatalogErrorModel(BaseModel):
    location: str = Field(description="Where in the file the problem is, as a JSON path such as `models[2].options`")
    message: str = Field(description="What is wrong")


class ExternalCatalogFileModel(BaseModel):
    name: str = Field(description="File name inside the external models folder")
    kind: CatalogFileKind = Field(
        description="`official`: shipped with Invoke and unchanged. `official_modified`: shipped, but the admin edited "
        "it, so it is not updated. `official_removed`: shipped, but the admin deleted it. `user`: the admin's own file."
    )
    update_available: bool = Field(
        description="An `official_modified` file whose shipped version differs from the one the admin started from"
    )
    errors: list[ExternalCatalogErrorModel] = Field(description="Problems found when loading the file")


class ExternalCatalogModelEntryModel(BaseModel):
    provider_id: str
    provider_model_id: str
    file: str = Field(description="The file that holds this definition")
    overridden_by: str | None = Field(
        default=None, description="Set on an official definition that a model of this file replaced"
    )
    required_version: str | None = Field(
        default=None,
        description="The Invoke version this model's entry needs when this Invoke is older: the model is locked",
    )


class ExternalCatalogStatusModel(BaseModel):
    files: list[ExternalCatalogFileModel] = Field(description="Every file of the external models folder")
    models: list[ExternalCatalogModelEntryModel] = Field(description="Every model the files define")
    folder_error: str | None = Field(
        default=None,
        description="Set when the external models folder cannot be used or updated: it cannot be created, is not a "
        "folder, or the official files could not be written to it. Shipped files missing from the folder are then "
        "loaded from the shipped copy, read-only, and Restore may fail.",
    )


_EXTERNAL_CATALOG_LOCK = Lock()


def _remove_nullable_default_from_schema(schema: dict[str, Any]) -> None:
    schema.pop("default", None)
    any_of = schema.pop("anyOf", None)
    if isinstance(any_of, list):
        non_null_schemas = [
            subschema for subschema in any_of if isinstance(subschema, dict) and subschema.get("type") != "null"
        ]
        if len(non_null_schemas) == 1:
            schema.update(non_null_schemas[0])


_GENERATION_DEVICE_PATTERN = re.compile(r"^(cpu|mps|xpu(:\d+)?|cuda(:\d+)?)$")


class GenerationDeviceOption(BaseModel):
    """A device that may be selected for generation."""

    device: str = Field(description="The device identifier, e.g. 'cuda:0', 'mps', or 'cpu'")
    name: str = Field(description="Human-readable device name")


class UpdateAppGenerationSettingsRequest(BaseModel):
    """Writable generation-related app settings."""

    image_subfolder_strategy: IMAGE_SUBFOLDER_STRATEGY | None = Field(
        default=None,
        description="Strategy for organizing images into subfolders.",
        json_schema_extra=_remove_nullable_default_from_schema,
    )
    max_queue_history: int | None = Field(
        default=None,
        ge=0,
        description="Keep the last N completed, failed, and canceled queue items on startup. Set to 0 to prune all terminal items.",
    )
    generation_devices: Union[Literal["auto"], list[str]] | None = Field(
        default=None,
        description="Devices to use for parallel generation. `auto` uses every available GPU; provide an explicit list (e.g. `[cuda:0, cuda:1]`) to use specific devices. Takes effect after restarting InvokeAI.",
        json_schema_extra=_remove_nullable_default_from_schema,
    )

    @field_validator("generation_devices")
    @classmethod
    def validate_generation_devices(
        cls, v: Union[Literal["auto"], list[str], None]
    ) -> Union[Literal["auto"], list[str], None]:
        if v is None or v == "auto":
            return v
        # Mirror the InvokeAIAppConfig validator: an empty list would be rejected there anyway,
        # but catching it here turns an eventual 500 into a request-validation 422.
        if len(v) == 0:
            raise ValueError("generation_devices cannot be an empty list. Use 'auto' or a list of devices.")
        for device in v:
            if not _GENERATION_DEVICE_PATTERN.match(device):
                raise ValueError(
                    f"Invalid generation device '{device}'. Valid values are 'auto', 'cpu', 'mps', 'cuda', 'cuda:N', "
                    "'xpu', or 'xpu:N'."
                )
        return v

    @model_validator(mode="after")
    def validate_explicit_nulls(self) -> "UpdateAppGenerationSettingsRequest":
        if "image_subfolder_strategy" in self.model_fields_set and self.image_subfolder_strategy is None:
            raise ValueError("image_subfolder_strategy may not be null")
        if "generation_devices" in self.model_fields_set and self.generation_devices is None:
            raise ValueError("generation_devices may not be null")
        return self


REDACTED_SECRET = "**********"


def _redact_config_secrets(config: InvokeAIAppConfig) -> InvokeAIAppConfig:
    """Return a copy of the config with credential fields masked.

    The runtime config carries provider API keys and model-download bearer tokens. The route is admin-only, but no
    client - not even an admin's browser - has any use for the raw values; the UI only cares whether a credential is
    configured.

    NOTE: coverage is by convention, not automatic. Only `*_api_key` fields listed in
    EXTERNAL_PROVIDER_CONFIG_FIELDS, the `api_key` of every `external_providers` entry, plus
    `remote_api_tokens` and credentials embedded in `download_proxy` are masked. If you add a
    credential to InvokeAIAppConfig under any other name, you must extend this function or it
    will be served verbatim.
    """
    updates: dict[str, Any] = {}

    if any(entry.api_key for entry in config.external_providers.values()):
        updates["external_providers"] = {
            provider_id: entry.model_copy(update={"api_key": REDACTED_SECRET if entry.api_key else None})
            for provider_id, entry in config.external_providers.items()
        }

    for field_name in EXTERNAL_PROVIDER_CONFIG_FIELDS:
        if not field_name.endswith("_api_key"):
            continue
        if getattr(config, field_name, None):
            updates[field_name] = REDACTED_SECRET

    if config.remote_api_tokens:
        updates["remote_api_tokens"] = [
            pair.model_copy(update={"token": REDACTED_SECRET}) for pair in config.remote_api_tokens
        ]

    if config.download_proxy and "@" in config.download_proxy:
        updates["download_proxy"] = REDACTED_SECRET

    if config.db_url:
        updates["db_url"] = redacted_database_url(config.db_url)

    return config.model_copy(update=updates) if updates else config


@app_router.get(
    "/generation_device_options",
    operation_id="get_generation_device_options",
    status_code=200,
    response_model=list[GenerationDeviceOption],
)
def get_generation_device_options(current_user: CurrentUserOrDefault) -> list[GenerationDeviceOption]:
    """List the devices available for generation, for use with the `generation_devices` setting."""
    options: list[GenerationDeviceOption] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            device = f"cuda:{index}"
            try:
                name = torch.cuda.get_device_name(index)
            except Exception:
                name = device
            options.append(GenerationDeviceOption(device=device, name=name))
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        for index in range(torch.xpu.device_count()):
            device = f"xpu:{index}"
            try:
                name = torch.xpu.get_device_name(index)
            except Exception:
                name = device
            options.append(GenerationDeviceOption(device=device, name=name))
    elif torch.backends.mps.is_available():
        options.append(GenerationDeviceOption(device="mps", name="Apple MPS"))
    else:
        options.append(GenerationDeviceOption(device="cpu", name="CPU"))
    return options


@app_router.get(
    "/runtime_config", operation_id="get_runtime_config", status_code=200, response_model=InvokeAIAppConfigWithSetFields
)
def get_runtime_config(current_admin: AdminUserOrDefault) -> InvokeAIAppConfigWithSetFields:
    config = get_config()
    return InvokeAIAppConfigWithSetFields(set_fields=config.model_fields_set, config=_redact_config_secrets(config))


@app_router.patch(
    "/runtime_config",
    operation_id="update_runtime_config",
    status_code=200,
    response_model=InvokeAIAppConfigWithSetFields,
)
def update_runtime_config(
    _: AdminUserOrDefault,
    changes: UpdateAppGenerationSettingsRequest = Body(description="Writable runtime configuration changes"),
) -> InvokeAIAppConfigWithSetFields:
    # The request model validates the *shape* of generation_devices; also verify the devices exist
    # on this machine before persisting, so we can't write a config that fails on the next startup
    # (e.g. 'cuda:99' on a 2-GPU box). Same resolution the startup path uses.
    if changes.generation_devices is not None:
        try:
            TorchDevice.get_generation_devices(changes.generation_devices)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
    with CONFIG_FILES_LOCK:
        config = get_config()
        update_dict = changes.model_dump(exclude_unset=True)
        config.update_config(update_dict)

        if config.config_file_path.exists():
            persisted_config = load_and_migrate_config(config.config_file_path)
        else:
            persisted_config = DefaultInvokeAIAppConfig()

        persisted_config.update_config(update_dict)
        persisted_config.write_file(config.config_file_path)
        return InvokeAIAppConfigWithSetFields(set_fields=config.model_fields_set, config=_redact_config_secrets(config))


@app_router.get(
    "/external_providers/status",
    operation_id="get_external_provider_statuses",
    status_code=200,
    response_model=list[ExternalProviderStatusModel],
)
def get_external_provider_statuses(current_user: CurrentUserOrDefault) -> list[ExternalProviderStatusModel]:
    statuses = ApiDependencies.invoker.services.external_generation.get_provider_statuses()
    return [status_to_model(status) for status in statuses.values()]


@app_router.get(
    "/external_providers/config",
    operation_id="get_external_provider_configs",
    status_code=200,
    response_model=list[ExternalProviderConfigModel],
)
def get_external_provider_configs(current_admin: AdminUserOrDefault) -> list[ExternalProviderConfigModel]:
    """One entry for every provider the external model catalog defines."""
    config = get_config()
    catalog = ApiDependencies.invoker.services.external_generation.catalog
    return [_build_external_provider_config(provider, config, catalog) for provider in catalog.providers.values()]


@app_router.post(
    "/external_providers/config/{provider_id}",
    operation_id="set_external_provider_config",
    status_code=200,
    response_model=ExternalProviderConfigModel,
    responses={
        400: {"description": "Nothing to set, a key for a provider that needs none, or a base URL that is not allowed"},
        404: {"description": "No provider with this ID in the external model catalog"},
    },
)
def set_external_provider_config(
    _: AdminUserOrDefault,
    provider_id: str = Path(description="The external provider identifier"),
    update: ExternalProviderConfigUpdate = Body(description="External provider configuration settings"),
) -> ExternalProviderConfigModel:
    catalog, provider = _get_catalog_provider(provider_id)
    if update.api_key is None and update.base_url is None:
        raise HTTPException(status_code=400, detail="No external provider config fields provided")

    api_key = update.api_key.strip() or None if update.api_key is not None else UNCHANGED
    base_url = update.base_url.strip() or None if update.base_url is not None else UNCHANGED
    if api_key is not UNCHANGED and not catalog.requires_api_key(provider_id):
        raise HTTPException(status_code=400, detail=f"Provider '{provider_id}' needs no API key")
    if isinstance(base_url, str):
        try:
            validate_base_url(base_url)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    config = get_config()
    save_credentials(config, provider_id, api_key=api_key, base_url=base_url)
    if api_key is None:
        _remove_external_models_for_provider(provider_id)
    elif api_key is not UNCHANGED:
        # Configuring a key should make the provider's models usable without a
        # restart; queue its external starter models the same way startup does.
        _sync_external_starter_models_for_provider(provider_id)
    return _build_external_provider_config(provider, config, catalog)


@app_router.delete(
    "/external_providers/config/{provider_id}",
    operation_id="reset_external_provider_config",
    status_code=200,
    response_model=ExternalProviderConfigModel,
    responses={404: {"description": "No provider with this ID in the external model catalog"}},
)
def reset_external_provider_config(
    _: AdminUserOrDefault,
    provider_id: str = Path(description="The external provider identifier"),
) -> ExternalProviderConfigModel:
    catalog, provider = _get_catalog_provider(provider_id)
    config = get_config()
    save_credentials(config, provider_id, api_key=None, base_url=None)
    if catalog.requires_api_key(provider_id):
        _remove_external_models_for_provider(provider_id)
    return _build_external_provider_config(provider, config, catalog)


@app_router.get(
    "/external_models/catalog",
    operation_id="get_external_models_catalog_status",
    status_code=200,
    response_model=ExternalCatalogStatusModel,
)
def get_external_models_catalog_status(current_admin: AdminUserOrDefault) -> ExternalCatalogStatusModel:
    """The files of the external models folder with the problems found in them, and the models they define."""
    return _build_external_catalog_status()


@app_router.post(
    "/external_models/catalog/files/{file_name}/restore",
    operation_id="restore_external_models_catalog_file",
    status_code=200,
    response_model=ExternalCatalogStatusModel,
    responses={
        404: {"description": "Invoke ships no external models file with this name"},
        409: {"description": "The file could not be written (it may be open in another program)"},
    },
)
def restore_external_models_catalog_file(
    current_admin: AdminUserOrDefault,
    file_name: str = Path(description="Name of an official file, e.g. `gemini.json`"),
) -> ExternalCatalogStatusModel:
    """Write the shipped version of an official file into the folder: brings back one the admin deleted, and
    overwrites one the admin edited. The catalog and its providers are reloaded at once."""
    invoker = ApiDependencies.invoker
    config = get_config()
    with _EXTERNAL_CATALOG_LOCK:
        service = invoker.services.external_generation
        if service.catalog.folder_error is not None and not config.external_models_path.is_dir():
            raise HTTPException(status_code=409, detail=service.catalog.folder_error)
        try:
            restore_official_file(BUNDLED_CATALOG_DIR, config.external_models_path, file_name, invoker.services.logger)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Invoke ships no external models file '{file_name}'")
        except OSError as error:
            # Nothing is reloaded: that would also apply hand edits made since startup.
            raise HTTPException(
                status_code=409,
                detail=f"Could not restore '{file_name}': {error.strerror or error}. "
                "Close any program that has the file open and try again.",
            ) from error
        catalog = load_external_catalog(config, invoker.services.logger, BUNDLED_CATALOG_DIR)
        service.reload(catalog, catalog.build_providers(config, invoker.services.logger))
    for provider_id, status in service.get_provider_statuses().items():
        if status.configured:
            _sync_external_starter_models_for_provider(provider_id)
    return _build_external_catalog_status()


def status_to_model(status: ExternalProviderStatus) -> ExternalProviderStatusModel:
    return ExternalProviderStatusModel(
        provider_id=status.provider_id,
        configured=status.configured,
        message=status.message,
    )


def _get_catalog_provider(provider_id: str) -> tuple[ExternalCatalog, CatalogProvider]:
    """The catalog and the provider in it. A request reads the catalog once and uses that one throughout, so a reload
    in between cannot take the provider away from it."""
    catalog = ApiDependencies.invoker.services.external_generation.catalog
    provider = catalog.providers.get(provider_id)
    if provider is None:
        raise HTTPException(status_code=404, detail=f"Unknown external provider '{provider_id}'")
    return catalog, provider


def _build_external_provider_config(
    provider: CatalogProvider, config: InvokeAIAppConfig, catalog: ExternalCatalog
) -> ExternalProviderConfigModel:
    credentials = get_credentials(config, provider.id)
    return ExternalProviderConfigModel(
        provider_id=provider.id,
        name=provider.name,
        description=provider.description,
        requires_api_key=catalog.requires_api_key(provider.id),
        api_key_configured=bool(credentials.api_key),
        base_url=credentials.base_url,
        base_url_error=base_url_problem(config, provider.id),
        default_base_url=provider.base_url,
    )


def _build_external_catalog_status() -> ExternalCatalogStatusModel:
    config = get_config()
    invoker = ApiDependencies.invoker
    catalog = invoker.services.external_generation.catalog
    errors_by_file: dict[str, list[CatalogLoadError]] = {}
    for error in catalog.errors:
        errors_by_file.setdefault(error.file, []).append(error)
    files = [
        ExternalCatalogFileModel(
            name=state.name,
            kind=state.kind,
            update_available=state.update_available,
            errors=[
                ExternalCatalogErrorModel(location=error.location, message=error.message)
                for error in errors_by_file.get(state.name, [])
            ],
        )
        for state in catalog_file_states(BUNDLED_CATALOG_DIR, config.external_models_path, invoker.services.logger)
    ]
    models = [
        *(
            ExternalCatalogModelEntryModel(
                provider_id=m.provider_id, provider_model_id=m.provider_model_id, file=m.file
            )
            for m in catalog.models
        ),
        *(
            ExternalCatalogModelEntryModel(
                provider_id=m.provider_id,
                provider_model_id=m.provider_model_id,
                file=m.file,
                overridden_by=m.overridden_by,
            )
            for m in catalog.overridden
        ),
        *(
            ExternalCatalogModelEntryModel(
                provider_id=m.provider_id,
                provider_model_id=m.provider_model_id,
                file=m.file,
                required_version=m.required_version,
            )
            for m in catalog.locked
        ),
    ]
    models.sort(key=lambda m: (m.provider_id, m.provider_model_id, m.file))
    return ExternalCatalogStatusModel(files=files, models=models, folder_error=catalog.folder_error)


def _sync_external_starter_models_for_provider(provider_id: str) -> None:
    invoker = ApiDependencies.invoker
    try:
        sync_configured_external_starter_models(
            catalog=invoker.services.external_generation.catalog,
            configured_provider_ids={provider_id},
            model_manager=invoker.services.model_manager,
            logger=invoker.services.logger,
            dismissed=invoker.services.external_generation.dismissals.sources(),
        )
    except Exception as error:
        # Queuing installs must never fail the config save; surface and move on.
        invoker.services.logger.warning(f"Failed queueing external starter models for '{provider_id}': {error}")


def _remove_external_models_for_provider(provider_id: str) -> None:
    # Not remembered as deleted on purpose: the models come back when the key is set again.
    model_manager = ApiDependencies.invoker.services.model_manager
    external_models = model_manager.store.search_by_attr(
        base_model=BaseModelType.External,
        model_type=ModelType.ExternalImageGenerator,
    )

    for model in external_models:
        if getattr(model, "provider_id", None) != provider_id:
            continue
        try:
            model_manager.install.delete(model.key)
        except UnknownModelException:
            logging.warning(f"External model key '{model.key}' was already removed while resetting '{provider_id}'")
        except Exception as error:
            logging.warning(f"Failed removing external model key '{model.key}' for '{provider_id}': {error}")


@app_router.get(
    "/logging",
    operation_id="get_log_level",
    responses={200: {"description": "The operation was successful"}},
    response_model=LogLevel,
)
def get_log_level(current_admin: AdminUserOrDefault) -> LogLevel:
    """Returns the log level"""
    return LogLevel(ApiDependencies.invoker.services.logger.level)


@app_router.post(
    "/logging",
    operation_id="set_log_level",
    responses={200: {"description": "The operation was successful"}},
    response_model=LogLevel,
)
def set_log_level(
    current_admin: AdminUserOrDefault,
    level: LogLevel = Body(description="New log verbosity level"),
) -> LogLevel:
    """Sets the log verbosity level"""
    ApiDependencies.invoker.services.logger.setLevel(level)
    return LogLevel(ApiDependencies.invoker.services.logger.level)


@app_router.delete(
    "/invocation_cache",
    operation_id="clear_invocation_cache",
    responses={200: {"description": "The operation was successful"}},
)
def clear_invocation_cache(current_admin: AdminUserOrDefault) -> None:
    """Clears the invocation cache"""
    ApiDependencies.invoker.services.invocation_cache.clear()


@app_router.put(
    "/invocation_cache/enable",
    operation_id="enable_invocation_cache",
    responses={200: {"description": "The operation was successful"}},
)
def enable_invocation_cache(current_admin: AdminUserOrDefault) -> None:
    """Clears the invocation cache"""
    ApiDependencies.invoker.services.invocation_cache.enable()


@app_router.put(
    "/invocation_cache/disable",
    operation_id="disable_invocation_cache",
    responses={200: {"description": "The operation was successful"}},
)
def disable_invocation_cache(current_admin: AdminUserOrDefault) -> None:
    """Clears the invocation cache"""
    ApiDependencies.invoker.services.invocation_cache.disable()


@app_router.get(
    "/invocation_cache/status",
    operation_id="get_invocation_cache_status",
    responses={200: {"model": InvocationCacheStatus}},
)
def get_invocation_cache_status(current_admin: AdminUserOrDefault) -> InvocationCacheStatus:
    """Clears the invocation cache"""
    return ApiDependencies.invoker.services.invocation_cache.get_status()
