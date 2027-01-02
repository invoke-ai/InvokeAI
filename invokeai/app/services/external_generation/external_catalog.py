"""The catalog of external image providers and their models, loaded from bundled JSON files.

Each file `catalog/<provider_id>.json` describes one provider instance and its models (format:
`external_catalog_schema.py`). The catalog is built once at startup and never raises: a file or model that cannot be
used is recorded in `errors` (and logged) and skipped, a model that needs a newer Invoke is recorded in `locked`, and
everything else stays usable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any, Literal

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, TypeAdapter, ValidationError

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog_schema import (
    SUPPORTED_SCHEMA_VERSION,
    CatalogModel,
    CatalogProvider,
)
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.protocols import PROTOCOLS, ExternalProtocol
from invokeai.backend.model_manager.configs.external_api import (
    ExternalApiModelConfig,
    ExternalApiModelDefaultSettings,
    ExternalModelCapabilities,
    ExternalModelOption,
    ExternalModelPanelSchema,
)
from invokeai.backend.model_manager.starter_models import StarterModel
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.version import __version__

BUNDLED_CATALOG_DIR = Path(__file__).parent / "catalog"

_TOP_LEVEL_KEYS = {"schema_version", "$schema", "provider", "models"}
_OPTION_LIST = TypeAdapter(list[ExternalModelOption])


@dataclass(frozen=True)
class CatalogLoadError:
    file: str
    location: str
    message: str

    def __str__(self) -> str:
        return f"{self.file}: {self.location}: {self.message}"


@dataclass(frozen=True)
class LockedCatalogModel:
    """A model whose catalog entry needs a newer Invoke. Its body is not validated."""

    provider_id: str
    provider_model_id: str
    required_version: str


@dataclass(frozen=True)
class ExternalCatalogModel:
    provider_id: str
    provider_model_id: str
    name: str
    description: str
    capabilities: ExternalModelCapabilities
    default_settings: ExternalApiModelDefaultSettings | None
    panel_schema: ExternalModelPanelSchema | None
    profile: BaseModel | None
    options: tuple[ExternalModelOption, ...] = ()

    @property
    def source(self) -> str:
        return f"external://{self.provider_id}/{self.provider_model_id}"

    def to_starter_model(self) -> StarterModel:
        return StarterModel(
            name=self.name,
            base=BaseModelType.External,
            source=self.source,
            description=self.description,
            type=ModelType.ExternalImageGenerator,
            format=ModelFormat.ExternalApi,
            capabilities=self.capabilities,
            default_settings=self.default_settings,
            panel_schema=self.panel_schema,
        )


def _location(loc: tuple[int | str, ...], prefix: str) -> str:
    return prefix + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in loc)


def _release(version: Version) -> tuple[int, ...]:
    """major.minor.patch of a version, so pre-release, dev and post builds count as their release."""
    return (*version.release, 0, 0, 0)[: max(3, len(version.release))]


def _parse_source(source: str) -> tuple[str, str] | None:
    """The (provider ID, provider model ID) of an `external://<provider>/<model>` source."""
    provider_id, _, model_id = source.removeprefix("external://").partition("/")
    if not source.startswith("external://") or not provider_id or not model_id:
        return None
    return provider_id, model_id


class ExternalCatalog:
    def __init__(self) -> None:
        self.providers: dict[str, CatalogProvider] = {}
        self.models: list[ExternalCatalogModel] = []
        self.locked: list[LockedCatalogModel] = []
        self.errors: list[CatalogLoadError] = []
        self._locked_providers: dict[str, str] = {}
        self._protocols: dict[str, type[ExternalProtocol]] = {}
        self._models_by_id: dict[tuple[str, str], ExternalCatalogModel] = {}

    @classmethod
    def load_bundled(cls, logger: Logger, invoke_version: str = __version__) -> ExternalCatalog:
        return cls.load(BUNDLED_CATALOG_DIR, logger, invoke_version)

    @classmethod
    def load(cls, directory: Path, logger: Logger, invoke_version: str = __version__) -> ExternalCatalog:
        catalog = cls()
        try:
            running = _release(Version(invoke_version))
        except InvalidVersion:
            running = None
        files = sorted(directory.glob("*.json"), key=lambda path: path.name)
        if not files:
            logger.error("External model catalog: no catalog files in %s; no external models are available", directory)
        for path in files:
            catalog._load_file(path, running, invoke_version)
        for error in catalog.errors:
            logger.warning("External model catalog: %s", error)
        for locked in catalog.locked:
            logger.info(
                "External model catalog: %s/%s needs Invoke %s or newer",
                locked.provider_id,
                locked.provider_model_id,
                locked.required_version,
            )
        return catalog

    def get_model(self, provider_id: str, provider_model_id: str) -> ExternalCatalogModel | None:
        return self._models_by_id.get((provider_id, provider_model_id))

    def locked_version(self, provider_id: str, provider_model_id: str) -> str | None:
        """The Invoke version a model needs when its provider or its own entry requires a newer one."""
        if provider_id in self._locked_providers:
            return self._locked_providers[provider_id]
        return next(
            (
                m.required_version
                for m in self.locked
                if m.provider_id == provider_id and m.provider_model_id == provider_model_id
            ),
            None,
        )

    def starter_models(self) -> list[StarterModel]:
        return [model.to_starter_model() for model in self.models]

    def apply_to_config(self, config: ExternalApiModelConfig) -> ExternalApiModelConfig:
        """Overlay the catalog's capabilities, default settings, panel schema and options onto an installed model, so
        a record stored by an older Invoke follows the catalog. The options are for API responses only: stored
        records never carry them. The record is matched by its `source`
        (`external://<provider>/<model>`, derived from its IDs when empty); a source that names no catalog model, or
        none at all, keeps the record's own data. The options alone follow `(provider_id, provider_model_id)`, as
        generation validates and sends them by those; a model the catalog does not describe gets its protocol's
        `uncatalogued_options`."""
        ids = _parse_source(config.source or f"external://{config.provider_id}/{config.provider_model_id}")
        entry = self.get_model(*ids) if ids is not None else None
        updates: dict[str, object] = {}
        routed = self.get_model(config.provider_id, config.provider_model_id)
        if routed is not None:
            updates["options"] = list(routed.options)
        elif self.locked_version(config.provider_id, config.provider_model_id) is None:
            protocol = self._protocols.get(config.provider_id)
            if protocol is not None and protocol.uncatalogued_options:
                updates["options"] = list(protocol.uncatalogued_options)
        if entry is not None:
            updates["capabilities"] = entry.capabilities
            if entry.default_settings is not None:
                updates["default_settings"] = entry.default_settings
            if entry.panel_schema is not None:
                updates["panel_schema"] = entry.panel_schema
        return config.model_copy(update=updates) if updates else config

    def build_providers(self, app_config: InvokeAIAppConfig, logger: Logger) -> dict[str, ExternalProvider]:
        return {
            provider_id: self._protocols[provider_id](app_config, logger, provider)
            for provider_id, provider in self.providers.items()
        }

    def _fail(self, path: Path, location: str, message: str) -> None:
        self.errors.append(CatalogLoadError(path.name, location, message))

    def _fail_validation(self, path: Path, exc: ValidationError, prefix: str) -> None:
        for error in exc.errors():
            self._fail(path, _location(error["loc"], prefix), error["msg"])

    def _check_version(
        self, path: Path, raw: dict[str, Any], location: str, running: tuple[int, ...] | None
    ) -> Literal["usable", "locked", "invalid"]:
        """Reads only the entry's `min_invoke_version`, so a locked entry's body can be anything."""
        value = raw.get("min_invoke_version")
        if value is None:
            return "usable"
        try:
            required = Version(value) if isinstance(value, str) else None
        except InvalidVersion:
            required = None
        if required is None:
            self._fail(path, f"{location}.min_invoke_version", "not a valid version string")
            return "invalid"
        return "locked" if running is not None and _release(required) > running else "usable"

    def _load_file(self, path: Path, running: tuple[int, ...] | None, invoke_version: str) -> None:
        try:
            self._read_file(path, running, invoke_version)
        except Exception as exc:  # one file must never take the catalog down
            self._fail(path, "$", f"unexpected {type(exc).__name__}: {exc}")

    def _read_file(self, path: Path, running: tuple[int, ...] | None, invoke_version: str) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._fail(path, "$", f"cannot read file: {exc}")
            return
        if not isinstance(raw, dict):
            self._fail(path, "$", "expected a JSON object")
            return

        version = raw.get("schema_version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            self._fail(path, "schema_version", "missing or not a positive integer")
            return
        if version > SUPPORTED_SCHEMA_VERSION:
            self._fail(
                path,
                "schema_version",
                f"{version} requires a newer Invoke (this Invoke {invoke_version} reads up to "
                f"{SUPPORTED_SCHEMA_VERSION})",
            )
            return

        provider_raw = raw.get("provider")
        models_raw = raw.get("models")
        if not isinstance(provider_raw, dict):
            self._fail(path, "provider", "expected an object")
            return

        # A provider that needs a newer Invoke may use keys and formats this one does not know, so its lock
        # is checked before anything else of the file is.
        provider_state = self._check_version(path, provider_raw, "provider", running)
        if provider_state == "invalid":
            return
        if provider_state == "locked":
            required = provider_raw["min_invoke_version"]
            provider_id = provider_raw.get("id")
            if isinstance(provider_id, str):
                if self._provider_taken(provider_id):
                    self._fail(path, "provider.id", f"duplicate provider id '{provider_id}'")
                    return
                self._locked_providers[provider_id] = required
            for index, model_raw in enumerate(models_raw if isinstance(models_raw, list) else []):
                if isinstance(model_raw, dict):
                    self._lock(path, f"models[{index}]", provider_raw.get("id"), model_raw, required)
            return

        unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
        if unknown:
            self._fail(path, "$", f"unknown keys: {', '.join(unknown)}")
            return
        if not isinstance(models_raw, list):
            self._fail(path, "models", "expected a list")
            return

        try:
            provider = CatalogProvider.model_validate(provider_raw)
        except ValidationError as exc:
            self._fail_validation(path, exc, "provider")
            return
        protocol = PROTOCOLS.get(provider.protocol)
        if protocol is None:
            self._fail(path, "provider.protocol", f"unknown protocol '{provider.protocol}'")
            return
        missing = [
            field
            for field in (f"external_{provider.id}_api_key", f"external_{provider.id}_base_url")
            if field not in InvokeAIAppConfig.model_fields
        ]
        if missing:
            self._fail(path, "provider.id", f"the app config has no field {', '.join(missing)}")
            return
        if self._provider_taken(provider.id):
            self._fail(path, "provider.id", f"duplicate provider id '{provider.id}'")
            return

        self.providers[provider.id] = provider
        self._protocols[provider.id] = protocol
        for index, model_raw in enumerate(models_raw):
            self._load_model(path, provider, protocol, index, model_raw, running)

    def _provider_taken(self, provider_id: str) -> bool:
        return provider_id in self.providers or provider_id in self._locked_providers

    def _is_listed(self, provider_id: str, provider_model_id: str) -> bool:
        return (provider_id, provider_model_id) in self._models_by_id or any(
            m.provider_id == provider_id and m.provider_model_id == provider_model_id for m in self.locked
        )

    def _lock(self, path: Path, location: str, provider_id: object, model_raw: dict[str, Any], required: str) -> None:
        model_id = model_raw.get("provider_model_id")
        if not isinstance(provider_id, str) or not isinstance(model_id, str):
            return
        if self._is_listed(provider_id, model_id):
            self._fail(path, f"{location}.provider_model_id", f"duplicate model id '{model_id}'")
            return
        self.locked.append(LockedCatalogModel(provider_id, model_id, required))

    def _resolve_options(
        self, path: Path, location: str, provider: CatalogProvider, declared: str | list[Any] | None
    ) -> tuple[ExternalModelOption, ...] | None:
        """The options of a model: its inline list, or the provider option set it names. None (recorded as an
        error) when the set is unknown or invalid, or when two options share a key."""
        if declared is None:
            return ()
        if isinstance(declared, str):
            sets = provider.option_sets or {}
            if declared not in sets:
                self._fail(path, location, f"unknown option set '{declared}'")
                return None
            raw, source = sets[declared], f"provider.option_sets.{declared}"
        else:
            raw, source = declared, location
        try:
            options = _OPTION_LIST.validate_python(raw)
        except ValidationError as exc:
            self._fail_validation(path, exc, source)
            return None
        keys = [option.key for option in options]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            self._fail(path, location, f"duplicate option key '{duplicates[0]}'")
            return None
        fields = [option.request_field for option in options]
        shared = sorted({field for field in fields if fields.count(field) > 1})
        if shared:
            self._fail(path, location, f"two options write the request field '{shared[0]}'")
            return None
        for field in fields:
            nested = next((other for other in fields if other.startswith(field + ".")), None)
            if nested is not None:
                self._fail(path, location, f"request field '{nested}' lies inside the request field '{field}'")
                return None
        return tuple(options)

    def _load_model(
        self,
        path: Path,
        provider: CatalogProvider,
        protocol: type[ExternalProtocol],
        index: int,
        model_raw: object,
        running: tuple[int, ...] | None,
    ) -> None:
        prefix = f"models[{index}]"
        if not isinstance(model_raw, dict):
            self._fail(path, prefix, "expected an object")
            return
        state = self._check_version(path, model_raw, prefix, running)
        if state == "locked":
            self._lock(path, prefix, provider.id, model_raw, model_raw["min_invoke_version"])
        if state != "usable":
            return

        try:
            model = CatalogModel.model_validate(model_raw)
        except ValidationError as exc:
            self._fail_validation(path, exc, prefix)
            return
        profile = None
        if model.protocol_profile is not None:
            try:
                profile = protocol.Profile.model_validate(model.protocol_profile)
            except ValidationError as exc:
                self._fail_validation(path, exc, f"{prefix}.protocol_profile")
                return
        options = self._resolve_options(path, f"{prefix}.options", provider, model.options)
        if options is None:
            return
        key = (provider.id, model.provider_model_id)
        if self._is_listed(*key):
            self._fail(path, f"{prefix}.provider_model_id", f"duplicate model id '{model.provider_model_id}'")
            return

        entry = ExternalCatalogModel(
            provider_id=provider.id,
            provider_model_id=model.provider_model_id,
            name=model.name,
            description=model.description,
            capabilities=model.capabilities,
            default_settings=model.default_settings,
            panel_schema=model.panel_schema,
            profile=profile,
            options=options,
        )
        self._models_by_id[key] = entry
        self.models.append(entry)
