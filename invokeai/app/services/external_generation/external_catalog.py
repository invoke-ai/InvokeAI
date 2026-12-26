"""The catalog of external image providers and their models, loaded from a folder of JSON files.

Each file describes one provider instance and its models, or only models for a provider that another file defines
(format: `external_catalog_schema.py`). The catalog is built from the whole folder and never raises: a file or model
that cannot be used is recorded in `errors` (and logged) and skipped, a model that needs a newer Invoke is recorded in
`locked`, and everything else stays usable.

The installation's official files (shipped by Invoke, whether the admin edited them or not) are loaded before the
others. A model of another file replaces an official model of the same provider and model ID (`overridden`). Two other
files that define the same model, replacing an official one or not, both lose it, and the official definition stands.
Of two files that define the same provider, the one loaded first keeps it; provider IDs are compared the way
credentials are (case-folded, `-` and `_` alike). The IDs of the providers Invoke ships are reserved for the official
files.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any, Literal

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, TypeAdapter, ValidationError

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.config.external_api_keys import normalize_provider_id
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

_TOP_LEVEL_KEYS = {"schema_version", "revision", "$schema", "provider", "provider_id", "models"}
_OPTION_LIST = TypeAdapter(list[ExternalModelOption])


@dataclass(frozen=True)
class CatalogLoadError:
    file: str
    location: str
    message: str
    # The model the error is about, when the entry names one.
    provider_id: str | None = None
    provider_model_id: str | None = None
    # The error stops the provider itself from loading from this file (as opposed to one of its models).
    provider_level: bool = False

    def __str__(self) -> str:
        return f"{self.file}: {self.location}: {self.message}"


@dataclass(frozen=True)
class LockedCatalogModel:
    """A model whose catalog entry needs a newer Invoke. Its body is not validated."""

    provider_id: str
    provider_model_id: str
    required_version: str
    file: str


@dataclass(frozen=True)
class OverriddenCatalogModel:
    """An official model that a model of another file replaced."""

    provider_id: str
    provider_model_id: str
    file: str
    overridden_by: str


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
    file: str = ""
    # The official file whose entry of this model this one replaced.
    overrides: str | None = None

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


def _is_unicode(value: object) -> bool:
    """Whether every string in a parsed JSON value can be written as UTF-8. JSON allows an unpaired surrogate escape,
    which the database, the API and YAML cannot carry."""
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _printable(text: str) -> str:
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


_SURROGATE_ERROR = "holds an unpaired surrogate (a broken \\u escape)"


def _location(loc: tuple[int | str, ...], prefix: str) -> str:
    return prefix + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in loc)


def _release(version: Version) -> tuple[int, ...]:
    """major.minor.patch of a version, so pre-release, dev and post builds count as their release."""
    return (*version.release, 0, 0, 0)[: max(3, len(version.release))]


def needs_newer_invoke(required: str, invoke_version: str) -> bool:
    """Whether a `min_invoke_version` is above the running Invoke (compared as releases, as the loader does)."""
    try:
        return _release(Version(required)) > _release(Version(invoke_version))
    except InvalidVersion:
        return False


@dataclass(frozen=True)
class _Owner:
    """The file that holds the definition of a model (usable or locked)."""

    file: str
    location: str
    official: bool


@dataclass(frozen=True)
class _FileContent:
    path: Path
    official: bool
    # The provider the file's models belong to unless they name another: its own `provider` block, or `provider_id`.
    provider_id: str | None
    has_provider_block: bool
    models: list[Any]

    @property
    def name(self) -> str:
        return self.path.name


class ExternalCatalog:
    def __init__(self) -> None:
        self.providers: dict[str, CatalogProvider] = {}
        self.models: list[ExternalCatalogModel] = []
        self.locked: list[LockedCatalogModel] = []
        self.overridden: list[OverriddenCatalogModel] = []
        self.errors: list[CatalogLoadError] = []
        # Set when the external models folder could not be used and the shipped catalog was loaded instead.
        self.folder_error: str | None = None
        self._locked_providers: dict[str, str] = {}
        self._provider_files: dict[str, str] = {}  # by normalized provider ID
        self._reserved: frozenset[str] = frozenset()
        self._provider_of_file: Mapping[str, str] = {}
        self._shadowed: dict[tuple[str, str], tuple[list[ExternalCatalogModel], list[LockedCatalogModel]]] = {}
        self._contested: dict[tuple[str, str], list[str]] = {}
        self._protocols: dict[str, type[ExternalProtocol]] = {}
        self._models_by_id: dict[tuple[str, str], ExternalCatalogModel] = {}
        self._owners: dict[tuple[str, str], _Owner] = {}

    @classmethod
    def load(
        cls,
        directory: Path,
        logger: Logger,
        invoke_version: str = __version__,
        official: Collection[str] = (),
        reserved: Collection[str] = (),
        provider_of_file: Mapping[str, str] | None = None,
        extra_files: Collection[Path] = (),
    ) -> ExternalCatalog:
        """Load every `*.json` file of `directory` (dotfiles are ignored).

        `official` names the files that are the installation's own, edited or not: they are loaded first and their
        models can be overridden. `reserved` holds the provider IDs Invoke ships; only an official file may define
        one, whatever state the shipped file is in. `provider_of_file` names the provider each official file defines,
        so a file that cannot be read can still be tied to its provider's models. `extra_files` are loaded as well, from
        wherever they are, unless the folder has a file of that name (shipped files the folder could not be given)."""
        catalog = cls()
        catalog._reserved = frozenset(normalize_provider_id(provider_id) for provider_id in reserved)
        catalog._provider_of_file = provider_of_file or {}
        try:
            running = _release(Version(invoke_version))
        except InvalidVersion:
            running = None
        found = [path for path in directory.glob("*.json") if not path.name.startswith(".") and path.is_file()]
        taken = {path.name for path in found}
        files = sorted(
            [*found, *(path for path in extra_files if path.name not in taken)],
            key=lambda path: (path.name not in official, path.name),
        )
        if not files:
            logger.error("External model catalog: no catalog files in %s; no external models are available", directory)
        contents = [
            content
            for path in files
            if (content := catalog._load_file(path, path.name in official, running, invoke_version)) is not None
        ]
        for content in contents:
            catalog._load_models(content, running)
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

    def provider_file(self, provider_id: str) -> str | None:
        """The file that defines a provider; IDs are compared the way credentials are (see the module docstring)."""
        return self._provider_files.get(normalize_provider_id(provider_id))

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

    def error_for(self, provider_id: str, provider_model_id: str) -> CatalogLoadError | None:
        """The load error of this model's entry, else the first error that kept its provider from loading."""
        return next(
            (
                error
                for error in self.errors
                if error.provider_id == provider_id and error.provider_model_id == provider_model_id
            ),
            None,
        ) or next(
            (
                error
                for error in self.errors
                if error.provider_level and error.provider_id == provider_id and error.provider_model_id is None
            ),
            None,
        )

    def requires_api_key(self, provider_id: str) -> bool:
        """Whether the provider needs an API key: its `auth`, or its protocol's default when the file names none."""
        provider = self.providers[provider_id]
        return (provider.auth or self._protocols[provider_id].default_auth) != "none"

    def starter_models(self) -> list[StarterModel]:
        return [model.to_starter_model() for model in self.models]

    def apply_to_config(self, config: ExternalApiModelConfig) -> ExternalApiModelConfig:
        """Overlay the catalog's definition onto an installed model, so a record stored by an older Invoke follows
        the catalog. The overlay is for API responses only: stored records never carry it.

        The record is matched to its catalog entry by `(provider_id, provider_model_id)`; its `source` only marks how it
        was installed. A record without an entry has no definition: it keeps its stored data but is marked
        `definition_missing` (with the load error of its entry, when there is one), or `locked_version` when the entry
        needs a newer Invoke. Generation refuses both."""
        entry = self.get_model(config.provider_id, config.provider_model_id)
        if entry is None:
            required = self.locked_version(config.provider_id, config.provider_model_id)
            if required is not None:
                return config.model_copy(update={"locked_version": required})
            error = self.error_for(config.provider_id, config.provider_model_id)
            return config.model_copy(
                update={"definition_missing": True, "definition_error": str(error) if error is not None else None}
            )
        updates: dict[str, object] = {
            "capabilities": entry.capabilities,
            "options": list(entry.options),
            "overridden_by": entry.file if entry.overrides is not None else None,
        }
        if entry.default_settings is not None:
            updates["default_settings"] = entry.default_settings
        if entry.panel_schema is not None:
            updates["panel_schema"] = entry.panel_schema
        return config.model_copy(update=updates)

    def build_providers(self, app_config: InvokeAIAppConfig, logger: Logger) -> dict[str, ExternalProvider]:
        return {
            provider_id: self._protocols[provider_id](app_config, logger, provider)
            for provider_id, provider in self.providers.items()
        }

    def _fail(
        self,
        path: Path,
        location: str,
        message: str,
        model: tuple[str | None, str | None] = (None, None),
        *,
        provider_level: bool = False,
    ) -> None:
        # Errors quote the file, and are served by the API.
        model = tuple(None if value is None else _printable(value) for value in model)
        self.errors.append(
            CatalogLoadError(
                path.name, _printable(location), _printable(message), *model, provider_level=provider_level
            )
        )

    def _fail_validation(
        self,
        path: Path,
        exc: ValidationError,
        prefix: str,
        model: tuple[str | None, str | None] = (None, None),
        *,
        provider_level: bool = False,
    ) -> None:
        for error in exc.errors():
            self._fail(path, _location(error["loc"], prefix), error["msg"], model, provider_level=provider_level)

    def _fail_provider(self, path: Path, location: str, message: str, provider_id: str | None) -> None:
        """An error that keeps the file's provider from loading. `provider_id` is the provider the file names, when it
        could be read; else the provider an official file of that name defines, so the error can be shown on that
        provider's installed models."""
        provider_id = provider_id or self._provider_of_file.get(path.name)
        self._fail(path, location, message, (provider_id, None), provider_level=provider_id is not None)

    def _check_version(
        self,
        path: Path,
        raw: dict[str, Any],
        location: str,
        running: tuple[int, ...] | None,
        model: tuple[str | None, str | None] = (None, None),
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
            self._fail(path, f"{location}.min_invoke_version", "not a valid version string", model)
            return "invalid"
        return "locked" if running is not None and _release(required) > running else "usable"

    def _load_file(
        self, path: Path, official: bool, running: tuple[int, ...] | None, invoke_version: str
    ) -> _FileContent | None:
        try:
            return self._read_file(path, official, running, invoke_version)
        except Exception as exc:  # one file must never take the catalog down
            self._fail_provider(path, "$", f"unexpected {type(exc).__name__}: {exc}", None)
            return None

    def _read_file(
        self, path: Path, official: bool, running: tuple[int, ...] | None, invoke_version: str
    ) -> _FileContent | None:
        """Read a file and register its provider. Its models are loaded once every file's provider is known."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            # An `OSError` names the server path; its `strerror` does not.
            reason = (exc.strerror or type(exc).__name__) if isinstance(exc, OSError) else exc
            self._fail_provider(path, "$", f"cannot read file: {reason}", None)
            return None
        if not isinstance(raw, dict):
            self._fail_provider(path, "$", "expected a JSON object", None)
            return None

        version = raw.get("schema_version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            self._fail_provider(path, "schema_version", "missing or not a positive integer", None)
            return None
        if version > SUPPORTED_SCHEMA_VERSION:
            self._fail_provider(
                path,
                "schema_version",
                f"{version} requires a newer Invoke (this Invoke {invoke_version} reads up to "
                f"{SUPPORTED_SCHEMA_VERSION})",
                None,
            )
            return None

        revision = raw.get("revision")
        if revision is not None and (not isinstance(revision, int) or isinstance(revision, bool) or revision < 1):
            self._fail_provider(path, "revision", "not a positive integer", None)
            return None

        provider_raw = raw.get("provider")
        file_provider_id = raw.get("provider_id")
        models_raw = raw.get("models")
        if provider_raw is None:
            return self._read_models_only_file(path, official, raw, file_provider_id, models_raw)
        if file_provider_id is not None:
            self._fail_provider(
                path, "provider_id", "a file with a 'provider' block does not take a 'provider_id'", None
            )
            return None
        if not isinstance(provider_raw, dict):
            self._fail_provider(path, "provider", "expected an object", None)
            return None
        named = provider_raw.get("id") if isinstance(provider_raw.get("id"), str) else None
        # Each option set is checked by the models that use it, so a broken one takes down only those.
        if not _is_unicode({key: value for key, value in provider_raw.items() if key != "option_sets"}):
            self._fail_provider(path, "provider", _SURROGATE_ERROR, named)
            return None

        # A provider that needs a newer Invoke may use keys and formats this one does not know, so its lock
        # is checked before anything else of the file is.
        provider_state = self._check_version(path, provider_raw, "provider", running)
        if provider_state == "invalid":
            return None
        if provider_state == "locked":
            if named is None:
                return None
            if self._reject_provider(path, named, official):
                return None
            self._locked_providers[named] = provider_raw["min_invoke_version"]
            self._provider_files[normalize_provider_id(named)] = path.name
            return _FileContent(path, official, named, True, models_raw if isinstance(models_raw, list) else [])

        unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
        if unknown:
            self._fail_provider(path, "$", f"unknown keys: {', '.join(unknown)}", named)
            return None
        if not isinstance(models_raw, list):
            self._fail_provider(path, "models", "expected a list", named)
            return None

        try:
            provider = CatalogProvider.model_validate(provider_raw)
        except ValidationError as exc:
            self._fail_validation(
                path, exc, "provider", (named or self._provider_of_file.get(path.name), None), provider_level=True
            )
            return None
        if provider.base_url is None and version < 2:
            self._fail_provider(
                path,
                "provider.base_url",
                "a provider without a default base URL needs schema_version 2",
                provider.id,
            )
            return None
        protocol = PROTOCOLS.get(provider.protocol)
        if protocol is None:
            self._fail_provider(path, "provider.protocol", f"unknown protocol '{provider.protocol}'", provider.id)
            return None
        if self._reject_provider(path, provider.id, official):
            return None

        self.providers[provider.id] = provider
        self._protocols[provider.id] = protocol
        self._provider_files[normalize_provider_id(provider.id)] = path.name
        return _FileContent(path, official, provider.id, True, models_raw)

    def _read_models_only_file(
        self, path: Path, official: bool, raw: dict[str, Any], provider_id: object, models_raw: object
    ) -> _FileContent | None:
        unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
        if unknown:
            self._fail(path, "$", f"unknown keys: {', '.join(unknown)}")
            return None
        if provider_id is not None and (not isinstance(provider_id, str) or not provider_id):
            self._fail(path, "provider_id", "expected a provider ID")
            return None
        if not isinstance(models_raw, list):
            self._fail(path, "models", "expected a list")
            return None
        return _FileContent(path, official, provider_id, False, models_raw)

    def _reject_provider(self, path: Path, provider_id: str, official: bool) -> bool:
        """Whether this file may not define the provider (the error is recorded). The IDs of the providers Invoke
        ships belong to the official files, whatever their state: a key stored for one is only ever sent to the
        provider the official file defines. IDs that differ only in case, `-` or `_` count as one provider, because
        their credentials are one."""
        key = normalize_provider_id(provider_id)
        if key in self._reserved and not (
            official and normalize_provider_id(self._provider_of_file.get(path.name, "")) == key
        ):
            self._fail(
                path,
                "provider.id",
                f"'{provider_id}' is the ID of a provider Invoke ships; only its own official file may define it "
                "(edit that file, or choose another ID)",
            )
            return True
        other = self._provider_files.get(key)
        if other is None:
            return False
        self._fail(
            path,
            "provider.id",
            f"duplicate provider id '{provider_id}': a provider with the same ID (ignoring case, '-' and '_') "
            f"is already defined in {other}",
        )
        return True

    def _load_models(self, content: _FileContent, running: tuple[int, ...] | None) -> None:
        for index, model_raw in enumerate(content.models):
            self._load_model(content, index, model_raw, running)

    def _lock(
        self, content: _FileContent, location: str, provider_id: str, model_raw: dict[str, Any], required: str
    ) -> None:
        model_id = model_raw.get("provider_model_id")
        if not isinstance(model_id, str):
            return
        accepted, _ = self._claim(content, location, (provider_id, model_id))
        if not accepted:
            return
        self.locked.append(LockedCatalogModel(provider_id, model_id, required, content.name))

    def _claim(self, content: _FileContent, location: str, key: tuple[str, str]) -> tuple[bool, str | None]:
        """Record that this file defines the model. Returns whether it may (when not, the error is recorded) and the
        official file whose definition it replaced, if any.

        A file that is not official replaces an official definition. If a second such file does the same, the two
        contradict each other: both get an error naming the other, and the official definition stands."""
        owner = self._owners.get(key)
        if owner is None:
            self._owners[key] = _Owner(content.name, location, content.official)
            return True, None
        where = f"{location}.provider_model_id"
        if owner.file == content.name:
            self._fail(content.path, where, f"duplicate model id '{key[1]}'", key)
            return False, None
        if content.official:
            self._fail(
                content.path, where, f"duplicate model id '{key[1]}': it is already defined in {owner.file}", key
            )
            return False, None
        contenders = self._contested.get(key)
        if contenders is not None:
            self._fail(content.path, where, self._conflict_message(key, contenders), key)
            contenders.append(content.name)
            return False, None
        if owner.official:
            self._shadowed[key] = self._forget(key)
            self.overridden.append(OverriddenCatalogModel(key[0], key[1], owner.file, content.name))
            self._owners[key] = _Owner(content.name, location, False)
            return True, owner.file

        # Two non-official files define the model.
        self._contested[key] = [owner.file, content.name]
        self.errors.append(
            CatalogLoadError(
                owner.file, f"{owner.location}.provider_model_id", self._conflict_message(key, [content.name]), *key
            )
        )
        self._fail(content.path, where, self._conflict_message(key, [owner.file]), key)
        self._forget(key)
        shadowed = self._shadowed.pop(key, None)
        if shadowed is not None:
            # They were meant to replace an official definition; that stands.
            models, locked = shadowed
            self.models.extend(models)
            self.locked.extend(locked)
            self._models_by_id.update({(m.provider_id, m.provider_model_id): m for m in models})
            self.overridden = [o for o in self.overridden if (o.provider_id, o.provider_model_id) != key]
            official_file = (models[0].file if models else locked[0].file) if (models or locked) else None
            if official_file is not None:
                self._owners[key] = _Owner(official_file, "", True)
        return False, None

    @staticmethod
    def _conflict_message(key: tuple[str, str], others: list[str]) -> str:
        return f"model '{key[1]}' of provider '{key[0]}' is also defined in {', '.join(others)}"

    def _forget(self, key: tuple[str, str]) -> tuple[list[ExternalCatalogModel], list[LockedCatalogModel]]:
        """Drop a model's loaded definition (usable or locked) and return what was dropped. Its owner record stays for
        the caller to settle."""
        gone = [m for m in self.models if (m.provider_id, m.provider_model_id) == key]
        gone_locked = [m for m in self.locked if (m.provider_id, m.provider_model_id) == key]
        self._models_by_id.pop(key, None)
        self.models = [m for m in self.models if m not in gone]
        self.locked = [m for m in self.locked if m not in gone_locked]
        return gone, gone_locked

    def _resolve_options(
        self,
        path: Path,
        location: str,
        provider: CatalogProvider,
        declared: str | list[Any] | None,
        model: tuple[str | None, str | None],
    ) -> tuple[ExternalModelOption, ...] | None:
        """The options of a model: its inline list, or the provider option set it names. None (recorded as an
        error) when the set is unknown or invalid, or when two options share a key."""
        if declared is None:
            return ()
        if isinstance(declared, str):
            sets = provider.option_sets or {}
            if declared not in sets:
                self._fail(path, location, f"unknown option set '{declared}'", model)
                return None
            raw, source = sets[declared], f"provider.option_sets.{declared}"
        else:
            raw, source = declared, location
        if not _is_unicode(raw):
            self._fail(path, source, _SURROGATE_ERROR, model)
            return None
        try:
            options = _OPTION_LIST.validate_python(raw)
        except ValidationError as exc:
            self._fail_validation(path, exc, source, model)
            return None
        keys = [option.key for option in options]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            self._fail(path, location, f"duplicate option key '{duplicates[0]}'", model)
            return None
        fields = [option.request_field for option in options]
        shared = sorted({field for field in fields if fields.count(field) > 1})
        if shared:
            self._fail(path, location, f"two options write the request field '{shared[0]}'", model)
            return None
        for field in fields:
            nested = next((other for other in fields if other.startswith(field + ".")), None)
            if nested is not None:
                self._fail(path, location, f"request field '{nested}' lies inside the request field '{field}'", model)
                return None
        return tuple(options)

    def _load_model(
        self, content: _FileContent, index: int, model_raw: object, running: tuple[int, ...] | None
    ) -> None:
        path = content.path
        prefix = f"models[{index}]"
        if not isinstance(model_raw, dict):
            self._fail(path, prefix, "expected an object")
            return
        named = model_raw.get("provider_id")
        if named is not None and not isinstance(named, str):
            self._fail(path, f"{prefix}.provider_id", "expected a provider ID")
            return
        if content.has_provider_block:
            if named is not None and named != content.provider_id:
                self._fail(
                    path,
                    f"{prefix}.provider_id",
                    f"names provider '{named}', but this file defines '{content.provider_id}'",
                )
                return
            provider_id = content.provider_id
        else:
            provider_id = named or content.provider_id
        if provider_id is None:
            self._fail(path, f"{prefix}.provider_id", "no provider: name one here or in the file's 'provider_id'")
            return
        model_id = model_raw.get("provider_model_id")
        ids = (provider_id, model_id if isinstance(model_id, str) else None)
        if not _is_unicode(model_raw):
            self._fail(path, prefix, _SURROGATE_ERROR, ids)
            return

        if provider_id in self._locked_providers:
            self._lock(content, prefix, provider_id, model_raw, self._locked_providers[provider_id])
            return
        provider = self.providers.get(provider_id)
        if provider is None:
            # Where the provider was named: on the model, or once for the whole file.
            where = f"{prefix}.provider_id" if named is not None else "provider_id"
            self._fail(path, where, f"unknown provider '{provider_id}'", ids)
            return
        protocol = self._protocols[provider_id]

        state = self._check_version(path, model_raw, prefix, running, ids)
        if state == "locked":
            self._lock(content, prefix, provider_id, model_raw, model_raw["min_invoke_version"])
        if state != "usable":
            return

        try:
            model = CatalogModel.model_validate(model_raw)
        except ValidationError as exc:
            self._fail_validation(path, exc, prefix, ids)
            return
        profile = None
        if model.protocol_profile is not None:
            try:
                profile = protocol.Profile.model_validate(model.protocol_profile)
            except ValidationError as exc:
                self._fail_validation(path, exc, f"{prefix}.protocol_profile", ids)
                return
        unsupported = protocol.unsupported_capabilities(model.capabilities, profile)
        if unsupported:
            message = f"the '{protocol.protocol_id}' protocol does not send: {', '.join(unsupported)}"
            self._fail(path, f"{prefix}.capabilities", message, ids)
            return
        options = self._resolve_options(path, f"{prefix}.options", provider, model.options, ids)
        if options is None:
            return
        key = (provider_id, model.provider_model_id)
        accepted, replaced = self._claim(content, prefix, key)
        if not accepted:
            return

        entry = ExternalCatalogModel(
            provider_id=provider_id,
            provider_model_id=model.provider_model_id,
            name=model.name,
            description=model.description,
            capabilities=model.capabilities,
            default_settings=model.default_settings,
            panel_schema=model.panel_schema,
            profile=profile,
            options=options,
            file=content.name,
            overrides=replaced,
        )
        self._models_by_id[key] = entry
        self.models.append(entry)
