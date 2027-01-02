"""
SQL implementation of the ModelRecordServiceBase API, on the database layer.

Typical usage:

  from invokeai.app.services.model_records import ModelRecordChanges, ModelRecordServiceSQL
  store = ModelRecordServiceSQL(database, logger)

  # adding - the config's key becomes the record's key
  store.add_model(config)

  # updating
  store.update_model(config.key, ModelRecordChanges(name="new name"))

  # checking for existence
  if store.exists(config.key):
      print("yes")

  # fetching a config
  config = store.get_model(config.key)

  # deleting
  store.del_model(config.key)

  # searching
  configs = store.search_by_path("/tmp/pokemon.bin")
  configs = store.search_by_hash("750a499f35e43b7e1b4d15c207aa2f01")
  configs = store.search_by_attr(base_model=BaseModelType.StableDiffusion2, model_type=ModelType.Main)
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Union

import pydantic
from pydantic import ValidationError

from invokeai.app.services.model_records.model_records_base import (
    DuplicateModelException,
    ModelRecordChanges,
    ModelRecordOrderBy,
    ModelRecordServiceBase,
    UnknownModelException,
)
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import UniqueViolation
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.queries.models import MAX_KEY_LENGTH, MAX_PATH_LENGTH
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Config_Base
from invokeai.backend.model_manager.configs.controlnet import ControlAdapterDefaultSettings
from invokeai.backend.model_manager.configs.default_settings import (
    LEGACY_FP8_SWITCH_CHOICES,
    MainModelDefaultSettings,
    resolve_weight_storage,
)
from invokeai.backend.model_manager.configs.external_api import (
    EXTERNAL_CATALOG_ONLY_CAPABILITIES,
    ExternalApiModelConfig,
)
from invokeai.backend.model_manager.configs.factory import (
    SINGLE_FILE_MODEL_SUFFIXES,
    AnyModelConfig,
    ModelConfigFactory,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType


def _construct_config_for_type(fields: dict, target_type: ModelType) -> AnyModelConfig:
    """Try every config class whose `type` default matches `target_type` and return the first that validates.

    Used when changing a model's type via the update endpoint: the existing record's `format`/`variant`
    fields belong to the old class and may not have a discriminator match in the new type space, so we
    fall back to constructing each candidate class directly with whatever fields it accepts.

    More than one class of a type can validate from the same stripped fields -- TextLLM has a folder and a
    single-file class -- so the candidates are tried in a fixed order rather than in the iteration order of
    `CONFIG_CLASSES`, a set. The single-file classes (`Checkpoint_Config_Base`) come first when the record's path
    is a model file and last otherwise; ties go by class name.
    """
    is_file = Path(str(fields.get("path", ""))).suffix.lower() in SINGLE_FILE_MODEL_SUFFIXES
    candidates = sorted(
        (
            candidate_class
            for candidate_class in Config_Base.CONFIG_CLASSES
            if (type_field := candidate_class.model_fields.get("type")) is not None
            and type_field.default == target_type
        ),
        key=lambda candidate_class: (
            issubclass(candidate_class, Checkpoint_Config_Base) != is_file,
            candidate_class.__name__,
        ),
    )
    last_error: Exception | None = None
    for candidate_class in candidates:
        try:
            return candidate_class(**fields)  # type: ignore[return-value]
        except ValidationError as e:
            last_error = e
    if last_error is not None:
        raise last_error
    raise ValidationError.from_exception_data(
        f"No model config class found for type={target_type!r}",
        line_errors=[],
    )


def _check_path_length(path: str) -> None:
    if len(path) > MAX_PATH_LENGTH:
        raise ValueError(f"A model's path can be at most {MAX_PATH_LENGTH} characters long")


def _changed_value(changes: ModelRecordChanges, field_name: str, record: AnyModelConfig) -> object:
    """The value `changes` sets for `field_name`.

    Omitted nested fields leave the stored values alone, so a client that cannot see a choice never clobbers it. A
    legacy FP8 switch updates the selector only when its effective storage choice changes.
    """
    value = getattr(changes, field_name)
    stored = getattr(record, field_name, None)
    if (
        field_name == "default_settings"
        and isinstance(value, MainModelDefaultSettings)
        and value.model_fields_set == {"fp8_storage"}
        and record.type in (ModelType.ControlNet, ModelType.T2IAdapter)
        and changes.type in (None, record.type)
    ):
        return ControlAdapterDefaultSettings(
            preprocessor=getattr(stored, "preprocessor", None), fp8_storage=value.fp8_storage
        )
    if field_name == "default_settings" and isinstance(value, MainModelDefaultSettings):
        if not isinstance(stored, MainModelDefaultSettings):
            stored = MainModelDefaultSettings()

        fields = value.model_fields_set
        updates = {
            field: getattr(stored, field) for field in MainModelDefaultSettings.model_fields if field not in fields
        }

        if "weight_storage" in fields:
            choice = value.weight_storage
            updates["weight_storage"] = choice
            updates["fp8_storage"] = True if choice == "fp8" else None
        elif "fp8_storage" in fields:
            current = resolve_weight_storage(stored)
            if value.fp8_storage is True:
                if current not in LEGACY_FP8_SWITCH_CHOICES:
                    # Let the old switch express legacy FP8 when no selector was sent.
                    updates.update(weight_storage=None, fp8_storage=True)
                else:
                    updates["fp8_storage"] = True if current == "fp8" else None
            elif current in LEGACY_FP8_SWITCH_CHOICES:
                updates.update(weight_storage="default", fp8_storage=None)
            else:
                updates["fp8_storage"] = None

        return value.model_copy(update=updates) if updates else value
    return value


def _storage_state(record: AnyModelConfig) -> tuple[str, tuple[str, ...], bool]:
    """The record's storage choice, selector provenance and the choices its class and contents offer."""
    from invokeai.backend.model_manager.load.fp8_capability import weight_storage_options_for_config

    settings = getattr(record, "default_settings", None)
    return (
        resolve_weight_storage(settings),
        weight_storage_options_for_config(record),
        getattr(settings, "weight_storage", None) is not None,
    )


def _validate_new_weight_storage(record: AnyModelConfig, previous: tuple[str, tuple[str, ...], bool]) -> None:
    """Refuse a choice the updated record does not offer.

    The choice is checked when it changed or when the record's options changed, so a class change cannot carry a
    converted choice into a class that cannot honour it. An unrelated edit of a record whose stored choice is no longer
    offered stays allowed. Adding an explicit selector to legacy FP8 is a change even when both resolve to `fp8`; an
    echoed selector already stored on the record stays unchanged. A legacy FP8 choice is checked against its loader's
    verdict, any other choice against the record's options.
    """
    if _storage_state(record) == previous:
        return

    from invokeai.backend.model_manager.load.fp8_capability import weight_storage_refusal

    if (reason := weight_storage_refusal(record)) is not None:
        raise ValueError(reason)


# What an older Invoke (7.0, `extra="forbid"`) accepts of an external record's fields. The catalog overlays everything
# else at runtime, so none of it needs storing, and an unknown key (even a null) would make that build drop the record.
_OLD_PANEL_CONTROLS = frozenset({"reference_images", "dimensions", "seed"})
_OVERLAID_CAPABILITIES = ("supports_strength", "min_input_images")
_OVERLAID_DEFAULT_SETTINGS = ("steps", "guidance", "strength")


def _stored_json(config: AnyModelConfig) -> str:
    """The JSON a record is stored as. Empty roles are left out: a config with `extra="forbid"` would make an older
    build, which has no `roles` field, drop the record. The response-only `weight_storage_options` is never stored.
    An external model's `options` and its definition status (`definition_missing`, `definition_error`,
    `overridden_by`, `locked_version`) are an API overlay from the catalog and are never stored, nor are the
    capability, default setting and panel control fields an older build does not know (`max_total_images`,
    `max_input_images`, `min_image_pixels`, `max_aspect_ratio`, `supports_strength`, `min_input_images`, `steps`,
    `guidance`, `strength`): they come from the catalog at runtime."""
    exclude: dict[str, object] = {"weight_storage_options": True}
    if not config.roles:
        exclude["roles"] = True
    if not isinstance(config, ExternalApiModelConfig):
        return config.model_dump_json(exclude=exclude)
    exclude["options"] = True
    exclude.update(dict.fromkeys(("definition_missing", "definition_error", "overridden_by", "locked_version"), True))
    exclude["capabilities"] = dict.fromkeys((*EXTERNAL_CATALOG_ONLY_CAPABILITIES, *_OVERLAID_CAPABILITIES), True)
    exclude["default_settings"] = dict.fromkeys(_OVERLAID_DEFAULT_SETTINGS, True)
    document = config.model_dump(mode="json", exclude=exclude)
    panel_schema = document.get("panel_schema")
    if panel_schema:
        for section, controls in panel_schema.items():
            panel_schema[section] = [c for c in controls if c["name"] in _OLD_PANEL_CONTROLS]
    return json.dumps(document)


def _parse(config: str) -> AnyModelConfig:
    return ModelConfigFactory.from_dict(json.loads(config))


class ModelRecordServiceSQL(ModelRecordServiceBase):
    """Implementation of the ModelConfigStore ABC using a SQL database."""

    def __init__(self, database: Database, logger: logging.Logger):
        super().__init__()
        self._queries = database.queries
        self._logger = logger

    def assert_unique_name_for_registration(self, name: str) -> None:
        """Raise DuplicateModelException when another model already uses this normalized name."""
        if self._queries.models.has_conflicting_name(name):
            raise DuplicateModelException(f"A model with name '{name}' is already installed")

    def add_model(self, config: AnyModelConfig, *, require_unique_name: bool = False) -> AnyModelConfig:
        """
        Add a model to the database.

        :param config: Model configuration record; its key becomes the record's key.
        :param require_unique_name: Reject another model with the same trimmed, case-insensitive name.

        Raises DuplicateModelException when a model with the same path or key is installed, and ValueError when
        its key or path is longer than a record holds.
        """
        if len(config.key) > MAX_KEY_LENGTH:
            raise ValueError(f"A model's key can be at most {MAX_KEY_LENGTH} characters long")
        _check_path_length(config.path)
        stored = _stored_json(config)
        try:
            if require_unique_name:

                def insert_and_check_name(q: Queries) -> None:
                    # The insert makes competing same-name registrations contend in the locking current read below.
                    q.models.insert(config.key, stored)
                    if q.models.has_conflicting_name_for_registration(config.key, config.name):
                        raise DuplicateModelException(f"A model with name '{config.name}' is already installed")

                self._queries.run(insert_and_check_name)
            else:
                self._queries.models.insert(config.key, stored)
        except UniqueViolation as error:
            if self._queries.models.at_path(str(config.path)):
                raise DuplicateModelException(f"A model with path '{config.path}' is already installed") from error
            raise DuplicateModelException(f"A model with key '{config.key}' is already installed") from error
        return _parse(stored)

    def del_model(self, key: str) -> None:
        """
        Delete a model.

        :param key: Unique key for the model to be deleted

        Can raise an UnknownModelException
        """
        if not self._queries.models.delete(key):
            raise UnknownModelException("model not found")

    def update_model(self, key: str, changes: ModelRecordChanges, allow_class_change: bool = False) -> AnyModelConfig:
        # Every set field is copied into the stored config, so a different key would be written into the blob while
        # the row keeps the old one: a record nothing can look up by the key it reports.
        if "key" in changes.model_fields_set and changes.key != key:
            raise ValueError("A model's key cannot be changed")

        def apply(q: Queries) -> str:
            # Locked, so that a concurrent update applies its changes to this one's result, not beside it.
            stored = q.models.lock(key)
            if stored is None:
                raise UnknownModelException("model not found")
            record = _parse(stored)
            previous = _storage_state(record)

            if allow_class_change:
                # The changes may cause the model config class to change. To handle this, we need to construct the new
                # class from scratch rather than trying to modify the existing instance in place.
                #
                # 1. Convert the existing record to a dict
                # 2. Apply the changes to the dict
                # 3. Attempt to create a new model config from the updated dict

                original = record

                # 1. Convert the existing record to a dict
                record_as_dict = record.model_dump()

                # 2. Apply the changes to the dict
                for field_name in changes.model_fields_set:
                    record_as_dict[field_name] = _changed_value(changes, field_name, original)

                # 3. Attempt to create a new model config from the updated dict.
                #
                # When the model type is being changed, the previous record's `format` and `variant` likely
                # belong to the old config class and won't validate against the new one (e.g. switching a
                # Qwen3 encoder to a Text LLM keeps format=qwen3_encoder, which has no matching discriminator
                # under text_llm). If the initial validation fails and the type changed, retry with stale
                # format/variant fields stripped so the new class can apply its own defaults.
                type_changed = "type" in changes.model_fields_set and changes.type != record.type
                if type_changed:
                    # Roles are derived by identification from the files. A manual type change discards them;
                    # Re-identify restores them.
                    record_as_dict["roles"] = []
                try:
                    record = ModelConfigFactory.from_dict(record_as_dict)
                except ValidationError:
                    if not type_changed:
                        raise
                    fallback_dict = dict(record_as_dict)
                    for stale_field in ("format", "variant"):
                        if stale_field not in changes.model_fields_set:
                            fallback_dict.pop(stale_field, None)
                    record = _construct_config_for_type(fallback_dict, changes.type)

                # Validation ignores keys the resulting class has no field for, so without this check a change it
                # cannot store would be dropped while the update reports success. None clears a value, and a field
                # of the original class may be dropped by a class change; neither is refused.
                unstorable = sorted(
                    field_name
                    for field_name in changes.model_fields_set
                    if getattr(changes, field_name) is not None
                    and field_name not in type(original).model_fields
                    and field_name not in type(record).model_fields
                )
                if unstorable:
                    raise ValueError(f"Model '{original.name}' does not support {', '.join(unstorable)}")
            else:
                # We are not allowing the model config class to change, so we can just update the existing instance in
                # place. If the changes are invalid for the existing class, an exception will be raised by pydantic.
                for field_name in changes.model_fields_set:
                    setattr(record, field_name, _changed_value(changes, field_name, record))

            _validate_new_weight_storage(record, previous)

            # If we get this far, the updated model config is valid, so we can save it to the database.
            if "path" in changes.model_fields_set:
                _check_path_length(record.path)
            updated = _stored_json(record)
            q.models.save(key, updated)
            return updated

        return _parse(self._queries.run(apply))

    def replace_model(self, key: str, new_config: AnyModelConfig) -> AnyModelConfig:
        if key != new_config.key:
            raise ValueError("key does not match new_config.key")
        stored = _stored_json(new_config)
        if not self._queries.models.save(key, stored):
            raise UnknownModelException("model not found")
        return _parse(stored)

    def get_model(self, key: str) -> AnyModelConfig:
        """
        Retrieve the ModelConfigBase instance for the indicated model.

        :param key: Key of model config to be fetched.

        Exceptions: UnknownModelException
        """
        stored = self._queries.models.get(key)
        if stored is None:
            raise UnknownModelException("model not found")
        return _parse(stored)

    def exists(self, key: str) -> bool:
        """
        Return True if a model with the indicated key exists in the databse.

        :param key: Unique key for the model to be deleted
        """
        return self._queries.models.exists(key)

    def search_by_attr(
        self,
        model_name: Optional[str] = None,
        base_model: Optional[BaseModelType] = None,
        model_type: Optional[ModelType] = None,
        model_format: Optional[ModelFormat] = None,
        order_by: ModelRecordOrderBy = ModelRecordOrderBy.Default,
        direction: SQLiteDirection = SQLiteDirection.Ascending,
    ) -> List[AnyModelConfig]:
        """
        Return models matching name, base and/or type.

        :param model_name: Filter by name of model (optional)
        :param base_model: Filter by base model (optional)
        :param model_type: Filter by type of model (optional)
        :param model_format: Filter by model format (e.g. "diffusers") (optional)
        :param order_by: Result order
        :param direction: Result direction

        If none of the optional filters are passed, will return all
        models in the database.
        """
        assert isinstance(order_by, ModelRecordOrderBy)
        configs = self._queries.models.search(
            name=model_name,
            base=base_model,
            model_type=model_type,
            model_format=model_format,
            order_by=order_by.value,
            descending=direction == SQLiteDirection.Descending,
        )

        # Parse the model configs.
        results: list[AnyModelConfig] = []
        for config in configs:
            try:
                model_config = _parse(config)
            except pydantic.ValidationError as e:
                # We catch this error so that the app can still run if there are invalid model configs in the database.
                # One reason that an invalid model config might be in the database is if someone had to rollback from a
                # newer version of the app that added a new model type.
                row_data = f"{config[:64]}..." if len(config) > 64 else config
                try:
                    name = json.loads(config).get("name", "<unknown>")
                except Exception:
                    name = "<unknown>"
                self._logger.warning(
                    f"Skipping invalid model config in the database with name {name}. Ignoring this model. ({row_data})"
                )
                self._logger.warning(f"Validation error: {e}")
            else:
                results.append(model_config)

        return results

    def search_by_path(self, path: Union[str, Path]) -> List[AnyModelConfig]:
        """Return models with the indicated path."""
        return [_parse(config) for config in self._queries.models.at_path(str(path))]

    def search_by_hash(self, hash: str) -> List[AnyModelConfig]:
        """Return models with the indicated hash."""
        return [_parse(config) for config in self._queries.models.with_hash(hash)]

    def get_model_paths(self) -> list[str]:
        return self._queries.models.paths()
