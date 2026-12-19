"""
Abstract base class for storing and retrieving model configuration records.
"""

from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any, List, Optional, Union

from pydantic import Field, PrivateAttr, field_validator

from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.app.util.model_exclude_null import BaseModelExcludeNull
from invokeai.backend.model_manager.configs.base import SourceURL
from invokeai.backend.model_manager.configs.controlnet import ControlAdapterDefaultSettings
from invokeai.backend.model_manager.configs.external_api import (
    ExternalApiModelDefaultSettings,
    ExternalModelCapabilities,
)
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.lora import LoraModelDefaultSettings
from invokeai.backend.model_manager.configs.main import MainModelDefaultSettings
from invokeai.backend.model_manager.taxonomy import (
    AnimaVariantType,
    BaseModelType,
    ClipVariantType,
    Flux2VariantType,
    Flux3VariantType,
    FluxVariantType,
    Krea2VariantType,
    LTX2VariantType,
    MiniMaxH3VariantType,
    MistralVariantType,
    ModelFormat,
    ModelSourceType,
    ModelType,
    ModelVariantType,
    PiDDecoderVariantType,
    Qwen3VariantType,
    Qwen3VLVariantType,
    Qwen35VariantType,
    QwenImage21VariantType,
    QwenImageVariantType,
    SchedulerPredictionType,
    SD3VariantType,
    WanLoRAVariantType,
    WanVariantType,
    ZImageVariantType,
)


class DuplicateModelException(Exception):
    """Raised on an attempt to add a model with the same key twice."""


class InvalidModelException(Exception):
    """Raised when an invalid model is detected."""


class UnknownModelException(Exception):
    """Raised on an attempt to fetch or delete a model with a nonexistent key."""


class ConfigFileVersionMismatchException(Exception):
    """Raised on an attempt to open a config with an incompatible version."""


class ModelRecordOrderBy(str, Enum):
    """The order in which to return model summaries."""

    Default = "default"  # order by type, base, format and name
    Type = "type"
    Base = "base"
    Name = "name"
    Format = "format"
    Size = "size"
    DateAdded = "created_at"
    DateModified = "updated_at"
    Path = "path"


class ModelRecordChanges(BaseModelExcludeNull):
    """A set of changes to apply to a model."""

    _weight_storage_api: int = PrivateAttr(default=0)

    # Changes applicable to all models
    source: Optional[str] = Field(description="original source of the model", default=None)
    source_type: Optional[ModelSourceType] = Field(description="type of model source", default=None)
    source_api_response: Optional[str] = Field(description="metadata from remote source", default=None)
    source_url: Optional[str] = Field(
        description="User-editable URL for the model (e.g. download page or model page)", default=None
    )
    source_urls: Optional[list[SourceURL]] = Field(
        default=None,
        description="Web pages about the model, set by starters and installs. Users edit source_url instead.",
    )

    @field_validator("source_urls", mode="before")
    @classmethod
    def clear_source_urls_on_null(cls, v: Any) -> Any:
        # The config field is a non-null list, so an explicit null clears it as [] does.
        return [] if v is None else v

    @field_validator("source_url", mode="before")
    @classmethod
    def validate_source_url(cls, v: Any) -> Optional[str]:
        if v is None or v == "":
            return None
        if not isinstance(v, str):
            raise ValueError("source_url must be a string")
        if not v.startswith(("https://", "http://")):
            raise ValueError("source_url must be an http or https URL")
        return v

    name: Optional[str] = Field(description="Name of the model.", default=None)
    path: Optional[str] = Field(description="Path to the model.", default=None)
    description: Optional[str] = Field(description="Model description", default=None)
    base: Optional[BaseModelType] = Field(description="The base model.", default=None)
    type: Optional[ModelType] = Field(description="Type of model", default=None)
    # Deliberately NOT validated here. This model is the *update* body as well as the install body, and the model
    # edit form posts the whole record back (`ModelEdit.tsx` seeds the form from the config, key included), so a
    # validator on this field makes a model whose key predates key validation impossible to edit: FastAPI answers
    # 422 before the handler runs, and the UI offers no way to change a key. The same model is also re-parsed from
    # install markers written by older versions during startup recovery. The key is validated where an install
    # adopts one (`install_model`) and again at every join that builds a path out of it.
    key: Optional[str] = Field(description="Database ID for this model", default=None)

    hash: Optional[str] = Field(description="hash of model file", default=None)
    file_size: Optional[int] = Field(description="Size of model file", default=None)
    format: Optional[str] = Field(description="format of model file", default=None)
    trigger_phrases: Optional[set[str]] = Field(description="Set of trigger phrases for this model", default=None)
    default_settings: Optional[
        MainModelDefaultSettings
        | LoraModelDefaultSettings
        | ControlAdapterDefaultSettings
        | ExternalApiModelDefaultSettings
    ] = Field(description="Default settings for this model", default=None)

    # External API model changes
    provider_id: Optional[str] = Field(description="External provider identifier", default=None)
    provider_model_id: Optional[str] = Field(description="External provider model identifier", default=None)
    capabilities: Optional[ExternalModelCapabilities] = Field(
        description="External model capabilities",
        default=None,
    )
    cpu_only: Optional[bool] = Field(description="Whether this model should run on CPU only", default=None)

    # Checkpoint-specific changes
    # TODO(MM2): Should we expose these? Feels footgun-y...
    variant: Optional[
        ModelVariantType
        | ClipVariantType
        | FluxVariantType
        | Flux2VariantType
        | Flux3VariantType
        | ZImageVariantType
        | QwenImageVariantType
        | WanVariantType
        | WanLoRAVariantType
        | SD3VariantType
        | Qwen3VariantType
        | Qwen3VLVariantType
        | Qwen35VariantType
        | AnimaVariantType
        | Krea2VariantType
        | QwenImage21VariantType
        | MiniMaxH3VariantType
        | LTX2VariantType
        | MistralVariantType
        | PiDDecoderVariantType
    ] = Field(description="The variant of the model.", default=None)
    prediction_type: Optional[SchedulerPredictionType] = Field(
        description="The prediction type of the model.", default=None
    )
    config_path: Optional[str] = Field(description="Path to config file for model", default=None)


class ModelRecordServiceBase(ABC):
    """Abstract base class for storage and retrieval of model configs."""

    @abstractmethod
    def add_model(self, config: AnyModelConfig, *, require_unique_name: bool = False) -> AnyModelConfig:
        """
        Add a model to the database; the config's key becomes the record's key.

        :param config: Model configuration record.
        :param require_unique_name: Reject a case-insensitive duplicate name when required by the caller.

        Raises DuplicateModelException when a model with the same path or key is installed.
        """
        pass

    @abstractmethod
    def assert_unique_name_for_registration(self, name: str) -> None:
        """Raise DuplicateModelException when a trimmed, case-insensitive model name already exists.

        This read-only check is for early feedback. A later add_model call must repeat it transactionally when name
        uniqueness is required.
        """
        pass

    @abstractmethod
    def del_model(self, key: str) -> None:
        """
        Delete a model.

        :param key: Unique key for the model to be deleted

        Can raise an UnknownModelException
        """
        pass

    @abstractmethod
    def update_model(self, key: str, changes: ModelRecordChanges, allow_class_change: bool = False) -> AnyModelConfig:
        """
        Update the model, returning the updated version.

        :param key: Unique key for the model to be updated.
        :param changes: A set of changes to apply to this model. Changes are validated before being written. A
        model's key cannot change: `changes.key`, if set, must equal `key`, or ValueError is raised.
        :param allow_class_change: If True, allows changes that would change the model config class. For example,
        changing a LoRA into a Main model. This does not disable validation, so the changes must still be valid.
        A non-null change to a field that neither the current nor the resulting config class has raises ValueError
        and nothing is written.
        """
        pass

    @abstractmethod
    def replace_model(self, key: str, new_config: AnyModelConfig) -> AnyModelConfig:
        """
        Replace the model record entirely, returning the new record.

        This is used when we re-identify a model and have a new config object.

        :param key: Unique key for the model to be updated.
        :param new_config: The new model config to write.
        """
        pass

    @abstractmethod
    def get_model(self, key: str) -> AnyModelConfig:
        """
        Retrieve the configuration for the indicated model.

        :param key: Key of model config to be fetched.

        Exceptions: UnknownModelException
        """
        pass

    @abstractmethod
    def get_model_paths(self) -> list[str]:
        """Return the path of every model record, also of a record whose config no longer validates."""
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """
        Return True if a model with the indicated key exists in the database.

        :param key: Unique key for the model to be deleted
        """
        pass

    @abstractmethod
    def search_by_path(
        self,
        path: Union[str, Path],
    ) -> List[AnyModelConfig]:
        """Return the model(s) having the indicated path."""
        pass

    @abstractmethod
    def search_by_hash(
        self,
        hash: str,
    ) -> List[AnyModelConfig]:
        """Return the model(s) having the indicated original hash."""
        pass

    @abstractmethod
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

        If none of the optional filters are passed, will return all
        models in the database.
        """
        pass

    def all_models(self) -> List[AnyModelConfig]:
        """Return all the model configs in the database."""
        return self.search_by_attr()

    def model_info_by_name(self, model_name: str, base_model: BaseModelType, model_type: ModelType) -> AnyModelConfig:
        """
        Return information about a single model using its name, base type and model type.

        If there are more than one model that match, raises a DuplicateModelException.
        If no model matches, raises an UnknownModelException
        """
        model_configs = self.search_by_attr(model_name=model_name, base_model=base_model, model_type=model_type)
        if len(model_configs) > 1:
            raise DuplicateModelException(
                f"More than one model matched the search criteria: base_model='{base_model}', model_type='{model_type}', model_name='{model_name}'."
            )
        if len(model_configs) == 0:
            raise UnknownModelException(
                f"More than one model matched the search criteria: base_model='{base_model}', model_type='{model_type}', model_name='{model_name}'."
            )
        return model_configs[0]
