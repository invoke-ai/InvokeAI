import math
import re
import sys
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelSourceType, ModelType

ExternalGenerationMode = Literal["txt2img", "img2img", "inpaint"]
ExternalMaskFormat = Literal["alpha", "binary", "none"]
ExternalPanelControlName = Literal["reference_images", "dimensions", "seed", "steps", "guidance", "strength"]


class ExternalImageSize(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    model_config = ConfigDict(extra="forbid")


class ExternalResolutionPreset(BaseModel):
    label: str = Field(min_length=1, description="Display label, e.g. '1:1 (1K)'")
    aspect_ratio: str = Field(min_length=1, description="Aspect ratio string, e.g. '1:1'")
    image_size: str = Field(min_length=1, description="Image size preset, e.g. '1K'")
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    model_config = ConfigDict(extra="forbid")


class ExternalModelCapabilities(BaseModel):
    modes: list[ExternalGenerationMode] = Field(default_factory=lambda: ["txt2img"])
    supports_reference_images: bool = Field(default=False)
    supports_negative_prompt: bool = Field(default=False)
    supports_seed: bool = Field(default=False)
    supports_guidance: bool = Field(default=False)
    supports_steps: bool = Field(default=False)
    supports_strength: bool = Field(
        default=False, description="The model takes a denoising strength for img2img and inpaint"
    )
    max_images_per_request: int | None = Field(default=None, gt=0)
    max_image_size: ExternalImageSize | None = Field(default=None)
    allowed_aspect_ratios: list[str] | None = Field(default=None)
    aspect_ratio_sizes: dict[str, ExternalImageSize] | None = Field(default=None)
    resolution_presets: list[ExternalResolutionPreset] | None = Field(default=None)
    max_reference_images: int | None = Field(
        default=None,
        gt=0,
        description="Most input images a request may carry: the init image and the reference images together",
    )
    min_input_images: int | None = Field(
        default=None,
        gt=0,
        description="Fewest input images (init image and reference images together) a request must carry in every "
        "mode; set on models that only edit",
    )
    mask_format: ExternalMaskFormat = Field(default="none")
    input_image_required_for: list[ExternalGenerationMode] | None = Field(default=None)
    max_total_images: int | None = Field(
        default=None, gt=0, description="Most images a request may carry, counting inputs and outputs together"
    )
    max_input_images: int | None = Field(
        default=None, gt=0, description="Most input images a request may send: the init image plus the references"
    )
    min_image_pixels: int | None = Field(default=None, gt=0, description="Smallest output area, width x height")
    max_aspect_ratio: float | None = Field(
        default=None, ge=1, description="Largest output aspect ratio, long side over short side"
    )

    model_config = ConfigDict(extra="forbid")


# Capability limits that only the catalog sets. They are never stored with a model record, so a build that predates
# them still reads the record, and a record always follows the catalog's current value.
EXTERNAL_CATALOG_ONLY_CAPABILITIES = ("max_total_images", "max_input_images", "min_image_pixels", "max_aspect_ratio")


class ExternalApiModelDefaultSettings(BaseModel):
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    num_images: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)
    guidance: float | None = Field(default=None, ge=0)
    strength: float | None = Field(default=None, ge=0, le=1)

    model_config = ConfigDict(extra="forbid")


class ExternalModelPanelControl(BaseModel):
    name: ExternalPanelControlName
    slider_min: float | None = Field(default=None)
    slider_max: float | None = Field(default=None)
    number_input_min: float | None = Field(default=None)
    number_input_max: float | None = Field(default=None)
    fine_step: float | None = Field(default=None)
    coarse_step: float | None = Field(default=None)
    marks: list[float] | None = Field(default=None)

    model_config = ConfigDict(extra="forbid")


class ExternalModelPanelSchema(BaseModel):
    prompts: list[ExternalModelPanelControl] = Field(default_factory=list)
    image: list[ExternalModelPanelControl] = Field(default_factory=list)
    generation: list[ExternalModelPanelControl] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")


ExternalOptionType = Literal["enum", "boolean", "integer", "number", "string"]
ExternalOptionValue = StrictBool | StrictInt | StrictFloat | StrictStr

_OPTION_KEY = re.compile(r"^[a-z][a-z0-9_]*$")
_REQUEST_FIELD_SEGMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _not_finite(value: object) -> bool:
    """A float that is NaN or infinite, or an int too large for a float (`math.isfinite` raises on those)."""
    if isinstance(value, float):
        return not math.isfinite(value)
    return isinstance(value, int) and abs(value) > sys.float_info.max


def external_option_value_error(option: "ExternalModelOption", value: object) -> str | None:
    """Why `value` is not a valid value of the option, or None when it is (null is checked by the caller)."""
    if option.type == "boolean":
        return None if isinstance(value, bool) else "expected a boolean"
    if option.type == "string":
        return None if isinstance(value, str) else "expected a string"
    if option.type == "enum":
        return None if isinstance(value, str) and value in (option.values or []) else f"expected one of {option.values}"
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not is_number or (option.type == "integer" and isinstance(value, float)):
        return f"expected {'an integer' if option.type == 'integer' else 'a number'}"
    if _not_finite(value):
        return "must be finite"
    if option.min is not None and value < option.min:  # type: ignore[operator]
        return f"must be at least {option.min}"
    if option.max is not None and value > option.max:  # type: ignore[operator]
        return f"must be at most {option.max}"
    return None


class ExternalModelOptionTranslation(BaseModel):
    label: str | None = None
    description: str | None = None
    value_labels: dict[str, str] | None = None

    model_config = ConfigDict(extra="forbid")


class ExternalModelOption(BaseModel):
    """A model-specific request option, declared in the external catalog. The server validates and defaults the
    values a request carries and writes them into the provider request at `request_field`."""

    key: str = Field(description="Identifier of the option; the key in a request's `provider_options`")
    type: ExternalOptionType
    values: list[str] | None = Field(default=None, description="Allowed values of an enum option")
    min: float | None = Field(
        default=None, allow_inf_nan=False, description="Lowest value of an integer or number option"
    )
    max: float | None = Field(
        default=None, allow_inf_nan=False, description="Highest value of an integer or number option"
    )
    step: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Suggested step of an integer or number option"
    )
    default: ExternalOptionValue | None = Field(default=None, description="Value used when a request has none")
    nullable: bool = Field(default=False, description="Null means the provider decides: nothing is sent")
    request_field: str = Field(description="Dotted path in the provider request body that receives the value")
    omit_values: list[ExternalOptionValue] | None = Field(
        default=None, description="Values that are not sent, e.g. ['auto']"
    )
    request_values: dict[str, ExternalOptionValue] | None = Field(
        default=None, description="Wire value to send for an enum value, where it differs from the value itself"
    )
    requires_image_inputs: bool = Field(
        default=False, description="Only used when the request has an init or reference image"
    )
    label: str = Field(min_length=1, description="Display label (English)")
    description: str | None = Field(default=None, description="Help text (English)")
    value_labels: dict[str, str] | None = Field(default=None, description="Display labels of enum values (English)")
    translations: dict[str, ExternalModelOptionTranslation] | None = Field(
        default=None, description="Label, description and value labels per language code"
    )

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _check_declaration(self) -> "ExternalModelOption":
        if not _OPTION_KEY.fullmatch(self.key):
            raise ValueError(f"key '{self.key}' must match {_OPTION_KEY.pattern}")
        if not all(_REQUEST_FIELD_SEGMENT.fullmatch(part) for part in self.request_field.split(".")):
            raise ValueError(f"request_field '{self.request_field}' must be a dotted path of identifiers")
        if self.type == "enum":
            if not self.values:
                raise ValueError("an enum option needs a non-empty 'values' list")
            if len(set(self.values)) != len(self.values):
                raise ValueError("'values' must not repeat a value")
        elif self.values is not None:
            raise ValueError("'values' is only allowed on an enum option")
        if self.type in ("integer", "number"):
            if self.min is not None and self.max is not None and self.min > self.max:
                raise ValueError("'min' must not exceed 'max'")
        elif self.min is not None or self.max is not None or self.step is not None:
            raise ValueError("'min', 'max' and 'step' are only allowed on an integer or number option")
        if self.type != "enum" and (self.value_labels is not None or self.request_values is not None):
            raise ValueError("'value_labels' and 'request_values' are only allowed on an enum option")
        if self.nullable and self.type not in ("enum", "integer", "number"):
            raise ValueError("'nullable' is only allowed on an enum, integer or number option")
        if self.default is None:
            if not self.nullable:
                raise ValueError("a non-nullable option needs a 'default'")
        else:
            error = external_option_value_error(self, self.default)
            if error is not None:
                raise ValueError(f"default {self.default!r}: {error}")
        for value in self.omit_values or []:
            error = external_option_value_error(self, value)
            if error is not None:
                raise ValueError(f"omit_values {value!r}: {error}")
        for wire in (self.request_values or {}).values():
            if _not_finite(wire):
                raise ValueError(f"request_values {wire!r}: must be finite")
        for name, mapping in (("value_labels", self.value_labels), ("request_values", self.request_values)):
            unknown = sorted(set(mapping or {}) - set(self.values or []))
            if unknown:
                raise ValueError(f"'{name}' names values that are not in 'values': {', '.join(unknown)}")
        for language, translation in (self.translations or {}).items():
            unknown = sorted(set(translation.value_labels or {}) - set(self.values or []))
            if unknown:
                raise ValueError(
                    f"translations.{language}.value_labels names values that are not in 'values': {', '.join(unknown)}"
                )
        return self


class ExternalApiModelConfig(Config_Base):
    base: Literal[BaseModelType.External] = Field(default=BaseModelType.External)
    type: Literal[ModelType.ExternalImageGenerator] = Field(default=ModelType.ExternalImageGenerator)
    format: Literal[ModelFormat.ExternalApi] = Field(default=ModelFormat.ExternalApi)

    provider_id: str = Field(min_length=1, description="External provider ID")
    provider_model_id: str = Field(min_length=1, description="Provider-specific model ID")
    capabilities: ExternalModelCapabilities = Field(description="Provider capability matrix")
    default_settings: ExternalApiModelDefaultSettings | None = Field(default=None)
    panel_schema: ExternalModelPanelSchema | None = Field(default=None)
    options: list[ExternalModelOption] | None = Field(
        default=None,
        description="Request options of the model. Filled from the catalog in API responses; never stored.",
    )
    definition_missing: bool = Field(
        default=False,
        description="No catalog entry defines this model (its file is gone or failed to load). The model is locked: "
        "it cannot generate. Filled from the catalog in API responses; never stored.",
    )
    definition_error: str | None = Field(
        default=None,
        description="Why the catalog entry of a model with a missing definition failed to load, when it did. "
        "Filled from the catalog in API responses; never stored.",
    )
    overridden_by: str | None = Field(
        default=None,
        description="The catalog file whose definition of this model replaces the official one. "
        "Filled from the catalog in API responses; never stored.",
    )
    locked_version: str | None = Field(
        default=None,
        description="The Invoke version this model's catalog entry needs, when this Invoke is older: the model "
        "cannot generate. Filled from the catalog in API responses; never stored.",
    )
    tags: list[str] | None = Field(default=None)
    is_default: bool = Field(default=False)

    source_type: ModelSourceType = Field(default=ModelSourceType.External)
    path: str = Field(default="")
    source: str = Field(default="")
    hash: str = Field(default="")
    file_size: int = Field(default=0, ge=0)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _populate_external_fields(self) -> "ExternalApiModelConfig":
        if not self.path:
            self.path = f"external://{self.provider_id}/{self.provider_model_id}"
        if not self.source:
            self.source = self.path
        if not self.hash:
            self.hash = f"external:{self.provider_id}:{self.provider_model_id}"
        return self

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, object]) -> Self:
        raise NotAMatchError("external API models are not probed from disk")
