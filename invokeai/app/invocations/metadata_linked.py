# Adopted from @skunworkxdark's metadata nodes (MIT License)
# https://github.com/skunkworxdark/metadata-linked-nodes
# Thanks to @skunworkxdark for the original implementation!

import copy
import math
from typing import Any, Callable, Dict, Optional, TypeVar, Union

from pydantic import model_validator

from invokeai.app.invocations.anima.anima_denoise import AnimaDenoiseInvocation
from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    Input,
    InputField,
    MetadataField,
    OutputField,
    TensorField,
    UIType,
    WithMetadata,
)
from invokeai.app.invocations.flux.flux_denoise import FluxDenoiseInvocation
from invokeai.app.invocations.metadata import (
    LatentsMetaOutput,
    MetadataOutput,
    build_denoise_metadata,
    unwrap_metadata_value,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS as CORE_LABELS,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_BOOL as CORE_LABELS_BOOL,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_FLOAT as CORE_LABELS_FLOAT,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_INTEGER as CORE_LABELS_INTEGER,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_MAIN_MODEL as CORE_LABELS_MAIN_MODEL,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_MODEL as CORE_LABELS_MODEL,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_SCHEDULER as CORE_LABELS_SCHEDULER,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_SDXL_MODEL as CORE_LABELS_SDXL_MODEL,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_STRING as CORE_LABELS_STRING,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_LABELS_VAE as CORE_LABELS_VAE,
)
from invokeai.app.invocations.metadata_constants import (
    CUSTOM_LABEL as CUSTOM_LABEL,
)
from invokeai.app.invocations.model import (
    CLIPField,
    LoRAField,
    LoRALoaderOutput,
    ModelIdentifierField,
    Qwen3EncoderField,
    SDXLLoRALoaderOutput,
    UNetField,
    VAEField,
    VAEOutput,
    WanTransformerField,
)
from invokeai.app.invocations.primitives import (
    BooleanCollectionOutput,
    BooleanOutput,
    FloatCollectionOutput,
    FloatOutput,
    IntegerCollectionOutput,
    IntegerOutput,
    StringCollectionOutput,
    StringOutput,
)
from invokeai.app.invocations.scheduler import SchedulerOutput
from invokeai.app.invocations.sd.controlnet import ControlField, ControlNetInvocation
from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation
from invokeai.app.invocations.sd.ip_adapter import IPAdapterField, IPAdapterInvocation
from invokeai.app.invocations.sd.t2i_adapter import T2IAdapterField, T2IAdapterInvocation
from invokeai.app.invocations.wan.wan_lora_loader import (
    WanLoRALoaderOutput,
    WanLoRATarget,
    _assert_is_wan_lora,
    _assert_lora_variant_matches_main,
    _correct_inert_low_routing,
    _resolve_target,
)
from invokeai.app.invocations.z_image.z_image_denoise import ZImageDenoiseInvocation
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.stable_diffusion.schedulers.schedulers import SCHEDULER_NAME_VALUES
from invokeai.version import __version__

T = TypeVar("T")


def append_list(item_cls: type[T], new_item: T, items: Union[T, list[T], None] = None) -> list[T]:
    """Combines any number of items or lists into a single list,
    ensuring consistency in type.

    Args:
        item_cls: The expected type of elements in the list.
        items: An existing list or single item of type `item_cls`.
        new_items: Additional item(s) to append. (default=None)

    Returns:
        The updated list containing valid items.

    Raises:
        ValueError: If any item in the list or new_item is not of the expected type.
    """

    if not isinstance(new_item, item_cls):
        raise ValueError(f"Invalid new_item type in: {new_item},  expected {item_cls}")

    if items is None:
        return [new_item]

    result: list[T] = []

    if isinstance(items, item_cls):
        result.append(items)
    elif isinstance(items, list) and all(isinstance(i, item_cls) for i in items):
        result.extend(items)
    else:
        raise ValueError(f"Invalid items type in: {items},  expected {item_cls}")

    result.append(new_item)
    return result


def validate_custom_label(
    model: Union[
        "MetadataItemLinkedInvocation",
        "MetadataToStringInvocation",
        "MetadataToIntegerInvocation",
        "MetadataToFloatInvocation",
        "MetadataToBoolInvocation",
        "MetadataToSchedulerInvocation",
        "MetadataToModelInvocation",
        "MetadataToSDXLModelInvocation",
        "MetadataToVAEInvocation",
    ],
):
    if model.label == CUSTOM_LABEL:
        if model.custom_label is None or model.custom_label.strip() == "":
            raise ValueError("You must enter a Custom Label")
    return model


def extract_model_key(
    metadata: dict[str, Any],
    label: Union[str, None],
    default_key: str,
    model_type: ModelType,
    context: InvocationContext,
) -> str:
    """
    Extracts a model key from the metadata based on the given label.

    Args:
        metadata (dict): The metadata root dictionary.
        label (str): The label to search for.
        default_key (str): The default model key to return if not found.
        model_type (ModelType): model_type to use in the search if a model name_is found in the metadata
        context (object): The context object containing models.

    Returns:
        Model key
    """

    if label in metadata and isinstance(metadata[label], dict):
        entry = metadata[label]
        if "key" in entry:
            key = entry["key"]
            if key is not None and context.models.exists(key):
                get_config = getattr(context.models, "get_config", None)
                if callable(get_config):
                    cfg = get_config(key)
                    cfg_type = getattr(cfg, "type", None)
                    if isinstance(cfg_type, (ModelType, str)) and cfg_type != model_type:
                        _warn(
                            context,
                            f"Metadata label '{label}' references model '{key}' of type '{cfg_type}', "
                            f"expected '{model_type}'; ignoring key.",
                        )
                    else:
                        return key
                else:
                    return key
        search_by_attrs = getattr(context.models, "search_by_attrs", None)
        if callable(search_by_attrs):
            if "name" in entry:
                search_model = search_by_attrs(name=entry["name"], type=model_type)
                if len(search_model) > 0:
                    return search_model[0].key
            if "model_name" in entry:
                search_model = search_by_attrs(name=entry["model_name"], type=model_type)
                if len(search_model) > 0:
                    return search_model[0].key

    return default_key


def get_model(
    model_key: str,
    context: InvocationContext,
) -> ModelIdentifierField:
    """
    Gets a model based upon a model_key

    Args:
        mode_key (str): The model key to get
        context (object): The context object containing models.

    Returns:
        ModelIdentifierField
    """
    if not context.models.exists(model_key):
        raise Exception(f"Unknown model: {model_key}")

    x = context.models.get_config(model_key)
    return ModelIdentifierField.from_config(x)


@invocation(
    "metadata_item_linked",
    title="Metadata Item Linked",
    tags=["metadata"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Beta,
)
class MetadataItemLinkedInvocation(BaseInvocation, WithMetadata):
    """Used to Create/Add/Update a value into a metadata label"""

    label: CORE_LABELS = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    value: Any = InputField(description=FieldDescriptions.metadata_item_value, ui_type=UIType.Any)

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def _validate_invoke_fields(self) -> None:
        # Upstream optional output ports (e.g. anima_model_loader.qwen3_5_encoder or sd3_model_loader.t5_encoder)
        # resolve to None when the selected model omits that submodel; allow value=None and skip it in invoke().
        if "value" not in self.model_fields_set:
            super()._validate_invoke_fields()

    def invoke(self, context: InvocationContext) -> MetadataOutput:
        data: Dict[str, Any] = {} if self.metadata is None else dict(self.metadata.root)
        if self.value is not None:
            k = self.custom_label if self.label == CUSTOM_LABEL else self.label
            v = unwrap_metadata_value(self.value, label=k)
            if v is not None:
                data.update({str(k): v})
        data.update({"app_version": __version__})

        return MetadataOutput(metadata=MetadataField.model_validate(data))


@invocation(
    "metadata_from_image",
    title="Metadata From Image",
    tags=["metadata"],
    category="metadata",
    version="1.0.1",
    classification=Classification.Beta,
)
class MetadataFromImageInvocation(BaseInvocation):
    """Used to create a core metadata item then Add/Update it to the provided metadata"""

    image: ImageField = InputField(description=FieldDescriptions.image)

    def invoke(self, context: InvocationContext) -> MetadataOutput:
        data: Dict[str, Any] = {}
        image_metadata = context.images.get_metadata(self.image.image_name)
        if image_metadata is not None:
            data.update(image_metadata.root)

        return MetadataOutput(metadata=MetadataField.model_validate(data))


def _coerce_str(val: Any) -> Optional[str]:
    if val is None or isinstance(val, (dict, list)):
        return None
    return str(val)


def _coerce_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, str)):
        try:
            return int(val)
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def _coerce_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, str)):
        try:
            return float(val)
        except (ValueError, TypeError):
            return None
    return None


def _coerce_bool(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    return None


def _extract_scalar_metadata(
    metadata: Optional[MetadataField],
    label: str,
    custom_label: Optional[str],
    default_value: T,
    coerce: Callable[[Any], Optional[T]],
) -> T:
    data: Dict[str, Any] = {} if metadata is None else metadata.root
    raw = data.get(str(custom_label if label == CUSTOM_LABEL else label))
    if isinstance(raw, list):
        if not raw:
            return default_value
        raw = raw[0]
    coerced = coerce(raw)
    return default_value if coerced is None else coerced


def _extract_collection_metadata(
    metadata: Optional[MetadataField],
    label: str,
    custom_label: Optional[str],
    default_value: list[T],
    coerce: Callable[[Any], Optional[T]],
) -> list[T]:
    data: Dict[str, Any] = {} if metadata is None else metadata.root
    raw = data.get(str(custom_label if label == CUSTOM_LABEL else label))
    if raw is None:
        return default_value
    if isinstance(raw, list):
        result: list[T] = []
        for item in raw:
            coerced = coerce(item)
            if coerced is None:
                return default_value
            result.append(coerced)
        return result
    coerced = coerce(raw)
    return default_value if coerced is None else [coerced]


@invocation(
    "metadata_to_string",
    title="Metadata To String",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToStringInvocation(BaseInvocation, WithMetadata):
    """Extracts a string value of a label from metadata"""

    label: CORE_LABELS_STRING = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: str = InputField(description="The default string to use if not found in the metadata")

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> StringOutput:
        return StringOutput(
            value=_extract_scalar_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_str
            )
        )


@invocation(
    "metadata_to_integer",
    title="Metadata To Integer",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToIntegerInvocation(BaseInvocation, WithMetadata):
    """Extracts an integer value of a label from metadata"""

    label: CORE_LABELS_INTEGER = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: int = InputField(description="The default integer to use if not found in the metadata")

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> IntegerOutput:
        return IntegerOutput(
            value=_extract_scalar_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_int
            )
        )


@invocation(
    "metadata_to_float",
    title="Metadata To Float",
    tags=["metadata"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Beta,
)
class MetadataToFloatInvocation(BaseInvocation, WithMetadata):
    """Extracts a Float value of a label from metadata"""

    label: CORE_LABELS_FLOAT = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: float = InputField(description="The default float to use if not found in the metadata")

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> FloatOutput:
        return FloatOutput(
            value=_extract_scalar_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_float
            )
        )


@invocation(
    "metadata_to_bool",
    title="Metadata To Bool",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToBoolInvocation(BaseInvocation, WithMetadata):
    """Extracts a Boolean value of a label from metadata"""

    label: CORE_LABELS_BOOL = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: bool = InputField(description="The default bool to use if not found in the metadata")

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> BooleanOutput:
        return BooleanOutput(
            value=_extract_scalar_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_bool
            )
        )


@invocation(
    "metadata_to_scheduler",
    title="Metadata To Scheduler",
    tags=["metadata"],
    category="metadata",
    version="1.1.0",
    classification=Classification.Beta,
)
class MetadataToSchedulerInvocation(BaseInvocation, WithMetadata):
    """Extracts a Scheduler value of a label from metadata"""

    label: CORE_LABELS_SCHEDULER = InputField(
        default="scheduler",
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: SCHEDULER_NAME_VALUES = InputField(
        default="euler",
        description="The default scheduler to use if not found in the metadata",
        ui_type=UIType.Scheduler,
    )

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> SchedulerOutput:
        data: Dict[str, Any] = {} if self.metadata is None else self.metadata.root
        output = data.get(str(self.custom_label if self.label == CUSTOM_LABEL else self.label), self.default_value)

        return SchedulerOutput(scheduler=output)


@invocation_output("metadata_to_model_output")
class MetadataToModelOutput(BaseInvocationOutput):
    """String to main model output"""

    model: ModelIdentifierField = OutputField(
        description=FieldDescriptions.main_model,
        title="Model",
    )
    name: str = OutputField(description="Model Name", title="Name")
    unet: UNetField = OutputField(description=FieldDescriptions.unet, title="UNet")
    vae: VAEField = OutputField(description=FieldDescriptions.vae, title="VAE")
    clip: CLIPField = OutputField(description=FieldDescriptions.clip, title="CLIP")


@invocation_output("metadata_to_sdxl_model_output")
class MetadataToSDXLModelOutput(BaseInvocationOutput):
    """String to SDXL main model output"""

    model: ModelIdentifierField = OutputField(
        description=FieldDescriptions.main_model,
        title="Model",
    )
    name: str = OutputField(description="Model Name", title="Name")
    unet: UNetField = OutputField(description=FieldDescriptions.unet, title="UNet")
    clip: CLIPField = OutputField(description=FieldDescriptions.clip, title="CLIP 1")
    clip2: CLIPField = OutputField(description=FieldDescriptions.clip, title="CLIP 2")
    vae: VAEField = OutputField(description=FieldDescriptions.vae, title="VAE")


@invocation(
    "metadata_to_model",
    title="Metadata To Model",
    tags=["metadata"],
    category="metadata",
    version="1.4.0",
    classification=Classification.Beta,
)
class MetadataToModelInvocation(BaseInvocation, WithMetadata):
    """Extracts a Model value of a label from metadata"""

    label: CORE_LABELS_MAIN_MODEL = InputField(
        default="model",
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: ModelIdentifierField = InputField(
        description="The default model to use if not found in the metadata", ui_model_type=ModelType.Main
    )

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> MetadataToModelOutput:
        data = {} if self.metadata is None else self.metadata.root
        label = self.custom_label if self.label == CUSTOM_LABEL else self.label

        model_key = extract_model_key(data, label, self.default_value.key, ModelType.Main, context)
        model = get_model(model_key, context)

        return MetadataToModelOutput(
            model=model,
            name=f"{model.base}: {model.name}",
            unet=UNetField(
                unet=model.model_copy(update={"submodel_type": SubModelType.UNet}),
                scheduler=model.model_copy(update={"submodel_type": SubModelType.Scheduler}),
                loras=[],
            ),
            clip=CLIPField(
                tokenizer=model.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
                text_encoder=model.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
                loras=[],
                skipped_layers=0,
            ),
            vae=VAEField(
                vae=model.model_copy(update={"submodel_type": SubModelType.VAE}),
            ),
        )


@invocation(
    "metadata_to_sdxl_model",
    title="Metadata To SDXL Model",
    tags=["metadata"],
    category="metadata",
    version="1.4.0",
    classification=Classification.Beta,
)
class MetadataToSDXLModelInvocation(BaseInvocation, WithMetadata):
    """Extracts a SDXL Model value of a label from metadata"""

    label: CORE_LABELS_SDXL_MODEL = InputField(
        default="model",
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: ModelIdentifierField = InputField(
        description="The default SDXL Model to use if not found in the metadata",
        ui_model_type=ModelType.Main,
        ui_model_base=BaseModelType.StableDiffusionXL,
    )

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> MetadataToSDXLModelOutput:
        data = {} if self.metadata is None else self.metadata.root
        label = self.custom_label if self.label == CUSTOM_LABEL else self.label

        model_key = extract_model_key(data, label, self.default_value.key, ModelType.Main, context)
        model = get_model(model_key, context)

        return MetadataToSDXLModelOutput(
            model=model,
            name=f"{model.base}: {model.name}",
            unet=UNetField(
                unet=model.model_copy(update={"submodel_type": SubModelType.UNet}),
                scheduler=model.model_copy(update={"submodel_type": SubModelType.Scheduler}),
                loras=[],
            ),
            clip=CLIPField(
                tokenizer=model.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
                text_encoder=model.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
                loras=[],
                skipped_layers=0,
            ),
            clip2=CLIPField(
                tokenizer=model.model_copy(update={"submodel_type": SubModelType.Tokenizer2}),
                text_encoder=model.model_copy(update={"submodel_type": SubModelType.TextEncoder2}),
                loras=[],
                skipped_layers=0,
            ),
            vae=VAEField(
                vae=model.model_copy(update={"submodel_type": SubModelType.VAE}),
            ),
        )


@invocation(
    "denoise_latents_meta",
    title=f"{DenoiseLatentsInvocation.UIConfig.title} + Metadata",
    tags=["latents", "denoise", "txt2img", "t2i", "t2l", "img2img", "i2i", "l2l"],
    category="metadata",
    version="1.7.0",
    classification=Classification.Deprecated,
)
class DenoiseLatentsMetaInvocation(DenoiseLatentsInvocation):
    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        obj = super().invoke(context)
        metadata = getattr(obj, "metadata", None) or self._build_metadata(obj.width, obj.height)
        return LatentsMetaOutput(
            latents=obj.latents,
            width=obj.width,
            height=obj.height,
            metadata=metadata,
        )


@invocation(
    "flux_denoise_meta",
    title=f"{FluxDenoiseInvocation.UIConfig.title} + Metadata",
    tags=["flux", "latents", "denoise", "txt2img", "t2i", "t2l", "img2img", "i2i", "l2l"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Deprecated,
)
class FluxDenoiseLatentsMetaInvocation(FluxDenoiseInvocation):
    """Run denoising process with a FLUX transformer model + metadata."""

    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        obj = super().invoke(context)
        metadata = getattr(obj, "metadata", None) or self._build_metadata()
        return LatentsMetaOutput(
            latents=obj.latents,
            width=obj.width,
            height=obj.height,
            metadata=metadata,
        )


@invocation(
    "z_image_denoise_meta",
    title=f"{ZImageDenoiseInvocation.UIConfig.title} + Metadata",
    tags=["z-image", "latents", "denoise", "txt2img", "t2i", "t2l", "img2img", "i2i", "l2l"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Deprecated,
)
class ZImageDenoiseMetaInvocation(ZImageDenoiseInvocation):
    """Run denoising process with a Z-Image transformer model + metadata."""

    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        obj = super().invoke(context)
        metadata = getattr(obj, "metadata", None) or self._build_metadata()
        return LatentsMetaOutput(
            latents=obj.latents,
            width=obj.width,
            height=obj.height,
            metadata=metadata,
        )


@invocation(
    "anima_denoise_meta",
    title=f"{AnimaDenoiseInvocation.UIConfig.title} + Metadata",
    tags=["anima", "latents", "denoise", "txt2img", "t2i", "t2l", "img2img", "i2i", "l2l"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Deprecated,
)
class AnimaDenoiseMetaInvocation(AnimaDenoiseInvocation):
    """Run denoising process with an Anima transformer model + metadata."""

    # Anima loads its VAE and text encoder as standalone models, so - unlike SD/FLUX, where they come out of
    # the main model - they cannot be derived from the transformer field. Accept them here so a workflow can
    # record the full component set the recall UI expects, without chaining extra Metadata Item Linked nodes.
    vae: Optional[VAEField] = InputField(
        default=None,
        description="Optional. The Anima VAE, recorded to metadata so recall can restore the VAE selection.",
        input=Input.Connection,
        title="VAE",
    )
    qwen3_encoder: Optional[Qwen3EncoderField] = InputField(
        default=None,
        description="Optional. The Anima Qwen3 encoder, recorded to metadata so recall can restore the encoder "
        "selection.",
        input=Input.Connection,
        title="Qwen3 Encoder",
    )

    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        obj = super().invoke(context)
        metadata = getattr(obj, "metadata", None) or self._build_metadata()
        extra: dict[str, Any] = {}
        if self.vae is not None:
            extra["vae"] = self.vae.vae
        if self.qwen3_encoder is not None:
            extra["qwen3_encoder"] = self.qwen3_encoder.text_encoder
        if extra:
            metadata = build_denoise_metadata(metadata, extra)
        return LatentsMetaOutput(
            latents=obj.latents,
            width=obj.width,
            height=obj.height,
            metadata=metadata,
        )


@invocation(
    "metadata_to_vae",
    title="Metadata To VAE",
    tags=["metadata"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Beta,
)
class MetadataToVAEInvocation(BaseInvocation, WithMetadata):
    """Extracts a VAE value of a label from metadata"""

    label: CORE_LABELS_VAE = InputField(
        default="vae",
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: VAEField = InputField(
        description="The default VAE to use if not found in the metadata",
    )

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> VAEOutput:
        data = {} if self.metadata is None else self.metadata.root
        label = self.custom_label if self.label == CUSTOM_LABEL else self.label

        model_key = extract_model_key(data, label, self.default_value.vae.key, ModelType.VAE, context)
        model = get_model(model_key, context)
        model.submodel_type = SubModelType.VAE

        return VAEOutput(vae=VAEField(vae=model))


_WAN_LORA_TARGETS = ("high", "low", "both")
_DENOISER_LORA_TARGETS = ("unet", "transformer")
_SPLIT_TEXT_ENCODER_LORA_TARGETS = ("text_encoder_1", "text_encoder_2")
_COMPONENT_LORA_TARGETS = (*_DENOISER_LORA_TARGETS, "text_encoder", *_SPLIT_TEXT_ENCODER_LORA_TARGETS)


def _extract_lora_target(lora: Any) -> Optional[str]:
    return lora.get("target") if isinstance(lora, dict) else getattr(lora, "target", None)


def _extract_lora_branch(lora: Any) -> Any:
    return lora.get("branch") if isinstance(lora, dict) else getattr(lora, "branch", None)


def _extract_lora_scope(lora: Any) -> Any:
    return lora.get("scope") if isinstance(lora, dict) else getattr(lora, "scope", None)


def _is_sdxl_refiner_model(model: Any) -> bool:
    base = model.get("base") if isinstance(model, dict) else getattr(model, "base", None)
    return base == BaseModelType.StableDiffusionXLRefiner


def _apply_resolved_component_loras(
    resolved_entries: list[tuple[str, float, list[str]]],
    component_fields: dict[str, UNetField | CLIPField],
    existing_keys: dict[str, set[str]],
    weights_by_component_key: dict[tuple[str, str], set[float]],
    reader_title: str,
    context: InvocationContext,
) -> None:
    warned_conflicts: set[tuple[str, str]] = set()
    added_keys: dict[str, set[str]] = {comp: set(keys) for comp, keys in existing_keys.items()}
    resolved_models: dict[str, ModelIdentifierField] = {}
    for model_key, weight, components in resolved_entries:
        targets_to_apply: list[str] = []
        for comp in components:
            if model_key in existing_keys[comp]:
                context.logger.info(f'LoRA "{model_key}" already applied to {comp}')
                continue
            key_weights = weights_by_component_key[(comp, model_key)]
            if len(key_weights) > 1:
                if (comp, model_key) not in warned_conflicts:
                    _warn(
                        context,
                        f'Skipping LoRA "{model_key}" on {comp} with conflicting weights {sorted(key_weights)} '
                        f"in {reader_title}",
                    )
                    warned_conflicts.add((comp, model_key))
                continue
            if model_key in added_keys[comp]:
                continue
            targets_to_apply.append(comp)
        if not targets_to_apply:
            continue
        model = resolved_models.get(model_key)
        if model is None:
            model = get_model(model_key, context)
            resolved_models[model_key] = model
        for comp in targets_to_apply:
            component_fields[comp].loras.append(LoRAField(lora=model, weight=weight))
            added_keys[comp].add(model_key)


def _extract_raw_lora_list(data: dict[str, Any], key: str, context: InvocationContext) -> list[Any]:
    raw = data.get(key)
    if raw is None:
        return []
    if not isinstance(raw, list):
        _warn(context, f'Expected list for metadata key "{key}", got {type(raw).__name__}; skipping')
        return []
    return raw


def _extract_lora_model_key(lora: Any, context: InvocationContext) -> str:
    if not isinstance(lora, dict):
        return ""
    return extract_model_key(lora, "model", "", ModelType.LoRA, context) or extract_model_key(
        lora, "lora", "", ModelType.LoRA, context
    )


def _parse_finite_lora_weight(
    raw_weight: Any,
    model_key: str,
    context: InvocationContext,
    label: str = "weight",
    fallback_note: Optional[str] = None,
) -> Optional[float]:
    suffix = f"; {fallback_note}" if fallback_note else "; skipping"
    if raw_weight is None or isinstance(raw_weight, bool):
        reason = "missing" if raw_weight is None else "invalid"
        _warn(context, f'LoRA "{model_key}" has {reason} {label} {raw_weight!r}{suffix}')
        return None
    try:
        weight = float(raw_weight)
    except (TypeError, ValueError, OverflowError):
        _warn(context, f'LoRA "{model_key}" has invalid {label} {raw_weight!r}{suffix}')
        return None
    if not math.isfinite(weight):
        _warn(context, f'LoRA "{model_key}" has non-finite {label} {raw_weight!r}{suffix}')
        return None
    return weight


@invocation_output("metadata_to_lora_collection_output")
class MetadataToLorasCollectionOutput(BaseInvocationOutput):
    """Model loader output"""

    lora: list[LoRAField] = OutputField(description="Collection of LoRA model and weights", title="LoRAs")


@invocation(
    "metadata_to_lora_collection",
    title="Metadata To LoRA Collection",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToLorasCollectionInvocation(BaseInvocation, WithMetadata):
    """Extracts Lora(s) from metadata into a collection"""

    custom_label: str = InputField(
        default="loras",
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    loras: Optional[LoRAField | list[LoRAField]] = InputField(
        default=[], description="LoRA models and weights. May be a single LoRA or collection.", title="LoRAs"
    )

    def invoke(self, context: InvocationContext) -> MetadataToLorasCollectionOutput:
        metadata = {} if self.metadata is None else self.metadata.root
        key: str = self.custom_label.strip()
        if not key:
            key = "loras"

        loras = _extract_raw_lora_list(metadata, key, context)

        if self.loras is None:
            input_loras: list[LoRAField] = []
        elif isinstance(self.loras, list):
            input_loras = self.loras
        else:
            input_loras = [self.loras]

        output = MetadataToLorasCollectionOutput(lora=[])
        added_loras: list[str] = []

        for lora in input_loras:
            assert isinstance(lora, LoRAField)
            if lora.lora.key in added_loras:
                continue
            output.lora.append(lora)
            added_loras.append(lora.lora.key)

        resolved_entries: list[tuple[str, float]] = []
        weights_by_key: dict[str, set[float]] = {}
        for lora in loras:
            model_key = _extract_lora_model_key(lora, context)
            if not model_key:
                continue
            branch = _extract_lora_branch(lora)
            if branch is not None:
                _warn(
                    context,
                    f'Skipping branch-scoped LoRA "{model_key}" (branch={branch!r}) in Metadata To LoRA Collection '
                    "(workflow reader cannot route separate positive/negative conditioning branches)",
                )
                continue
            scope = _extract_lora_scope(lora)
            if scope is not None:
                _warn(
                    context,
                    f'Skipping scoped LoRA "{model_key}" (scope={scope!r}) in Metadata To LoRA Collection '
                    "(cannot reproduce global vs. regional conditioning scope)",
                )
                continue
            target = _extract_lora_target(lora)
            if target in _WAN_LORA_TARGETS:
                _warn(
                    context,
                    f'Skipping Wan-targeted LoRA "{model_key}" (target={target!r}) in Metadata To LoRA Collection',
                )
                continue
            if target in _COMPONENT_LORA_TARGETS:
                _warn(
                    context,
                    f'Skipping component-targeted LoRA "{model_key}" (target={target!r}) '
                    "in Metadata To LoRA Collection",
                )
                continue
            if target is not None:
                _warn(
                    context,
                    f'Skipping LoRA "{model_key}" with unsupported target={target!r} in Metadata To LoRA Collection',
                )
                continue
            raw_weight = lora.get("weight") if isinstance(lora, dict) else getattr(lora, "weight", None)
            weight = _parse_finite_lora_weight(raw_weight, model_key, context)
            if weight is None:
                continue
            resolved_entries.append((model_key, weight))
            weights_by_key.setdefault(model_key, set()).add(weight)

        warned_conflicts: set[str] = set()
        for model_key, weight in resolved_entries:
            if model_key in added_loras:
                continue
            key_weights = weights_by_key[model_key]
            if len(key_weights) > 1:
                if model_key not in warned_conflicts:
                    _warn(
                        context,
                        f'Skipping LoRA "{model_key}" with conflicting weights {sorted(key_weights)} '
                        "in Metadata To LoRA Collection",
                    )
                    warned_conflicts.add(model_key)
                continue
            model = get_model(model_key, context)
            output.lora.append(LoRAField(lora=model, weight=weight))
            added_loras.append(model.key)

        return output


@invocation(
    "metadata_to_loras",
    title="Metadata To LoRAs",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToLorasInvocation(BaseInvocation, WithMetadata):
    """Extracts a Loras value of a label from metadata"""

    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    clip: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP",
    )

    def invoke(self, context: InvocationContext) -> LoRALoaderOutput:
        data = {} if self.metadata is None else self.metadata.root
        loras = _extract_raw_lora_list(data, "loras", context)

        output = LoRALoaderOutput()

        if self.unet is not None:
            output.unet = copy.deepcopy(self.unet)

        if self.clip is not None:
            output.clip = copy.deepcopy(self.clip)

        component_fields: dict[str, UNetField | CLIPField] = {}
        existing_keys: dict[str, set[str]] = {}
        if output.unet is not None:
            component_fields["unet"] = output.unet
            existing_keys["unet"] = {existing.lora.key for existing in output.unet.loras}
        if output.clip is not None:
            component_fields["clip"] = output.clip
            existing_keys["clip"] = {existing.lora.key for existing in output.clip.loras}

        resolved_entries: list[tuple[str, float, list[str]]] = []
        weights_by_component_key: dict[tuple[str, str], set[float]] = {}

        for lora in loras:
            model_key = _extract_lora_model_key(lora, context)
            if not model_key:
                continue

            branch = _extract_lora_branch(lora)
            if branch is not None:
                _warn(
                    context,
                    f'Skipping branch-scoped LoRA "{model_key}" (branch={branch!r}) in Metadata To LoRAs '
                    "(workflow reader cannot route separate positive/negative conditioning branches)",
                )
                continue

            scope = _extract_lora_scope(lora)
            if scope is not None:
                _warn(
                    context,
                    f'Skipping scoped LoRA "{model_key}" (scope={scope!r}) in Metadata To LoRAs '
                    "(cannot reproduce global vs. regional conditioning scope)",
                )
                continue

            target = _extract_lora_target(lora)
            if target in _WAN_LORA_TARGETS:
                _warn(context, f'Skipping Wan-targeted LoRA "{model_key}" (target={target!r}) in Metadata To LoRAs')
                continue

            apply_unet = target is None or target in _DENOISER_LORA_TARGETS
            apply_clip = target is None or target == "text_encoder"
            if not apply_unet and not apply_clip:
                if target in _SPLIT_TEXT_ENCODER_LORA_TARGETS:
                    _warn(
                        context,
                        f'Skipping SDXL encoder-targeted LoRA "{model_key}" (target={target!r}) in Metadata To LoRAs '
                        "(single CLIP port cannot separate CLIP 1 and CLIP 2)",
                    )
                else:
                    _warn(
                        context, f'Skipping LoRA "{model_key}" with unsupported target={target!r} in Metadata To LoRAs'
                    )
                continue
            components = [
                comp
                for comp, applies in (("unet", apply_unet), ("clip", apply_clip))
                if applies and comp in existing_keys
            ]
            if not components:
                continue

            raw_weight = lora.get("weight") if isinstance(lora, dict) else getattr(lora, "weight", None)
            weight = _parse_finite_lora_weight(raw_weight, model_key, context)
            if weight is None:
                continue
            resolved_entries.append((model_key, weight, components))
            for comp in components:
                if model_key not in existing_keys[comp]:
                    weights_by_component_key.setdefault((comp, model_key), set()).add(weight)

        _apply_resolved_component_loras(
            resolved_entries,
            component_fields,
            existing_keys,
            weights_by_component_key,
            "Metadata To LoRAs",
            context,
        )

        return output


@invocation(
    "metadata_to_sdlx_loras",
    title="Metadata To SDXL LoRAs",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToSDXLLorasInvocation(BaseInvocation, WithMetadata):
    """Extracts a SDXL Loras value of a label from metadata"""

    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    clip: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP 1",
    )
    clip2: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP 2",
    )

    def invoke(self, context: InvocationContext) -> SDXLLoRALoaderOutput:
        data = {} if self.metadata is None else self.metadata.root
        output = SDXLLoRALoaderOutput()

        if self.unet is not None:
            output.unet = copy.deepcopy(self.unet)

        if self.clip is not None:
            output.clip = copy.deepcopy(self.clip)

        if self.clip2 is not None:
            output.clip2 = copy.deepcopy(self.clip2)

        component_fields: dict[str, UNetField | CLIPField] = {}
        existing_keys: dict[str, set[str]] = {}
        base_comps: list[str] = []
        refiner_comps: list[str] = []
        if output.unet is not None:
            component_fields["unet"] = output.unet
            existing_keys["unet"] = {existing.lora.key for existing in output.unet.loras}
            (refiner_comps if _is_sdxl_refiner_model(output.unet.unet) else base_comps).append("unet")
        if output.clip is not None:
            component_fields["clip"] = output.clip
            existing_keys["clip"] = {existing.lora.key for existing in output.clip.loras}
            (refiner_comps if _is_sdxl_refiner_model(output.clip.text_encoder) else base_comps).append("clip")
        if output.clip2 is not None:
            component_fields["clip2"] = output.clip2
            existing_keys["clip2"] = {existing.lora.key for existing in output.clip2.loras}
            (refiner_comps if _is_sdxl_refiner_model(output.clip2.text_encoder) else base_comps).append("clip2")

        # Select loras vs refiner_loras independently per wired port; merge into a single pass
        # when a legacy standalone refiner record routes both groups to "loras" to avoid double warnings.
        uses_legacy_refiner_fallback = "refiner_loras" not in data and _is_sdxl_refiner_model(data.get("model"))
        pass_groups: list[tuple[list[Any], set[str]]] = []
        if base_comps and refiner_comps and uses_legacy_refiner_fallback:
            pass_groups.append((_extract_raw_lora_list(data, "loras", context), set(base_comps) | set(refiner_comps)))
        else:
            if base_comps:
                pass_groups.append((_extract_raw_lora_list(data, "loras", context), set(base_comps)))
            if refiner_comps:
                if "refiner_loras" in data:
                    ref_loras = _extract_raw_lora_list(data, "refiner_loras", context)
                elif uses_legacy_refiner_fallback:
                    ref_loras = _extract_raw_lora_list(data, "loras", context)
                else:
                    ref_loras = []
                pass_groups.append((ref_loras, set(refiner_comps)))

        for loras, group_comps in pass_groups:
            resolved_entries: list[tuple[str, float, list[str]]] = []
            weights_by_component_key: dict[tuple[str, str], set[float]] = {}

            for lora in loras:
                model_key = _extract_lora_model_key(lora, context)
                if not model_key:
                    continue

                branch = _extract_lora_branch(lora)
                if branch is not None:
                    _warn(
                        context,
                        f'Skipping branch-scoped LoRA "{model_key}" (branch={branch!r}) in Metadata To SDXL LoRAs '
                        "(workflow reader cannot route separate positive/negative conditioning branches)",
                    )
                    continue

                scope = _extract_lora_scope(lora)
                if scope is not None:
                    _warn(
                        context,
                        f'Skipping scoped LoRA "{model_key}" (scope={scope!r}) in Metadata To SDXL LoRAs '
                        "(cannot reproduce global vs. regional conditioning scope)",
                    )
                    continue

                target = _extract_lora_target(lora)
                if target in _WAN_LORA_TARGETS:
                    _warn(
                        context,
                        f'Skipping Wan-targeted LoRA "{model_key}" (target={target!r}) in Metadata To SDXL LoRAs',
                    )
                    continue

                apply_unet = target is None or target in _DENOISER_LORA_TARGETS
                apply_clip = target is None or target in ("text_encoder", "text_encoder_1")
                apply_clip2 = target is None or target in ("text_encoder", "text_encoder_2")
                if not apply_unet and not apply_clip and not apply_clip2:
                    _warn(
                        context,
                        f'Skipping LoRA "{model_key}" with unsupported target={target!r} in Metadata To SDXL LoRAs',
                    )
                    continue
                components = [
                    comp
                    for comp, applies in (("unet", apply_unet), ("clip", apply_clip), ("clip2", apply_clip2))
                    if applies and comp in group_comps
                ]
                if not components:
                    continue

                raw_weight = lora.get("weight") if isinstance(lora, dict) else getattr(lora, "weight", None)
                weight = _parse_finite_lora_weight(raw_weight, model_key, context)
                if weight is None:
                    continue
                resolved_entries.append((model_key, weight, components))
                for comp in components:
                    if model_key not in existing_keys[comp]:
                        weights_by_component_key.setdefault((comp, model_key), set()).add(weight)

            _apply_resolved_component_loras(
                resolved_entries,
                component_fields,
                existing_keys,
                weights_by_component_key,
                "Metadata To SDXL LoRAs",
                context,
            )

        return output


@invocation(
    "metadata_to_wan_loras",
    title="Metadata To Wan LoRAs",
    tags=["metadata", "wan"],
    category="metadata",
    version="1.1.0",
    classification=Classification.Beta,
)
class MetadataToWanLorasInvocation(BaseInvocation, WithMetadata):
    """Extracts Wan 2.2 LoRAs from metadata and applies them to a Wan transformer"""

    transformer: Optional[WanTransformerField] = InputField(
        default=None,
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Wan Transformer",
    )
    custom_label: str = InputField(
        default="loras",
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )

    def invoke(self, context: InvocationContext) -> WanLoRALoaderOutput:
        if self.transformer is None:
            return WanLoRALoaderOutput()

        output_transformer = self.transformer.model_copy(deep=True)
        metadata = {} if self.metadata is None else self.metadata.root
        key = self.custom_label.strip() or "loras"
        raw_loras = _extract_raw_lora_list(metadata, key, context)
        if not raw_loras:
            return WanLoRALoaderOutput(transformer=output_transformer)

        main_config = context.models.get_config(self.transformer.transformer)

        for entry in raw_loras:
            if not isinstance(entry, dict):
                _warn(context, f"Skipping invalid Wan LoRA metadata entry: {entry}")
                continue
            model_key = _extract_lora_model_key(entry, context)
            if not model_key:
                _warn(context, f"Could not resolve Wan LoRA model from metadata: {entry}")
                continue
            branch = _extract_lora_branch(entry)
            if branch is not None:
                _warn(
                    context,
                    f'Skipping branch-scoped LoRA "{model_key}" (branch={branch!r}) in Metadata To Wan LoRAs '
                    "(workflow reader cannot route separate positive/negative conditioning branches)",
                )
                continue
            scope = _extract_lora_scope(entry)
            if scope is not None:
                _warn(
                    context,
                    f'Skipping scoped LoRA "{model_key}" (scope={scope!r}) in Metadata To Wan LoRAs '
                    "(cannot reproduce global vs. regional conditioning scope)",
                )
                continue
            if not context.models.exists(model_key):
                _warn(context, f"Could not resolve Wan LoRA model from metadata: {entry}")
                continue

            raw_target = entry.get("target")
            if raw_target is not None and raw_target not in _WAN_LORA_TARGETS:
                if raw_target in _COMPONENT_LORA_TARGETS:
                    _warn(
                        context,
                        f'Skipping component-targeted LoRA "{model_key}" (target={raw_target!r}) '
                        "in Metadata To Wan LoRAs",
                    )
                else:
                    _warn(
                        context,
                        f'Skipping LoRA "{model_key}" with unsupported target={raw_target!r} in Metadata To Wan LoRAs',
                    )
                continue

            lora_config = context.models.get_config(model_key)
            _assert_is_wan_lora(lora_config, model_key)
            _assert_lora_variant_matches_main(lora_config, main_config, model_key)
            lora_model = ModelIdentifierField.from_config(lora_config)

            target: WanLoRATarget = raw_target if raw_target is not None else "auto"
            lora_expert = getattr(lora_config, "expert", None)
            to_primary, to_low_noise = _resolve_target(target, lora_expert)
            to_primary, to_low_noise = _correct_inert_low_routing(
                context, main_config, model_key, to_primary, to_low_noise
            )

            if "weight" in entry:
                parsed_high_weight = _parse_finite_lora_weight(entry["weight"], model_key, context)
                if parsed_high_weight is None:
                    continue
                high_weight = parsed_high_weight
            else:
                high_weight = 1.0

            low_weight_raw = entry.get("low_noise_weight")
            low_weight = high_weight
            if low_weight_raw is not None and (target == "both" or (to_primary and to_low_noise)):
                parsed_low_weight = _parse_finite_lora_weight(
                    low_weight_raw,
                    model_key,
                    context,
                    label="low_noise_weight",
                    fallback_note=f"falling back to weight {high_weight}",
                )
                if parsed_low_weight is not None:
                    low_weight = parsed_low_weight

            if to_primary:
                existing_high = next((item for item in output_transformer.loras if item.lora.key == model_key), None)
                if existing_high is None:
                    output_transformer.loras.append(LoRAField(lora=lora_model, weight=high_weight))
                elif existing_high.weight != high_weight:
                    _warn(
                        context,
                        f'Skipping duplicate Wan LoRA "{model_key}" on high-noise expert with conflicting weight '
                        f"{high_weight} (keeping {existing_high.weight})",
                    )
            if to_low_noise:
                existing_low = next(
                    (item for item in output_transformer.loras_low_noise if item.lora.key == model_key), None
                )
                if existing_low is None:
                    output_transformer.loras_low_noise.append(LoRAField(lora=lora_model, weight=low_weight))
                elif existing_low.weight != low_weight:
                    _warn(
                        context,
                        f'Skipping duplicate Wan LoRA "{model_key}" on low-noise expert with conflicting weight '
                        f"{low_weight} (keeping {existing_low.weight})",
                    )

        return WanLoRALoaderOutput(transformer=output_transformer)


def _resolve_ref_image_field(img_container: Any) -> Optional[dict[str, Any]]:
    if isinstance(img_container, dict):
        crop = img_container.get("crop")
        if isinstance(crop, dict) and isinstance(crop.get("image"), dict) and crop["image"].get("image_name"):
            return {"image_name": crop["image"]["image_name"]}
        orig = img_container.get("original")
        if isinstance(orig, dict) and isinstance(orig.get("image"), dict) and orig["image"].get("image_name"):
            return {"image_name": orig["image"]["image_name"]}
        if img_container.get("image_name"):
            return {"image_name": img_container["image_name"]}
    return None


def _warn(context: InvocationContext, msg: str) -> None:
    logger = getattr(context, "logger", None)
    if logger is not None:
        logger.warning(msg)


def _extract_canvas_control_layer_image(entity: dict[str, Any]) -> Optional[dict[str, Any]]:
    for obj in entity.get("objects") or []:
        if isinstance(obj, dict) and obj.get("type") == "image":
            obj_img = obj.get("image")
            if isinstance(obj_img, dict) and obj_img.get("image_name"):
                return {"image_name": obj_img["image_name"]}
            if obj.get("image_name"):
                return {"image_name": obj["image_name"]}
    return None


def _extract_controlnets_from_metadata(data: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if "controlnets" in data:
        for item in data.get("controlnets") or []:
            if not isinstance(item, dict):
                continue
            img = item.get("image") or ({"image_name": item["image_name"]} if item.get("image_name") else None)
            if img is None or ("control_model" not in item and "model" not in item):
                continue
            normalized = dict(item)
            normalized["image"] = img
            result.append(normalized)
        return result
    if not result:
        raw_control_layers = data.get("control_layers")
        if isinstance(raw_control_layers, list):
            for item in raw_control_layers:
                if not isinstance(item, dict) or item.get("type") != "controlnet":
                    continue
                img = (
                    item.get("processed_image")
                    or item.get("image")
                    or ({"image_name": item["image_name"]} if item.get("image_name") else None)
                )
                model = item.get("control_model") or item.get("model")
                if img is None or not model:
                    continue
                result.append(
                    {
                        "image": img,
                        "control_model": model,
                        "control_weight": item.get("control_weight", item.get("weight", 1.0)),
                        "begin_step_percent": item.get("begin_step_percent", 0.0),
                        "end_step_percent": item.get("end_step_percent", 1.0),
                        "control_mode": item.get("control_mode", "balanced"),
                        "resize_mode": item.get("resize_mode", "just_resize"),
                    }
                )
    if not result:
        canvas_v2 = data.get("canvas_v2_metadata")
        control_layers = canvas_v2.get("controlLayers") if isinstance(canvas_v2, dict) else None
        entities = (
            control_layers
            if isinstance(control_layers, list)
            else (control_layers.get("entities", []) if isinstance(control_layers, dict) else [])
        )
        for entity in entities:
            if not isinstance(entity, dict) or entity.get("isEnabled", True) is False:
                continue
            adapter = entity.get("controlAdapter")
            if not isinstance(adapter, dict) or adapter.get("type") != "controlnet":
                continue
            model = adapter.get("model")
            img = _extract_canvas_control_layer_image(entity)
            if not model or img is None:
                continue
            begin_end = adapter.get("beginEndStepPct") or [0.0, 1.0]
            result.append(
                {
                    "image": img,
                    "control_model": model,
                    "control_weight": adapter.get("weight", 1.0),
                    "begin_step_percent": begin_end[0] if len(begin_end) > 0 else 0.0,
                    "end_step_percent": begin_end[1] if len(begin_end) > 1 else 1.0,
                    "control_mode": adapter.get("controlMode", "balanced"),
                    "resize_mode": "just_resize",
                }
            )
    return result


def _extract_ip_adapters_from_metadata(data: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if "ref_images" in data:
        ref_images = data.get("ref_images")
        if isinstance(ref_images, list):
            for entry in ref_images:
                if not isinstance(entry, dict) or entry.get("isEnabled", True) is False:
                    continue
                cfg = entry.get("config")
                if not isinstance(cfg, dict) or cfg.get("type") != "ip_adapter":
                    continue
                img = _resolve_ref_image_field(cfg.get("image"))
                model = cfg.get("model")
                if img is None or not model:
                    continue
                begin_end = cfg.get("beginEndStepPct") or [0.0, 1.0]
                raw_weight = cfg.get("weight", 1.0)
                if isinstance(raw_weight, (list, tuple)):
                    weight: Union[float, list[float]] = [float(w) for w in raw_weight]
                else:
                    weight = float(raw_weight)
                res_entry: dict[str, Any] = {
                    "image": img,
                    "ip_adapter_model": model,
                    "weight": weight,
                    "begin_step_percent": begin_end[0] if len(begin_end) > 0 else 0.0,
                    "end_step_percent": begin_end[1] if len(begin_end) > 1 else 1.0,
                    "clip_vision_model": cfg.get("clipVisionModel", "ViT-H"),
                    "method": cfg.get("method", "full"),
                }
                if cfg.get("mask") is not None:
                    res_entry["mask"] = cfg["mask"]
                result.append(res_entry)
        return result
    if not result:
        canvas_v2 = data.get("canvas_v2_metadata")
        ref_imgs = canvas_v2.get("referenceImages") if isinstance(canvas_v2, dict) else None
        entities = (
            ref_imgs
            if isinstance(ref_imgs, list)
            else (ref_imgs.get("entities", []) if isinstance(ref_imgs, dict) else [])
        )
        for entity in entities:
            if not isinstance(entity, dict) or entity.get("isEnabled", True) is False:
                continue
            ipa_cfg = entity.get("ipAdapter") or entity.get("config")
            if not isinstance(ipa_cfg, dict):
                continue
            if "type" in ipa_cfg and ipa_cfg.get("type") != "ip_adapter":
                continue
            img = _resolve_ref_image_field(ipa_cfg.get("image"))
            model = ipa_cfg.get("model")
            if img is None or not model:
                continue
            begin_end = ipa_cfg.get("beginEndStepPct") or [0.0, 1.0]
            raw_weight = ipa_cfg.get("weight", 1.0)
            if isinstance(raw_weight, (list, tuple)):
                weight: Union[float, list[float]] = [float(w) for w in raw_weight]
            else:
                weight = float(raw_weight)
            entry = {
                "image": img,
                "ip_adapter_model": model,
                "weight": weight,
                "begin_step_percent": begin_end[0] if len(begin_end) > 0 else 0.0,
                "end_step_percent": begin_end[1] if len(begin_end) > 1 else 1.0,
                "clip_vision_model": ipa_cfg.get("clipVisionModel", "ViT-H"),
                "method": ipa_cfg.get("method", "full"),
            }
            if ipa_cfg.get("mask") is not None:
                entry["mask"] = ipa_cfg["mask"]
            result.append(entry)
    if not result:
        for x in data.get("ipAdapters") or []:
            if not isinstance(x, dict):
                continue
            raw_img = x.get("image")
            if raw_img is None:
                continue
            img_list = raw_img if isinstance(raw_img, list) else [raw_img]
            cvm = x.get("clip_vision_model") or x.get("clipVisionModel")
            if cvm not in ("ViT-H", "ViT-G", "ViT-L"):
                enc = x.get("image_encoder_model")
                enc_name = str(enc.get("name", "") if isinstance(enc, dict) else getattr(enc, "name", "")).lower()
                if "vit-l" in enc_name or "large" in enc_name:
                    cvm = "ViT-L"
                elif "sdxl" in enc_name or "vit-g" in enc_name:
                    cvm = "ViT-G"
                else:
                    cvm = "ViT-H"
            raw_weight = x.get("weight", 1.0)
            if isinstance(raw_weight, (list, tuple)):
                weight: Union[float, list[float]] = [float(w) for w in raw_weight]
            else:
                weight = float(raw_weight)
            for img in img_list:
                normalized = dict(x)
                normalized["image"] = img
                normalized["weight"] = weight
                normalized["clip_vision_model"] = cvm
                normalized["method"] = x.get("method") or "full"
                result.append(normalized)
    return result


def _extract_t2i_adapters_from_metadata(data: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if "t2iAdapters" in data:
        for item in data.get("t2iAdapters") or []:
            if not isinstance(item, dict):
                continue
            img = item.get("image") or ({"image_name": item["image_name"]} if item.get("image_name") else None)
            if img is None or ("t2i_adapter_model" not in item and "model" not in item):
                continue
            normalized = dict(item)
            normalized["image"] = img
            result.append(normalized)
        return result
    if not result:
        raw_control_layers = data.get("control_layers")
        if isinstance(raw_control_layers, list):
            for item in raw_control_layers:
                if not isinstance(item, dict) or item.get("type") != "t2i_adapter":
                    continue
                img = (
                    item.get("processed_image")
                    or item.get("image")
                    or ({"image_name": item["image_name"]} if item.get("image_name") else None)
                )
                model = item.get("t2i_adapter_model") or item.get("model")
                if img is None or not model:
                    continue
                result.append(
                    {
                        "image": img,
                        "t2i_adapter_model": model,
                        "weight": item.get("weight", 1.0),
                        "begin_step_percent": item.get("begin_step_percent", 0.0),
                        "end_step_percent": item.get("end_step_percent", 1.0),
                        "resize_mode": item.get("resize_mode", "just_resize"),
                    }
                )
    if not result:
        canvas_v2 = data.get("canvas_v2_metadata")
        control_layers = canvas_v2.get("controlLayers") if isinstance(canvas_v2, dict) else None
        entities = (
            control_layers
            if isinstance(control_layers, list)
            else (control_layers.get("entities", []) if isinstance(control_layers, dict) else [])
        )
        for entity in entities:
            if not isinstance(entity, dict) or entity.get("isEnabled", True) is False:
                continue
            adapter = entity.get("controlAdapter")
            if not isinstance(adapter, dict) or adapter.get("type") != "t2i_adapter":
                continue
            model = adapter.get("model")
            img = _extract_canvas_control_layer_image(entity)
            if not model or img is None:
                continue
            begin_end = adapter.get("beginEndStepPct") or [0.0, 1.0]
            result.append(
                {
                    "image": img,
                    "t2i_adapter_model": model,
                    "weight": adapter.get("weight", 1.0),
                    "begin_step_percent": begin_end[0] if len(begin_end) > 0 else 0.0,
                    "end_step_percent": begin_end[1] if len(begin_end) > 1 else 1.0,
                    "resize_mode": "just_resize",
                }
            )
    return result


@invocation_output("md_control_list_output")
class MDControlListOutput(BaseInvocationOutput):
    # Outputs
    control_list: Optional[Union[ControlField, list[ControlField]]] = OutputField(
        description=FieldDescriptions.control,
        title="ControlNet-List",
    )


@invocation(
    "metadata_to_controlnets",
    title="Metadata To ControlNets",
    tags=["metadata"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Beta,
)
class MetadataToControlnetsInvocation(BaseInvocation, WithMetadata):
    """Extracts a Controlnets value of a label from metadata"""

    control_list: Optional[Union[ControlField, list[ControlField]]] = InputField(
        default=None,
        title="ControlNet-List",
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> MDControlListOutput:
        data = {} if self.metadata is None else self.metadata.root
        md_controls = _extract_controlnets_from_metadata(data)

        controls: Optional[Union[ControlField, list[ControlField]]]

        if self.control_list is not None:
            controls = self.control_list
        else:
            controls = []

        for x in md_controls:
            model_key = extract_model_key(x, "control_model", "", ModelType.ControlNet, context) or extract_model_key(
                x, "model", "", ModelType.ControlNet, context
            )
            if not model_key:
                _warn(context, f"Could not resolve ControlNet model from metadata: {x}")
                continue
            try:
                model = get_model(model_key, context)
            except Exception as e:
                _warn(context, f"Could not load ControlNet model '{model_key}': {e}")
                continue
            if model.base not in (
                BaseModelType.StableDiffusion1,
                BaseModelType.StableDiffusion2,
                BaseModelType.StableDiffusionXL,
            ):
                _warn(context, f"Unsupported ControlNet base model '{model.base}' for SD ControlNet")
                continue

            cn = ControlNetInvocation(
                image=x["image"],
                control_model=model,
                control_weight=x.get("control_weight", x.get("weight", 1.0)),
                begin_step_percent=x.get("begin_step_percent", 0.0),
                end_step_percent=x.get("end_step_percent", 1.0),
                control_mode=x.get("control_mode", "balanced"),
                resize_mode=x.get("resize_mode", "just_resize"),
            )
            i = cn.invoke(context)

            controls = append_list(ControlField, i.control, controls)

        return MDControlListOutput(control_list=controls)


@invocation_output("md_ip_adapter_list_output")
class MDIPAdapterListOutput(BaseInvocationOutput):
    # Outputs
    ip_adapter_list: Optional[Union[IPAdapterField, list[IPAdapterField]]] = OutputField(
        description=FieldDescriptions.ip_adapter, title="IP-Adapter-List"
    )


@invocation(
    "metadata_to_ip_adapters",
    title="Metadata To IP-Adapters",
    tags=["metadata"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Beta,
)
class MetadataToIPAdaptersInvocation(BaseInvocation, WithMetadata):
    """Extracts a IP-Adapters value of a label from metadata"""

    ip_adapter_list: Optional[Union[IPAdapterField, list[IPAdapterField]]] = InputField(
        description=FieldDescriptions.ip_adapter,
        title="IP-Adapter-List",
        default=None,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> MDIPAdapterListOutput:
        data = {} if self.metadata is None else self.metadata.root
        md_adapters = _extract_ip_adapters_from_metadata(data)

        adapters: Optional[Union[IPAdapterField, list[IPAdapterField]]]

        if self.ip_adapter_list is not None:
            adapters = self.ip_adapter_list
        else:
            adapters = []

        for x in md_adapters:
            model_key = extract_model_key(x, "ip_adapter_model", "", ModelType.IPAdapter, context) or extract_model_key(
                x, "model", "", ModelType.IPAdapter, context
            )
            if not model_key:
                _warn(context, f"Could not resolve IP-Adapter model from metadata: {x}")
                continue
            try:
                model = get_model(model_key, context)
            except Exception as e:
                _warn(context, f"Could not load IP-Adapter model '{model_key}': {e}")
                continue
            if model.base not in (BaseModelType.StableDiffusion1, BaseModelType.StableDiffusionXL):
                _warn(context, f"Unsupported IP-Adapter base model '{model.base}' for SD IP-Adapter")
                continue

            raw_mask = x.get("mask")
            mask_field: Optional[TensorField] = None
            if raw_mask is not None:
                if isinstance(raw_mask, TensorField):
                    mask_field = raw_mask
                elif isinstance(raw_mask, dict) and "tensor_name" in raw_mask:
                    mask_field = TensorField.model_validate(raw_mask)

            ipa = IPAdapterInvocation(
                image=x["image"],
                ip_adapter_model=model,
                clip_vision_model=x.get("clip_vision_model", "ViT-H"),
                method=x.get("method", "full"),
                weight=x.get("weight", 1.0),
                begin_step_percent=x.get("begin_step_percent", 0.0),
                end_step_percent=x.get("end_step_percent", 1.0),
                mask=mask_field,
            )
            i = ipa.invoke(context)
            if mask_field is not None and getattr(i.ip_adapter, "mask", None) is None:
                i.ip_adapter.mask = mask_field

            adapters = append_list(IPAdapterField, i.ip_adapter, adapters)

        return MDIPAdapterListOutput(ip_adapter_list=adapters)


@invocation_output("md_ip_adapters_output")
class MDT2IAdapterListOutput(BaseInvocationOutput):
    # Outputs
    t2i_adapter_list: Optional[Union[T2IAdapterField, list[T2IAdapterField]]] = OutputField(
        description=FieldDescriptions.t2i_adapter, title="T2I Adapter-List"
    )


@invocation(
    "metadata_to_t2i_adapters",
    title="Metadata To T2I-Adapters",
    tags=["metadata"],
    category="metadata",
    version="1.3.0",
    classification=Classification.Beta,
)
class MetadataToT2IAdaptersInvocation(BaseInvocation, WithMetadata):
    """Extracts a T2I-Adapters value of a label from metadata"""

    t2i_adapter_list: Optional[Union[T2IAdapterField, list[T2IAdapterField]]] = InputField(
        description=FieldDescriptions.ip_adapter,
        title="T2I-Adapter",
        default=None,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> MDT2IAdapterListOutput:
        data = {} if self.metadata is None else self.metadata.root
        md_adapters = _extract_t2i_adapters_from_metadata(data)

        adapters: Optional[Union[T2IAdapterField, list[T2IAdapterField]]]

        if self.t2i_adapter_list is not None:
            adapters = self.t2i_adapter_list
        else:
            adapters = []

        for x in md_adapters:
            model_key = extract_model_key(
                x, "t2i_adapter_model", "", ModelType.T2IAdapter, context
            ) or extract_model_key(x, "model", "", ModelType.T2IAdapter, context)
            if not model_key:
                _warn(context, f"Could not resolve T2I-Adapter model from metadata: {x}")
                continue
            try:
                model = get_model(model_key, context)
            except Exception as e:
                _warn(context, f"Could not load T2I-Adapter model '{model_key}': {e}")
                continue
            if model.base not in (BaseModelType.StableDiffusion1, BaseModelType.StableDiffusionXL):
                _warn(context, f"Unsupported T2I-Adapter base model '{model.base}' for SD T2I-Adapter")
                continue

            t2i = T2IAdapterInvocation(
                image=x["image"],
                t2i_adapter_model=model,
                weight=x.get("weight", 1.0),
                begin_step_percent=x.get("begin_step_percent", 0.0),
                end_step_percent=x.get("end_step_percent", 1.0),
                resize_mode=x.get("resize_mode", "just_resize"),
            )
            i = t2i.invoke(context)

            adapters = append_list(T2IAdapterField, i.t2i_adapter, adapters)

        return MDT2IAdapterListOutput(t2i_adapter_list=adapters)


@invocation(
    "metadata_to_string_collection",
    title="Metadata To String Collection",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToStringCollectionInvocation(BaseInvocation, WithMetadata):
    """Extracts a string collection value of a label from metadata"""

    label: CORE_LABELS_STRING = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: list[str] = InputField(
        description="The default string collection to use if not found in the metadata"
    )

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> StringCollectionOutput:
        return StringCollectionOutput(
            collection=_extract_collection_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_str
            )
        )


@invocation(
    "metadata_to_integer_collection",
    title="Metadata To Integer Collection",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToIntegerCollectionInvocation(BaseInvocation, WithMetadata):
    """Extracts an integer value Collection of a label from metadata"""

    label: CORE_LABELS_INTEGER = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: list[int] = InputField(description="The default integer to use if not found in the metadata")

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> IntegerCollectionOutput:
        return IntegerCollectionOutput(
            collection=_extract_collection_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_int
            )
        )


@invocation(
    "metadata_to_float_collection",
    title="Metadata To Float Collection",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToFloatCollectionInvocation(BaseInvocation, WithMetadata):
    """Extracts a Float value Collection of a label from metadata"""

    label: CORE_LABELS_FLOAT = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: list[float] = InputField(description="The default float to use if not found in the metadata")

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> FloatCollectionOutput:
        return FloatCollectionOutput(
            collection=_extract_collection_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_float
            )
        )


@invocation(
    "metadata_to_bool_collection",
    title="Metadata To Bool Collection",
    tags=["metadata"],
    category="metadata",
    version="1.2.0",
    classification=Classification.Beta,
)
class MetadataToBoolCollectionInvocation(BaseInvocation, WithMetadata):
    """Extracts a Boolean value Collection of a label from metadata"""

    label: CORE_LABELS_BOOL = InputField(
        default=CUSTOM_LABEL,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    custom_label: Optional[str] = InputField(
        default=None,
        description=FieldDescriptions.metadata_item_label,
        input=Input.Direct,
    )
    default_value: list[bool] = InputField(description="The default bool to use if not found in the metadata")

    _validate_custom_label = model_validator(mode="after")(validate_custom_label)

    def invoke(self, context: InvocationContext) -> BooleanCollectionOutput:
        return BooleanCollectionOutput(
            collection=_extract_collection_metadata(
                self.metadata, self.label, self.custom_label, self.default_value, _coerce_bool
            )
        )
