import heapq
import json
import logging
import math
from collections import Counter
from typing import Any, Literal, Optional, Sequence, Union

import torch
from pydantic import BaseModel, ConfigDict, Field

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.constants import LATENT_SCALE_FACTOR
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    InputField,
    LatentsField,
    MetadataField,
    ModelIdentifierField,
    OutputField,
    TensorField,
    UIType,
    VideoField,
)
from invokeai.app.invocations.fields import (
    LoRAMetadataField as LoRAMetadataField,
)
from invokeai.app.invocations.metadata_constants import (
    CORE_MODEL_LABELS as CORE_MODEL_LABELS,
)
from invokeai.app.invocations.metadata_constants import (
    CUSTOM_LABEL as CUSTOM_LABEL,
)
from invokeai.app.invocations.model import (
    PiDDecoderField,
    TransformerField,
    UNetField,
    VAEField,
    WanTransformerField,
)
from invokeai.app.invocations.primitives import LatentsOutput, StringOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.util.controlnet_utils import CONTROLNET_MODE_VALUES, CONTROLNET_RESIZE_VALUES
from invokeai.backend.model_manager.taxonomy import ModelType
from invokeai.version.invokeai_version import __version__

logger = logging.getLogger(__name__)


class MetadataItemField(BaseModel):
    label: str = Field(description=FieldDescriptions.metadata_item_label)
    value: Any = Field(description=FieldDescriptions.metadata_item_value)


class IPAdapterMetadataField(BaseModel):
    """IP Adapter Field, minus the CLIP Vision Encoder model"""

    image: ImageField = Field(description="The IP-Adapter image prompt.")
    ip_adapter_model: ModelIdentifierField = Field(description="The IP-Adapter model.")
    clip_vision_model: Literal["ViT-L", "ViT-H", "ViT-G"] = Field(description="The CLIP Vision model")
    method: Literal["full", "style", "composition", "style_strong", "style_precise"] = Field(
        description="Method to apply IP Weights with"
    )
    weight: Union[float, list[float]] = Field(description="The weight given to the IP-Adapter")
    begin_step_percent: float = Field(description="When the IP-Adapter is first applied (% of total steps)")
    end_step_percent: float = Field(description="When the IP-Adapter is last applied (% of total steps)")


class T2IAdapterMetadataField(BaseModel):
    image: ImageField = Field(description="The control image.")
    processed_image: Optional[ImageField] = Field(default=None, description="The control image, after processing.")
    t2i_adapter_model: ModelIdentifierField = Field(description="The T2I-Adapter model to use.")
    weight: Union[float, list[float]] = Field(default=1, description="The weight given to the T2I-Adapter")
    begin_step_percent: float = Field(
        default=0, ge=0, le=1, description="When the T2I-Adapter is first applied (% of total steps)"
    )
    end_step_percent: float = Field(
        default=1, ge=0, le=1, description="When the T2I-Adapter is last applied (% of total steps)"
    )
    resize_mode: CONTROLNET_RESIZE_VALUES = Field(default="just_resize", description="The resize mode to use")


class ControlNetMetadataField(BaseModel):
    image: ImageField = Field(description="The control image")
    processed_image: Optional[ImageField] = Field(default=None, description="The control image, after processing.")
    control_model: ModelIdentifierField = Field(description="The ControlNet model to use")
    control_weight: Union[float, list[float]] = Field(default=1, description="The weight given to the ControlNet")
    begin_step_percent: float = Field(
        default=0, ge=0, le=1, description="When the ControlNet is first applied (% of total steps)"
    )
    end_step_percent: float = Field(
        default=1, ge=0, le=1, description="When the ControlNet is last applied (% of total steps)"
    )
    control_mode: CONTROLNET_MODE_VALUES = Field(default="balanced", description="The control mode to use")
    resize_mode: CONTROLNET_RESIZE_VALUES = Field(default="just_resize", description="The resize mode to use")


@invocation_output("metadata_item_output")
class MetadataItemOutput(BaseInvocationOutput):
    """Metadata Item Output"""

    item: MetadataItemField = OutputField(description="Metadata Item")


_SUBMODEL_WRAPPER_ATTRS: tuple[str, ...] = (
    "vae",
    "text_encoder",
    "unet",
    "transformer",
    "decoder",
    "vocoder",
    "latent_upsampler",
)

_WAN_TRANSFORMER_DICT_KEYS: frozenset[str] = frozenset(
    {"transformer", "transformer_low_noise", "loras", "loras_low_noise", "boundary_ratio"}
)

_PRESERVE_TRUTHY_FIELDS: tuple[str, ...] = ("loras", "loras_low_noise", "seamless_axes", "skipped_layers")
_PRESERVE_NOT_NONE_FIELDS: tuple[str, ...] = (
    "transformer_low_noise",
    "boundary_ratio",
    "variant",
    "adaln_overlay",
    "processor",
    "connectors",
    "vision_tower",
    "freeu_config",
)

# (primary_key, allowed_keys, preserve_when_custom_keys)
_WRAPPER_DICT_SPECS: tuple[tuple[str, frozenset[str], tuple[str, ...]], ...] = (
    (
        "text_encoder",
        frozenset({"tokenizer", "processor", "text_encoder", "vision_tower", "connectors", "loras", "skipped_layers"}),
        ("loras", "processor", "connectors", "vision_tower", "skipped_layers"),
    ),
    ("clip", frozenset({"tokenizer", "clip", "loras", "skipped_layers"}), ("loras", "skipped_layers")),
    ("vae", frozenset({"vae", "seamless_axes"}), ("seamless_axes",)),
    (
        "transformer",
        frozenset({"transformer", "loras", "variant", "adaln_overlay"}),
        ("loras", "variant", "adaln_overlay"),
    ),
    (
        "unet",
        frozenset({"unet", "scheduler", "loras", "seamless_axes", "freeu_config"}),
        ("loras", "seamless_axes", "freeu_config"),
    ),
    ("decoder", frozenset({"decoder"}), ()),
    ("vocoder", frozenset({"vocoder"}), ()),
    ("latent_upsampler", frozenset({"latent_upsampler"}), ()),
)


def _is_model_identifier_value(val: Any) -> bool:
    return isinstance(val, ModelIdentifierField) or (isinstance(val, dict) and "key" in val)


def _has_preservable_wrapper_fields(val: Any, keys: Optional[Sequence[str]] = None) -> bool:
    if isinstance(val, dict):
        check_keys = keys if keys is not None else (*_PRESERVE_TRUTHY_FIELDS, *_PRESERVE_NOT_NONE_FIELDS)
        for k in check_keys:
            if k not in val:
                continue
            v = val[k]
            if k in _PRESERVE_NOT_NONE_FIELDS:
                if v is not None:
                    return True
            elif v:
                return True
        return False

    for attr in _PRESERVE_TRUTHY_FIELDS:
        if getattr(val, attr, None):
            return True
    for attr in _PRESERVE_NOT_NONE_FIELDS:
        if getattr(val, attr, None) is not None:
            return True
    return False


def unwrap_metadata_value(val: Any, label: Optional[str] = None) -> Any:
    """Unwrap model loader submodel fields (VAEField, encoder fields, UNetField, TransformerField, PiDDecoderField)
    into their inner ModelIdentifierField (or ModelIdentifierField-shaped dict) when stored in metadata.

    For core model labels (e.g. 'model', 'vae', 'clip_l_model'), wrappers are always unwrapped so gallery recall
    can find the top-level 'key'. For custom labels (e.g. user-named labels or CUSTOM_LABEL), outer wrappers with
    LoRAs or non-default submodel/routing/config fields are preserved so user modifications are not discarded.
    """
    is_custom = label not in CORE_MODEL_LABELS
    if isinstance(val, UNetField):
        if is_custom and _has_preservable_wrapper_fields(val):
            return val
        return val.unet
    if isinstance(val, (TransformerField, WanTransformerField)):
        if is_custom and _has_preservable_wrapper_fields(val):
            return val
        if isinstance(val, WanTransformerField) and label == "wan_transformer_low_noise":
            return val.transformer_low_noise
        return val.transformer
    if isinstance(val, VAEField):
        if is_custom and _has_preservable_wrapper_fields(val):
            return val
        return val.vae
    if isinstance(val, PiDDecoderField):
        return val.decoder
    if isinstance(val, BaseModel) and not isinstance(val, ModelIdentifierField):
        for attr in ("text_encoder", "clip", "transformer", "unet", "vae", "decoder", "vocoder", "latent_upsampler"):
            if hasattr(val, attr):
                if is_custom and _has_preservable_wrapper_fields(val):
                    return val
                inner = getattr(val, attr)
                if _is_model_identifier_value(inner):
                    return inner
    elif isinstance(val, dict) and "key" not in val and "image_name" not in val and "video_name" not in val:
        keys = set(val.keys())
        if keys.issubset(_WAN_TRANSFORMER_DICT_KEYS) and "transformer" in val:
            if is_custom and _has_preservable_wrapper_fields(
                val, ("loras", "loras_low_noise", "transformer_low_noise", "boundary_ratio")
            ):
                return val
            if label == "wan_transformer_low_noise":
                inner = val.get("transformer_low_noise")
                if inner is None:
                    return None
                if _is_model_identifier_value(inner):
                    return inner
                return val
            inner = val["transformer"]
            if _is_model_identifier_value(inner):
                return inner
        for primary_key, allowed_keys, preserve_keys in _WRAPPER_DICT_SPECS:
            if primary_key in val and keys.issubset(allowed_keys):
                if is_custom and _has_preservable_wrapper_fields(val, preserve_keys):
                    return val
                inner = val[primary_key]
                if _is_model_identifier_value(inner):
                    return inner
    return val


@invocation("metadata_item", title="Metadata Item", tags=["metadata"], category="metadata", version="1.1.0")
class MetadataItemInvocation(BaseInvocation):
    """Used to create an arbitrary metadata item. Provide "label" and make a connection to "value" to store that data as the value."""

    label: str = InputField(description=FieldDescriptions.metadata_item_label)
    value: Any = InputField(description=FieldDescriptions.metadata_item_value, ui_type=UIType.Any)

    def _validate_invoke_fields(self) -> None:
        if "value" not in self.model_fields_set:
            super()._validate_invoke_fields()
        elif self.label is None:
            super()._validate_invoke_fields()

    def invoke(self, context: InvocationContext) -> MetadataItemOutput:
        return MetadataItemOutput(
            item=MetadataItemField(label=self.label, value=unwrap_metadata_value(self.value, label=self.label))
        )


@invocation_output("metadata_output")
class MetadataOutput(BaseInvocationOutput):
    metadata: MetadataField = OutputField(description="Metadata Dict")


@invocation_output("latents_meta_output")
class LatentsMetaOutput(LatentsOutput, MetadataOutput):
    """Base class for invocations that output latents with metadata"""

    @classmethod
    def build(
        cls,
        latents_name: str,
        latents: torch.Tensor,
        seed: Optional[int] = None,
        metadata: Optional[MetadataField] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> "LatentsMetaOutput":
        return cls(
            latents=LatentsField(latents_name=latents_name, seed=seed),
            width=width if width is not None else latents.shape[-1] * LATENT_SCALE_FACTOR,
            height=height if height is not None else latents.shape[-2] * LATENT_SCALE_FACTOR,
            metadata=metadata or MetadataField.model_validate({}),
        )


@invocation("metadata", title="Metadata", tags=["metadata"], category="metadata", version="1.1.0")
class MetadataInvocation(BaseInvocation):
    """Takes a MetadataItem or collection of MetadataItems and outputs a MetadataDict."""

    items: Union[list[MetadataItemField], MetadataItemField] = InputField(
        description=FieldDescriptions.metadata_item_polymorphic
    )

    def invoke(self, context: InvocationContext) -> MetadataOutput:
        if isinstance(self.items, MetadataItemField):
            # single metadata item
            data = {self.items.label: self.items.value} if self.items.value is not None else {}
        else:
            # collection of metadata items
            data = {item.label: item.value for item in self.items if item.value is not None}

        # add app version
        data.update({"app_version": __version__, "metadata_version": CORE_METADATA_VERSION})
        return MetadataOutput(metadata=MetadataField.model_validate(data))


@invocation("merge_metadata", title="Metadata Merge", tags=["metadata"], category="metadata", version="1.0.1")
class MergeMetadataInvocation(BaseInvocation):
    """Merged a collection of MetadataDict into a single MetadataDict."""

    collection: list[MetadataField] = InputField(description=FieldDescriptions.metadata_collection)

    def invoke(self, context: InvocationContext) -> MetadataOutput:
        data = {}
        for item in self.collection:
            data.update(item.model_dump())

        return MetadataOutput(metadata=MetadataField.model_validate(data))


GENERATION_MODES = Literal[
    "txt2img",
    "img2img",
    "inpaint",
    "outpaint",
    "sdxl_txt2img",
    "sdxl_img2img",
    "sdxl_inpaint",
    "sdxl_outpaint",
    "flux_txt2img",
    "flux_img2img",
    "flux_inpaint",
    "flux_outpaint",
    "flux2_txt2img",
    "flux2_img2img",
    "flux2_inpaint",
    "flux2_outpaint",
    "sd3_txt2img",
    "sd3_img2img",
    "sd3_inpaint",
    "sd3_outpaint",
    "cogview4_txt2img",
    "cogview4_img2img",
    "cogview4_inpaint",
    "cogview4_outpaint",
    "z_image_txt2img",
    "z_image_img2img",
    "z_image_inpaint",
    "z_image_outpaint",
    "ernie_image_txt2img",
    "ideogram4_txt2img",
    "qwen_image_txt2img",
    "qwen_image_img2img",
    "qwen_image_inpaint",
    "qwen_image_outpaint",
    "anima_txt2img",
    "anima_img2img",
    "anima_inpaint",
    "anima_outpaint",
    "krea2_txt2img",
    "krea2_img2img",
    "krea2_inpaint",
    "krea2_outpaint",
    "qwen_image_2_1_txt2img",
    "qwen_image_2_1_img2img",
    "qwen_image_2_1_inpaint",
    "qwen_image_2_1_outpaint",
    "flux3_txt2img",
    "flux3_img2img",
    "flux3_inpaint",
    "flux3_outpaint",
    "moss_image_txt2img",
    "moss_image_img2img",
    "moss_image_inpaint",
    "moss_image_outpaint",
    "wan_txt2img",
    "wan_img2img",
    "wan_inpaint",
    "wan_outpaint",
    "wan_t2v",
    "wan_i2v",
    "wan_interpolate",
    "wan_extend_video",
    "minimax_h3_t2v",
    "minimax_h3_i2v",
    "ltx2_t2v",
    "ltx2_i2v",
    "ltx2_a2v",
    "ltx2_v2a",
    "ltx2_lf2v",
    "ltx2_flf2v",
    "ltx2_extend_video",
    "minimax_h3_lf2v",
    "minimax_h3_flf2v",
    "minimax_h3_extend_video",
    "minimax_h3_ref2v",
    "minimax_h3_ref2v_frames",
    "minimax_h3_txt2img",
    "minimax_h3_image_txt2img",
    "minimax_h3_image_img2img",
    "minimax_h3_image_inpaint",
    "minimax_h3_image_outpaint",
]


class MiniMaxH3ReferenceMetadataField(BaseModel):
    """One recorded Ref2VA reference: names and options only, in conditioning order."""

    kind: Literal["image", "video"] = Field(description="Whether the reference was an image or a video.")
    image_name: Optional[str] = Field(default=None, description="The reference image's name.")
    video_name: Optional[str] = Field(default=None, description="The reference video's name.")
    conditioning: Optional[str] = Field(
        default=None, description="A video reference's conditioning choice (video_audio / video / audio)."
    )
    detail: Optional[str] = Field(default=None, description="An image reference's sizing choice (max / match).")
    start_frame: Optional[int] = Field(default=None, description="A video reference's trim start (inclusive).")
    end_frame: Optional[int] = Field(default=None, description="A video reference's trim end (inclusive).")


# The version of the metadata record `core_metadata` emits, stamped as `metadata_version`. It is
# semver over the *record*, not this node: a minor bump adds keys (any 1.x reader parses any
# other 1.x, ignoring unknown keys); a major bump renames, removes or retypes one. A record
# without the key predates versioning and is read with the same rules. Documented, with the
# field table, in docs/development/Architecture/media-metadata.
CORE_METADATA_VERSION = "1.6.0"


_LORA_TARGET = Literal["high", "low", "both", "transformer", "unet", "text_encoder", "text_encoder_1", "text_encoder_2"]
_DENOISER_COMPONENT_TARGETS = (None, "transformer", "unet")


def _serialize_lora_entry(
    lora_model: Any,
    weight: float,
    target: Optional[_LORA_TARGET] = None,
    low_noise_weight: Optional[float] = None,
    branch: Optional[Literal["positive", "negative"]] = None,
    scope: Optional[Literal["global", "regional"]] = None,
) -> dict[str, Any]:
    if isinstance(lora_model, ModelIdentifierField):
        return LoRAMetadataField(
            model=lora_model,
            weight=weight,
            target=target,
            low_noise_weight=low_noise_weight,
            branch=branch,
            scope=scope,
        ).model_dump(exclude_none=True, exclude={"id", "type", "is_intermediate", "use_cache"})
    entry: dict[str, Any] = {"model": lora_model, "weight": weight}
    if target is not None:
        entry["target"] = target
    if low_noise_weight is not None:
        entry["low_noise_weight"] = low_noise_weight
    if branch is not None:
        entry["branch"] = branch
    if scope is not None:
        entry["scope"] = scope
    return entry


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _lora_dedup_key(lora: Any) -> Any:
    """Return a hashable deduplication key for ModelIdentifierField, dict, or fallback LoRA values."""
    if isinstance(lora, dict):
        key = lora.get("key")
        if key is not None and _is_hashable(key):
            return key
        try:
            return json.dumps(lora, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return repr(lora)
    key = getattr(lora, "key", None)
    if key is not None and _is_hashable(key):
        return key
    return lora if _is_hashable(lora) else repr(lora)


def serialize_lora_metadata(
    *lora_lists: Optional[Sequence[Any]],
    target: Optional[_LORA_TARGET] = None,
    collapse_targets: bool = True,
) -> list[dict[str, Any]]:
    """Serialize and deduplicate LoRA field sequences into metadata dictionaries.

    When keyword ``target`` is provided, entries that do not already declare an explicit ``target``
    receive it without mutating caller dicts. Malformed entries (primitives, missing ``model``,
    invalid/non-finite ``weight`` or ``low_noise_weight``, non-string/empty ``target``, ``branch``,
    or ``scope``) log a warning and are skipped so valid neighbor entries survive. When
    ``collapse_targets=True`` (default), for non-Wan ``(model_key, weight, branch, scope)`` pairs
    without ``low_noise_weight``, ``"text_encoder"`` covers both ``"text_encoder_1"`` and
    ``"text_encoder_2"``, and ``None`` / ``"transformer"`` / ``"unet"`` cover the denoiser.
    Coverage collapses order-independently: denoiser + te1 + te2 collapses to a single untargeted
    entry (``target=None``); te1 + te2 without a denoiser collapses to a single
    ``target="text_encoder"`` entry; partial combinations (e.g. denoiser + te1) stay separate, and
    entries with different ``branch`` or ``scope`` values never collapse together. Pass
    ``collapse_targets=False`` to preserve original per-encoder order for downstream cycle-safe
    collapsing. Wan expert targets (``"high"``, ``"low"``, ``"both"``) keep their exact entries."""
    seen: set[tuple[Any, ...]] = set()
    # Track indices and (has_denoiser, has_te1, has_te2) for non-Wan (key, weight, branch, scope) pairs.
    # Tombstone collapsed slots with None so stored indices never shift.
    component_slots: dict[tuple[Any, Any, Any, Any], tuple[list[int], bool, bool, bool]] = {}
    result: list[Optional[dict[str, Any]]] = []
    for lora_list in lora_lists:
        if not lora_list:
            continue
        for item in lora_list:
            if isinstance(item, dict):
                model_val = item.get("model")
                raw_weight = item.get("weight", 1.0)
                item_target = item.get("target")
                low_noise_weight = item.get("low_noise_weight")
                item_branch = item.get("branch")
                item_scope = item.get("scope")
                is_dict_item = True
            elif item is None or isinstance(item, (str, bytes, int, float, bool, list, tuple, set)):
                logger.warning(
                    "Skipping malformed LoRA metadata entry (expected dict or object, got %s): %r",
                    type(item).__name__,
                    item,
                )
                continue
            else:
                model_val = getattr(item, "model", None) or getattr(item, "lora", None)
                raw_weight = getattr(item, "weight", 1.0)
                item_target = getattr(item, "target", None)
                low_noise_weight = getattr(item, "low_noise_weight", None)
                item_branch = getattr(item, "branch", None)
                item_scope = getattr(item, "scope", None)
                is_dict_item = False

            if not model_val:
                logger.warning("Skipping malformed LoRA metadata entry missing 'model': %r", item)
                continue

            if raw_weight is None or isinstance(raw_weight, bool):
                logger.warning("Skipping malformed LoRA metadata entry with invalid 'weight': %r", item)
                continue
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError, OverflowError):
                logger.warning("Skipping malformed LoRA metadata entry with non-numeric 'weight': %r", item)
                continue
            if not math.isfinite(weight):
                logger.warning("Skipping malformed LoRA metadata entry with non-finite 'weight': %r", item)
                continue

            needs_target_override = item_target is None and target is not None
            if needs_target_override:
                item_target = target
            if item_target is not None and (not isinstance(item_target, str) or item_target == ""):
                logger.warning("Skipping malformed LoRA metadata entry with invalid 'target': %r", item)
                continue

            if item_branch is not None and (
                not isinstance(item_branch, str) or item_branch not in ("positive", "negative")
            ):
                logger.warning("Skipping malformed LoRA metadata entry with invalid 'branch': %r", item)
                continue

            if item_scope is not None and (not isinstance(item_scope, str) or item_scope not in ("global", "regional")):
                logger.warning("Skipping malformed LoRA metadata entry with invalid 'scope': %r", item)
                continue

            raw_low_noise_weight = low_noise_weight
            if low_noise_weight is not None:
                if isinstance(low_noise_weight, bool):
                    logger.warning("Skipping malformed LoRA metadata entry with invalid 'low_noise_weight': %r", item)
                    continue
                try:
                    low_noise_weight = float(low_noise_weight)
                except (TypeError, ValueError, OverflowError):
                    logger.warning(
                        "Skipping malformed LoRA metadata entry with non-numeric 'low_noise_weight': %r", item
                    )
                    continue
                if not math.isfinite(low_noise_weight):
                    logger.warning(
                        "Skipping malformed LoRA metadata entry with non-finite 'low_noise_weight': %r", item
                    )
                    continue

            if is_dict_item:
                needs_weight_norm = "weight" in item and not isinstance(raw_weight, float)
                needs_low_norm = raw_low_noise_weight is not None and not isinstance(raw_low_noise_weight, float)
                if needs_target_override or needs_weight_norm or needs_low_norm:
                    entry: dict[str, Any] = dict(item)
                    if needs_target_override:
                        entry["target"] = item_target
                    if needs_weight_norm:
                        entry["weight"] = weight
                    if needs_low_norm:
                        entry["low_noise_weight"] = low_noise_weight
                else:
                    entry = item
            else:
                entry = _serialize_lora_entry(
                    model_val,
                    weight,
                    target=item_target,
                    low_noise_weight=low_noise_weight,
                    branch=item_branch,
                    scope=item_scope,
                )

            key = _lora_dedup_key(model_val)
            ident = (key, weight, item_target, low_noise_weight, item_branch, item_scope)
            if ident in seen:
                continue
            seen.add(ident)

            is_denoiser = item_target in _DENOISER_COMPONENT_TARGETS
            is_te1 = item_target in ("text_encoder", "text_encoder_1")
            is_te2 = item_target in ("text_encoder", "text_encoder_2")
            if collapse_targets and low_noise_weight is None and (is_denoiser or is_te1 or is_te2):
                pair_key = (key, weight, item_branch, item_scope)
                existing_slot = component_slots.get(pair_key)
                if existing_slot is not None:
                    indices, has_denoiser, has_te1, has_te2 = existing_slot
                    new_has_denoiser = has_denoiser or is_denoiser
                    new_has_te1 = has_te1 or is_te1
                    new_has_te2 = has_te2 or is_te2
                    first_idx = indices[0]
                    if new_has_denoiser and new_has_te1 and new_has_te2:
                        if not (has_denoiser and has_te1 and has_te2):
                            first_entry = result[first_idx]
                            assert first_entry is not None
                            collapsed = dict(first_entry)
                            collapsed.pop("target", None)
                            result[first_idx] = collapsed
                            for idx in indices[1:]:
                                result[idx] = None
                        component_slots[pair_key] = ([first_idx], True, True, True)
                        continue
                    if not new_has_denoiser and new_has_te1 and new_has_te2:
                        if not (has_te1 and has_te2):
                            first_entry = result[first_idx]
                            assert first_entry is not None
                            collapsed = dict(first_entry)
                            collapsed["target"] = "text_encoder"
                            result[first_idx] = collapsed
                            for idx in indices[1:]:
                                result[idx] = None
                        component_slots[pair_key] = ([first_idx], False, True, True)
                        continue
                    indices.append(len(result))
                    component_slots[pair_key] = (indices, new_has_denoiser, new_has_te1, new_has_te2)
                else:
                    component_slots[pair_key] = ([len(result)], is_denoiser, is_te1, is_te2)

            result.append(entry)
    return [entry for entry in result if entry is not None]


_TEXT_ENCODER_TARGETS = frozenset({"text_encoder", "text_encoder_1", "text_encoder_2"})


def _text_encoder_coverage(entries: Sequence[dict[str, Any]]) -> dict[tuple[Any, Any], tuple[bool, bool]]:
    """Map unbranched, unscoped non-Wan text-encoder ``(model_key, weight)`` pairs to ``(has_te1, has_te2)``."""
    cov: dict[tuple[Any, Any], tuple[bool, bool]] = {}
    for entry in entries:
        if (
            entry.get("low_noise_weight") is not None
            or entry.get("branch") is not None
            or entry.get("scope") is not None
        ):
            continue
        target = entry.get("target")
        if target not in _TEXT_ENCODER_TARGETS:
            continue
        pair_key = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        has_te1, has_te2 = cov.get(pair_key, (False, False))
        if target == "text_encoder":
            cov[pair_key] = (True, True)
        elif target == "text_encoder_1":
            cov[pair_key] = (True, has_te2)
        else:
            cov[pair_key] = (has_te1, True)
    return cov


def _scoped_text_encoder_coverage(entries: Sequence[dict[str, Any]]) -> dict[tuple[Any, Any, str], tuple[bool, bool]]:
    """Map unbranched, scoped non-Wan text-encoder ``(model_key, weight, scope)`` pairs to ``(has_te1, has_te2)``."""
    cov: dict[tuple[Any, Any, str], tuple[bool, bool]] = {}
    for entry in entries:
        scope = entry.get("scope")
        if entry.get("low_noise_weight") is not None or entry.get("branch") is not None or scope is None:
            continue
        target = entry.get("target")
        if target not in _TEXT_ENCODER_TARGETS:
            continue
        sp_key = (_lora_dedup_key(entry.get("model")), entry.get("weight"), scope)
        has_te1, has_te2 = cov.get(sp_key, (False, False))
        if target == "text_encoder":
            cov[sp_key] = (True, True)
        elif target == "text_encoder_1":
            cov[sp_key] = (True, has_te2)
        else:
            cov[sp_key] = (has_te1, True)
    return cov


def _encoder_lane_sequences(
    entries: Sequence[dict[str, Any]],
    *,
    scope: Optional[str] = None,
    branch: Optional[str] = None,
) -> tuple[tuple[tuple[Any, Any], ...], tuple[tuple[Any, Any], ...]]:
    """Return ordered deduplicated ``(model_key, weight)`` sequences ``(te1_seq, te2_seq)``
    for non-Wan text-encoder entries matching ``scope`` and ``branch``."""
    te1_seq: list[tuple[Any, Any]] = []
    te2_seq: list[tuple[Any, Any]] = []
    seen_te1: set[tuple[Any, Any]] = set()
    seen_te2: set[tuple[Any, Any]] = set()
    for entry in entries:
        if entry.get("low_noise_weight") is not None:
            continue
        if entry.get("scope") != scope or entry.get("branch") != branch:
            continue
        target = entry.get("target")
        if target not in _TEXT_ENCODER_TARGETS:
            continue
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        if target in ("text_encoder", "text_encoder_1") and pair not in seen_te1:
            seen_te1.add(pair)
            te1_seq.append(pair)
        if target in ("text_encoder", "text_encoder_2") and pair not in seen_te2:
            seen_te2.add(pair)
            te2_seq.append(pair)
    return (tuple(te1_seq), tuple(te2_seq))


def _inverted_pairs(seqs: Sequence[Sequence[tuple[Any, Any]]]) -> set[tuple[Any, Any]]:
    """Return every ``(model_key, weight)`` pair involved in a pairwise order inversion across
    ``seqs`` (``a`` precedes ``b`` in one sequence and ``b`` precedes ``a`` in another)."""
    precedes: set[tuple[tuple[Any, Any], tuple[Any, Any]]] = set()
    for seq in seqs:
        for i in range(len(seq)):
            a = seq[i]
            for j in range(i + 1, len(seq)):
                b = seq[j]
                if a != b:
                    precedes.add((a, b))
    inverted: set[tuple[Any, Any]] = set()
    for a, b in precedes:
        if (b, a) in precedes:
            inverted.add(a)
            inverted.add(b)
    return inverted


def _all_te_lane_pairs(entries: Sequence[dict[str, Any]], *, is_te1: bool) -> tuple[tuple[Any, Any], ...]:
    """Return ordered deduplicated ``(model_key, weight)`` pairs for all non-Wan text-encoder
    entries on the given encoder lane, regardless of ``branch`` or ``scope``."""
    seq: list[tuple[Any, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    allowed = ("text_encoder", "text_encoder_1") if is_te1 else ("text_encoder", "text_encoder_2")
    for entry in entries:
        if entry.get("low_noise_weight") is not None:
            continue
        if entry.get("target") not in allowed:
            continue
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        if pair not in seen:
            seen.add(pair)
            seq.append(pair)
    return tuple(seq)


_LaneBaseKey = tuple[Any, Any, Any, Any, Any]  # (model_key, weight, low_noise_weight, branch, scope)
_LaneKey = tuple[Any, Any, Any, Any, Any, Any]  # (model_key, weight, target, low_noise_weight, branch, scope)
_LaneChain = tuple[bool, tuple[_LaneKey, ...]]  # (is_te1_lane, ordered keys)


def _build_lane_chains(
    entries: Sequence[dict[str, Any]],
    *,
    partition_by_scope_branch: bool = False,
) -> list[_LaneChain]:
    """Build ordered, per-encoder deduplicated pre-dedup lane chains from non-Wan TE entries.

    When ``partition_by_scope_branch=True``, entries are grouped by ``(branch, scope)`` so
    direct callers with mixed scopes/branches do not merge unrelated items into one chain."""
    if partition_by_scope_branch:
        groups: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
        for entry in entries:
            _, is_te1, is_te2 = _component_membership(entry)
            if not (is_te1 or is_te2):
                continue
            gkey = (entry.get("branch"), entry.get("scope"))
            groups.setdefault(gkey, []).append(entry)
        chains: list[_LaneChain] = []
        for group_entries in groups.values():
            chains.extend(_build_lane_chains(group_entries, partition_by_scope_branch=False))
        return chains

    te1_keys: list[_LaneKey] = []
    te2_keys: list[_LaneKey] = []
    seen_te1: set[_LaneKey] = set()
    seen_te2: set[_LaneKey] = set()
    for entry in entries:
        _, is_te1, is_te2 = _component_membership(entry)
        if not (is_te1 or is_te2):
            continue
        lkey: _LaneKey = (
            _lora_dedup_key(entry.get("model")),
            entry.get("weight"),
            entry.get("target"),
            entry.get("low_noise_weight"),
            entry.get("branch"),
            entry.get("scope"),
        )
        if is_te1 and lkey not in seen_te1:
            seen_te1.add(lkey)
            te1_keys.append(lkey)
        if is_te2 and lkey not in seen_te2:
            seen_te2.add(lkey)
            te2_keys.append(lkey)
    chains = []
    if te1_keys:
        chains.append((True, tuple(te1_keys)))
    if te2_keys:
        chains.append((False, tuple(te2_keys)))
    return chains


def _merge_conditioning_branch_loras(
    pos_loras: list[dict[str, Any]],
    neg_loras: list[dict[str, Any]],
    *,
    split_only_pairs: Optional[set[tuple[Any, Any]]] = None,
    pos_chains: Optional[Sequence[_LaneChain]] = None,
    neg_chains: Optional[Sequence[_LaneChain]] = None,
    cross_inverted: Optional[set[tuple[Any, Any]]] = None,
) -> tuple[list[dict[str, Any]], set[tuple[Any, Any]], list[_LaneChain]]:
    """Merge serialized positive and negative branch LoRAs while preserving branch identity
    and per-branch order whenever active positive and negative branches differ in text-encoder
    coverage or encoder-lane order.

    Entries are emitted in their original per-branch order without eager ``(te1, te2)`` collapse
    so downstream cycle-safe collapsing (``_collapse_text_encoder_targets``) never introduces
    cross-encoder inversions. Symmetric unscoped pairs omit ``branch`` (and remain eligible for
    denoiser collapsing unless single-encoder or in ``split_only_pairs``). Asymmetric pairs (by
    coverage or order, including cross-scope/pre-tagged inversions) emit ``branch="positive"`` /
    ``branch="negative"`` and are returned in ``asymmetric_te_pairs``. Scoped entries (``scope``
    set) never collapse into unscoped or untargeted entries. Returns resolved pre-dedup per-item
    encoder lane chains so ordering constraints from deduplicated shared entries are preserved."""
    pos_cov = _text_encoder_coverage(pos_loras)
    neg_cov = _text_encoder_coverage(neg_loras)
    scoped_pos_cov = _scoped_text_encoder_coverage(pos_loras)
    scoped_neg_cov = _scoped_text_encoder_coverage(neg_loras)
    split_only = split_only_pairs or set()

    pos_u1, pos_u2 = _encoder_lane_sequences(pos_loras, scope=None, branch=None)
    neg_u1, neg_u2 = _encoder_lane_sequences(neg_loras, scope=None, branch=None)
    unscoped_inverted = _inverted_pairs((pos_u1, neg_u1)) | _inverted_pairs((pos_u2, neg_u2))

    all_scopes: set[str] = {sp[2] for sp in scoped_pos_cov} | {sp[2] for sp in scoped_neg_cov}
    scoped_inverted: dict[str, set[tuple[Any, Any]]] = {}
    for sc in all_scopes:
        pos_s1, pos_s2 = _encoder_lane_sequences(pos_loras, scope=sc, branch=None)
        neg_s1, neg_s2 = _encoder_lane_sequences(neg_loras, scope=sc, branch=None)
        inv = _inverted_pairs((pos_s1, neg_s1)) | _inverted_pairs((pos_s2, neg_s2))
        if inv:
            scoped_inverted[sc] = inv

    if cross_inverted is None:
        all_inv: set[tuple[Any, Any]] = set()
        for is_te1_lane in (True, False):
            all_inv.update(
                _inverted_pairs(
                    (
                        _all_te_lane_pairs(pos_loras, is_te1=is_te1_lane),
                        _all_te_lane_pairs(neg_loras, is_te1=is_te1_lane),
                    )
                )
            )
        effective_cross_inv = all_inv
    else:
        effective_cross_inv = cross_inverted

    asymmetric_te_pairs: set[tuple[Any, Any]] = set(unscoped_inverted) | set(effective_cross_inv)
    for inv in scoped_inverted.values():
        asymmetric_te_pairs.update(inv)

    def _resolve_entry_branch(
        key: Any,
        weight: Any,
        low_noise_weight: Any,
        branch: Any,
        scope: Any,
        branch_name: str,
    ) -> tuple[Any, bool]:
        if low_noise_weight is not None or branch is not None:
            return branch, False
        pair_key = (key, weight)
        if scope is None:
            p_cov = pos_cov.get(pair_key, (False, False))
            n_cov = neg_cov.get(pair_key, (False, False))
            if p_cov == n_cov and pair_key not in unscoped_inverted and pair_key not in effective_cross_inv:
                return None, (p_cov != (True, True) or pair_key in split_only)
            return branch_name, True
        sp_key = (key, weight, scope)
        p_cov = scoped_pos_cov.get(sp_key, (False, False))
        n_cov = scoped_neg_cov.get(sp_key, (False, False))
        is_inv = pair_key in scoped_inverted.get(scope, ()) or pair_key in effective_cross_inv
        if p_cov == n_cov and not is_inv:
            return None, True
        return branch_name, True

    resolved_chains: list[_LaneChain] = []
    for branch_name, branch_loras, branch_chains in (
        ("positive", pos_loras, pos_chains),
        ("negative", neg_loras, neg_chains),
    ):
        src_chains = (
            _build_lane_chains(branch_loras, partition_by_scope_branch=True) if branch_chains is None else branch_chains
        )
        for is_te1_lane, chain_keys in src_chains:
            resolved_keys: list[_LaneKey] = []
            for key, weight, target, low_noise_weight, branch, scope in chain_keys:
                resolved_branch, _ = _resolve_entry_branch(key, weight, low_noise_weight, branch, scope, branch_name)
                resolved_keys.append((key, weight, target, low_noise_weight, resolved_branch, scope))
            if resolved_keys:
                resolved_chains.append((is_te1_lane, tuple(resolved_keys)))

    te_result: list[dict[str, Any]] = []
    non_te_result: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def _append_unique(target_list: list[dict[str, Any]], out_entry: dict[str, Any]) -> None:
        ident = (
            _lora_dedup_key(out_entry.get("model")),
            out_entry.get("weight"),
            out_entry.get("target"),
            out_entry.get("low_noise_weight"),
            out_entry.get("branch"),
            out_entry.get("scope"),
        )
        if ident in seen:
            return
        seen.add(ident)
        target_list.append(out_entry)

    for branch_name, branch_loras in (("positive", pos_loras), ("negative", neg_loras)):
        for entry in branch_loras:
            model_val = entry.get("model")
            weight = entry.get("weight")
            target = entry.get("target")
            low_noise_weight = entry.get("low_noise_weight")
            branch = entry.get("branch")
            scope = entry.get("scope")
            key = _lora_dedup_key(model_val)

            if low_noise_weight is None and target in _TEXT_ENCODER_TARGETS:
                resolved_branch, is_asym = _resolve_entry_branch(
                    key, weight, low_noise_weight, branch, scope, branch_name
                )
                if is_asym:
                    asymmetric_te_pairs.add((key, weight))
                if resolved_branch != branch:
                    out_entry = dict(entry)
                    out_entry["branch"] = resolved_branch
                    _append_unique(te_result, out_entry)
                else:
                    _append_unique(te_result, entry)
            else:
                _append_unique(non_te_result, entry)

    return [*te_result, *non_te_result], asymmetric_te_pairs, resolved_chains


def _component_membership(entry: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return ``(is_denoiser, is_te1, is_te2)`` for non-Wan entries."""
    if entry.get("low_noise_weight") is not None:
        return (False, False, False)
    target = entry.get("target")
    return (
        target in _DENOISER_COMPONENT_TARGETS,
        target in ("text_encoder", "text_encoder_1"),
        target in ("text_encoder", "text_encoder_2"),
    )


def _topo_sort_lora_nodes(
    norm_denoise: list[dict[str, Any]],
    norm_cond: list[dict[str, Any]],
    collapsed_pairs: set[Any],
    eligible_denoise: set[int],
    eligible_cond: set[int],
    *,
    collapse_target: Optional[str] = None,
    extra_lane_chains: Optional[Sequence[_LaneChain]] = None,
) -> Optional[list[dict[str, Any]]]:
    """Topologically sort denoiser and conditioning LoRA entries given ``collapsed_pairs``.

    When ``collapse_target`` is ``None``, ``collapsed_pairs`` holds ``(model_key, weight)`` pairs
    and collapsing removes ``"target"``. When ``collapse_target`` is set (e.g. ``"text_encoder"``),
    ``collapsed_pairs`` holds ``((model_key, weight), branch, scope)`` tuples so distinct
    ``(branch, scope)`` groups never merge across boundaries. When ``extra_lane_chains`` is
    provided, those pre-dedup per-item encoder chains replace the reconstructed
    ``(encoder, branch, scope)`` lanes so deduplicated shared entries do not invent false
    precedence edges or drop second-prompt constraints. Returns ``None`` if collapsing creates a
    directed order cycle on any component lane."""
    node_entries: dict[Any, dict[str, Any]] = {}
    node_priority: dict[Any, tuple[int, int]] = {}
    denoise_nodes: list[Any] = []
    cond_nodes: list[tuple[Any, dict[str, Any]]] = []

    def _register(node_id: Any, entry: dict[str, Any], priority: tuple[int, int], *, collapsed: bool) -> None:
        if node_id not in node_entries:
            out = dict(entry) if collapsed else entry
            if collapsed:
                if collapse_target is None:
                    out.pop("target", None)
                else:
                    out["target"] = collapse_target
            node_entries[node_id] = out
            node_priority[node_id] = priority
        elif priority < node_priority[node_id]:
            node_priority[node_id] = priority

    def _collapse_key(pair: tuple[Any, Any], entry: dict[str, Any]) -> Any:
        if collapse_target is None:
            return pair
        return (pair, entry.get("branch"), entry.get("scope"))

    for idx, entry in enumerate(norm_denoise):
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        ckey = _collapse_key(pair, entry)
        is_collapsed = idx in eligible_denoise and ckey in collapsed_pairs
        if is_collapsed:
            node_id: Any = ("collapsed", ckey)
        else:
            node_id = (
                "entry",
                pair[0],
                pair[1],
                entry.get("target"),
                entry.get("low_noise_weight"),
                entry.get("branch"),
                entry.get("scope"),
            )
        _register(node_id, entry, (0, idx), collapsed=is_collapsed)
        denoise_nodes.append(node_id)

    for idx, entry in enumerate(norm_cond):
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        ckey = _collapse_key(pair, entry)
        is_collapsed = idx in eligible_cond and ckey in collapsed_pairs
        if is_collapsed:
            node_id = ("collapsed", ckey)
        else:
            node_id = (
                "entry",
                pair[0],
                pair[1],
                entry.get("target"),
                entry.get("low_noise_weight"),
                entry.get("branch"),
                entry.get("scope"),
            )
        _register(node_id, entry, (1, idx), collapsed=is_collapsed)
        cond_nodes.append((node_id, entry))

    edges: dict[Any, set[Any]] = {nid: set() for nid in node_entries}
    in_degree: dict[Any, int] = dict.fromkeys(node_entries, 0)

    def _add_chain(seq: Sequence[Any]) -> None:
        prev: Any = None
        has_prev = False
        for nid in seq:
            if has_prev and nid != prev and nid not in edges[prev]:
                edges[prev].add(nid)
                in_degree[nid] += 1
            prev = nid
            has_prev = True

    # Preserve denoiser execution order (including Wan/non-collapsing entries).
    _add_chain(denoise_nodes)

    # Preserve conditioning order on every encoder lane. When pre-dedup per-item chains are
    # supplied, use them instead of rebuilding from deduplicated norm_cond (which can drop
    # second-prompt constraints or invent false edges across branches/scopes on shared entries).
    # Match exact (model_key, weight, target, low_noise_weight, branch, scope) first so coexisting
    # target-distinct entries (e.g. text_encoder vs text_encoder_1) never overwrite or fuse.
    if extra_lane_chains is not None:
        exact_nodes_by_key: dict[_LaneKey, list[Any]] = {}
        te1_nodes_by_base: dict[_LaneBaseKey, list[Any]] = {}
        te2_nodes_by_base: dict[_LaneBaseKey, list[Any]] = {}
        for nid, entry in cond_nodes:
            _, is_te1, is_te2 = _component_membership(entry)
            if not (is_te1 or is_te2):
                continue
            model_key = _lora_dedup_key(entry.get("model"))
            weight = entry.get("weight")
            low_noise_weight = entry.get("low_noise_weight")
            branch = entry.get("branch")
            scope = entry.get("scope")
            base_key: _LaneBaseKey = (model_key, weight, low_noise_weight, branch, scope)
            full_key: _LaneKey = (model_key, weight, entry.get("target"), low_noise_weight, branch, scope)
            exact_bucket = exact_nodes_by_key.setdefault(full_key, [])
            if nid not in exact_bucket:
                exact_bucket.append(nid)
            if is_te1:
                te1_bucket = te1_nodes_by_base.setdefault(base_key, [])
                if nid not in te1_bucket:
                    te1_bucket.append(nid)
            if is_te2:
                te2_bucket = te2_nodes_by_base.setdefault(base_key, [])
                if nid not in te2_bucket:
                    te2_bucket.append(nid)
        for is_te1_lane, chain_keys in extra_lane_chains:
            base_map = te1_nodes_by_base if is_te1_lane else te2_nodes_by_base
            groups: list[list[Any]] = []
            for lk in chain_keys:
                model_key, weight, target, low_noise_weight, branch, scope = lk
                base_key = (model_key, weight, low_noise_weight, branch, scope)
                if lk in exact_nodes_by_key:
                    group = exact_nodes_by_key[lk]
                elif target == "text_encoder":
                    combined: list[Any] = []
                    for nid in (*te1_nodes_by_base.get(base_key, ()), *te2_nodes_by_base.get(base_key, ())):
                        if nid not in combined:
                            combined.append(nid)
                    group = combined
                else:
                    group = base_map.get(base_key, [])
                if group:
                    groups.append(group)
            for i in range(len(groups) - 1):
                for prev_nid in groups[i]:
                    for curr_nid in groups[i + 1]:
                        if prev_nid != curr_nid and curr_nid not in edges[prev_nid]:
                            edges[prev_nid].add(curr_nid)
                            in_degree[curr_nid] += 1
    else:
        for is_te1_lane in (True, False):
            for branch_val in ("positive", "negative"):
                for scope_val in ("global", "regional"):
                    lane: list[Any] = []
                    for nid, entry in cond_nodes:
                        _, is_te1, is_te2 = _component_membership(entry)
                        if not (is_te1 if is_te1_lane else is_te2):
                            continue
                        eb = entry.get("branch")
                        es = entry.get("scope")
                        if (eb is None or eb == branch_val) and (es is None or es == scope_val):
                            lane.append(nid)
                    _add_chain(lane)

    # Preserve relative order of non-text-encoder conditioning entries (e.g., Wan/denoiser extras in cond).
    non_te_cond = [nid for nid, entry in cond_nodes if not any(_component_membership(entry)[1:])]
    _add_chain(non_te_cond)

    heap: list[tuple[tuple[int, int], Any]] = [(node_priority[nid], nid) for nid, deg in in_degree.items() if deg == 0]
    heapq.heapify(heap)
    ordered: list[dict[str, Any]] = []
    while heap:
        _, nid = heapq.heappop(heap)
        ordered.append(node_entries[nid])
        for nxt in edges[nid]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, (node_priority[nxt], nxt))

    if len(ordered) != len(node_entries):
        return None
    return ordered


def merge_denoise_and_conditioning_loras(
    denoise_loras: Optional[Sequence[Any]],
    cond_loras: Optional[Sequence[Any]],
    *,
    asymmetric_te_pairs: Optional[set[tuple[Any, Any]]] = None,
    extra_lane_chains: Optional[Sequence[_LaneChain]] = None,
) -> list[dict[str, Any]]:
    """Merge denoiser and conditioning LoRAs using cycle-safe topological ordering.

    Collapsible ``(model_key, weight)`` pairs covering both denoiser and ``text_encoder``
    (unbranched, unscoped, non-Wan, and not split/asymmetric) collapse into a single untargeted
    entry only when doing so keeps the component-precedence graph acyclic; otherwise they remain
    split so every component (denoiser, ``text_encoder_1``, ``text_encoder_2``) replays in its
    exact input order."""
    norm_denoise = serialize_lora_metadata(denoise_loras)
    # Normalize each conditioning entry individually so split (te1, te2) pairs are not re-collapsed.
    norm_cond: list[dict[str, Any]] = []
    seen_cond_idents: set[tuple[Any, ...]] = set()
    for raw_entry in cond_loras or ():
        for entry in serialize_lora_metadata([raw_entry]):
            ident = (
                _lora_dedup_key(entry.get("model")),
                entry.get("weight"),
                entry.get("target"),
                entry.get("low_noise_weight"),
                entry.get("branch"),
                entry.get("scope"),
            )
            if ident in seen_cond_idents:
                continue
            seen_cond_idents.add(ident)
            norm_cond.append(entry)

    protected_pairs = _split_text_encoder_pairs(norm_cond)
    if asymmetric_te_pairs:
        protected_pairs = protected_pairs | asymmetric_te_pairs

    eligible_denoise: set[int] = set()
    denoise_pairs: set[tuple[Any, Any]] = set()
    for idx, entry in enumerate(norm_denoise):
        is_denoiser, _, _ = _component_membership(entry)
        if not is_denoiser or entry.get("branch") is not None or entry.get("scope") is not None:
            continue
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        if pair in protected_pairs:
            continue
        eligible_denoise.add(idx)
        denoise_pairs.add(pair)

    eligible_cond: set[int] = set()
    cond_te_cov: dict[tuple[Any, Any], tuple[bool, bool]] = {}
    for idx, entry in enumerate(norm_cond):
        _, is_te1, is_te2 = _component_membership(entry)
        if not (is_te1 or is_te2) or entry.get("branch") is not None or entry.get("scope") is not None:
            continue
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        if pair in protected_pairs:
            continue
        eligible_cond.add(idx)
        has_te1, has_te2 = cond_te_cov.get(pair, (False, False))
        cond_te_cov[pair] = (has_te1 or is_te1, has_te2 or is_te2)

    candidates: list[tuple[Any, Any]] = []
    seen_candidates: set[tuple[Any, Any]] = set()
    for entry in (*norm_denoise, *norm_cond):
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        if pair in seen_candidates:
            continue
        if pair in denoise_pairs and cond_te_cov.get(pair) == (True, True):
            seen_candidates.add(pair)
            candidates.append(pair)

    collapsed_pairs: set[tuple[Any, Any]] = set()
    best_result = _topo_sort_lora_nodes(
        norm_denoise,
        norm_cond,
        collapsed_pairs,
        eligible_denoise,
        eligible_cond,
        extra_lane_chains=extra_lane_chains,
    )
    if best_result is None:
        # Contradictory ordering on non-TE entries shared across denoise and cond:
        # preserve norm_denoise order first and deduplicate by full identity.
        fallback: list[dict[str, Any]] = []
        seen_fallback: set[tuple[Any, ...]] = set()
        for entry in (*norm_denoise, *norm_cond):
            ident = (
                _lora_dedup_key(entry.get("model")),
                entry.get("weight"),
                entry.get("target"),
                entry.get("low_noise_weight"),
                entry.get("branch"),
                entry.get("scope"),
            )
            if ident in seen_fallback:
                continue
            seen_fallback.add(ident)
            fallback.append(entry)
        return fallback
    for pair in candidates:
        trial = collapsed_pairs | {pair}
        trial_result = _topo_sort_lora_nodes(
            norm_denoise,
            norm_cond,
            trial,
            eligible_denoise,
            eligible_cond,
            extra_lane_chains=extra_lane_chains,
        )
        if trial_result is not None:
            collapsed_pairs = trial
            best_result = trial_result
    return best_result


def _collapse_text_encoder_targets(
    entries: list[dict[str, Any]],
    *,
    split_only_pairs: set[tuple[Any, Any]],
    scoped_split_only_pairs: set[tuple[Any, Any, str]],
    asymmetric_te_pairs: set[tuple[Any, Any]],
    extra_lane_chains: Optional[Sequence[_LaneChain]] = None,
) -> list[dict[str, Any]]:
    """Collapse ``(text_encoder_1, text_encoder_2)`` pairs sharing the same
    ``(model_key, weight, branch, scope)`` to ``target="text_encoder"`` only when
    keeping all ``(encoder, branch, scope)`` lanes acyclic."""
    eligible: set[int] = set()
    cov: dict[tuple[tuple[Any, Any], Any, Any], tuple[bool, bool]] = {}
    for idx, entry in enumerate(entries):
        _, is_te1, is_te2 = _component_membership(entry)
        if not (is_te1 or is_te2):
            continue
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        branch = entry.get("branch")
        scope = entry.get("scope")
        if scope is None:
            if pair in split_only_pairs:
                continue
            if branch is None and pair in asymmetric_te_pairs:
                continue
        elif (pair[0], pair[1], scope) in scoped_split_only_pairs:
            continue
        ckey = (pair, branch, scope)
        eligible.add(idx)
        has_te1, has_te2 = cov.get(ckey, (False, False))
        cov[ckey] = (has_te1 or is_te1, has_te2 or is_te2)

    candidates: list[tuple[tuple[Any, Any], Any, Any]] = []
    seen_candidates: set[tuple[tuple[Any, Any], Any, Any]] = set()
    for entry in entries:
        _, is_te1, is_te2 = _component_membership(entry)
        if not (is_te1 or is_te2):
            continue
        pair = (_lora_dedup_key(entry.get("model")), entry.get("weight"))
        ckey = (pair, entry.get("branch"), entry.get("scope"))
        if ckey in seen_candidates:
            continue
        if cov.get(ckey) == (True, True):
            seen_candidates.add(ckey)
            candidates.append(ckey)

    if not candidates:
        return entries

    collapsed: set[Any] = set()
    best = _topo_sort_lora_nodes(
        [],
        entries,
        collapsed,
        set(),
        eligible,
        collapse_target="text_encoder",
        extra_lane_chains=extra_lane_chains,
    )
    if best is None:
        return entries
    for ckey in candidates:
        trial = collapsed | {ckey}
        trial_result = _topo_sort_lora_nodes(
            [],
            entries,
            trial,
            set(),
            eligible,
            collapse_target="text_encoder",
            extra_lane_chains=extra_lane_chains,
        )
        if trial_result is not None:
            collapsed = trial
            best = trial_result
    return best


def _split_text_encoder_pairs(loras: Sequence[Any]) -> set[tuple[Any, Any]]:
    """Return unbranched, unscoped ``(model_key, weight)`` pairs carrying both ``text_encoder_1``
    and ``text_encoder_2`` without a collapsed ``text_encoder`` target."""
    coverage: dict[tuple[Any, Any], tuple[bool, bool, bool]] = {}
    for item in loras:
        if not isinstance(item, dict) or item.get("low_noise_weight") is not None:
            continue
        if item.get("branch") is not None or item.get("scope") is not None:
            continue
        target = item.get("target")
        if target not in _TEXT_ENCODER_TARGETS:
            continue
        pair_key = (_lora_dedup_key(item.get("model")), item.get("weight"))
        has_te, has_te1, has_te2 = coverage.get(pair_key, (False, False, False))
        coverage[pair_key] = (
            has_te or target == "text_encoder",
            has_te1 or target == "text_encoder_1",
            has_te2 or target == "text_encoder_2",
        )
    return {pk for pk, (has_te, has_te1, has_te2) in coverage.items() if not has_te and has_te1 and has_te2}


def serialize_wan_lora_metadata(
    high_loras: Optional[Sequence[Any]],
    low_loras: Optional[Sequence[Any]],
) -> list[dict[str, Any]]:
    """Serialize Wan high/low expert LoRA lists into one metadata entry per unique LoRA key."""
    high_by_key: dict[Any, Any] = {}
    for item in high_loras or ():
        key = _lora_dedup_key(item.lora)
        if key not in high_by_key:
            high_by_key[key] = item

    low_by_key: dict[Any, Any] = {}
    for item in low_loras or ():
        key = _lora_dedup_key(item.lora)
        if key not in low_by_key:
            low_by_key[key] = item

    result: list[dict[str, Any]] = []
    for key, high_item in high_by_key.items():
        low_item = low_by_key.get(key)
        if low_item is None:
            result.append(_serialize_lora_entry(high_item.lora, high_item.weight, target="high"))
        elif high_item.weight == low_item.weight:
            result.append(_serialize_lora_entry(high_item.lora, high_item.weight, target="both"))
        else:
            result.append(
                _serialize_lora_entry(
                    high_item.lora,
                    high_item.weight,
                    target="both",
                    low_noise_weight=low_item.weight,
                )
            )

    for key, low_item in low_by_key.items():
        if key not in high_by_key:
            result.append(_serialize_lora_entry(low_item.lora, low_item.weight, target="low"))

    return result


def serialize_adapter_metadata(item_or_items: Any) -> list[Any]:
    """Normalize a single adapter field or list of adapter fields into serialized metadata dicts."""
    if item_or_items is None:
        return []
    items = item_or_items if isinstance(item_or_items, list) else [item_or_items]
    return [
        item.model_dump(exclude_none=True, exclude={"id", "type", "is_intermediate", "use_cache"})
        if hasattr(item, "model_dump")
        else item
        for item in items
    ]


def serialize_ip_adapter_ref_images(
    ip_adapter: Any,
    context: Optional[Any] = None,
    default_width: int = 1024,
    default_height: int = 1024,
) -> list[dict[str, Any]]:
    """Serialize IP-Adapter inputs into v7 GenerateReferenceImage metadata entries (`ref_images`)."""
    if ip_adapter is None:
        return []
    items = ip_adapter if isinstance(ip_adapter, list) else [ip_adapter]
    ref_images: list[dict[str, Any]] = []
    idx = 0
    for item in items:
        raw_image = item.get("image") if isinstance(item, dict) else getattr(item, "image", None)
        if raw_image is None:
            raw_image_name = item.get("image_name") if isinstance(item, dict) else getattr(item, "image_name", None)
            if raw_image_name:
                raw_image = {"image_name": raw_image_name}
            else:
                continue
        img_list = raw_image if isinstance(raw_image, list) else [raw_image]
        ip_adapter_model = (
            item.get("ip_adapter_model") if isinstance(item, dict) else getattr(item, "ip_adapter_model", None)
        )
        image_encoder_model = (
            item.get("image_encoder_model") if isinstance(item, dict) else getattr(item, "image_encoder_model", None)
        )
        if hasattr(ip_adapter_model, "model_dump"):
            model_dict = ip_adapter_model.model_dump(exclude_none=True, exclude={"id", "is_intermediate", "use_cache"})
        elif isinstance(ip_adapter_model, dict):
            model_dict = dict(ip_adapter_model)
            model_dict.setdefault("type", "ip_adapter")
        else:
            model_dict = {}

        explicit_cvm = (
            item.get("clip_vision_model") if isinstance(item, dict) else getattr(item, "clip_vision_model", None)
        )
        if explicit_cvm in ("ViT-H", "ViT-G", "ViT-L"):
            clip_vision_model = explicit_cvm
        else:
            enc_name = (
                image_encoder_model.get("name", "")
                if isinstance(image_encoder_model, dict)
                else getattr(image_encoder_model, "name", "")
            ) or ""
            enc_lower = str(enc_name).lower()
            if "vit-l" in enc_lower or "large" in enc_lower:
                clip_vision_model = "ViT-L"
            elif "sdxl" in enc_lower or "vit-g" in enc_lower:
                clip_vision_model = "ViT-G"
            else:
                clip_vision_model = "ViT-H"

        method = (item.get("method") if isinstance(item, dict) else getattr(item, "method", None)) or "full"
        has_weight = ("weight" in item) if isinstance(item, dict) else hasattr(item, "weight")
        has_strength = ("strength" in item) if isinstance(item, dict) else hasattr(item, "strength")
        if has_weight:
            raw_weight = item["weight"] if isinstance(item, dict) else item.weight
        elif has_strength:
            raw_weight = item["strength"] if isinstance(item, dict) else item.strength
            if raw_weight is not None and float(raw_weight) <= 0.0:
                continue
        else:
            raw_weight = 1.0
        if isinstance(raw_weight, (list, tuple)):
            weight: Union[float, list[float]] = [float(w) for w in raw_weight]
        else:
            weight = float(raw_weight)
        begin_step_percent = float(
            item.get("begin_step_percent", 0.0) if isinstance(item, dict) else getattr(item, "begin_step_percent", 0.0)
        )
        end_step_percent = float(
            item.get("end_step_percent", 1.0) if isinstance(item, dict) else getattr(item, "end_step_percent", 1.0)
        )

        raw_mask = item.get("mask") if isinstance(item, dict) else getattr(item, "mask", None)
        serialized_mask = None
        if raw_mask is not None:
            # Ephemeral tensor masks (TensorField) are runtime-only and must not be serialized into metadata.
            is_tensor_mask = (
                isinstance(raw_mask, TensorField)
                or getattr(raw_mask, "tensor_name", None) is not None
                or (isinstance(raw_mask, dict) and "tensor_name" in raw_mask)
            )
            if not is_tensor_mask:
                if hasattr(raw_mask, "model_dump"):
                    serialized_mask = raw_mask.model_dump(exclude_none=True)
                elif isinstance(raw_mask, dict):
                    serialized_mask = dict(raw_mask)
                else:
                    serialized_mask = raw_mask

        for img in img_list:
            img_name = img.get("image_name") if isinstance(img, dict) else getattr(img, "image_name", None)
            if not img_name:
                continue
            img_width, img_height = int(default_width), int(default_height)
            if context is not None:
                try:
                    dto = context.images.get_dto(img_name)
                    dto_w = getattr(dto, "width", None)
                    dto_h = getattr(dto, "height", None)
                    if isinstance(dto_w, int) and dto_w > 0 and isinstance(dto_h, int) and dto_h > 0:
                        img_width, img_height = int(dto_w), int(dto_h)
                except Exception:
                    pass
            idx += 1
            config_entry: dict[str, Any] = {
                "type": "ip_adapter",
                "image": {
                    "original": {
                        "image": {
                            "image_name": img_name,
                            "width": img_width,
                            "height": img_height,
                        }
                    }
                },
                "model": model_dict,
                "clipVisionModel": clip_vision_model,
                "method": method,
                "weight": weight,
                "beginEndStepPct": [begin_step_percent, end_step_percent],
            }
            if serialized_mask is not None:
                config_entry["mask"] = serialized_mask
            ref_images.append(
                {
                    "id": f"ip_adapter_{idx}",
                    "isEnabled": True,
                    "config": config_entry,
                }
            )
    return ref_images


def _ref_image_dedup_key(entry: Any) -> Optional[tuple[Any, Any, Any]]:
    if not isinstance(entry, dict):
        return None
    cfg = entry.get("config")
    if not isinstance(cfg, dict):
        return None
    cfg_type = cfg.get("type")
    img = cfg.get("image")
    image_name = None
    if isinstance(img, dict):
        crop = img.get("crop")
        orig = img.get("original")
        if isinstance(crop, dict) and isinstance(crop.get("image"), dict):
            image_name = crop["image"].get("image_name")
        if not image_name and isinstance(orig, dict) and isinstance(orig.get("image"), dict):
            image_name = orig["image"].get("image_name")
        if not image_name:
            image_name = img.get("image_name")
    if not image_name:
        return None
    model = cfg.get("model")
    model_key = model.get("key") if isinstance(model, dict) else getattr(model, "key", None)
    return (cfg_type, image_name, model_key)


def _extract_model_identifier(field: Any) -> Optional[ModelIdentifierField]:
    """Safely extract ModelIdentifierField from an encoder wrapper or submodel field,
    ignoring test mocks (MagicMock), strings, and non-model objects."""
    if field is None:
        return None
    val = getattr(field, "text_encoder", field)
    if isinstance(val, ModelIdentifierField):
        return val
    if isinstance(val, dict) and "key" in val:
        try:
            return ModelIdentifierField.model_validate(val)
        except Exception:
            return None
    return None


def extract_encoder_model(
    field: Any,
    *,
    expected_types: Optional[frozenset[ModelType]] = None,
) -> Optional[ModelIdentifierField]:
    """Safely extract a standalone encoder ModelIdentifierField from an encoder wrapper or submodel field,
    ignoring test mocks (MagicMock), strings, and non-model objects.

    When ``expected_types`` is omitted, ``ModelType.Main`` is rejected so bundled checkpoints are never
    written into standalone encoder slots. Pass ``expected_types`` explicitly to restrict or allow types."""
    model = _extract_model_identifier(field)
    if model is None:
        return None
    if expected_types is None:
        if model.type == ModelType.Main:
            return None
    elif model.type not in expected_types:
        return None
    return model


def extract_component_source(field: Any) -> Optional[ModelIdentifierField]:
    """Safely extract a component source ModelIdentifierField from a direct field or wrapper."""
    return _extract_model_identifier(field)


def extract_standalone_encoder_and_source(
    field: Any,
    expected_encoder_types: Optional[frozenset[ModelType]] = None,
) -> tuple[Optional[ModelIdentifierField], Optional[ModelIdentifierField]]:
    """Split an encoder field into ``(standalone_encoder, component_source)``.

    A ``ModelIdentifierField`` with ``type == ModelType.Main`` is routed to ``component_source``
    rather than misclassified as a standalone encoder. For composite wrappers where a standalone
    encoder pairs with a ``Main`` Diffusers source on ``connectors``, ``tokenizer``, or ``processor``
    (LTX-2, MiniMax H3, MiniMax-H3-Image), both ``(standalone_encoder, source)`` are returned.
    ``build_denoise_metadata()`` drops ``*_component_source`` when it matches the denoise main model."""
    model = _extract_model_identifier(field)
    if model is None:
        return None, None
    if model.type == ModelType.Main:
        return None, model
    standalone = None if (expected_encoder_types is not None and model.type not in expected_encoder_types) else model
    source: Optional[ModelIdentifierField] = None
    for attr in ("connectors", "tokenizer", "processor"):
        candidate = _extract_model_identifier(getattr(field, attr, None))
        if candidate is not None and candidate.type == ModelType.Main:
            source = candidate
            break
    return standalone, source


def extract_loras_metadata(
    loras: Any,
    *,
    target: Optional[_LORA_TARGET] = None,
) -> Optional[list[LoRAMetadataField]]:
    """Safely extract LoRAMetadataField list, tolerating mock lora strings/objects from tests."""
    if not loras:
        return None
    res: list[LoRAMetadataField] = []
    for item in loras:
        model = getattr(item, "lora", None)
        weight = getattr(item, "weight", 1.0)
        if isinstance(model, ModelIdentifierField):
            res.append(LoRAMetadataField(model=model, weight=weight, target=target))
        elif isinstance(model, dict) and "key" in model:
            try:
                res.append(
                    LoRAMetadataField(model=ModelIdentifierField.model_validate(model), weight=weight, target=target)
                )
            except Exception:
                pass
    return res or None


_STANDALONE_ENCODER_ATTRS: tuple[str, ...] = (
    "t5_encoder",
    "clip_embed_model",
    "clip_l_model",
    "clip_g_model",
    "mistral_encoder",
    "mistral_source",
    "qwen3_encoder",
    "qwen3_source",
    "qwen3_5_encoder",
    "qwen3_vl_encoder",
    "qwen3_vl_vision_tower",
    "qwen_vl_encoder",
    "qwen_image_qwen_vl_encoder",
    "qwen_image_component_source",
    "glm_encoder",
    "wan_t5_encoder_model",
    "wan_component_source",
    "ltx2_text_encoder_model",
    "ltx2_component_source",
    "minimax_h3_text_encoder_model",
    "minimax_h3_component_source",
    "minimax_h3_image_component_source",
)

_COMPONENT_SOURCE_KEYS: tuple[str, ...] = (
    "ltx2_component_source",
    "minimax_h3_component_source",
    "minimax_h3_image_component_source",
    "wan_component_source",
    "qwen_image_component_source",
    "qwen3_source",
    "mistral_source",
)

_POSITIVE_COND_DERIVED_KEYS: tuple[str, ...] = (
    "krea2_rebalance_enabled",
    "krea2_rebalance_multiplier",
    "krea2_rebalance_weights",
    "krea2_seed_variance_enabled",
    "krea2_seed_variance_strength",
    "krea2_seed_variance_randomize_percent",
    "krea2_seed_variance_seed",
    "z_image_seed_variance_enabled",
    "z_image_seed_variance_strength",
    "z_image_seed_variance_randomize_percent",
    "z_image_seed_variance_seed",
    "ideogram4_color_palette",
    "qwen_image_quantization",
    "positive_style_prompt",
    "clip_skip",
    "positive_aesthetic_score",
    # Preserve *_component_source / *_source across conditioning replacement; main_keys cleanup handles self-matches.
    *(k for k in _STANDALONE_ENCODER_ATTRS if k not in _COMPONENT_SOURCE_KEYS),
    "flux3_caption",
    "moss_image_layout_prompt",
    "ideogram4_caption",
)


def _get_cond_attr(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def _has_conditioning_provenance(item: Any) -> bool:
    """Return True if a conditioning item establishes prompt provenance (including empty prompt="")."""
    if item is None:
        return False
    return _get_cond_attr(item, "prompt") is not None


def _is_zeroed_empty_sdxl_conditioning(item: Any) -> bool:
    """Return True for SDXLCompelPromptInvocation outputs where both CLIP-L and CLIP-G zeroed on
    empty input (``prompt == ""`` and whitespace-only ``style_prompt`` string) without LoRAs."""
    if _get_cond_attr(item, "prompt") != "":
        return False
    style = _get_cond_attr(item, "style_prompt")
    if not isinstance(style, str) or style.strip() != "":
        return False
    return not _get_cond_attr(item, "loras")


def extract_conditioning_metadata_with_branch_info(
    positive_conditioning: Union[Any, list[Any], None] = None,
    negative_conditioning: Union[Any, list[Any], None] = None,
) -> tuple[dict[str, Any], set[tuple[Any, Any]]]:
    """Extract conditioning metadata alongside asymmetric ``(model_key, weight)`` text-encoder pairs
    so denoiser merging preserves branch-distinct LoRA entries without polluting the metadata dict."""
    updates, asymmetric_te_pairs, _ = _extract_conditioning_metadata_full(positive_conditioning, negative_conditioning)
    return updates, asymmetric_te_pairs


def extract_conditioning_metadata(
    positive_conditioning: Union[Any, list[Any], None] = None,
    negative_conditioning: Union[Any, list[Any], None] = None,
) -> dict[str, Any]:
    """Extract prompt strings, standalone text encoders, SDXL styles, modifier parameters,
    and LoRAs from positive and negative conditioning fields into metadata update dict."""
    updates, _, _ = _extract_conditioning_metadata_full(positive_conditioning, negative_conditioning)
    return updates


def _extract_conditioning_metadata_full(
    positive_conditioning: Union[Any, list[Any], None] = None,
    negative_conditioning: Union[Any, list[Any], None] = None,
) -> tuple[dict[str, Any], set[tuple[Any, Any]], Optional[list[_LaneChain]]]:
    updates: dict[str, Any] = {}
    cond_lane_chains: Optional[list[_LaneChain]] = None

    pos_list: list[Any] = (
        positive_conditioning
        if isinstance(positive_conditioning, list)
        else ([positive_conditioning] if positive_conditioning is not None else [])
    )
    neg_list: list[Any] = (
        negative_conditioning
        if isinstance(negative_conditioning, list)
        else ([negative_conditioning] if negative_conditioning is not None else [])
    )

    def _get(item: Any, key: str) -> Any:
        if isinstance(item, dict):
            return item.get(key)
        return getattr(item, key, None)

    def _select_prompt(items: Sequence[Any]) -> Optional[str]:
        if not items:
            return None
        if len(items) == 1:
            return _get(items[0], "prompt")
        unmasked = [p for item in items if _get(item, "mask") is None and (p := _get(item, "prompt")) is not None]
        if unmasked:
            candidates = unmasked
        elif all(_get(item, "mask") is not None for item in items):
            candidates = [p for item in items if (p := _get(item, "prompt")) is not None]
        else:
            return None
        if not candidates:
            return None
        non_empty = [p for p in candidates if isinstance(p, str) and p.strip()]
        return ", ".join(non_empty) if non_empty else candidates[0]

    def _strict_first_unmasked(items: Sequence[Any]) -> Optional[Any]:
        for item in items:
            if _get(item, "mask") is None:
                return item
        return None

    # Single vs. Multi-Prompt: Positive & Negative
    for prefix, items in (("positive", pos_list), ("negative", neg_list)):
        prompt = _select_prompt(items)
        if prompt is not None:
            updates[f"{prefix}_prompt"] = prompt
        if len(items) > 1:
            prompts = [p for item in items if (p := _get(item, "prompt")) is not None]
            if prompts:
                updates[f"{prefix}_prompts"] = prompts

    regions: list[dict[str, str]] = []
    for item in pos_list:
        if _get(item, "mask") is not None and (p := _get(item, "prompt")) is not None:
            regions.append({"positive_prompt": p})
    for item in neg_list:
        if _get(item, "mask") is not None and (p := _get(item, "prompt")) is not None:
            regions.append({"negative_prompt": p})
    if regions:
        updates["regions"] = regions

    # SDXL style prompts & clip skip (global only — never leak from masked regions)
    pos_primary = _strict_first_unmasked(pos_list)
    if pos_primary is not None:
        style_prompt = _get(pos_primary, "style_prompt")
        if style_prompt is not None:
            updates["positive_style_prompt"] = style_prompt
        skipped_layers = _get(pos_primary, "skipped_layers")
        if skipped_layers is not None:
            updates["clip_skip"] = skipped_layers
        aesthetic_score = _get(pos_primary, "aesthetic_score")
        if aesthetic_score is not None:
            updates["positive_aesthetic_score"] = aesthetic_score

    neg_primary = _strict_first_unmasked(neg_list)
    if neg_primary is not None:
        style_prompt = _get(neg_primary, "style_prompt")
        if style_prompt is not None:
            updates["negative_style_prompt"] = style_prompt
        aesthetic_score = _get(neg_primary, "aesthetic_score")
        if aesthetic_score is not None:
            updates["negative_aesthetic_score"] = aesthetic_score

    # Select standalone encoder fields from one coherent global conditioning so a masked regional
    # encoder never fills a slot left None by a bundled global encoder regardless of collection order.
    encoder_source = pos_primary if pos_primary is not None else neg_primary
    if encoder_source is not None:
        for attr in _STANDALONE_ENCODER_ATTRS:
            val = _get(encoder_source, attr)
            if val is not None:
                updates[attr] = unwrap_metadata_value(val, label=attr)

    # Modifier Parameters (global only — masked regional conditionings must not leak into global settings)
    unmasked_pos = [item for item in pos_list if _get(item, "mask") is None]
    for item in unmasked_pos:
        cls_name = type(item).__name__
        has_krea_attrs = (
            "Krea2" in cls_name
            or hasattr(item, "rebalance_enabled")
            or hasattr(item, "rebalance_multiplier")
            or hasattr(item, "rebalance_weights")
        )
        has_z_attrs = "ZImage" in cls_name or hasattr(item, "qwen3_source") or hasattr(item, "seed_variance_enabled")
        if has_krea_attrs:
            krea_fields = (
                "rebalance_enabled",
                "rebalance_multiplier",
                "rebalance_weights",
                "seed_variance_enabled",
                "seed_variance_strength",
                "seed_variance_randomize_percent",
                "seed_variance_seed",
            )
            for k in krea_fields:
                val = _get(item, k)
                if val is not None and f"krea2_{k}" not in updates:
                    updates[f"krea2_{k}"] = val
        elif has_z_attrs:
            z_fields = (
                "seed_variance_enabled",
                "seed_variance_strength",
                "seed_variance_randomize_percent",
                "seed_variance_seed",
            )
            for k in z_fields:
                val = _get(item, k)
                if val is not None and f"z_image_{k}" not in updates:
                    updates[f"z_image_{k}"] = val

        color_palette = _get(item, "color_palette")
        if color_palette is not None and "ideogram4_color_palette" not in updates:
            updates["ideogram4_color_palette"] = color_palette

        quantization = _get(item, "quantization")
        if quantization is not None and "qwen_image_quantization" not in updates:
            updates["qwen_image_quantization"] = quantization

    # Compiled caption / layout prompts belong strictly to positive conditioning; extracting them from
    # negative conditioning would make build_denoise_metadata() preserve a stale positive_prompt.
    for item in pos_list:
        ideogram4_caption = _get(item, "ideogram4_caption")
        if ideogram4_caption is not None and "ideogram4_caption" not in updates:
            updates["ideogram4_caption"] = ideogram4_caption

        flux3_caption = _get(item, "flux3_caption")
        if flux3_caption is not None and "flux3_caption" not in updates:
            updates["flux3_caption"] = flux3_caption

        layout_prompt = _get(item, "layout_prompt")
        if layout_prompt is not None and "moss_image_layout_prompt" not in updates:
            updates["moss_image_layout_prompt"] = layout_prompt

    # LoRAs (serialize positive and negative branches separately so branch-asymmetric and
    # scope-asymmetric encoder targets preserve identity). Zeroed-empty SDXL conditionings returned
    # zeros before patching, so exclude them from branch/scope symmetry and per-item coverage checks.
    asymmetric_te_pairs: set[tuple[Any, Any]] = set()
    active_pos_list = [item for item in pos_list if not _is_zeroed_empty_sdxl_conditioning(item)]
    active_neg_list = [item for item in neg_list if not _is_zeroed_empty_sdxl_conditioning(item)]
    pos_item_loras = [
        serialize_lora_metadata(item_loras, collapse_targets=False) if (item_loras := _get(item, "loras")) else []
        for item in active_pos_list
    ]
    neg_item_loras = [
        serialize_lora_metadata(item_loras, collapse_targets=False) if (item_loras := _get(item, "loras")) else []
        for item in active_neg_list
    ]
    if any(pos_item_loras) or any(neg_item_loras):
        pos_item_scopes = ["regional" if _get(item, "mask") is not None else "global" for item in active_pos_list]
        neg_item_scopes = ["regional" if _get(item, "mask") is not None else "global" for item in active_neg_list]
        pos_item_covs = [_text_encoder_coverage(entries) for entries in pos_item_loras]
        neg_item_covs = [_text_encoder_coverage(entries) for entries in neg_item_loras]
        all_item_scopes = [*pos_item_scopes, *neg_item_scopes]
        all_item_covs = [*pos_item_covs, *neg_item_covs]

        all_te_pairs: set[tuple[Any, Any]] = set()
        for cov in all_item_covs:
            all_te_pairs.update(cov.keys())

        has_masked = any(s == "regional" for s in all_item_scopes)
        distinct_active_scopes = set(all_item_scopes)
        scope_tagged_pairs: set[tuple[Any, Any]] = set()
        for pair_key in all_te_pairs:
            if all(cov.get(pair_key) == (True, True) for cov in all_item_covs):
                continue
            asymmetric_te_pairs.add(pair_key)
            pos_uniform_within = len({c.get(pair_key, (False, False)) for c in pos_item_covs}) <= 1
            neg_uniform_within = len({c.get(pair_key, (False, False)) for c in neg_item_covs}) <= 1
            scopes_with_pair = {
                s
                for s, cov in zip(all_item_scopes, all_item_covs, strict=True)
                if cov.get(pair_key, (False, False)) != (False, False)
            }
            if (
                not pos_uniform_within
                or not neg_uniform_within
                or (has_masked and len(scopes_with_pair) == 1 and len(distinct_active_scopes) > 1)
            ):
                scope_tagged_pairs.add(pair_key)

        # Detect encoder-lane order inversions across ALL items regardless of pre-existing
        # scope/branch tags so cross-scope, cross-polarity, and pre-tagged inversions never
        # collapse into untargeted/unscoped entries.
        pos_all_inv: set[tuple[Any, Any]] = set()
        neg_all_inv: set[tuple[Any, Any]] = set()
        cross_all_inv: set[tuple[Any, Any]] = set()
        for is_te1_lane in (True, False):
            pos_seqs = [_all_te_lane_pairs(entries, is_te1=is_te1_lane) for entries in pos_item_loras]
            neg_seqs = [_all_te_lane_pairs(entries, is_te1=is_te1_lane) for entries in neg_item_loras]
            pos_all_inv.update(_inverted_pairs(pos_seqs))
            neg_all_inv.update(_inverted_pairs(neg_seqs))
            cross_all_inv.update(_inverted_pairs([*pos_seqs, *neg_seqs]))
        asymmetric_te_pairs.update(pos_all_inv | neg_all_inv | cross_all_inv)
        scope_tagged_pairs.update(pos_all_inv | neg_all_inv)

        # Concatenate per-item normalized lists without re-running component collapse across items,
        # so te1 on one conditioning item and te2 on another never merge into "text_encoder".
        # Also record resolved (post-scope-tagging) pre-dedup per-item encoder lane chains so
        # ordering constraints from shared entries survive deduplication. Check transitive
        # reachability on a single per-polarity, per-encoder adjacency graph and skip any chain
        # that would introduce a directed cycle (covers 2-cycles, 3-item transitive cycles, and
        # pre-existing scope tags shared across masked/unmasked items).
        def _can_reach(adj: dict[_LaneKey, set[_LaneKey]], src: _LaneKey, dst: _LaneKey) -> bool:
            stack = [src]
            visited: set[_LaneKey] = set()
            while stack:
                node = stack.pop()
                if node == dst:
                    return True
                if node in visited:
                    continue
                visited.add(node)
                stack.extend(adj.get(node, ()))
            return False

        def _concat_dedup(
            item_lists: Sequence[list[dict[str, Any]]],
            item_scopes: Sequence[str],
        ) -> tuple[list[dict[str, Any]], list[_LaneChain]]:
            deduped: list[dict[str, Any]] = []
            chains: list[_LaneChain] = []
            adj_by_lane: dict[bool, dict[_LaneKey, set[_LaneKey]]] = {True: {}, False: {}}
            seen: set[tuple[Any, ...]] = set()
            for entries, item_scope in zip(item_lists, item_scopes, strict=True):
                item_resolved: list[dict[str, Any]] = []
                for entry in entries:
                    out_entry = entry
                    if (
                        entry.get("low_noise_weight") is None
                        and entry.get("branch") is None
                        and entry.get("scope") is None
                        and entry.get("target") in _TEXT_ENCODER_TARGETS
                        and (_lora_dedup_key(entry.get("model")), entry.get("weight")) in scope_tagged_pairs
                    ):
                        out_entry = dict(entry)
                        out_entry["scope"] = item_scope
                    item_resolved.append(out_entry)
                    ident = (
                        _lora_dedup_key(out_entry.get("model")),
                        out_entry.get("weight"),
                        out_entry.get("target"),
                        out_entry.get("low_noise_weight"),
                        out_entry.get("branch"),
                        out_entry.get("scope"),
                    )
                    if ident in seen:
                        continue
                    seen.add(ident)
                    deduped.append(out_entry)
                for is_te1_lane, chain_keys in _build_lane_chains(item_resolved):
                    pending_edges = [
                        (chain_keys[i], chain_keys[i + 1])
                        for i in range(len(chain_keys) - 1)
                        if chain_keys[i] != chain_keys[i + 1]
                    ]
                    if pending_edges:
                        trial_adj: dict[_LaneKey, set[_LaneKey]] = {
                            k: set(v) for k, v in adj_by_lane[is_te1_lane].items()
                        }
                        creates_cycle = False
                        for u, v in pending_edges:
                            if _can_reach(trial_adj, v, u):
                                creates_cycle = True
                                break
                            trial_adj.setdefault(u, set()).add(v)
                        if creates_cycle:
                            continue
                        adj_by_lane[is_te1_lane] = trial_adj
                    chains.append((is_te1_lane, chain_keys))
            return deduped, chains

        pos_loras, pos_chains = _concat_dedup(pos_item_loras, pos_item_scopes)
        neg_loras, neg_chains = _concat_dedup(neg_item_loras, neg_item_scopes)

        split_only_pairs: set[tuple[Any, Any]] = set()
        scoped_split_only_pairs: set[tuple[Any, Any, str]] = set()
        pos_item_scoped_covs = [_scoped_text_encoder_coverage(entries) for entries in pos_item_loras]
        neg_item_scoped_covs = [_scoped_text_encoder_coverage(entries) for entries in neg_item_loras]
        for branch_loras, branch_item_covs, branch_item_scoped_covs, branch_item_scopes in (
            (pos_loras, pos_item_covs, pos_item_scoped_covs, pos_item_scopes),
            (neg_loras, neg_item_covs, neg_item_scoped_covs, neg_item_scopes),
        ):
            for pk, cov in _text_encoder_coverage(branch_loras).items():
                if cov == (True, True) and not any(c.get(pk) == (True, True) for c in branch_item_covs):
                    split_only_pairs.add(pk)
            for sp_key, cov in _scoped_text_encoder_coverage(branch_loras).items():
                pk = (sp_key[0], sp_key[1])
                scope_val = sp_key[2]
                if cov == (True, True) and not any(
                    sc.get(sp_key) == (True, True) or (s == scope_val and c.get(pk) == (True, True))
                    for s, c, sc in zip(branch_item_scopes, branch_item_covs, branch_item_scoped_covs, strict=True)
                ):
                    scoped_split_only_pairs.add(sp_key)

        if not active_neg_list:
            merged_loras = pos_loras
            cond_lane_chains = pos_chains
        elif not active_pos_list:
            merged_loras = neg_loras
            cond_lane_chains = neg_chains
        else:
            merged_loras, branch_asym, cond_lane_chains = _merge_conditioning_branch_loras(
                pos_loras,
                neg_loras,
                split_only_pairs=split_only_pairs,
                pos_chains=pos_chains,
                neg_chains=neg_chains,
                cross_inverted=cross_all_inv,
            )
            asymmetric_te_pairs.update(branch_asym)

        if merged_loras:
            merged_loras = _collapse_text_encoder_targets(
                merged_loras,
                split_only_pairs=split_only_pairs,
                scoped_split_only_pairs=scoped_split_only_pairs,
                asymmetric_te_pairs=asymmetric_te_pairs,
                extra_lane_chains=cond_lane_chains,
            )
            updates["loras"] = merged_loras

    return updates, asymmetric_te_pairs, cond_lane_chains


def build_denoise_metadata(
    existing: Optional[MetadataField],
    updates: dict[str, Any],
    *,
    positive_conditioning: Union[Any, list[Any], None] = None,
    negative_conditioning: Union[Any, list[Any], None] = None,
    cond_updates: Optional[dict[str, Any]] = None,
) -> MetadataField:
    """Build a new MetadataField by copying existing metadata and merging denoise updates without mutating input.

    When ``cond_updates`` is provided (e.g. after family-specific remapping such as SDXL refiner) or
    ``positive_conditioning`` / ``negative_conditioning`` are passed, conditioning LoRAs are merged and
    deduplicated with ``updates["loras"]`` and non-overridden conditioning keys fill into a copy of ``updates``."""
    merged_updates = dict(updates)
    resolved_cond_updates: Optional[dict[str, Any]] = None
    asymmetric_te_pairs: set[tuple[Any, Any]] = set()
    cond_lane_chains: Optional[list[_LaneChain]] = None
    if cond_updates is not None:
        resolved_cond_updates = cond_updates
    elif positive_conditioning is not None or negative_conditioning is not None:
        resolved_cond_updates, asymmetric_te_pairs, cond_lane_chains = _extract_conditioning_metadata_full(
            positive_conditioning, negative_conditioning
        )

    if resolved_cond_updates:
        if "loras" in resolved_cond_updates and "loras" in merged_updates:
            merged_updates["loras"] = merge_denoise_and_conditioning_loras(
                merged_updates.get("loras"),
                resolved_cond_updates.get("loras"),
                asymmetric_te_pairs=asymmetric_te_pairs,
                extra_lane_chains=cond_lane_chains,
            )
        for k, v in resolved_cond_updates.items():
            if k not in merged_updates:
                merged_updates[k] = v

    md: dict[str, Any] = {} if existing is None else existing.root.copy()

    # Drop redundant *_component_source / *_source keys when they merely point at the active main model
    # (popping from both merged_updates and md so an older stale source cannot survive model replacement).
    main_keys: set[str] = set()
    for mk in ("model", "minimax_h3_hybrid_base_model"):
        mv = merged_updates.get(mk)
        key = mv.get("key") if isinstance(mv, dict) else getattr(mv, "key", None)
        if isinstance(key, str) and key:
            main_keys.add(key)
    if main_keys:
        for src_key in _COMPONENT_SOURCE_KEYS:
            mv_src = merged_updates.get(src_key)
            m_key = mv_src.get("key") if isinstance(mv_src, dict) else getattr(mv_src, "key", None)
            if isinstance(m_key, str) and m_key in main_keys:
                merged_updates.pop(src_key, None)
                md.pop(src_key, None)
            else:
                ev_src = md.get(src_key)
                e_key = ev_src.get("key") if isinstance(ev_src, dict) else getattr(ev_src, "key", None)
                if isinstance(e_key, str) and e_key in main_keys:
                    md.pop(src_key, None)

    existing_gen_mode = md.get("generation_mode")
    existing_pos_prompt = md.get("positive_prompt")
    has_compiled_caption = any(
        k in merged_updates for k in ("flux3_caption", "moss_image_layout_prompt", "ideogram4_caption")
    )
    md.update(merged_updates)
    if existing_gen_mode is not None and "generation_mode" in merged_updates:
        md["generation_mode"] = existing_gen_mode
    # Keep the user's typed positive_prompt when a caption/layout builder supplied the encoded string.
    if (
        has_compiled_caption
        and isinstance(existing_pos_prompt, str)
        and existing_pos_prompt.strip()
        and "positive_prompt" in (resolved_cond_updates or {})
        and "positive_prompt" not in updates
    ):
        md["positive_prompt"] = existing_pos_prompt

    pos_list: list[Any] = (
        positive_conditioning
        if isinstance(positive_conditioning, list)
        else ([positive_conditioning] if positive_conditioning is not None else [])
    )
    neg_list: list[Any] = (
        negative_conditioning
        if isinstance(negative_conditioning, list)
        else ([negative_conditioning] if negative_conditioning is not None else [])
    )
    has_global_pos_prov = any(
        _get_cond_attr(item, "mask") is None and _has_conditioning_provenance(item) for item in pos_list
    )
    has_global_neg_prov = any(
        _get_cond_attr(item, "mask") is None and _has_conditioning_provenance(item) for item in neg_list
    )
    has_reg_pos_prov = any(
        _get_cond_attr(item, "mask") is not None and _has_conditioning_provenance(item) for item in pos_list
    )
    has_reg_neg_prov = any(
        _get_cond_attr(item, "mask") is not None and _has_conditioning_provenance(item) for item in neg_list
    )
    has_pos_mask = any(_get_cond_attr(item, "mask") is not None for item in pos_list)
    has_neg_mask = any(_get_cond_attr(item, "mask") is not None for item in neg_list)
    has_opaque_pos_mask = any(
        _get_cond_attr(item, "mask") is not None and not _has_conditioning_provenance(item) for item in pos_list
    )
    has_opaque_neg_mask = any(
        _get_cond_attr(item, "mask") is not None and not _has_conditioning_provenance(item) for item in neg_list
    )

    # Clear stale conditioning-derived keys on fresh conditioning replacement (never on cond_updates remapping
    # such as SDXL refiner, partial updates without conditioning such as anima_denoise_meta, or legacy
    # conditioning edges carrying no Stage 2 metadata).
    is_cond_replacement = cond_updates is None and (
        positive_conditioning is not None or negative_conditioning is not None
    )
    replaces_pos_regions = has_reg_pos_prov or (has_global_pos_prov and not has_pos_mask)
    replaces_neg_regions = (
        has_reg_neg_prov
        or (has_global_neg_prov and not has_neg_mask)
        or (has_global_pos_prov and not has_pos_mask and negative_conditioning is None and not has_neg_mask)
    )
    if is_cond_replacement:
        if has_global_pos_prov:
            for stale_key in _POSITIVE_COND_DERIVED_KEYS:
                if stale_key not in merged_updates:
                    md.pop(stale_key, None)
        if has_global_neg_prov or (has_global_pos_prov and negative_conditioning is None):
            for neg_key in (
                "negative_prompt",
                "negative_prompts",
                "negative_style_prompt",
                "negative_aesthetic_score",
            ):
                if neg_key not in merged_updates:
                    md.pop(neg_key, None)
        if "regions" not in updates and (replaces_pos_regions or replaces_neg_regions):
            raw_existing_regions = existing.root.get("regions") if existing is not None else None
            existing_regions = raw_existing_regions if isinstance(raw_existing_regions, list) else []
            keep_existing_pos = (not replaces_pos_regions) or has_opaque_pos_mask
            keep_existing_neg = (not replaces_neg_regions) or has_opaque_neg_mask

            def _slice_region(r: dict[str, Any], *, keep_p: bool, keep_n: bool) -> Optional[dict[str, Any]]:
                has_p = bool(r.get("positive_prompt")) or bool(r.get("positivePrompt"))
                has_n = bool(r.get("negative_prompt")) or bool(r.get("negativePrompt"))
                eff_p = keep_p and has_p
                eff_n = keep_n and has_n
                if not eff_p and not eff_n:
                    return None
                if eff_p and eff_n:
                    return r
                sliced = dict(r)
                if not eff_p:
                    sliced.pop("positive_prompt", None)
                    sliced.pop("positivePrompt", None)
                if not eff_n:
                    sliced.pop("negative_prompt", None)
                    sliced.pop("negativePrompt", None)
                return sliced

            def _region_dedup_key(r: Any) -> str:
                try:
                    return json.dumps(r, sort_keys=True, default=str)
                except (TypeError, ValueError):
                    return repr(r)

            raw_incoming_regions = merged_updates.get("regions")
            incoming_regions = raw_incoming_regions if isinstance(raw_incoming_regions, list) else []

            if replaces_pos_regions and not replaces_neg_regions:
                kept_existing = [
                    s
                    for r in existing_regions
                    if isinstance(r, dict)
                    and (s := _slice_region(r, keep_p=has_opaque_pos_mask, keep_n=keep_existing_neg)) is not None
                ]
                incoming_first = not has_opaque_pos_mask
            elif replaces_neg_regions and not replaces_pos_regions:
                kept_existing = [
                    s
                    for r in existing_regions
                    if isinstance(r, dict)
                    and (s := _slice_region(r, keep_p=keep_existing_pos, keep_n=has_opaque_neg_mask)) is not None
                ]
                incoming_first = False
            elif has_opaque_pos_mask or has_opaque_neg_mask:
                kept_existing = [
                    s
                    for r in existing_regions
                    if isinstance(r, dict)
                    and (s := _slice_region(r, keep_p=keep_existing_pos, keep_n=keep_existing_neg)) is not None
                ]
                incoming_first = False
            else:
                kept_existing = []
                incoming_first = False

            # Deduplicate incoming regions only against overlap with kept_existing so distinct
            # masks that share identical prompt text are all preserved.
            overlap_counts = Counter(_region_dedup_key(r) for r in kept_existing)
            deduped_incoming: list[dict[str, Any]] = []
            for r in incoming_regions:
                rk = _region_dedup_key(r)
                if overlap_counts[rk] > 0:
                    overlap_counts[rk] -= 1
                    continue
                deduped_incoming.append(r)

            merged_regions = (
                [*deduped_incoming, *kept_existing] if incoming_first else [*kept_existing, *deduped_incoming]
            )
            if merged_regions:
                md["regions"] = merged_regions
            else:
                md.pop("regions", None)

    # Clear stale regional, multi-prompt, and compiled-caption fields when switching to plain/non-regional
    if "positive_prompt" in merged_updates:
        if "positive_prompts" not in merged_updates:
            md.pop("positive_prompts", None)
        if "regions" not in merged_updates and not (
            is_cond_replacement and (replaces_pos_regions or replaces_neg_regions or has_pos_mask or has_neg_mask)
        ):
            md.pop("regions", None)
        for caption_key in ("flux3_caption", "moss_image_layout_prompt", "ideogram4_caption"):
            if caption_key not in merged_updates:
                md.pop(caption_key, None)
    if "negative_prompt" in merged_updates and "negative_prompts" not in merged_updates:
        md.pop("negative_prompts", None)

    # Omit redundant seed-variance seeds when they equal the denoise seed (or are stale on global positive replacement).
    denoise_seed = md.get("seed")
    for var_seed_key in ("krea2_seed_variance_seed", "z_image_seed_variance_seed"):
        if var_seed_key in merged_updates:
            if denoise_seed is not None and md.get(var_seed_key) == denoise_seed:
                md.pop(var_seed_key, None)
        elif is_cond_replacement and has_global_pos_prov:
            md.pop(var_seed_key, None)

    # Denoise execution lists must be authoritative to the executing denoise node.
    authoritative_lists = ("loras", "controlnets", "t2iAdapters", "ref_images")
    for key in authoritative_lists:
        if key in merged_updates:
            md[key] = merged_updates[key]
            if key == "controlnets":
                md.pop("control_layers", None)
            elif key == "ref_images":
                md.pop("ipAdapters", None)

    md["app_version"] = __version__
    md.setdefault("metadata_version", CORE_METADATA_VERSION)
    return MetadataField.model_validate(md)


@invocation(
    "core_metadata",
    title="Core Metadata",
    tags=["metadata"],
    category="metadata",
    version="2.13.0",
    classification=Classification.Internal,
)
class CoreMetadataInvocation(BaseInvocation):
    """Used internally by Invoke to collect metadata for generations."""

    generation_mode: Optional[GENERATION_MODES] = InputField(
        default=None,
        description="The generation mode that output this image",
    )
    positive_prompt: Optional[str] = InputField(default=None, description="The positive prompt parameter")
    negative_prompt: Optional[str] = InputField(default=None, description="The negative prompt parameter")
    width: Optional[int] = InputField(default=None, description="The width parameter")
    height: Optional[int] = InputField(default=None, description="The height parameter")
    seed: Optional[int] = InputField(default=None, description="The seed used for noise generation")
    rand_device: Optional[str] = InputField(default=None, description="The device used for random number generation")
    cfg_scale: Optional[float | list[float]] = InputField(
        default=None, description="The classifier-free guidance scale parameter (scalar or per-step schedule)"
    )
    cfg_rescale_multiplier: Optional[float] = InputField(
        default=None, description=FieldDescriptions.cfg_rescale_multiplier
    )
    steps: Optional[int] = InputField(default=None, description="The number of steps used for inference")
    scheduler: Optional[str] = InputField(default=None, description="The scheduler used for inference")
    seamless_x: Optional[bool] = InputField(default=None, description="Whether seamless tiling was used on the X axis")
    seamless_y: Optional[bool] = InputField(default=None, description="Whether seamless tiling was used on the Y axis")
    clip_skip: Optional[int] = InputField(
        default=None,
        description="The number of skipped CLIP layers",
    )
    model: Optional[ModelIdentifierField] = InputField(default=None, description="The main model used for inference")
    controlnets: Optional[list[ControlNetMetadataField]] = InputField(
        default=None, description="The ControlNets used for inference"
    )
    ipAdapters: Optional[list[IPAdapterMetadataField]] = InputField(
        default=None, description="The IP Adapters used for inference"
    )
    t2iAdapters: Optional[list[T2IAdapterMetadataField]] = InputField(
        default=None, description="The IP Adapters used for inference"
    )
    loras: Optional[list[LoRAMetadataField]] = InputField(default=None, description="The LoRAs used for inference")
    strength: Optional[float] = InputField(
        default=None,
        description="The strength used for latents-to-latents",
    )
    init_image: Optional[str] = InputField(
        default=None,
        description="The name of the initial image",
    )
    vae: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The VAE used for decoding, if the main model's default was not used",
    )
    vae_precision: Optional[Literal["fp16", "fp32"]] = InputField(
        default=None,
        description="The VAE precision requested for decoding and encoding (SD 1.x, SD 2.x, SDXL); the backend may run the VAE in fp32 regardless, e.g. on CPU",
    )
    color_compensation: Optional[bool] = InputField(
        default=None,
        description="Whether the SDXL image encode applied VAE color compensation",
    )
    qwen3_encoder: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The Qwen3 text encoder model used for Z-Image inference",
    )
    # FLUX.2 [dev] and ERNIE-Image use Mistral-family text encoders where FLUX.2 Klein uses Qwen3, so they
    # need their own slot rather than reusing `qwen3_encoder` - the two are never both present on one image.
    mistral_encoder: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The Mistral text encoder model used for FLUX.2 [dev] or ERNIE-Image inference",
    )
    mistral_source: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The FLUX.2 [dev] Diffusers install that supplied the Mistral encoder or VAE the main model lacks",
    )
    tile_controlnet: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The Tile or Union ControlNet an upscale held the tiles to the source image with",
    )
    # Ideogram 4 assembles its structured JSON caption at generation time (ideogram4_caption_builder),
    # so this is a declared field rather than a static extra: the graph wires the builder's output to it
    # via an edge, capturing the exact caption encoded for each (possibly batched) image.
    ideogram4_caption: Optional[str] = InputField(
        default=None,
        description="The structured JSON caption encoded for Ideogram 4 inference",
    )
    # MOSS-Image places canvas regions on the prompt at generation time (moss_image_layout_prompt), so, as for
    # `ideogram4_caption`, the graph records the layout prompt actually encoded through an edge.
    moss_image_layout_prompt: Optional[str] = InputField(
        default=None,
        description="The JSON layout prompt encoded for MOSS-Image inference",
    )
    # FLUX.3 can encode a caption other than the typed prompt: canvas regions append a box table to it at generation
    # time (flux3_layout_prompt). As for `ideogram4_caption`, an edge records the caption encoded.
    flux3_caption: Optional[str] = InputField(
        default=None,
        description="The caption encoded for FLUX.3 inference, when it is not the positive prompt as typed",
    )

    # Video generation. Frame count and keyframes have no home among the image fields, and
    # the two MiniMax H3 single-file overrides are separate models from the main install, so
    # `model` alone would not identify what actually ran.
    num_frames: Optional[int] = InputField(
        default=None,
        description="The number of video frames generated",
    )
    first_frame_image: Optional[ImageField] = InputField(
        default=None,
        description="The image used as the video's first frame",
    )
    last_frame_image: Optional[ImageField] = InputField(
        default=None,
        description="The image used as the video's last frame",
    )
    source_video: Optional[VideoField] = InputField(
        default=None,
        description="The video this generation was derived from, e.g. the clip an extend workflow continues",
    )
    source_video_start_frame: Optional[int] = InputField(
        default=None,
        description="The first frame (inclusive) of the source video that was kept",
    )
    source_video_end_frame: Optional[int] = InputField(
        default=None,
        description="The last frame (inclusive) of the source video that was kept",
    )
    ltx2_context_frames: Optional[int] = InputField(
        default=None,
        description="Frames of the source an LTX-2 continuation opened with, which the join then crossfaded "
        "out of both halves",
    )
    fps: Optional[int] = InputField(
        default=None,
        description="The frame rate of the generated video",
    )
    wan_guidance_scale_low_noise: Optional[float] = InputField(
        default=None,
        description="The classifier-free guidance scale used by the Wan low-noise expert, when it differed",
    )
    wan_t5_encoder_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The standalone UMT5-XXL encoder used with a single-file Wan main model",
    )
    wan_transformer_low_noise: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The standalone low-noise expert used with a single-file Wan main model",
    )
    wan_component_source: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The Wan Diffusers install whose VAE and encoder served a single-file main model",
    )
    minimax_h3_transformer_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The single-file MiniMax H3 transformer used in place of the main model's transformer",
    )
    minimax_h3_text_encoder_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The single-file MiniMax H3 Qwen3-VL text encoder used in place of the main model's",
    )
    minimax_h3_component_source: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The MiniMax H3 Diffusers install whose VAEs and encoder served a single-file transformer",
    )
    minimax_h3_image_component_source: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The MiniMax-H3-Image Diffusers install whose VAE, tokenizer and processor served a single-file "
        "transformer",
    )
    minimax_h3_hybrid_base_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The FL2VA transformer whose later blocks overlaid the Ref2VA transformer (the hybrid)",
    )
    minimax_h3_hybrid_start_block: Optional[int] = InputField(
        default=None,
        description="The first transformer block taken from the hybrid base",
    )
    minimax_h3_references: Optional[list[MiniMaxH3ReferenceMetadataField]] = InputField(
        default=None,
        description="The ordered Ref2VA references this generation was conditioned on (names and options only; "
        "the media is re-resolved from the gallery at recall time)",
    )

    # High resolution fix metadata.
    hrf_enabled: Optional[bool] = InputField(
        default=None,
        description="Whether or not high resolution fix was enabled.",
    )
    # TODO: should this be stricter or do we just let the UI handle it?
    hrf_method: Optional[str] = InputField(
        default=None,
        description="The high resolution fix upscale method.",
    )
    hrf_strength: Optional[float] = InputField(
        default=None,
        description="The high resolution fix img2img strength used in the upscale pass.",
    )

    # SDXL
    positive_style_prompt: Optional[str] = InputField(
        default=None,
        description="The positive style prompt parameter",
    )
    negative_style_prompt: Optional[str] = InputField(
        default=None,
        description="The negative style prompt parameter",
    )

    # SDXL Refiner
    refiner_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="The SDXL Refiner model used",
    )
    refiner_cfg_scale: Optional[float] = InputField(
        default=None,
        description="The classifier-free guidance scale parameter used for the refiner",
    )
    refiner_steps: Optional[int] = InputField(
        default=None,
        description="The number of steps used for the refiner",
    )
    refiner_scheduler: Optional[str] = InputField(
        default=None,
        description="The scheduler used for the refiner",
    )
    refiner_positive_aesthetic_score: Optional[float] = InputField(
        default=None,
        description="The aesthetic score used for the refiner",
    )
    refiner_negative_aesthetic_score: Optional[float] = InputField(
        default=None,
        description="The aesthetic score used for the refiner",
    )
    refiner_start: Optional[float] = InputField(
        default=None,
        description="The start value used for refiner denoising",
    )

    # Independent seed variance seeds (omitted when equal to generation seed)
    krea2_seed_variance_seed: Optional[int] = InputField(
        default=None,
        description="Independent seed used for Krea-2 seed variance noise, when it differs from the generation seed.",
    )
    z_image_seed_variance_seed: Optional[int] = InputField(
        default=None,
        description="Independent seed used for Z-Image seed variance noise, when it differs from the generation seed.",
    )

    def invoke(self, context: InvocationContext) -> MetadataOutput:
        """Collects and outputs a CoreMetadata object"""

        as_dict = self.model_dump(exclude_none=True, exclude={"id", "type", "is_intermediate", "use_cache"})
        as_dict["app_version"] = __version__
        as_dict["metadata_version"] = CORE_METADATA_VERSION

        return MetadataOutput(metadata=MetadataField.model_validate(as_dict))

    model_config = ConfigDict(extra="allow")


@invocation(
    "metadata_field_extractor",
    title="Metadata Field Extractor",
    tags=["metadata"],
    category="metadata",
    version="1.0.0",
    classification=Classification.Deprecated,
)
class MetadataFieldExtractorInvocation(BaseInvocation):
    """Extracts the text value from an image's metadata given a key.
    Raises an error if the image has no metadata or if the value is not a string (nesting not permitted)."""

    image: ImageField = InputField(description="The image to extract metadata from")
    key: str = InputField(description="The key in the image's metadata to extract the value from")

    def invoke(self, context: InvocationContext) -> StringOutput:
        image_name = self.image.image_name

        metadata = context.images.get_metadata(image_name=image_name)
        if not metadata:
            raise ValueError(f"No metadata found on image {image_name}")

        try:
            val = metadata.root[self.key]
            if not isinstance(val, str):
                raise ValueError(f"Metadata at key '{self.key}' must be a string")
            return StringOutput(value=val)
        except KeyError as e:
            raise ValueError(f"No key '{self.key}' found in the metadata for {image_name}") from e
