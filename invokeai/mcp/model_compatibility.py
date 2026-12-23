"""Compare installed component metadata without inspecting files or loading weights."""

from typing import Literal

from invokeai.app.invocations.flux2.flux2_klein_model_loader import KLEIN_TO_QWEN3_VARIANT
from invokeai.backend.architectures import FeaturesFacet, accepts_vae, get, get_variant_enum
from invokeai.backend.architectures.facets.variant import wan_lora_matches_main
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.roles import role_variant, serves_as
from invokeai.backend.model_manager.taxonomy import (
    AnimaVariantType,
    AnyVariant,
    BaseModelType,
    ClipVariantType,
    Flux2VariantType,
    MistralVariantType,
    ModelFormat,
    ModelType,
    Qwen3VariantType,
    Qwen3VLVariantType,
    Qwen35VariantType,
    WanLoRAVariantType,
    WanVariantType,
)

_Match = tuple[Literal["compatible", "unknown", "incompatible"], str]

# Standalone encoder inputs on the first-party model loaders. An empty tuple means the type is sufficient.
_ENCODERS: dict[BaseModelType, dict[ModelType, tuple[AnyVariant, ...]]] = {
    BaseModelType.Flux: {ModelType.T5Encoder: (), ModelType.CLIPEmbed: (ClipVariantType.L,)},
    BaseModelType.StableDiffusion3: {
        ModelType.T5Encoder: (),
        ModelType.CLIPEmbed: (ClipVariantType.L, ClipVariantType.G),
    },
    BaseModelType.Flux2: {ModelType.MistralEncoder: (MistralVariantType.Cow, MistralVariantType.Mistral24B)},
    BaseModelType.ErnieImage: {ModelType.MistralEncoder: (MistralVariantType.Ministral3B,)},
    BaseModelType.Wan: {ModelType.WanT5Encoder: ()},
    BaseModelType.LTX2: {ModelType.Gemma4Encoder: ()},
    BaseModelType.QwenImage: {ModelType.QwenVLEncoder: ()},
    BaseModelType.ZImage: {ModelType.Qwen3Encoder: (Qwen3VariantType.Qwen3_4B,)},
    BaseModelType.Anima: {
        ModelType.Qwen3Encoder: (Qwen3VariantType.Qwen3_06B,),
        ModelType.Qwen35Encoder: (Qwen35VariantType.Qwen35_4B,),
    },
    BaseModelType.MossImage: {ModelType.Qwen35Encoder: (Qwen35VariantType.Qwen35_9B,)},
    BaseModelType.Krea2: {ModelType.Qwen3VLEncoder: (Qwen3VLVariantType.Qwen3VL_4B,)},
    BaseModelType.Flux3: {ModelType.Qwen3VLEncoder: (Qwen3VLVariantType.Qwen3VL_4B,)},
    BaseModelType.Ideogram4: {ModelType.Qwen3VLEncoder: (Qwen3VLVariantType.Qwen3VL_8B,)},
    BaseModelType.QwenImage21: {ModelType.Qwen3VLEncoder: (Qwen3VLVariantType.Qwen3VL_8B,)},
    BaseModelType.MiniMaxH3: {ModelType.Qwen3VLEncoder: ()},
    BaseModelType.MiniMaxH3Image: {ModelType.Qwen3VLEncoder: ()},
}
_ENCODER_TYPES = frozenset(kind for slots in _ENCODERS.values() for kind in slots)


def is_local_model(config: AnyModelConfig) -> bool:
    return config.base != BaseModelType.External and config.format != ModelFormat.ExternalApi


def is_main_model(config: AnyModelConfig) -> bool:
    """Whether the first-party loader can use this record in its primary model slot."""
    if config.type != ModelType.Main:
        return False
    if config.base == BaseModelType.MiniMaxH3:
        # Even a components-only folder supplies the tokenizer and VAEs. The checkpoint is an override.
        return config.format == ModelFormat.Diffusers
    if config.base == BaseModelType.Flux:
        return config.format != ModelFormat.Diffusers
    if config.base == BaseModelType.Ideogram4 and config.format != ModelFormat.Diffusers:
        return getattr(config, "branch", None) == "conditional"
    return not getattr(config, "components_only", False)


def _encoder_match(candidate: AnyModelConfig, main: AnyModelConfig, kind: ModelType) -> _Match:
    slots = _ENCODERS.get(main.base)
    if slots is None:
        return "unknown", "No standalone encoder rule for this architecture."
    main_variant = getattr(main, "variant", None)
    variants = slots.get(kind)
    if main.base == BaseModelType.Flux2 and main_variant != Flux2VariantType.Dev:
        if main_variant not in KLEIN_TO_QWEN3_VARIANT:
            return "unknown", "The FLUX.2 encoder depends on the main variant."
        variants = (KLEIN_TO_QWEN3_VARIANT[main_variant],) if kind == ModelType.Qwen3Encoder else None
    if main.base == BaseModelType.Anima and kind == ModelType.Qwen35Encoder and main_variant != AnimaVariantType.Qwen35:
        variants = None
    # Both MiniMax models use the truncated 32B file, which has its own base and no variant.
    if kind == ModelType.Qwen3VLEncoder:
        uses_minimax = main.base in (BaseModelType.MiniMaxH3, BaseModelType.MiniMaxH3Image)
        if uses_minimax != (candidate.base == BaseModelType.MiniMaxH3):
            variants = None
    if variants is None:
        return "incompatible", "The main model does not use this encoder."
    if variants:
        variant = role_variant(candidate, kind)
        if variant is None:
            return "unknown", "The encoder variant is unrecorded."
        if variant not in variants:
            return "incompatible", "The encoder variant does not match."
    return "compatible", f"The main model accepts the {kind.value} role."


def model_compatibility(candidate: AnyModelConfig, main: AnyModelConfig, model_type: ModelType | None = None) -> _Match:
    """Report a metadata match for the requested role, independent of a specific workflow."""
    if not is_local_model(candidate) or not is_main_model(main):
        return "incompatible", "A local component and main model are required."
    features = get(main.base, FeaturesFacet)
    if features is None:
        return "unknown", "The main model architecture is unrecognized."
    if model_type is not None and not serves_as(candidate, model_type):
        return "incompatible", "The model does not serve the requested role."
    kind = model_type or candidate.type
    if model_type is None and kind == ModelType.TextLLM:
        kind = next((role.type for role in candidate.roles if role.type in _ENCODER_TYPES), kind)
    if kind in _ENCODER_TYPES:
        return _encoder_match(candidate, main, kind)
    if kind == ModelType.Qwen3VLVisionTower and main.base in (BaseModelType.Krea2, BaseModelType.QwenImage21):
        if role_variant(candidate, kind) not in _ENCODERS[main.base][ModelType.Qwen3VLEncoder]:
            return "incompatible", "The vision tower size does not match the required Qwen3-VL encoder."
        return "unknown", "The vision tower requires a matching GGUF Qwen3-VL encoder."

    main_variant = getattr(main, "variant", None)
    if kind == ModelType.VAE:
        if accepts_vae(main.base, candidate.base, getattr(candidate, "latent_channels", None), main_variant):
            return "compatible", "The architecture accepts this VAE."
        return "incompatible", "The architecture does not accept this VAE."
    if candidate.base in (BaseModelType.Any, BaseModelType.Unknown):
        return "unknown", "The component does not specify a target architecture."
    if candidate.base != main.base:
        return "incompatible", "The component targets a different architecture."
    if kind == ModelType.LoRA:
        if get_variant_enum(main.base, kind) is None:
            return "compatible", "The LoRA targets this architecture."
        variant = role_variant(candidate, kind)
        if variant is None or main_variant is None:
            return "unknown", "The LoRA or main model variant is unrecorded."
        if main.base == BaseModelType.Wan:
            if not isinstance(variant, WanLoRAVariantType) or not isinstance(main_variant, WanVariantType):
                return "unknown", "The Wan variant is unrecognized."
            matches = wan_lora_matches_main(variant, main_variant)
        else:
            matches = variant == main_variant
        if matches:
            return "compatible", "The LoRA targets this main model variant."
        if main.base == BaseModelType.ZImage:
            return "unknown", "Z-Image warns about differing LoRA and main variants."
        return "incompatible", "The LoRA targets a different variant."

    if kind == ModelType.IPAdapter:
        required = features.reference_images_require_variant
        if features.supports_reference_images and (required is None or main_variant == required):
            return "compatible", "The architecture supports this IP-Adapter."
        return "incompatible", "The main model does not support this IP-Adapter."
    if kind == ModelType.ControlNet:
        if main.base == BaseModelType.Flux2 and main_variant != Flux2VariantType.Dev:
            return "incompatible", "FLUX.2 ControlNet requires the dev variant."
        if features.control_kinds:
            return "compatible", "The architecture supports this ControlNet."
    if kind in (ModelType.ControlLoRa, ModelType.T2IAdapter) and kind.value in features.control_kinds:
        return "compatible", f"The architecture supports this {kind.value}."
    return "unknown", "No compatibility rule for this model type."
