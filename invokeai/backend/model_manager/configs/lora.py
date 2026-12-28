from abc import ABC
from pathlib import Path
from typing import (
    Any,
    Literal,
    Self,
)
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, Field, model_validator

from invokeai.backend.model_manager.configs.backbone_names import name_components
from invokeai.backend.model_manager.configs.base import (
    Config_Base,
)
from invokeai.backend.model_manager.configs.controlnet import ControlAdapterDefaultSettings
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
)
from invokeai.backend.model_manager.configs.main import _detect_wan_expert
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, diffusers_lora_weight_file
from invokeai.backend.model_manager.omi import flux_dev_1_lora, stable_diffusion_xl_1_lora
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    Flux2VariantType,
    FluxLoRAFormat,
    ModelFormat,
    ModelType,
    SD3VariantType,
    WanLoRAVariantType,
    ZImageVariantType,
)
from invokeai.backend.patches.lora_conversions.flux2_lora_constants import flux2_lora_variant
from invokeai.backend.patches.lora_conversions.flux3_lora_constants import has_flux3_lora_keys
from invokeai.backend.patches.lora_conversions.ideogram4_lora_constants import ideogram4_lora_refusal
from invokeai.backend.patches.lora_conversions.ideogram46_lora_constants import (
    ideogram46_lora_refusal,
    ideogram46_lora_target,
    names_ideogram46,
)
from invokeai.backend.patches.lora_conversions.krea2_lora_constants import (
    has_complete_lokr_layer,
    has_complete_lora_pair,
    key_is_supported_krea2_layout,
    lokr_layers_are_all_complete,
    lora_weight_keys_are_all_paired,
)
from invokeai.backend.patches.lora_conversions.lora_families import (
    LoRARecognition,
    LoRARefusal,
    lora_family_for,
    recognize_lora,
)
from invokeai.backend.patches.lora_conversions.minimax_h3_lora_constants import (
    minimax_h3_lora_target,
    names_minimax_h3_image,
)
from invokeai.backend.patches.lora_conversions.peft_adapter_utils import peft_scale
from invokeai.backend.patches.lora_conversions.sd3_lora_constants import sd3_lora_variant
from invokeai.backend.patches.lora_conversions.wan_lora_constants import detect_wan_lora_variant

# Defaults used to compute the effective slider range when one or both bounds
# are unset. These intentionally mirror the frontend's DEFAULT_LORA_WEIGHT_CONFIG
# in invokeai/frontend/web/src/features/generation/core/settings.ts so that
# bound/weight validation produces the same result whether it runs in the form
# or in this pydantic model.
_DEFAULT_LORA_WEIGHT_SLIDER_MIN = -1.0
_DEFAULT_LORA_WEIGHT_SLIDER_MAX = 2.0


class LoraModelDefaultSettings(BaseModel):
    weight: float | None = Field(default=None, description="Default weight for this model")
    weight_min: float | None = Field(default=None, description="Minimum weight slider value for this model")
    weight_max: float | None = Field(default=None, description="Maximum weight slider value for this model")
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_weight_bounds(self) -> "LoraModelDefaultSettings":
        effective_min = self.weight_min if self.weight_min is not None else _DEFAULT_LORA_WEIGHT_SLIDER_MIN
        effective_max = self.weight_max if self.weight_max is not None else _DEFAULT_LORA_WEIGHT_SLIDER_MAX
        if effective_min >= effective_max:
            raise ValueError(
                f"effective weight range is invalid: min ({effective_min}) must be less than max ({effective_max})"
            )
        if self.weight is not None and not (effective_min <= self.weight <= effective_max):
            raise ValueError(
                f"weight ({self.weight}) must be within the effective range [{effective_min}, {effective_max}]"
            )
        return self


class LoRA_Config_Base(ABC, BaseModel):
    """Base class for LoRA models."""

    type: Literal[ModelType.LoRA] = Field(default=ModelType.LoRA)
    trigger_phrases: set[str] | None = Field(
        default=None,
        description="Set of trigger phrases for this model",
    )
    default_settings: LoraModelDefaultSettings | None = Field(
        default=None,
        description="Default settings for this model",
    )


# Every candidate class asks for the same recognition, so it is made once per model and weight file. Weak keys keep
# no state dict alive past its model; the state dict's identity tells a swapped one apart.
_RECOGNITIONS: "WeakKeyDictionary[Any, dict[Path | None, tuple[Any, LoRARecognition | None]]]" = WeakKeyDictionary()


def _recognize(mod: ModelOnDisk, weight_file: Path | None = None) -> LoRARecognition | None:
    state_dict = mod.load_state_dict() if weight_file is None else mod.load_state_dict(weight_file)
    by_file = _RECOGNITIONS.setdefault(mod, {})
    cached = by_file.get(weight_file)
    if cached is not None and cached[0] is state_dict:
        return cached[1]
    metadata = mod.metadata() if weight_file is None else mod.metadata(weight_file)
    # A plain copy of the header: the recognition is kept under the model as a weak key and must not refer back to it.
    recognition = recognize_lora(state_dict, dict(metadata))
    by_file[weight_file] = (state_dict, recognition)
    return recognition


def _raise_unless_recognized_as(
    config_class: type[Config_Base],
    recognition: LoRARecognition | None,
    override_fields: dict[str, Any],
    decided_base: BaseModelType | None = None,
) -> None:
    """Raise unless the recognition is this config class's family and base. Only the owning family's classes raise
    its refusal, so a file another family owns is no match for them. `decided_base` replaces the family's verdict
    where the config knows more than the file's content, as the H3 configs do from the file name. A final refusal is
    raised once: by the config of the base the request names, else by the config of the family's first base."""
    model_type = config_class.model_fields["type"].default
    base = config_class.model_fields["base"].default
    family = lora_family_for(model_type, base)
    assert family is not None, f"no LoRA family records {model_type} {base}"
    if recognition is None or recognition.family is not family:
        owner = f" (recognized as {recognition.family.name})" if recognition is not None else ""
        raise NotAMatchError(f"model does not match {family.name} LoRA heuristics{owner}")
    verdict = recognition.verdict
    if isinstance(verdict, LoRARefusal):
        # The refusal is the family's, said once. With an explicit base the other bases' configs are no match for the
        # request already, so the named base's config must say it, or the file ends as Unknown.
        explicit = override_fields.get("base")
        if verdict.final and (base is family.bases[0] if explicit is None else base is BaseModelType(explicit)):
            raise InvalidMatchError(verdict.reason)
        raise NotAMatchError(verdict.reason)
    if (decided_base or verdict) is not base:
        raise NotAMatchError(f"base is {decided_base or verdict}, not {base}")


class LoRA_OMI_Config_Base(LoRA_Config_Base):
    format: Literal[ModelFormat.OMI] = Field(default=ModelFormat.OMI)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        cls._validate_looks_like_omi_lora(mod)

        cls._validate_base(mod)

        return cls(**override_fields)

    @classmethod
    def _validate_base(cls, mod: ModelOnDisk) -> None:
        """Raise `NotAMatch` if the model base does not match this config class."""
        expected_base = cls.model_fields["base"].default
        recognized_base = cls._get_base_or_raise(mod)
        if expected_base is not recognized_base:
            raise NotAMatchError(f"base is {recognized_base}, not {expected_base}")

    @classmethod
    def _validate_looks_like_omi_lora(cls, mod: ModelOnDisk) -> None:
        """Raise `NotAMatch` if the model metadata does not look like an OMI LoRA."""
        metadata = mod.metadata()

        metadata_looks_like_omi_lora = (
            bool(metadata.get("modelspec.sai_model_spec"))
            and metadata.get("ot_branch") == "omi_format"
            and metadata.get("modelspec.architecture", "").split("/")[1].lower() == "lora"
        )

        if not metadata_looks_like_omi_lora:
            raise NotAMatchError("metadata does not look like OMI LoRA")

        # Imported here: the FLUX format probes are conversion modules, which reach the model loaders.
        from invokeai.backend.patches.lora_conversions.formats import flux_format_from_state_dict

        # FLUX.3's BFL keys overlap FLUX.1 and FLUX.2. This standalone check does not use the family order.
        state_dict = mod.load_state_dict()
        flux_format = None if has_flux3_lora_keys(state_dict) else flux_format_from_state_dict(state_dict, metadata)
        if flux_format in [FluxLoRAFormat.Control, FluxLoRAFormat.Diffusers]:
            raise NotAMatchError("model looks like ControlLoRA or Diffusers LoRA")

    @classmethod
    def _get_base_or_raise(cls, mod: ModelOnDisk) -> Literal[BaseModelType.Flux, BaseModelType.StableDiffusionXL]:
        metadata = mod.metadata()
        architecture = metadata["modelspec.architecture"]

        if architecture == stable_diffusion_xl_1_lora:
            return BaseModelType.StableDiffusionXL
        elif architecture == flux_dev_1_lora:
            return BaseModelType.Flux
        else:
            raise NotAMatchError(f"unrecognised/unsupported architecture for OMI LoRA: {architecture}")


class LoRA_OMI_SDXL_Config(LoRA_OMI_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusionXL] = Field(default=BaseModelType.StableDiffusionXL)


class LoRA_OMI_FLUX_Config(LoRA_OMI_Config_Base, Config_Base):
    base: Literal[BaseModelType.Flux] = Field(default=BaseModelType.Flux)


class LoRA_LyCORIS_Config_Base(LoRA_Config_Base):
    """Model config for LoRA/Lycoris models."""

    type: Literal[ModelType.LoRA] = Field(default=ModelType.LoRA)
    format: Literal[ModelFormat.LyCORIS] = Field(default=ModelFormat.LyCORIS)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_recognized_as(cls, _recognize(mod), override_fields)
        return cls(**override_fields)


class LoRA_LyCORIS_SD1_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion1] = Field(default=BaseModelType.StableDiffusion1)


class LoRA_LyCORIS_SD2_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion2] = Field(default=BaseModelType.StableDiffusion2)


class LoRA_LyCORIS_SDXL_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusionXL] = Field(default=BaseModelType.StableDiffusionXL)


class LoRA_LyCORIS_FLUX_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    base: Literal[BaseModelType.Flux] = Field(default=BaseModelType.Flux)


class LoRA_LyCORIS_Flux2_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for FLUX.2 (Klein) LoRA models in LyCORIS format."""

    base: Literal[BaseModelType.Flux2] = Field(default=BaseModelType.Flux2)
    variant: Flux2VariantType | None = Field(default=None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_recognized_as(cls, _recognize(mod), override_fields)
        override_fields.setdefault("variant", flux2_lora_variant(mod.load_state_dict()))
        return cls(**override_fields)


class LoRA_LyCORIS_ZImage_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Z-Image LoRA models in LyCORIS format."""

    base: Literal[BaseModelType.ZImage] = Field(default=BaseModelType.ZImage)
    variant: ZImageVariantType | None = Field(default=None)


class LoRA_LyCORIS_QwenImage_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Qwen Image Edit LoRA models in LyCORIS format."""

    base: Literal[BaseModelType.QwenImage] = Field(default=BaseModelType.QwenImage)


class LoRA_LyCORIS_Krea2_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Krea-2 LoRA models in LyCORIS (single-file diffusers PEFT) format."""

    base: Literal[BaseModelType.Krea2] = Field(default=BaseModelType.Krea2)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)

        # An explicit Krea-2 base installs a transformer-only or text-encoder-only LoRA that lacks the text-fusion
        # keys recognition needs, as long as a layer is in a layout the converter maps. An orphaned half or an
        # incomplete LoKr module anywhere would install here but fail during conversion at generation time.
        if override_fields.get("base") is BaseModelType.Krea2:
            state_dict = mod.load_state_dict()
            has_supported_explicit_layer = has_complete_lora_pair(
                state_dict, key_is_supported_krea2_layout
            ) or has_complete_lokr_layer(state_dict, key_is_supported_krea2_layout)
            if (
                has_supported_explicit_layer
                and lora_weight_keys_are_all_paired(state_dict)
                and lokr_layers_are_all_complete(state_dict)
            ):
                return cls(**override_fields)

        _raise_unless_recognized_as(cls, _recognize(mod), override_fields)
        return cls(**override_fields)


class LoRA_LyCORIS_QwenImage21_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Qwen-Image-2.1 LoRAs: ComfyUI (`diffusion_model.`, fused `gate_up`), diffusers/PEFT and
    Kohya layouts, of low-rank, DoRA, LoKR, LoHA or full layers that apply to it in full."""

    base: Literal[BaseModelType.QwenImage21] = Field(default=BaseModelType.QwenImage21)


class LoRA_LyCORIS_Flux3_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for FLUX.3 Image LoRA files: diffusers/PEFT, Black Forest Labs' native names (ai-toolkit, ComfyUI)
    and raw PEFT, of low-rank, DoRA, LoKR, LoHA or full layers that apply to the transformer in full, with no diffusers
    header or one describing a PEFT LoRA (`peft_scale`). LyCORIS here is the single-file format: LyCORIS's own
    flattened key names (`lycoris_...`) are none of these layouts and are not recognized.

    No variant: Klein and Klein Base share the transformer, so a LoRA trained on either runs on both.
    """

    base: Literal[BaseModelType.Flux3] = Field(default=BaseModelType.Flux3)


class LoRA_LyCORIS_MossImage_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for MOSS-Image LoRA files: ai-toolkit, ComfyUI, kohya/LyCORIS, DiffSynth and diffusers/PEFT key
    layouts, of low-rank, DoRA, LoKR, LoHA or full layers that apply to the transformer in full, with no diffusers
    header or one describing a PEFT LoRA (`peft_scale`).

    No variant: Base and SFT share the transformer's geometry, so a LoRA trained on either runs on both. Its blocks'
    `proj.q`..`ffn_down` and the embedders and modulations exist in no other supported transformer, which makes the
    match exclusive; see `moss_image_lora_constants`.
    """

    base: Literal[BaseModelType.MossImage] = Field(default=BaseModelType.MossImage)


class LoRA_LyCORIS_Anima_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Anima LoRA models in LyCORIS format."""

    base: Literal[BaseModelType.Anima] = Field(default=BaseModelType.Anima)


class LoRA_LyCORIS_Wan_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Wan 2.2 LoRA models in LyCORIS format.

    Wan LoRAs target ``WanTransformer3DModel`` blocks. The Wan 2.2 A14B family
    is dual-expert (high-noise + low-noise) — LoRAs are typically trained
    against one expert. ``expert`` records which one so the model loader
    invocation can wire it to the correct ``loras`` / ``loras_low_noise`` list.
    Many LoRAs are expert-agnostic (TI2V-5B family, or community LoRAs that
    just don't tag the expert) — these get ``expert=None`` and are applied to
    both experts by default.
    """

    base: Literal[BaseModelType.Wan] = Field(default=BaseModelType.Wan)
    expert: Literal["high", "low"] | None = Field(
        default=None,
        description="For Wan 2.2 A14B dual-expert LoRAs: 'high' targets the high-noise expert, "
        "'low' targets the low-noise expert. None means the LoRA is expert-agnostic "
        "(TI2V-5B, or community LoRAs without explicit tagging) and is applied to both.",
    )
    variant: WanLoRAVariantType | None = Field(
        default=None,
        description="The Wan model family this LoRA targets, detected from its inner-dim "
        "(5120 -> A14B, 3072 -> TI2V-5B). A14B LoRAs are incompatible with TI2V-5B mains "
        "(and vice versa) — they crash with a shape mismatch in the layer patcher. The "
        "linear-view graph builder filters LoRAs on variant when building the LoRA "
        "collection. None means the LoRA's inner-dim couldn't be identified.",
    )

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        instance = super().from_model_on_disk(mod, override_fields)

        # Auto-detect the model-family variant from inner_dim in the state
        # dict. The override field skips this if the user has set it.
        #
        # Resolved *before* the expert tag because the expert is only meaningful for
        # A14B — see below.
        if instance.variant is None:
            instance.variant = detect_wan_lora_variant(mod.load_state_dict())

        # Auto-detect the expert tag from the filename if the user didn't override
        # it, using the same helper as the transformer probes so the two can't drift
        # apart. That also picks up the bare ``HIGH``/``LOW`` convention, which
        # matters here: an expert-specific LoRA left untagged is applied to *both*
        # experts by the Wan LoRA loader, which is wrong for the high/low pairs the
        # Lightning-style distills ship in.
        #
        # TI2V-5B is single-transformer, so it has no experts and the denoise path
        # reads only the primary LoRA list. Tagging a 5B LoRA would route it through
        # ``_resolve_target("auto", ...)`` into ``loras_low_noise`` alone, where it is
        # silently inert. The bare-token convention makes that reachable on ordinary
        # names — ``Wan2.2_TI2V_5B_low_light_v2`` has ``low`` as a standalone token —
        # so pin the field the same way ``_resolve_wan_expert`` pins the main-model
        # probe. Only A14B (or an inconclusive variant) gets a tag.
        #
        # Note 'none' vs None: this config uses None for "untagged, apply to both",
        # so a 'none' result must leave the field alone.
        if instance.expert is None and instance.variant != WanLoRAVariantType.Wan5B:
            detected = _detect_wan_expert(mod.path.stem)
            if detected != "none":
                instance.expert = detected

        return instance


class LoRA_LyCORIS_MiniMaxH3_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for MiniMax H3 LoRA models in LyCORIS (single-file PEFT or kohya) format.

    H3 LoRAs (e.g. the MiniMax-H3 Turbo step-distillation LoRA) target the
    ``MiniMaxH3Transformer3DModel`` in the checkpoint's native single-file layout,
    with dotted keys or kohya-flattened ``lora_unet_*`` keys.
    Detection keys on H3-exclusive submodule names (the fused ``attn.qkv_proj``
    under a bare ``attn.``, and ``adaln_proj.linear``) and rejects any state dict
    carrying another architecture's signature — see
    ``minimax_h3_lora_constants`` for the exact patterns and why ``mlp.fc1``
    alone would not be safe.

    H3-Image LoRAs use the same layout; this config takes every file that is not one of them, see
    ``_minimax_h3_lora_base``.
    """

    base: Literal[BaseModelType.MiniMaxH3] = Field(default=BaseModelType.MiniMaxH3)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_minimax_h3_lora_for(cls, mod, override_fields)
        return cls(**override_fields)


class LoRA_LyCORIS_MiniMaxH3Image_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for MiniMax H3-Image LoRA models: the native H3 layout (see ``LoRA_LyCORIS_MiniMaxH3_Config``)
    on the image transformer, whose six per-step output heads replace ``proj_out``.

    The file says it is for H3-Image in its header or by the shape of its output head, or only in its name.
    """

    base: Literal[BaseModelType.MiniMaxH3Image] = Field(default=BaseModelType.MiniMaxH3Image)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_minimax_h3_lora_for(cls, mod, override_fields)
        return cls(**override_fields)


def _minimax_h3_lora_base(
    mod: ModelOnDisk, override_fields: dict[str, Any], recognition: LoRARecognition
) -> BaseModelType:
    """The H3 base a native-layout LoRA is for. Both H3 configs ask, so exactly one claims each file.

    An explicit base wins; then what the file itself says (output-head shape, audio keys, header); only for a file that
    says nothing, its file name, folder or install source. Without any signal it is video, the base every H3 LoRA
    registered before H3-Image was.
    """
    if (explicit := override_fields.get("base")) is not None:
        return BaseModelType(explicit)
    target = minimax_h3_lora_target(recognition.probe)
    if target is None:
        named_image = any(names_minimax_h3_image(c) for c in name_components(mod, override_fields))
        target = "image" if named_image else "video"
    return BaseModelType.MiniMaxH3Image if target == "image" else BaseModelType.MiniMaxH3


def _raise_unless_minimax_h3_lora_for(
    config_class: type[Config_Base], mod: ModelOnDisk, override_fields: dict[str, Any]
) -> None:
    recognition = _recognize(mod)
    decided = None
    if (
        recognition is not None
        and recognition.family is lora_family_for(ModelType.LoRA, config_class.model_fields["base"].default)
        and not isinstance(recognition.verdict, LoRARefusal)
    ):
        decided = _minimax_h3_lora_base(mod, override_fields, recognition)
    _raise_unless_recognized_as(config_class, recognition, override_fields, decided)


class LoRA_LyCORIS_LTX2_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for LTX-2 LoRA models in LyCORIS (single-file PEFT) format.

    LTX-2 LoRAs (e.g. the 2.5 distilled step-accelerator) target the
    ``LTX2VideoTransformer3DModel`` in the official Lightricks single-file layout. Detection keys
    on submodules that exist only because LTX-2 is a *dual-stream* video+audio transformer -- the
    per-block audio tower and the cross-modal attentions, or the top-level cross-modal modulation
    heads -- and rejects any state dict carrying another architecture's signature. See
    ``ltx2_lora_constants`` for the exact patterns, and for why the block path alone is not
    sufficient: LTX-2 shares ``transformer_blocks.N.attn1`` with Wan's diffusers layout and with
    QwenImage.
    """

    base: Literal[BaseModelType.LTX2] = Field(default=BaseModelType.LTX2)


class LoRA_LyCORIS_ErnieImage_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for ERNIE-Image LoRA models (single file; PEFT, kohya-style or LyCORIS tensors).

    ERNIE-Image LoRAs name the transformer's own modules behind a container prefix. `layers.N.self_attention.*` and
    `layers.N.mlp.linear_fc2` exist in no other supported transformer, which is what makes the match exclusive;
    `mlp.gate_proj` / `up_proj` are shared with LLM layers and only count once those identified the file. See
    `ernie_image_lora_constants`.
    """

    base: Literal[BaseModelType.ErnieImage] = Field(default=BaseModelType.ErnieImage)


def _ideogram_lora_base(
    mod: ModelOnDisk, override_fields: dict[str, Any], recognition: LoRARecognition
) -> BaseModelType:
    """The Ideogram base a LoRA of the shared layout is for. Both configs ask, so exactly one claims each file.

    An explicit base wins; then what the file itself says (a 4.6-only module, its header); then its file name, folder
    or install source; then the family's verdict, which is Ideogram 4 -- the base every LoRA of this layout registered
    before 4.6 was -- also for a file only 4.6 could apply (a LoKR over split projections), which the Ideogram 4 config
    then refuses (`_raise_unless_ideogram_lora_for`).
    """
    if (explicit := override_fields.get("base")) is not None:
        return BaseModelType(explicit)
    probe = recognition.probe
    if ideogram46_lora_target(probe.keys, probe.metadata) or any(
        names_ideogram46(c) for c in name_components(mod, override_fields)
    ):
        return BaseModelType.Ideogram46
    assert isinstance(recognition.verdict, BaseModelType)
    return recognition.verdict


def _raise_unless_ideogram_lora_for(
    config_class: type[Config_Base], mod: ModelOnDisk, override_fields: dict[str, Any], weight_file: Path | None = None
) -> None:
    recognition = _recognize(mod, weight_file)
    decided = None
    if (
        recognition is not None
        and recognition.family is lora_family_for(ModelType.LoRA, config_class.model_fields["base"].default)
        and not isinstance(recognition.verdict, LoRARefusal)
    ):
        decided = _ideogram_lora_base(mod, override_fields, recognition)
    named = override_fields.get("base")
    if (
        named is not None
        and decided is None
        and recognition is not None
        and recognition.family is lora_family_for(ModelType.LoRA, config_class.model_fields["base"].default)
        and isinstance(recognition.verdict, LoRARefusal)
        and recognition.verdict.final
        and BaseModelType(named) is config_class.model_fields["base"].default
    ):
        # The family's refusal is worded for the base it judged the file as; the config the request names says it
        # for its own base.
        is_named_46 = BaseModelType(named) is BaseModelType.Ideogram46
        reason = (ideogram46_lora_refusal if is_named_46 else ideogram4_lora_refusal)(recognition.probe.state_dict)
        if reason is not None:
            raise InvalidMatchError(f"Ideogram {'4.6' if is_named_46 else '4'} LoRA cannot be applied: {reason}")
    _raise_unless_recognized_as(config_class, recognition, override_fields, decided)
    # The claiming config holds the file to its own base's refusals: a name can make a file 4.6's that the family's
    # content verdict (which cannot see names) judged as Ideogram 4's, and the refusal belongs at install, not at the
    # first generation.
    assert recognition is not None and decided is not None
    is_46 = decided is BaseModelType.Ideogram46
    refusal = (ideogram46_lora_refusal if is_46 else ideogram4_lora_refusal)(recognition.probe.state_dict)
    if refusal is not None:
        hint = ""
        if not is_46 and ideogram46_lora_refusal(recognition.probe.state_dict) is None:
            hint = " A file meant for Ideogram 4.6 installs as such when its file name or header names that model."
        raise InvalidMatchError(f"Ideogram {'4.6' if is_46 else '4'} LoRA cannot be applied: {refusal}{hint}")
    if is_46:
        # A header the conversion would refuse at generation (an adapter that is not a LoRA, a per-module rank).
        try:
            peft_scale(recognition.probe.metadata, family="Ideogram 4.6")
        except ValueError as error:
            raise InvalidMatchError(str(error)) from None


class LoRA_LyCORIS_Ideogram4_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Ideogram 4 LoRA models (single file; PEFT, kohya-style or LoKR tensors).

    Ideogram 4 LoRAs name the vendored transformer's modules (fused `attention.qkv`, `attention.o`,
    `feed_forward.w1..3`, `adaln_modulation`) or diffusers' split ones behind a container prefix. Z-Image uses the
    same block names, so the match also needs a patched weight at one of Ideogram 4's widths; see
    `ideogram4_lora_constants`.

    Ideogram 4.6 LoRAs use the same names and widths: this config takes every file that is not one of those, see
    `_ideogram_lora_base`.
    """

    base: Literal[BaseModelType.Ideogram4] = Field(default=BaseModelType.Ideogram4)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_ideogram_lora_for(cls, mod, override_fields)
        return cls(**override_fields)


class LoRA_LyCORIS_Ideogram46_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for Ideogram 4.6 LoRA models: the layout of `LoRA_LyCORIS_Ideogram4_Config` on 4.6's transformer.

    The file says it is for 4.6 in its tensors (`ref_latent_proj`) or header, or only in its name.
    """

    base: Literal[BaseModelType.Ideogram46] = Field(default=BaseModelType.Ideogram46)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_ideogram_lora_for(cls, mod, override_fields)
        return cls(**override_fields)


class LoRA_LyCORIS_SD3_Config(LoRA_LyCORIS_Config_Base, Config_Base):
    """Model config for SD 3 / 3.5 LoRA files: diffusers / ai-toolkit, PEFT, SimpleTuner LyCORIS and kohya MMDiT.

    Qwen-Image shares diffusers' attention names, so the match rests on an attention layer at an SD 3 width (1536
    Medium, 2432 Large) -- in kohya's fused naming too; see `sd3_lora_constants`. The width also gives the variant, so
    the UI can keep a Large LoRA off a Medium model.
    """

    base: Literal[BaseModelType.StableDiffusion3] = Field(default=BaseModelType.StableDiffusion3)
    variant: SD3VariantType | None = Field(default=None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_recognized_as(cls, _recognize(mod), override_fields)
        # Into the config, not the caller's dict: the factory hands the same fields to every candidate.
        variant = override_fields.get("variant") or sd3_lora_variant(mod.load_state_dict())
        return cls(**{**override_fields, "variant": variant})


class ControlAdapter_Config_Base(ABC, BaseModel):
    default_settings: ControlAdapterDefaultSettings | None = Field(None)


class ControlLoRA_LyCORIS_FLUX_Config(ControlAdapter_Config_Base, Config_Base):
    """Model config for Control LoRA models."""

    base: Literal[BaseModelType.Flux] = Field(default=BaseModelType.Flux)
    type: Literal[ModelType.ControlLoRa] = Field(default=ModelType.ControlLoRa)
    format: Literal[ModelFormat.LyCORIS] = Field(default=ModelFormat.LyCORIS)

    trigger_phrases: set[str] | None = Field(None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_recognized_as(cls, _recognize(mod), override_fields)
        return cls(**override_fields)


class ControlLoRA_LyCORIS_Krea2_Config(ControlAdapter_Config_Base, Config_Base):
    """Model config for Krea-2 Control LoRAs: native block LoRAs (`.A`/`.B`) and a widened `first` projection."""

    base: Literal[BaseModelType.Krea2] = Field(default=BaseModelType.Krea2)
    type: Literal[ModelType.ControlLoRa] = Field(default=ModelType.ControlLoRa)
    format: Literal[ModelFormat.LyCORIS] = Field(default=ModelFormat.LyCORIS)

    trigger_phrases: set[str] | None = Field(None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_recognized_as(cls, _recognize(mod), override_fields)
        return cls(**override_fields)


def _diffusers_weight_file(mod: ModelOnDisk) -> Path:
    weight_file = diffusers_lora_weight_file(mod.path)
    if weight_file is None:
        raise NotAMatchError("missing pytorch_lora_weights.bin or pytorch_lora_weights.safetensors")
    return weight_file


class LoRA_Diffusers_Config_Base(LoRA_Config_Base):
    """Model config for LoRA/Diffusers models."""

    # TODO(psyche): Needs base handling. For FLUX, the Diffusers format does not indicate a folder model; it indicates
    # the weights format. FLUX Diffusers LoRAs are single files.

    format: Literal[ModelFormat.Diffusers] = Field(default=ModelFormat.Diffusers)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_recognized_as(cls, _recognize(mod, _diffusers_weight_file(mod)), override_fields)
        return cls(**override_fields)


class LoRA_Diffusers_SD1_Config(LoRA_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion1] = Field(default=BaseModelType.StableDiffusion1)


class LoRA_Diffusers_SD2_Config(LoRA_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion2] = Field(default=BaseModelType.StableDiffusion2)


class LoRA_Diffusers_SDXL_Config(LoRA_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusionXL] = Field(default=BaseModelType.StableDiffusionXL)


class LoRA_Diffusers_FLUX_Config(LoRA_Diffusers_Config_Base, Config_Base):
    base: Literal[BaseModelType.Flux] = Field(default=BaseModelType.Flux)


class LoRA_Diffusers_Flux2_Config(LoRA_Diffusers_Config_Base, Config_Base):
    """Model config for FLUX.2 (Klein) LoRA models in Diffusers format."""

    base: Literal[BaseModelType.Flux2] = Field(default=BaseModelType.Flux2)
    variant: Flux2VariantType | None = Field(default=None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)
        weight_file = _diffusers_weight_file(mod)
        _raise_unless_recognized_as(cls, _recognize(mod, weight_file), override_fields)
        override_fields.setdefault("variant", flux2_lora_variant(mod.load_state_dict(weight_file)))
        return cls(**override_fields)


class LoRA_Diffusers_SD3_Config(LoRA_Diffusers_Config_Base, Config_Base):
    """Model config for SD 3 / 3.5 LoRAs in a Diffusers folder, as diffusers' DreamBooth script saves them.

    The folder holds `pytorch_lora_weights.safetensors` (often next to `checkpoint-*/` copies, which are not read).
    """

    base: Literal[BaseModelType.StableDiffusion3] = Field(default=BaseModelType.StableDiffusion3)
    variant: SD3VariantType | None = Field(default=None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)
        weight_file = _diffusers_weight_file(mod)
        _raise_unless_recognized_as(cls, _recognize(mod, weight_file), override_fields)
        # Into the config, not the caller's dict: the factory hands the same fields to every candidate.
        variant = override_fields.get("variant") or sd3_lora_variant(mod.load_state_dict(weight_file))
        return cls(**{**override_fields, "variant": variant})


class LoRA_Diffusers_Flux3_Config(LoRA_Diffusers_Config_Base, Config_Base):
    """Model config for a FLUX.3 Image LoRA saved as a diffusers folder (`pytorch_lora_weights.safetensors`), as a
    repository-id install of a diffusers trainer's output leaves it. The file is held to what
    `LoRA_LyCORIS_Flux3_Config` holds a single file to."""

    base: Literal[BaseModelType.Flux3] = Field(default=BaseModelType.Flux3)


class LoRA_Diffusers_MossImage_Config(LoRA_Diffusers_Config_Base, Config_Base):
    """Model config for a MOSS-Image LoRA saved as a diffusers folder (`pytorch_lora_weights.safetensors`), as a
    repository-id install of a diffusers trainer's output leaves it. The file is held to what
    `LoRA_LyCORIS_MossImage_Config` holds a single file to."""

    base: Literal[BaseModelType.MossImage] = Field(default=BaseModelType.MossImage)


class LoRA_Diffusers_Ideogram4_Config(LoRA_Diffusers_Config_Base, Config_Base):
    """Model config for an Ideogram 4 LoRA saved as a diffusers folder (`pytorch_lora_weights.safetensors`), as a
    repository-id install of a diffusers trainer's output leaves it. The file is held to what
    `LoRA_LyCORIS_Ideogram4_Config` holds a single file to; one that says it is for 4.6 is not this config's."""

    base: Literal[BaseModelType.Ideogram4] = Field(default=BaseModelType.Ideogram4)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_ideogram_lora_for(cls, mod, override_fields, _diffusers_weight_file(mod))
        return cls(**override_fields)


class LoRA_Diffusers_Ideogram46_Config(LoRA_Diffusers_Config_Base, Config_Base):
    """Model config for an Ideogram 4.6 LoRA saved as a diffusers folder, as `train_dreambooth_lora_ideogram4_6.py`
    leaves it. The file is held to what `LoRA_LyCORIS_Ideogram46_Config` holds a single file to."""

    base: Literal[BaseModelType.Ideogram46] = Field(default=BaseModelType.Ideogram46)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)
        _raise_unless_ideogram_lora_for(cls, mod, override_fields, _diffusers_weight_file(mod))
        return cls(**override_fields)


class LoRA_Diffusers_ZImage_Config(LoRA_Diffusers_Config_Base, Config_Base):
    """Model config for Z-Image LoRA models in Diffusers format."""

    base: Literal[BaseModelType.ZImage] = Field(default=BaseModelType.ZImage)
    variant: ZImageVariantType | None = Field(default=None)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)
        # The record stays in the union, but no diffusers folder identifies as a Z-Image LoRA.
        raise NotAMatchError("Z-Image LoRAs are not identified in a diffusers folder")
