"""Which family a LoRA belongs to, decided once per state dict, and the converter that loads it.

`LORA_FAMILIES` is the precedence. `recognize_lora` asks each family in turn whether a state dict is its own; the first
that says so decides, accepting it under a base or refusing it, and no later family is asked. A fingerprint therefore
names its own family's modules, and facts about its own transformer, never another family's recognizer: a family
that would claim another's files goes after it in the list. A fingerprint that cannot read the file ends recognition.

The model config classes and `LoRALoader` both read this table. SimpleTuner's flat `lycoris_` layout is a layout rule,
like OMI's key conversion, not a family: `lycoris_flat_lora_constants.py` resolves it with its own table, and the
loader consults that before the family's converter. Conversion modules are imported only where used, by converters
and by the fingerprints that live in them: they reach the model loaders, which import the configs.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch

from invokeai.backend.model_manager.taxonomy import BaseModelType, FluxLoRAFormat, ModelFormat, ModelType
from invokeai.backend.model_manager.util.model_util import lora_token_vector_length
from invokeai.backend.patches.lora_conversions.anima_lora_constants import (
    anima_width_violation,
    has_cosmos_dit_kohya_keys,
    has_cosmos_dit_kohya_keys_strict,
    has_cosmos_dit_peft_keys,
    has_cosmos_dit_peft_keys_strict,
)
from invokeai.backend.patches.lora_conversions.ernie_image_lora_constants import (
    has_ernie_image_markers,
    is_ernie_image_lora,
    split_ernie_image_lora_key,
)
from invokeai.backend.patches.lora_conversions.flux2_lora_constants import is_flux2_lora_state_dict
from invokeai.backend.patches.lora_conversions.flux3_lora_constants import (
    describe_refusal as describe_flux3_lora_refusal,
)
from invokeai.backend.patches.lora_conversions.flux3_lora_constants import (
    has_flux3_lora_keys,
    misshapen_flux3_layers,
    read_flux3_lora_keys,
)
from invokeai.backend.patches.lora_conversions.flux_control_lora_utils import is_state_dict_likely_flux_control
from invokeai.backend.patches.lora_conversions.ideogram4_lora_constants import (
    has_ideogram4_lora_keys,
    ideogram4_lora_refusal,
    patches_ideogram4_width,
    split_ideogram4_lora_key,
)
from invokeai.backend.patches.lora_conversions.ideogram46_lora_constants import (
    ideogram46_lora_refusal,
    ideogram46_lora_target,
)
from invokeai.backend.patches.lora_conversions.krea2_lora_constants import (
    has_complete_lokr_layer,
    has_complete_lora_pair,
    has_krea2_lora_keys,
    is_krea2_control_lora_state_dict,
    lokr_layers_are_all_complete,
    lora_weight_keys_are_all_paired,
)
from invokeai.backend.patches.lora_conversions.ltx2_lora_constants import (
    has_ltx2_lora_keys,
    has_non_ltx2_architecture_keys,
    has_unsupported_ltx2_lora_variant_keys,
)
from invokeai.backend.patches.lora_conversions.lycoris_flat_lora_constants import LycorisFlatFamily, lycoris_flat_family
from invokeai.backend.patches.lora_conversions.minimax_h3_lora_constants import (
    find_minimax_h3_lora_defect,
    has_minimax_h3_lora_keys,
    has_non_minimax_h3_architecture_keys,
    has_unsupported_minimax_h3_lora_variant_keys,
    minimax_h3_lora_target,
)
from invokeai.backend.patches.lora_conversions.moss_image_lora_constants import (
    describe_refusal as describe_moss_image_lora_refusal,
)
from invokeai.backend.patches.lora_conversions.moss_image_lora_constants import has_moss_image_lora_keys
from invokeai.backend.patches.lora_conversions.moss_image_lora_constants import (
    unsupported_keys as moss_image_unsupported_lora_keys,
)
from invokeai.backend.patches.lora_conversions.peft_adapter_utils import peft_scale
from invokeai.backend.patches.lora_conversions.qwen_image_2_1_lora_constants import has_qwen_image21_lora_keys
from invokeai.backend.patches.lora_conversions.qwen_image_2_1_lora_constants import (
    unsupported_keys as qwen_image_21_unsupported_lora_keys,
)
from invokeai.backend.patches.lora_conversions.qwen_image_lora_constants import (
    NON_QWEN_IMAGE_BLOCK_PREFIXES,
    QWEN_IMAGE_LORA_KEY_PREFIXES,
    QWEN_IMAGE_LYCORIS_ONLY_SUFFIXES,
    QWEN_IMAGE_ONLY_MODULE_RE,
    has_attn1_keys,
    has_flattened_qwen_image_lora_keys,
    has_prefixed_qwen_image_lora_keys,
    is_not_a_qwen_image_lora,
)
from invokeai.backend.patches.lora_conversions.sd3_lora_constants import (
    is_sd3_lora,
    is_sd3_named_without_width,
    sd3_lora_refusal,
)
from invokeai.backend.patches.lora_conversions.sd_lora_constants import (
    SD_LORA_KEY_PREFIXES,
    SD_LORA_KEY_SUFFIXES,
    state_dict_looks_like_sdxl_unet_lora,
)
from invokeai.backend.patches.lora_conversions.wan_lora_constants import (
    has_non_wan_architecture_keys,
    has_wan_kohya_keys,
    has_wan_peft_keys,
)
from invokeai.backend.patches.lora_conversions.z_image_lora_constants import Z_IMAGE_LORA_KEY_PREFIXES
from invokeai.backend.util.logging import InvokeAILogger

if TYPE_CHECKING:
    from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

logger = InvokeAILogger.get_logger(__name__)


class LoRAProbe:
    """A state dict and its file header, with the views several fingerprints read computed once."""

    def __init__(self, state_dict: dict[str | int, Any], metadata: dict[str, Any]):
        self.state_dict = state_dict
        self.metadata = metadata

    @cached_property
    def keys(self) -> list[str]:
        return [key for key in self.state_dict if isinstance(key, str)]

    @cached_property
    def flux_format(self) -> FluxLoRAFormat | None:
        from invokeai.backend.patches.lora_conversions.formats import flux_format_from_state_dict

        return flux_format_from_state_dict(self.state_dict, self.metadata)

    @cached_property
    def flat_family(self) -> LycorisFlatFamily | None:
        return lycoris_flat_family(self.state_dict)

    def has_key_ending_with(self, suffixes: tuple[str, ...]) -> bool:
        return any(key.endswith(suffixes) for key in self.keys)

    def has_key_starting_with(self, prefixes: tuple[str, ...]) -> bool:
        return any(key.startswith(prefixes) for key in self.keys)


@dataclass(frozen=True)
class LoRARefusal:
    """Why a family refuses a state dict it owns.

    `final`: the file is that family's LoRA but would fail, or silently do less, once applied, so the installer shows
    the reason instead of registering an unknown model.
    """

    reason: str
    final: bool = False


@dataclass(frozen=True)
class LoRALoad:
    """What a converter may read besides the state dict."""

    name: str
    base: BaseModelType
    format: ModelFormat
    # The file's header; read only by the converters that take their scale from it.
    read_metadata: Callable[[], dict[str, Any]]


LoRAConverter = Callable[[dict[str, torch.Tensor], LoRALoad], "ModelPatchRaw"]


@dataclass(frozen=True, eq=False)
class LoRAFamily:
    name: str
    type: ModelType
    # The bases a model config of this family records, and the loader converts for.
    bases: tuple[BaseModelType, ...]
    # Whether a state dict is this family's: its own module names, and facts about its own transformer.
    owns: Callable[[LoRAProbe], bool]
    # For a state dict it owns: the base it is a LoRA for, or why it is refused.
    judge: Callable[[LoRAProbe], BaseModelType | LoRARefusal]
    convert: LoRAConverter
    # Bases earlier versions of InvokeAI registered this family's files under, and how the refusal names them.
    registered_earlier_as: Mapping[BaseModelType, str] = field(default_factory=dict)


class LoRARecognition:
    """The family that owns a state dict. Its verdict is reached on first use, so a family's judgement runs, and can
    fail, only for that family's model configs."""

    def __init__(self, family: LoRAFamily, probe: LoRAProbe):
        self.family = family
        self.probe = probe

    @cached_property
    def verdict(self) -> BaseModelType | LoRARefusal:
        return self.family.judge(self.probe)


_LOW_RANK_SUFFIXES = ("lora_A.weight", "lora_B.weight", "lora_down.weight", "lora_up.weight")
_LOW_RANK_OR_DORA_SUFFIXES = (*_LOW_RANK_SUFFIXES, "dora_scale")


def _accept(base: BaseModelType) -> Callable[[LoRAProbe], BaseModelType]:
    return lambda _probe: base


def _peft_scale_refusal(metadata: dict[str, Any], family: str) -> LoRARefusal | None:
    try:
        peft_scale(metadata, family=family)
    except ValueError as e:
        return LoRARefusal(str(e), final=True)
    return None


def _judge_flux3(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    keys = read_flux3_lora_keys(p.state_dict)
    refused = {**keys.refused, **misshapen_flux3_layers(p.state_dict, keys)}
    if refused:
        return LoRARefusal(describe_flux3_lora_refusal(refused), final=True)
    return _peft_scale_refusal(p.metadata, "FLUX.3") or BaseModelType.Flux3


def _owns_flux(p: LoRAProbe) -> bool:
    return p.flux_format is not None or p.flat_family in ("flux1", "flux2")


def _judge_flux(p: LoRAProbe) -> BaseModelType:
    if p.flux_format is not None:
        return BaseModelType.Flux2 if is_flux2_lora_state_dict(p.state_dict) else BaseModelType.Flux
    # SimpleTuner's LyCORIS flat keys: FLUX.2 Klein's own module names (`to_qkv_mlp_proj`, `ff.linear_in`) say so,
    # whatever the tensor shapes can (#10174).
    return BaseModelType.Flux2 if p.flat_family == "flux2" else BaseModelType.Flux


def _judge_moss_image(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    refused = moss_image_unsupported_lora_keys(p.state_dict)
    if refused:
        return LoRARefusal(describe_moss_image_lora_refusal(refused), final=True)
    return _peft_scale_refusal(p.metadata, "MOSS-Image") or BaseModelType.MossImage


def _judge_ernie_image(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    if not is_ernie_image_lora(p.keys):
        return LoRARefusal("model does not match ERNIE-Image LoRA heuristics")
    # A transformer checkpoint carries the same module names, but only `.weight`/`.bias` tensors.
    if not any(split_ernie_image_lora_key(k) is not None for k in p.keys):
        return LoRARefusal("model has ERNIE-Image module names but no LoRA tensors")
    from invokeai.backend.patches.lora_conversions.ernie_image_lora_conversion_utils import ernie_image_lora_defect

    defect = ernie_image_lora_defect(p.state_dict)
    if defect is not None:
        return LoRARefusal(f"ERNIE-Image LoRA cannot be applied: {defect}", final=True)
    return BaseModelType.ErnieImage


def _judge_ideogram4(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    if not has_ideogram4_lora_keys(p.state_dict):
        return LoRARefusal("model does not match Ideogram 4 LoRA heuristics")
    # A transformer checkpoint carries the same module names, but only `.weight`/`.bias` tensors.
    if not any(split_ideogram4_lora_key(k) is not None for k in p.keys):
        return LoRARefusal("model has Ideogram 4 module names but no LoRA tensors")
    # The two models share every module name and width, so only what the file says tells them apart. A file that says
    # nothing is Ideogram 4 -- every LoRA of this layout registered before 4.6 existed stays valid. The model config
    # may still read the file's name, and then holds the file to that base's own refusals
    # (`_raise_unless_ideogram_lora_for`).
    refusal46 = ideogram46_lora_refusal(p.state_dict)
    if ideogram46_lora_target(p.keys, p.metadata):
        if refusal46 is not None:
            return LoRARefusal(f"Ideogram 4.6 LoRA cannot be applied: {refusal46}", final=True)
        return _peft_scale_refusal(p.metadata, "Ideogram 4.6") or BaseModelType.Ideogram46
    refusal4 = ideogram4_lora_refusal(p.state_dict)
    if refusal4 is None or refusal46 is None:
        # A file only 4.6 could apply (a LoKR over split projections) is no 4.6 LoRA until the file, its name or the
        # request says so: diffusers' Ideogram 4 transformer has the same split names, and 7.0.x refused it. The
        # Ideogram 4 config refuses it (`_raise_unless_ideogram_lora_for`); a 4.6 name or an explicit base claims it.
        return BaseModelType.Ideogram4
    return LoRARefusal(f"Ideogram 4 LoRA cannot be applied: {refusal4}", final=True)


def _judge_sd3(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    if not is_sd3_lora(p.state_dict):
        return LoRARefusal(
            "SD 3 LoRA cannot be identified: it names only SD 3 modules but has no complete attention, "
            "MLP-input or modulation layer, "
            "so its size (Medium or Large) is unknown.",
            final=True,
        )
    refusal = sd3_lora_refusal(p.state_dict)
    if refusal is not None:
        return LoRARefusal(f"SD 3 LoRA cannot be applied: {refusal}", final=True)
    return BaseModelType.StableDiffusion3


def _judge_ltx2(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    # The conversion emits ordinary low-rank pairs; LoKR/LoHA factors and DoRA magnitudes are another patch shape.
    if has_unsupported_ltx2_lora_variant_keys(p.keys):
        return LoRARefusal(
            "LTX-2 LoRAs must be plain low-rank (lora_A/lora_B); LoKR/LoHA/DoRA variants are not supported"
        )
    if not p.has_key_ending_with(_LOW_RANK_SUFFIXES) or has_non_ltx2_architecture_keys(p.keys):
        return LoRARefusal("model does not match LTX-2 LoRA heuristics")
    return BaseModelType.LTX2


def _judge_minimax_h3(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    if has_non_minimax_h3_architecture_keys(p.keys):
        return LoRARefusal("model does not match MiniMax H3 LoRA heuristics")
    # LoKR/LoHA/DoRA cannot be applied across H3's fused qkv/SwiGLU tensors.
    if has_unsupported_minimax_h3_lora_variant_keys(p.keys):
        return LoRARefusal(
            "MiniMax H3 LoRAs must be plain low-rank (lora_A/lora_B); LoKR/LoHA/DoRA variants "
            "are not supported on H3's fused transformer layers"
        )
    # The converter's own rule: every layer one complete low-rank pair, no stray tensors.
    defect = find_minimax_h3_lora_defect(p.keys)
    if defect is not None:
        return LoRARefusal(f"malformed MiniMax H3 LoRA: {defect}")
    # The two transformers share every module name, so only the content tells them apart. A file that says nothing is
    # video: every H3 LoRA registered before H3-Image existed stays valid. The model config may still read the name.
    return BaseModelType.MiniMaxH3Image if minimax_h3_lora_target(p) == "image" else BaseModelType.MiniMaxH3


def _judge_krea2(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    # A complete layer, not merely a LoRA suffix: a file with only `dora_scale` would fail on missing weights.
    if not (has_complete_lora_pair(p.state_dict) or has_complete_lokr_layer(p.state_dict)):
        return LoRARefusal(
            "model does not match Krea-2 LoRA heuristics (no complete lora_A/B, lora_down/up or LoKr layer)"
        )
    # An orphaned half or an incomplete LoKr module anywhere would install and then fail in conversion.
    if not lora_weight_keys_are_all_paired(p.state_dict):
        return LoRARefusal("Krea-2 LoRA has an incomplete lora_A/B (or lora_down/up) weight pair")
    if not lokr_layers_are_all_complete(p.state_dict):
        return LoRARefusal("Krea-2 LoRA has an incomplete LoKr module (lokr_w1 / lokr_w2 operands)")
    return BaseModelType.Krea2


def _judge_qwen_image21(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    # Every layer must apply in full: complete, on a module Qwen-Image-2.1 has, and of that module's weight shape.
    if qwen_image_21_unsupported_lora_keys(p.state_dict):
        return LoRARefusal("model does not match Qwen-Image-2.1 LoRA heuristics")
    return BaseModelType.QwenImage21


def _owns_anima(p: LoRAProbe) -> bool:
    # The strict detectors require a module only Cosmos DiT has (`mlp`, `adaln_modulation`, `_proj` attention).
    return has_cosmos_dit_kohya_keys_strict(p.keys) or has_cosmos_dit_peft_keys_strict(p.keys)


def _judge_anima(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    if not p.has_key_ending_with((*_LOW_RANK_OR_DORA_SUFFIXES, ".lokr_w1", ".lokr_w2")):
        return LoRARefusal("model does not match Anima LoRA heuristics")
    # Diffusers' Cosmos layout (`transformer_blocks.N.attn1` / `attn2`) is shared with other transformers; the
    # projections' widths tell them apart.
    if violation := anima_width_violation(p.state_dict):
        return LoRARefusal(f"model does not match Anima LoRA heuristics: {violation}")
    return BaseModelType.Anima


def _owns_wan(p: LoRAProbe) -> bool:
    return has_wan_kohya_keys(p.keys) or has_wan_peft_keys(p.keys) or p.flat_family == "wan"


def _judge_wan(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    if not p.has_key_ending_with((*_LOW_RANK_OR_DORA_SUFFIXES, ".lokr_w1", ".lokr_w2")):
        return LoRARefusal("model does not match Wan LoRA heuristics")
    if has_non_wan_architecture_keys(p.keys):
        return LoRARefusal("model does not match Wan LoRA heuristics")
    return BaseModelType.Wan


def _z_image_by_name(p: LoRAProbe) -> bool:
    # SimpleTuner's LyCORIS flat names resolve to Z-Image's modules; the family detection keeps Ideogram 4's
    # same-named blocks out by width (#10174).
    from invokeai.backend.patches.lora_conversions.z_image_lora_conversion_utils import (
        is_state_dict_likely_z_image_kohya_lora,
    )

    return is_state_dict_likely_z_image_kohya_lora(p.state_dict) or p.flat_family == "z_image"


def _owns_z_image(p: LoRAProbe) -> bool:
    return _z_image_by_name(p) or p.has_key_starting_with(Z_IMAGE_LORA_KEY_PREFIXES)


def _judge_z_image(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    if _z_image_by_name(p) or p.has_key_ending_with(_LOW_RANK_OR_DORA_SUFFIXES):
        return BaseModelType.ZImage
    return LoRARefusal("model does not match Z-Image LoRA heuristics")


def _owns_qwen_image(p: LoRAProbe) -> bool:
    return (
        p.has_key_starting_with(QWEN_IMAGE_LORA_KEY_PREFIXES)
        or has_prefixed_qwen_image_lora_keys(p.state_dict)
        or has_flattened_qwen_image_lora_keys(p.state_dict)
    )


def _judge_qwen_image(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    has_lora_suffix = p.has_key_ending_with((*_LOW_RANK_OR_DORA_SUFFIXES, "lokr_w1", "lokr_w2")) or (
        p.has_key_ending_with(QWEN_IMAGE_LYCORIS_ONLY_SUFFIXES)
        and any(QWEN_IMAGE_ONLY_MODULE_RE.search(key) for key in p.keys)
    )
    if not has_lora_suffix:
        return LoRARefusal("model does not match Qwen-Image LoRA heuristics")
    # Facts about Qwen-Image's own transformer: no `attn1`, 3072-wide attention, no `ff.net`, no single-stream blocks.
    if has_attn1_keys(p.state_dict):
        return LoRARefusal("model names `attn1`, which Qwen-Image does not have")
    if (not_qwen := is_not_a_qwen_image_lora(p.state_dict)) is not None:
        return LoRARefusal(f"model is not a Qwen-Image LoRA: {not_qwen}")
    if p.has_key_starting_with(NON_QWEN_IMAGE_BLOCK_PREFIXES):
        return LoRARefusal("model names blocks Qwen-Image does not have")
    return BaseModelType.QwenImage


def _owns_stable_diffusion(p: LoRAProbe) -> bool:
    return p.has_key_starting_with(SD_LORA_KEY_PREFIXES) or p.has_key_ending_with(SD_LORA_KEY_SUFFIXES)


def _judge_stable_diffusion(p: LoRAProbe) -> BaseModelType | LoRARefusal:
    # The SD UNet has no DiT `blocks.N` attention/MLP modules: this keeps unsupported Cosmos-derived LoRAs out.
    if has_cosmos_dit_kohya_keys(p.keys) or has_cosmos_dit_peft_keys(p.keys):
        return LoRARefusal("model names Cosmos DiT blocks, which Stable Diffusion does not have")
    if p.flat_family == "sdxl":
        return BaseModelType.StableDiffusionXL
    token_vector_length = lora_token_vector_length(p.state_dict)
    if token_vector_length == 768:
        return BaseModelType.StableDiffusion1
    if token_vector_length == 1024:
        return BaseModelType.StableDiffusion2
    if token_vector_length in (1280, 2048):  # 1280: https://civitai.com/models/224641
        return BaseModelType.StableDiffusionXL
    # UNet-only SDXL LoRAs (self-attention "sliders") lack the keys the token vector length reads.
    if state_dict_looks_like_sdxl_unet_lora(p.state_dict):
        return BaseModelType.StableDiffusionXL
    return LoRARefusal(f"unrecognized token vector length {token_vector_length}")


# Converters. Each imports its conversion module when called; see the module docstring.


def _convert_flux(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.flux_aitoolkit_lora_conversion_utils import (
        is_state_dict_likely_in_flux_aitoolkit_format,
        lora_model_from_flux_aitoolkit_state_dict,
    )
    from invokeai.backend.patches.lora_conversions.flux_bfl_peft_lora_conversion_utils import (
        is_state_dict_likely_in_flux_bfl_peft_format,
        lora_model_from_flux2_bfl_peft_state_dict,
        lora_model_from_flux_bfl_peft_state_dict,
    )
    from invokeai.backend.patches.lora_conversions.flux_control_lora_utils import (
        lora_model_from_flux_control_state_dict,
    )
    from invokeai.backend.patches.lora_conversions.flux_diffusers_lora_conversion_utils import (
        is_state_dict_flux2_diffusers_format,
        is_state_dict_likely_in_flux_diffusers_format,
        lora_model_from_flux2_diffusers_state_dict,
        lora_model_from_flux_diffusers_state_dict,
    )
    from invokeai.backend.patches.lora_conversions.flux_kohya_lora_conversion_utils import (
        is_state_dict_likely_in_flux_kohya_format,
        lora_model_from_flux_kohya_state_dict,
    )
    from invokeai.backend.patches.lora_conversions.flux_onetrainer_bfl_lora_conversion_utils import (
        is_state_dict_likely_in_flux_onetrainer_bfl_format,
        lora_model_from_flux_onetrainer_bfl_state_dict,
    )
    from invokeai.backend.patches.lora_conversions.flux_onetrainer_lora_conversion_utils import (
        is_state_dict_likely_in_flux_onetrainer_format,
        lora_model_from_flux_onetrainer_state_dict,
    )
    from invokeai.backend.patches.lora_conversions.flux_xlabs_lora_conversion_utils import (
        is_state_dict_likely_in_flux_xlabs_format,
        lora_model_from_flux_xlabs_state_dict,
    )

    # This chain probes in its own order and without the header, unlike `flux_format_from_state_dict`; aligning the
    # two would change which converter runs for some files.
    if load.format is ModelFormat.OMI:
        # HACK(ryand): We set alpha=None for diffusers PEFT format models. These models are typically
        # distributed as a single file without the associated metadata containing the alpha value. We chose
        # alpha=None, because this is treated as alpha=rank internally in `LoRALayerBase.scale()`. alpha=rank
        # is a popular choice. For example, in the diffusers training scripts:
        # https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux.py#L1194
        #
        # We assume the same for LyCORIS models in diffusers key format.
        return lora_model_from_flux_diffusers_state_dict(state_dict=state_dict, alpha=None)
    if load.format is not ModelFormat.LyCORIS:
        raise ValueError(f"LoRA model is in unsupported FLUX format: {load.format}")
    if is_state_dict_likely_in_flux_diffusers_format(state_dict=state_dict):
        if is_state_dict_flux2_diffusers_format(state_dict=state_dict):
            # Flux2 Klein native diffusers naming (to_qkv_mlp_proj, ff.linear_in, etc.)
            return lora_model_from_flux2_diffusers_state_dict(state_dict=state_dict, alpha=None)
        # Flux.1 diffusers naming (to_q/to_k/to_v, ff.net.0.proj, etc.)
        return lora_model_from_flux_diffusers_state_dict(state_dict=state_dict, alpha=None)
    if is_state_dict_likely_in_flux_kohya_format(state_dict=state_dict):
        return lora_model_from_flux_kohya_state_dict(state_dict=state_dict)
    if is_state_dict_likely_in_flux_onetrainer_bfl_format(state_dict=state_dict):
        return lora_model_from_flux_onetrainer_bfl_state_dict(state_dict=state_dict)
    if is_state_dict_likely_in_flux_onetrainer_format(state_dict=state_dict):
        return lora_model_from_flux_onetrainer_state_dict(state_dict=state_dict)
    if is_state_dict_likely_flux_control(state_dict=state_dict):
        return lora_model_from_flux_control_state_dict(state_dict=state_dict)
    if is_state_dict_likely_in_flux_aitoolkit_format(state_dict=state_dict):
        return lora_model_from_flux_aitoolkit_state_dict(state_dict=state_dict)
    if is_state_dict_likely_in_flux_xlabs_format(state_dict=state_dict):
        return lora_model_from_flux_xlabs_state_dict(state_dict=state_dict)
    if is_state_dict_likely_in_flux_bfl_peft_format(state_dict=state_dict):
        if load.base == BaseModelType.Flux2:
            # FLUX.2 Klein uses Flux2Transformer2DModel (diffusers naming), so BFL keys are renamed to it.
            return lora_model_from_flux2_bfl_peft_state_dict(state_dict=state_dict, alpha=None)
        # FLUX.1 uses BFL Flux class, so BFL keys work directly.
        return lora_model_from_flux_bfl_peft_state_dict(state_dict=state_dict, alpha=None)
    raise ValueError("LoRA model is in unsupported FLUX format")


def _convert_krea2_control(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.krea2.control_lora import krea2_control_lora_from_state_dict

    return krea2_control_lora_from_state_dict(state_dict)


def _convert_flux3(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.flux3_lora_conversion_utils import lora_model_from_flux3_state_dict

    # diffusers/PEFT, BFL-native (ai-toolkit, ComfyUI) or raw PEFT keys, mapped onto the diffusers transformer; the
    # header holds a diffusers file's PEFT config, which sets its scale.
    return lora_model_from_flux3_state_dict(state_dict=state_dict, name=load.name, metadata=load.read_metadata())


def _convert_moss_image(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.moss_image_lora_conversion_utils import (
        lora_model_from_moss_image_state_dict,
    )

    # A fused `proj.qkv` is cut into the `proj.q/k/v` the transformer has. The header holds a diffusers file's PEFT
    # config, which sets its scale.
    return lora_model_from_moss_image_state_dict(state_dict=state_dict, name=load.name, metadata=load.read_metadata())


def _convert_ernie_image(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.ernie_image_lora_conversion_utils import (
        lora_model_from_ernie_image_state_dict,
    )

    return lora_model_from_ernie_image_state_dict(state_dict=state_dict)


def _convert_ideogram4(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    if load.base is BaseModelType.Ideogram46:
        from invokeai.backend.patches.lora_conversions.ideogram46_lora_conversion_utils import (
            lora_model_from_ideogram46_state_dict,
        )

        # The header is passed for the 4.6 base only: Ideogram 4 ignores a diffusers file's `lora_alpha` (fixed apart).
        return lora_model_from_ideogram46_state_dict(state_dict=state_dict, metadata=load.read_metadata())
    from invokeai.backend.patches.lora_conversions.ideogram4_lora_conversion_utils import (
        lora_model_from_ideogram4_state_dict,
    )

    return lora_model_from_ideogram4_state_dict(state_dict=state_dict)


def _convert_sd3(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.sd3_lora_conversion_utils import lora_model_from_sd3_state_dict

    return lora_model_from_sd3_state_dict(state_dict=state_dict)


def _convert_ltx2(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.ltx2_lora_conversion_utils import lora_model_from_ltx2_state_dict

    # alpha=None -> alpha=rank, which the published distilled accelerator (no .alpha tensors) expects.
    return lora_model_from_ltx2_state_dict(state_dict=state_dict, alpha=None)


def _convert_minimax_h3(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.minimax_h3_lora_conversion_utils import (
        lora_model_from_minimax_h3_state_dict,
    )

    # alpha=None -> a file's own .alpha tensors, else alpha=rank: the published Turbo LoRA's "no extra scaling".
    return lora_model_from_minimax_h3_state_dict(
        state_dict=state_dict, alpha=None, image=load.base == BaseModelType.MiniMaxH3Image
    )


def _convert_krea2(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.krea2_lora_conversion_utils import lora_model_from_krea2_state_dict

    return lora_model_from_krea2_state_dict(state_dict=state_dict, alpha=None)


def _convert_qwen_image21(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.qwen_image_2_1_lora_conversion_utils import (
        lora_model_from_qwen_image_21_state_dict,
    )

    return lora_model_from_qwen_image_21_state_dict(state_dict=state_dict)


def _convert_anima(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.anima_lora_conversion_utils import lora_model_from_anima_state_dict

    return lora_model_from_anima_state_dict(state_dict=state_dict, alpha=None)


def _convert_wan(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.wan_lora_conversion_utils import lora_model_from_wan_state_dict

    return lora_model_from_wan_state_dict(state_dict=state_dict, alpha=None)


def _convert_z_image(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.z_image_lora_conversion_utils import (
        lora_model_from_z_image_state_dict,
    )

    return lora_model_from_z_image_state_dict(state_dict=state_dict, alpha=None)


def _convert_qwen_image(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.qwen_image_lora_conversion_utils import (
        lora_model_from_qwen_image_state_dict,
    )

    return lora_model_from_qwen_image_state_dict(state_dict=state_dict, alpha=None)


def _convert_stable_diffusion(state_dict: dict[str, torch.Tensor], load: LoRALoad) -> "ModelPatchRaw":
    from invokeai.backend.patches.lora_conversions.sd_lora_conversion_utils import lora_model_from_sd_state_dict
    from invokeai.backend.patches.lora_conversions.sdxl_lora_conversion_utils import lora_model_from_sdxl_state_dict

    # SD 1 and SD 2 keys are used as they are.
    if load.base == BaseModelType.StableDiffusionXL:
        return lora_model_from_sdxl_state_dict(state_dict=state_dict, name=load.name)
    return lora_model_from_sd_state_dict(state_dict=state_dict)


# The precedence. FLUX's format probes accept any key under their layouts, so FLUX follows FLUX.3, whose keys its BFL
# probes would admit, and precedes Qwen-Image-2.1, whose 4096-wide attention a FLUX.2 Klein 9B file shares. Families
# with markers of their own come next; Z-Image, Qwen-Image and Stable Diffusion name the most generic modules and
# come last.
LORA_FAMILIES: tuple[LoRAFamily, ...] = (
    LoRAFamily(
        "FLUX Control",
        ModelType.ControlLoRa,
        (BaseModelType.Flux,),
        owns=lambda p: is_state_dict_likely_flux_control(p.state_dict),
        judge=_accept(BaseModelType.Flux),
        convert=_convert_flux,
    ),
    LoRAFamily(
        "Krea-2 Control",
        ModelType.ControlLoRa,
        (BaseModelType.Krea2,),
        owns=lambda p: is_krea2_control_lora_state_dict(p.state_dict),
        judge=_accept(BaseModelType.Krea2),
        convert=_convert_krea2_control,
    ),
    LoRAFamily(
        "FLUX.3",
        ModelType.LoRA,
        (BaseModelType.Flux3,),
        owns=lambda p: has_flux3_lora_keys(p.state_dict),
        judge=_judge_flux3,
        convert=_convert_flux3,
        registered_earlier_as={
            BaseModelType.Flux: "FLUX.1",
            BaseModelType.Flux2: "FLUX.2",
        },
    ),
    LoRAFamily(
        "FLUX",
        ModelType.LoRA,
        (BaseModelType.Flux, BaseModelType.Flux2),
        owns=_owns_flux,
        judge=_judge_flux,
        convert=_convert_flux,
    ),
    LoRAFamily(
        "MOSS-Image",
        ModelType.LoRA,
        (BaseModelType.MossImage,),
        owns=lambda p: has_moss_image_lora_keys(p.state_dict),
        judge=_judge_moss_image,
        convert=_convert_moss_image,
        registered_earlier_as={BaseModelType.ZImage: "Z-Image"},
    ),
    LoRAFamily(
        "ERNIE-Image",
        ModelType.LoRA,
        (BaseModelType.ErnieImage,),
        owns=lambda p: has_ernie_image_markers(p.keys),
        judge=_judge_ernie_image,
        convert=_convert_ernie_image,
    ),
    LoRAFamily(
        "Ideogram 4",
        ModelType.LoRA,
        (BaseModelType.Ideogram4, BaseModelType.Ideogram46),
        owns=lambda p: patches_ideogram4_width(p.state_dict),
        judge=_judge_ideogram4,
        convert=_convert_ideogram4,
    ),
    LoRAFamily(
        "SD 3",
        ModelType.LoRA,
        (BaseModelType.StableDiffusion3,),
        owns=lambda p: is_sd3_lora(p.state_dict) or is_sd3_named_without_width(p.state_dict),
        judge=_judge_sd3,
        convert=_convert_sd3,
    ),
    LoRAFamily(
        "LTX-2",
        ModelType.LoRA,
        (BaseModelType.LTX2,),
        owns=lambda p: has_ltx2_lora_keys(p.keys),
        judge=_judge_ltx2,
        convert=_convert_ltx2,
    ),
    LoRAFamily(
        "MiniMax H3",
        ModelType.LoRA,
        (BaseModelType.MiniMaxH3, BaseModelType.MiniMaxH3Image),
        owns=lambda p: has_minimax_h3_lora_keys(p.keys),
        judge=_judge_minimax_h3,
        convert=_convert_minimax_h3,
    ),
    LoRAFamily(
        "Krea-2",
        ModelType.LoRA,
        (BaseModelType.Krea2,),
        owns=lambda p: has_krea2_lora_keys(p.state_dict),
        judge=_judge_krea2,
        convert=_convert_krea2,
    ),
    LoRAFamily(
        "Qwen-Image-2.1",
        ModelType.LoRA,
        (BaseModelType.QwenImage21,),
        owns=lambda p: has_qwen_image21_lora_keys(p.state_dict),
        judge=_judge_qwen_image21,
        convert=_convert_qwen_image21,
    ),
    LoRAFamily(
        "Anima",
        ModelType.LoRA,
        (BaseModelType.Anima,),
        owns=_owns_anima,
        judge=_judge_anima,
        convert=_convert_anima,
    ),
    LoRAFamily(
        "Wan",
        ModelType.LoRA,
        (BaseModelType.Wan,),
        owns=_owns_wan,
        judge=_judge_wan,
        convert=_convert_wan,
    ),
    LoRAFamily(
        "Z-Image",
        ModelType.LoRA,
        (BaseModelType.ZImage,),
        owns=_owns_z_image,
        judge=_judge_z_image,
        convert=_convert_z_image,
    ),
    LoRAFamily(
        "Qwen-Image",
        ModelType.LoRA,
        (BaseModelType.QwenImage,),
        owns=_owns_qwen_image,
        judge=_judge_qwen_image,
        convert=_convert_qwen_image,
    ),
    LoRAFamily(
        "Stable Diffusion",
        ModelType.LoRA,
        (BaseModelType.StableDiffusion1, BaseModelType.StableDiffusion2, BaseModelType.StableDiffusionXL),
        owns=_owns_stable_diffusion,
        judge=_judge_stable_diffusion,
        convert=_convert_stable_diffusion,
    ),
)


def _match_fingerprint(family: LoRAFamily, probe: LoRAProbe) -> bool:
    try:
        return family.owns(probe)
    except Exception as e:
        raise ValueError(f"Could not check the {family.name} LoRA fingerprint: {e}") from e


def recognize_lora(state_dict: dict[str | int, Any], metadata: dict[str, Any]) -> LoRARecognition | None:
    """The first family in `LORA_FAMILIES` that owns the state dict; None when it cannot be identified."""
    probe = LoRAProbe(state_dict, metadata)
    for family in LORA_FAMILIES:
        try:
            owns = _match_fingerprint(family, probe)
        except ValueError as e:
            logger.warning(str(e))
            return None
        if owns:
            return LoRARecognition(family, probe)
    return None


def lora_family_for(model_type: ModelType, base: BaseModelType) -> LoRAFamily | None:
    """The family whose model configs record this type and base, and whose converter loads them."""
    return next((f for f in LORA_FAMILIES if f.type == model_type and base in f.bases), None)


def raise_if_registered_by_an_earlier_version(state_dict: dict[Any, Any], name: str, base: BaseModelType) -> None:
    """Refuse a file that an earlier version registered under another family's base: that family's conversion would
    map its layers onto nothing or onto the wrong modules."""
    probe = LoRAProbe(state_dict, {})
    for family in LORA_FAMILIES:
        registered_as = family.registered_earlier_as.get(base)
        if registered_as is not None and _match_fingerprint(family, probe):
            raise ValueError(
                f"LoRA '{name}' is a {family.name} LoRA, registered as a {registered_as} LoRA by an earlier version of "
                f"InvokeAI. Use Re-identify model in the Model Manager to register it as a {family.name} LoRA."
            )
