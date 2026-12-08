# Anima LoRA prefix constants
# These prefixes are used for key mapping when applying LoRA patches to Anima models

import re
from typing import Any

from invokeai.backend.patches.lora_conversions.attention_widths import attention_in_features

# Prefix for Anima transformer (Cosmos DiT architecture) LoRA layers
ANIMA_LORA_TRANSFORMER_PREFIX = "lora_transformer-"

# Prefix for Qwen3 text encoder LoRA layers
ANIMA_LORA_QWEN3_PREFIX = "lora_qwen3-"

# ---------------------------------------------------------------------------
# Cosmos DiT detection helpers
#
# Shared by ``anima_lora_conversion_utils`` and Anima's entry in ``lora_families``.
# ---------------------------------------------------------------------------

# Cosmos DiT subcomponent names that ALSO appear in Wan (cross_attn, self_attn)
# plus those unique to Cosmos. Used by ``anima_lora_conversion_utils`` to find
# block layers during state-dict conversion, where the architecture is already
# known to be Anima.
_COSMOS_DIT_SUBCOMPONENTS_RE = r"(cross_attn|self_attn|mlp|adaln_modulation)"

# Kohya format: lora_unet_[llm_adapter_]blocks_N_<cosmos_subcomponent>
_KOHYA_ANIMA_RE = re.compile(r"lora_unet_(llm_adapter_)?blocks_\d+_" + _COSMOS_DIT_SUBCOMPONENTS_RE)

# PEFT format: <prefix>.blocks.N.<cosmos_subcomponent>
_PEFT_ANIMA_RE = re.compile(
    r"(diffusion_model|transformer|base_model\.model\.transformer)\.blocks\.\d+\." + _COSMOS_DIT_SUBCOMPONENTS_RE
)

# Diffusers' ``CosmosTransformer3DModel`` uses ``transformer_blocks.N.attn1`` / ``attn2`` where Anima's native
# module uses ``blocks.N.self_attn`` / ``cross_attn``. These names are distinct from Qwen-Image's
# ``transformer_blocks.N.attn`` and Wan's ``blocks.N.attn1`` layouts. ``ff.net`` is not a signature because FLUX
# uses the same path; it is converted only after another layer has identified the file as Anima.
_DIFFUSERS_PREFIX = r"(?:transformer\.|base_model\.model\.(?:transformer\.)?)?"
_DIFFUSERS_ANIMA_RE = re.compile(rf"^{_DIFFUSERS_PREFIX}transformer_blocks\.\d+\.(?:attn1|attn2)\.")

# The attention projections of that layout whose input width is checked against Anima's. Other transformers use the
# same names, so the names alone do not make a LoRA Anima's. Group 1 is the attention, group 2 the projection.
DIFFUSERS_ANIMA_PROJECTION_RE = re.compile(
    rf"^{_DIFFUSERS_PREFIX}transformer_blocks\.\d+\.(attn1|attn2)\.(to_q|to_k|to_v|to_out\.0)\."
)

# Input widths of the projections above; the same in every Anima variant (base, 2.9B, 3.8B). `attn2.to_k` and
# `attn2.to_v` read the text context, every other projection the hidden state.
ANIMA_HIDDEN_SIZE = 2048
ANIMA_CROSS_ATTENTION_CONTEXT_SIZE = 1024


# Subcomponents *uniquely* identifying Anima/Cosmos DiT: the DiT block MLP (``mlp.layer_0`` / ``mlp_layer1``)
# and ``adaln_modulation`` (Wan calls those ``ffn`` and ``modulation`` respectively), plus the Cosmos
# attention naming with a ``_proj`` suffix on the projection letter (Wan native uses bare
# ``.q``/``.k``/``.v``/``.o`` — no ``_proj``).
#
# The MLP matcher requires the Anima-specific ``mlp.layer_N`` (PEFT) / ``mlp_layerN`` (Kohya) naming rather
# than a bare ``mlp`` — Krea-2's native single-stream blocks also carry ``blocks.N.mlp.{down,gate,up}``, and
# matching a bare ``mlp`` there would misidentify a native Krea-2 LoRA as Anima.
#
# Anima's fingerprint: a state dict carrying only ``cross_attn.q`` / ``ffn.0`` (Wan native) does not match here.
_COSMOS_DIT_EXCLUSIVE_SUBCOMPONENTS_RE = (
    r"(mlp[._]layer|adaln_modulation|"
    r"(?:cross|self)_attn[._](?:[qkv]_proj|output_proj))"
)

_KOHYA_ANIMA_STRICT_RE = re.compile(r"lora_unet_(llm_adapter_)?blocks_\d+_" + _COSMOS_DIT_EXCLUSIVE_SUBCOMPONENTS_RE)
_PEFT_ANIMA_STRICT_RE = re.compile(
    r"(diffusion_model|transformer|base_model\.model\.transformer)\.blocks\.\d+\."
    + _COSMOS_DIT_EXCLUSIVE_SUBCOMPONENTS_RE
)


def has_cosmos_dit_kohya_keys(str_keys: list[str]) -> bool:
    """Loose detector — matches any Cosmos-shaped block submodule including
    those whose names collide with Wan (``cross_attn``, ``self_attn``).

    To recognize an Anima LoRA, use ``has_cosmos_dit_kohya_keys_strict``.
    This loose form is still useful
    inside the Anima conversion utility, where the architecture is already
    confirmed to be Anima and we just need to enumerate matching layers.
    """
    return any(_KOHYA_ANIMA_RE.search(k) is not None for k in str_keys)


def has_cosmos_dit_peft_keys(str_keys: list[str]) -> bool:
    """Loose PEFT-format detector — see ``has_cosmos_dit_kohya_keys`` docstring."""
    return any(_PEFT_ANIMA_RE.search(k) is not None or _DIFFUSERS_ANIMA_RE.search(k) is not None for k in str_keys)


def has_cosmos_dit_kohya_keys_strict(str_keys: list[str]) -> bool:
    """Strict Kohya detector requiring an Anima-exclusive submodule (``mlp``,
    ``adaln_modulation``, or Cosmos's ``_proj``-suffixed attention names).

    No Wan LoRA can satisfy this.
    """
    return any(_KOHYA_ANIMA_STRICT_RE.search(k) is not None for k in str_keys)


def has_cosmos_dit_peft_keys_strict(str_keys: list[str]) -> bool:
    """Strict PEFT detector. See ``has_cosmos_dit_kohya_keys_strict`` docstring."""
    return any(
        _PEFT_ANIMA_STRICT_RE.search(k) is not None or _DIFFUSERS_ANIMA_RE.search(k) is not None for k in str_keys
    )


def anima_width_violation(state_dict: dict[str | int, Any]) -> str | None:
    """Why a diffusers-layout LoRA cannot be Anima's, or None: an attention projection whose input width is not
    Anima's. Other transformers share these layer names (LTX-2, LTX-Video, CogView4, PixArt, Sana, ...)."""
    direct, factored = attention_in_features(state_dict, DIFFUSERS_ANIMA_PROJECTION_RE)
    for layer, width in {**direct, **factored}.items():
        match = DIFFUSERS_ANIMA_PROJECTION_RE.match(f"{layer}.")
        assert match is not None
        reads_context = match.group(1) == "attn2" and match.group(2) in ("to_k", "to_v")
        expected = ANIMA_CROSS_ATTENTION_CONTEXT_SIZE if reads_context else ANIMA_HIDDEN_SIZE
        if width != expected:
            return f"{layer} reads {width} features; Anima's reads {expected}"
    return None
