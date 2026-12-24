# Ideogram 4.6 LoRA detection helpers.
#
# Ideogram 4.6 shares Ideogram 4's transformer geometry (4608 wide, 34 blocks) and its LoRA namings: ai-toolkit's fused
# `diffusion_model.layers.N.attention.qkv` / `attention.o`, and diffusers' training script's split
# `transformer.layers.N.attention.to_{q,k,v}` / `to_out.0` (its default targets are those four plus `w1..w3`). The two
# models' LoRAs are therefore one family in `lora_families`, told apart by what the file says about itself:
# `ref_latent_proj`, the one module only 4.6 has, or its header. A file that says nothing is Ideogram 4, the base every
# earlier LoRA of this layout was registered under. The model config may still read the file's name.
#
# The conversion targets diffusers' `Ideogram46Transformer2DModel`, which keeps q, k and v apart, so a fused `qkv` layer is
# split and a split layer is kept.

import re
from typing import Any

from invokeai.backend.patches.lora_conversions.ideogram4_lora_constants import (
    IDEOGRAM4_LORA_KEY_PREFIXES,
    group_ideogram4_lora_layers,
    layer_delta_shape,
    strip_ideogram4_prefix,
)

IDEOGRAM46_LORA_TRANSFORMER_PREFIX = "lora_transformer-"

_PREFIX_RE = r"^(?:" + "|".join(re.escape(p) for p in IDEOGRAM4_LORA_KEY_PREFIXES) + r")?"

# Ideogram 4's modules plus the reference projection.
_IDEOGRAM46_MODULE_RE = re.compile(
    _PREFIX_RE
    + r"(?:layers\.\d+\.(?:attention\.(?:qkv|o|to_q|to_k|to_v|to_out\.0)|feed_forward\.w[123]|adaln_modulation)"
    + r"|input_proj|ref_latent_proj|llm_cond_proj|adaln_proj|t_embedding\.mlp_(?:in|out)"
    + r"|final_layer\.(?:linear|adaln_modulation))\."
)
_IDEOGRAM46_ONLY_RE = re.compile(r"(?:^|\.)(?:ref_latent_proj|reference_latent_indicator)(?:\.|$)")
# A header or name that calls the model Ideogram 4.6: "Ideogram-4.6-dev", "ideogram_4.6", "ideogram4_6_dev",
# "ideogram46". The digits must stand alone: a count or multiplier that follows them is not a version ("ideogram4_6steps",
# "ideogram4-6step-lightning", "Ideogram 4 6x upscale", "ideogram4_6_steps"), nor is a longer number ("4.60"). Between the
# 4 and the 6 is at most one `.`, `_` or `-`, never a space, so "Ideogram 4 6 steps" is no version either.
_NAME_RE = re.compile(
    r"ideogram[\s._-]*4[._-]?6"
    r"(?!(?!dev)[0-9a-z])"  # not the start of a longer word or number, except "dev"
    r"(?![\s._-]*(?:steps?|x|px)(?![a-z]))",  # nor a step count or multiplier after a separator
    re.IGNORECASE,
)
_SPLIT = ("to_q", "to_k", "to_v")


def names_ideogram46(text: str) -> bool:
    """True if a header field, file name or source names Ideogram 4.6 as the model."""
    return _NAME_RE.search(text) is not None


def ideogram46_lora_target(keys: list[str], metadata: dict[str, Any]) -> bool:
    """True if the file itself says it is a 4.6 LoRA: it trains a module only 4.6 has, or its header names the model."""
    if any(_IDEOGRAM46_ONLY_RE.search(key) for key in keys):
        return True
    return any(isinstance(value, str) and len(value) < 256 and names_ideogram46(value) for value in metadata.values())


def ideogram46_lora_refusal(state_dict: dict[str | int, Any]) -> str | None:
    """Why an Ideogram 4.6 LoRA cannot be applied, or ``None`` if every tensor converts.

    The probe refuses the install with this message and the conversion raises it, so a file is never accepted and then
    half-applied.
    """
    from invokeai.backend.patches.lora_conversions.ideogram4_lora_constants import unsupported_ideogram4_lora_keys

    unsupported = unsupported_ideogram4_lora_keys([k for k in state_dict if isinstance(k, str)])
    if unsupported:
        return (
            f"{len(unsupported)} tensor(s) are not low-rank or LoKR parameters, e.g. {unsupported[0]!r}. "
            "Supported are lora_A/lora_B, lora_down/lora_up and LoKR layers; LoHA and DoRA are not."
        )
    grouped = group_ideogram4_lora_layers(state_dict)
    unknown = [path for path in grouped if not _IDEOGRAM46_MODULE_RE.search(path + ".")]
    if unknown:
        return f"{len(unknown)} layer(s) target no Ideogram 4.6 transformer module, e.g. {unknown[0]!r}."
    incomplete = [path for path, values in grouped.items() if layer_delta_shape(values) is None]
    if incomplete:
        return (
            f"layer {incomplete[0]!r} is incomplete (has {sorted(grouped[incomplete[0]])}); the file is truncated or "
            "was edited."
        )
    stripped = {strip_ideogram4_prefix(path) for path in grouped}
    collisions = sorted(
        path
        for path in stripped
        if (path.endswith(".attention.qkv") and any(f"{path[: -len('qkv')]}{p}" in stripped for p in _SPLIT))
        or (path.endswith(".attention.o") and f"{path[: -len('.o')]}.to_out.0" in stripped)
    )
    if collisions:
        return f"{collisions[0]!r} is trained both fused and as split projections; only one can be applied."
    # The transformer keeps q, k and v apart, so a fused layer is split by its output rows. A low-rank pair splits
    # exactly (the three share `down`, `up` divides); a Kronecker product does not.
    fused_non_low_rank = [
        path
        for path, values in grouped.items()
        if strip_ideogram4_prefix(path).endswith(".attention.qkv")
        and not ({"lora_A.weight", "lora_down.weight"} & values.keys())
    ]
    if fused_non_low_rank:
        return (
            f"layer {fused_non_low_rank[0]!r} is a LoKR layer over the fused `attention.qkv`. Ideogram 4.6 keeps q, k and "
            "v apart, and a Kronecker product cannot be split between them."
        )
    return None
