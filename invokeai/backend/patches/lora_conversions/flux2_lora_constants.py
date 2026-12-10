"""Whether a FLUX-format LoRA is FLUX.2's (Klein, [dev]) and which variant it was trained on.

FLUX.1 and FLUX.2 share their key layouts, so the widths the layers state decide.
"""

import re
from collections.abc import Iterator
from typing import Any, Literal

from invokeai.backend.model_manager.configs.flux2_variant import (
    FLUX2_CONTEXT_IN_DIMS,
    flux2_variant_from_context_dim,
    flux2_variant_from_hidden_size,
    flux2_variant_from_vec_dim,
)
from invokeai.backend.model_manager.taxonomy import Flux2VariantType
from invokeai.backend.patches.lora_conversions.lycoris_flat_lora_constants import (
    lycoris_flat_family,
    resolve_lycoris_flat_module,
    split_lycoris_flat_key,
)

# FLUX.2 context_in_dim values (Klein 4B 7680 / Klein 9B 12288 / Dev 15360) come from the
# shared dimension table so this "is it FLUX.2?" check can't drift from variant detection.
_FLUX2_CONTEXT_IN_DIMS = FLUX2_CONTEXT_IN_DIMS

# FLUX.2 vec_in_dim values: text encoder hidden_size
# Klein 4B: 2560 (Qwen3-4B), Klein 9B: 4096 (Qwen3-8B), Dev: 5120 (Mistral Small 3)
_FLUX2_VEC_IN_DIMS = {2560, 4096, 5120}

# FLUX.1 hidden_size is 3072. Klein 9B uses 4096, FLUX.2 [dev] uses 6144 (48 heads × 128 head_dim).
# Klein 4B also uses 3072, so hidden_size alone can't distinguish Klein 4B from FLUX.1.
_FLUX1_HIDDEN_SIZE = 3072

# FLUX.1 uses mlp_ratio=4 (ffn_dim=12288 for hidden_size=3072).
# Klein 4B uses mlp_ratio=6 (ffn_dim=18432 for hidden_size=3072).
_FLUX1_MLP_RATIO = 4

# Trigger once per LyCORIS layer from its w1 entry; the dimension helpers resolve w2 independently.
_LYCORIS_IN_DIM_SUFFIXES = (
    ".lokr_w1",
    ".lokr_w1_b",
    ".hada_w1_b",
)
_LYCORIS_OUT_DIM_SUFFIXES = (
    ".lokr_w1",
    ".lokr_w1_a",
    ".hada_w1_a",
)
_BFL_LYCORIS_ATTN_IN_SUFFIXES = tuple(f".img_attn.proj{suffix}" for suffix in _LYCORIS_IN_DIM_SUFFIXES)
_BFL_LYCORIS_MLP_OUT_SUFFIXES = tuple(f".img_mlp.0{suffix}" for suffix in _LYCORIS_OUT_DIM_SUFFIXES)

# FLUX.2 modules whose input dimension is the transformer's hidden size: every block shares that width, whatever
# variant it belongs to, so any one of them settles the variant on its own. The feed-forward outputs take the MLP
# width instead, which is why they are left out.
_FLUX2_HIDDEN_SIZE_MODULE_TAILS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "attn.to_qkv_mlp_proj",
    "ff.linear_in",
    "ff_context.linear_in",
)


def _lokr_operand_dim(
    state_dict: dict[str | int, Any],
    key_prefix: str,
    operand: Literal["w1", "w2"],
    axis: Literal[0, 1],
) -> int | None:
    full_key = f"{key_prefix}.lokr_{operand}"
    if full_key in state_dict:
        return state_dict[full_key].shape[axis]

    factor_key = f"{full_key}_{'a' if axis == 0 else 'b'}"
    if factor_key not in state_dict:
        return None
    return state_dict[factor_key].shape[axis]


def _lokr_in_dim(state_dict: dict[str | int, Any], key_prefix: str) -> int | None:
    """Compute the input dimension of a LOKR layer: w1.shape[1] * w2.shape[1].

    Each Kronecker operand may independently be stored whole or as an ``_a``/``_b`` factor pair.
    """
    w1_dim = _lokr_operand_dim(state_dict, key_prefix, "w1", 1)
    w2_dim = _lokr_operand_dim(state_dict, key_prefix, "w2", 1)
    if w1_dim is None or w2_dim is None:
        return None
    return w1_dim * w2_dim


def _lokr_out_dim(state_dict: dict[str | int, Any], key_prefix: str) -> int | None:
    """Compute the output dimension of a LOKR layer: w1.shape[0] * w2.shape[0].

    Each Kronecker operand may independently be stored whole or as an ``_a``/``_b`` factor pair.
    """
    w1_dim = _lokr_operand_dim(state_dict, key_prefix, "w1", 0)
    w2_dim = _lokr_operand_dim(state_dict, key_prefix, "w2", 0)
    if w1_dim is None or w2_dim is None:
        return None
    return w1_dim * w2_dim


def _loha_dim(state_dict: dict[str | int, Any], key_prefix: str, axis: Literal[0, 1]) -> int | None:
    factor = "a" if axis == 0 else "b"
    w1_key = f"{key_prefix}.hada_w1_{factor}"
    w2_key = f"{key_prefix}.hada_w2_{factor}"
    if w1_key not in state_dict or w2_key not in state_dict:
        return None
    w1_dim = state_dict[w1_key].shape[axis]
    w2_dim = state_dict[w2_key].shape[axis]
    return w1_dim if w1_dim == w2_dim else None


def _lycoris_in_dim(state_dict: dict[str | int, Any], key_prefix: str) -> int | None:
    lokr_dim = _lokr_in_dim(state_dict, key_prefix)
    return lokr_dim if lokr_dim is not None else _loha_dim(state_dict, key_prefix, 1)


def _lycoris_out_dim(state_dict: dict[str | int, Any], key_prefix: str) -> int | None:
    lokr_dim = _lokr_out_dim(state_dict, key_prefix)
    return lokr_dim if lokr_dim is not None else _loha_dim(state_dict, key_prefix, 0)


# Kohya layers outside the blocks (the keys of `FLUX_KOHYA_NON_BLOCK_LAYERS`) whose shape tells FLUX.1 from FLUX.2.
# Layers that are in no table, and those that are only in the hidden-axis table at 3072, have the same shape in FLUX.1
# and Klein 4B and stay ambiguous: they apply to either without a shape error, so the FLUX.1 fallback stands for them.
# The axis ("in" or "out") that is the transformer's hidden size: 3072 in FLUX.1 and Klein 4B, 4096 in Klein 9B.
_KOHYA_NON_BLOCK_HIDDEN_AXIS = {
    "img_in": "out",
    "time_in_in_layer": "out",
    "time_in_out_layer": "in",
    "guidance_in_in_layer": "out",
    "guidance_in_out_layer": "in",
    "final_layer_linear": "in",
    "final_layer_adaLN_modulation_1": "in",
}
# The axis that is the latent channels, 128 in both Klein variants. FLUX.1 differs (64, and 384 on `img_in` of FLUX.1
# Fill, which adds the masked image), so only 128 is evidence of FLUX.2; any other width leaves the FLUX.1 fallback.
# (FLUX.1 Canny/Depth-dev and BFL control LoRAs also take 128 on `img_in`; they are no supported FLUX.1 variant here,
# and such a file fails on FLUX.1 either way.)
_KOHYA_NON_BLOCK_LATENT_AXIS = {"img_in": "in", "final_layer_linear": "out"}
_FLUX2_LATENT_CHANNELS = 128


def _kohya_non_block_widths(state_dict: dict[str | int, Any]) -> Iterator[tuple[str, str, int]]:
    """Yield (layer, axis, width) for each width a kohya layer outside the blocks reveals, as the block checks read it:
    from `lora_down`/`lora_up`, or from the LyCORIS operands (a whole `lokr_w1` reveals both axes).

    Only for a FLUX kohya file: `final_layer_linear`, `img_in` and the like are other families' module names too.
    """
    # Imported here: the conversion module reaches the model loaders, which import the configs.
    from invokeai.backend.patches.lora_conversions.flux_kohya_lora_conversion_utils import (
        is_state_dict_likely_in_flux_kohya_format,
    )

    if not is_state_dict_likely_in_flux_kohya_format(state_dict):
        return
    for key in state_dict:
        if not isinstance(key, str) or not key.startswith("lora_unet_"):
            continue
        layer, _, param = key.removeprefix("lora_unet_").partition(".")
        if layer not in _KOHYA_NON_BLOCK_HIDDEN_AXIS:
            continue
        prefix = key.rsplit(".", 1)[0]
        if param == "lora_down.weight":
            yield layer, "in", state_dict[key].shape[1]
        elif param == "lora_up.weight":
            yield layer, "out", state_dict[key].shape[0]
        if key.endswith(_LYCORIS_IN_DIM_SUFFIXES) and (in_dim := _lycoris_in_dim(state_dict, prefix)) is not None:
            yield layer, "in", in_dim
        if key.endswith(_LYCORIS_OUT_DIM_SUFFIXES) and (out_dim := _lycoris_out_dim(state_dict, prefix)) is not None:
            yield layer, "out", out_dim


_KOHYA_FLUX1_BLOCK_MODULATION_REGEX = re.compile(
    r"lora_unet_(double_blocks_\d+_(img|txt)_mod_lin|single_blocks_\d+_modulation_lin)\."
)
# The block layers whose shape depends on the MLP: the MLP input and output, a single block's fused linear1 (q, k, v and
# the MLP input) and its linear2 (attention output and MLP). The whole (in, out) shape is compared, because one axis
# alone can repeat in FLUX.2: Klein 9B's MLP output takes 4096 * 3 = 12288 inputs, as FLUX.1's does.
_KOHYA_FLUX1_BLOCK_SHAPE_REGEX = re.compile(
    r"(lora_unet_(?:double_blocks_\d+_(?:img|txt)_mlp_(?P<mlp>[02])|single_blocks_\d+_linear(?P<linear>[12])))\."
)
_FLUX1_MLP_WIDTH = _FLUX1_HIDDEN_SIZE * _FLUX1_MLP_RATIO
_KOHYA_FLUX1_BLOCK_SHAPES = {
    ("mlp", "0"): (_FLUX1_HIDDEN_SIZE, _FLUX1_MLP_WIDTH),
    ("mlp", "2"): (_FLUX1_MLP_WIDTH, _FLUX1_HIDDEN_SIZE),
    ("linear", "1"): (_FLUX1_HIDDEN_SIZE, 3 * _FLUX1_HIDDEN_SIZE + _FLUX1_MLP_WIDTH),
    ("linear", "2"): (_FLUX1_HIDDEN_SIZE + _FLUX1_MLP_WIDTH, _FLUX1_HIDDEN_SIZE),
}


def _kohya_layer_shape(state_dict: dict[str | int, Any], prefix: str) -> tuple[int | None, int | None]:
    """(in, out) of a kohya layer, from `lora_down`/`lora_up` or from its LyCORIS operands."""
    down, up = state_dict.get(f"{prefix}.lora_down.weight"), state_dict.get(f"{prefix}.lora_up.weight")
    if down is not None or up is not None:
        return (down.shape[1] if down is not None else None, up.shape[0] if up is not None else None)
    return _lycoris_in_dim(state_dict, prefix), _lycoris_out_dim(state_dict, prefix)


def _has_kohya_flux1_only_blocks(state_dict: dict[str | int, Any]) -> bool:
    """True if a kohya file holds a block layer that FLUX.2 does not have, or one shaped as FLUX.1's: per-block
    modulations (FLUX.2 has the shared ones only), or FLUX.1's MLP and single-block shapes, which Klein's 3x MLP ratio
    with a gated input changes."""
    seen: set[str] = set()
    for key in state_dict:
        if not isinstance(key, str) or not key.startswith("lora_unet_"):
            continue
        if _KOHYA_FLUX1_BLOCK_MODULATION_REGEX.match(key):
            return True
        match = _KOHYA_FLUX1_BLOCK_SHAPE_REGEX.match(key)
        if not match or match[1] in seen:
            continue
        seen.add(match[1])
        kind = ("mlp", match["mlp"]) if match["mlp"] else ("linear", match["linear"])
        if _kohya_layer_shape(state_dict, match[1]) == _KOHYA_FLUX1_BLOCK_SHAPES[kind]:
            return True
    return False


def is_flux2_lora_state_dict(state_dict: dict[str | int, Any]) -> bool:
    """Check if a FLUX-format LoRA is specifically for FLUX.2 (Klein) rather than FLUX.1.

    Detection is based on:
    1. Tensor shapes of embedding layers (context_embedder, vector_in) that differ between FLUX.1 and FLUX.2
    2. Hidden size of attention layers (3072 for FLUX.1/Klein 4B, 4096 for Klein 9B)

    Returns False for ambiguous LoRAs (e.g. Klein 4B transformer-only LoRAs with no distinguishing layers).
    """
    # Check diffusers/PEFT format keys (with various prefixes).
    # This covers both Flux.1 diffusers naming AND Flux2 Klein diffusers naming.
    for prefix in ["transformer.", "base_model.model.", ""]:
        # Check context_embedder (txt_in) dimensions
        # FLUX.1: context_in_dim=4096, FLUX.2 Klein 4B: 7680, Klein 9B: 12288
        ctx_key_a = f"{prefix}context_embedder.lora_A.weight"
        if ctx_key_a in state_dict:
            return state_dict[ctx_key_a].shape[1] in _FLUX2_CONTEXT_IN_DIMS

        # Check vector_in (time_text_embed.text_embedder) dimensions
        # FLUX.1: vec_in_dim=768, FLUX.2 Klein 4B: 2560, Klein 9B: 4096
        vec_key_a = f"{prefix}time_text_embed.text_embedder.linear_1.lora_A.weight"
        if vec_key_a in state_dict:
            return state_dict[vec_key_a].shape[1] in _FLUX2_VEC_IN_DIMS

        # Check Flux2 Klein diffusers naming: fused QKV+MLP in single blocks.
        # This key only exists in Flux2 models (Flux.1 uses separate to_q/to_k/to_v + proj_mlp).
        fused_key_a = f"{prefix}single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight"
        if fused_key_a in state_dict:
            return True

        # Check Flux2 Klein diffusers naming: ff.linear_in (Flux.1 uses ff.net.0.proj).
        ff_key_a = f"{prefix}transformer_blocks.0.ff.linear_in.lora_A.weight"
        if ff_key_a in state_dict:
            return True

    # Check BFL PEFT format (diffusion_model.* or base_model.model.* prefix with BFL layer names).
    # Klein 9B has hidden_size=4096 (vs 3072 for FLUX.1 and Klein 4B).
    # Klein 4B has same hidden_size as FLUX.1 (3072) but different mlp_ratio (6 vs 4),
    # and different txt_in/vector_in dimensions.
    _bfl_prefixes = ("diffusion_model.", "base_model.model.")
    bfl_hidden_size: int | None = None
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if not key.startswith(_bfl_prefixes):
            continue

        # BFL PEFT: attention projection → check hidden_size
        if key.endswith(".img_attn.proj.lora_A.weight"):
            bfl_hidden_size = state_dict[key].shape[1]
            if bfl_hidden_size != _FLUX1_HIDDEN_SIZE:
                return True
            # hidden_size=3072 is ambiguous (could be Klein 4B or FLUX.1), keep checking

        # BFL PEFT: context_embedder/txt_in
        elif "txt_in" in key and key.endswith("lora_A.weight"):
            return state_dict[key].shape[1] in _FLUX2_CONTEXT_IN_DIMS

        # BFL PEFT: vector_in
        elif "vector_in" in key and key.endswith("lora_A.weight"):
            return state_dict[key].shape[1] in _FLUX2_VEC_IN_DIMS

        # BFL LyCORIS: attention projection → check hidden_size from the reconstructed layer dimensions
        elif key.endswith(_BFL_LYCORIS_ATTN_IN_SUFFIXES):
            layer_prefix = key.rsplit(".", 1)[0]
            in_dim = _lycoris_in_dim(state_dict, layer_prefix)
            if in_dim is not None:
                if in_dim != _FLUX1_HIDDEN_SIZE:
                    return True
                bfl_hidden_size = in_dim  # ambiguous, keep checking

        # BFL LyCORIS: context_embedder/txt_in
        elif "txt_in" in key and key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
            layer_prefix = key.rsplit(".", 1)[0]
            in_dim = _lycoris_in_dim(state_dict, layer_prefix)
            if in_dim is not None:
                return in_dim in _FLUX2_CONTEXT_IN_DIMS

        # BFL LyCORIS: vector_in
        elif "vector_in" in key and key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
            layer_prefix = key.rsplit(".", 1)[0]
            in_dim = _lycoris_in_dim(state_dict, layer_prefix)
            if in_dim is not None:
                return in_dim in _FLUX2_VEC_IN_DIMS

    # BFL PEFT/LyCORIS: hidden_size matches FLUX.1. Check MLP ratio to distinguish Klein 4B.
    # Klein 4B uses mlp_ratio=6 (ffn_dim=18432), FLUX.1 uses mlp_ratio=4 (ffn_dim=12288).
    if bfl_hidden_size == _FLUX1_HIDDEN_SIZE:
        for key in state_dict:
            if not isinstance(key, str):
                continue
            if key.startswith(_bfl_prefixes) and key.endswith(".img_mlp.0.lora_B.weight"):
                ffn_dim = state_dict[key].shape[0]
                if ffn_dim != bfl_hidden_size * _FLUX1_MLP_RATIO:
                    return True
                break
            # BFL LyCORIS: check output dim of img_mlp.0
            if key.startswith(_bfl_prefixes) and key.endswith(_BFL_LYCORIS_MLP_OUT_SUFFIXES):
                layer_prefix = key.rsplit(".", 1)[0]
                out_dim = _lycoris_out_dim(state_dict, layer_prefix)
                if out_dim is not None and out_dim != bfl_hidden_size * _FLUX1_MLP_RATIO:
                    return True
                break

    # Check kohya format: look for context_embedder or vector_in keys
    # Kohya format uses lora_unet_ prefix with underscores instead of dots
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if key.startswith("lora_unet_txt_in.") or key.startswith("lora_unet_context_embedder."):
            if key.endswith("lora_down.weight"):
                return state_dict[key].shape[1] in _FLUX2_CONTEXT_IN_DIMS
            # Kohya LyCORIS
            elif key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
                layer_prefix = key.rsplit(".", 1)[0]
                in_dim = _lycoris_in_dim(state_dict, layer_prefix)
                if in_dim is not None:
                    return in_dim in _FLUX2_CONTEXT_IN_DIMS
        if key.startswith("lora_unet_vector_in.") or key.startswith("lora_unet_time_text_embed_text_embedder_"):
            if key.endswith("lora_down.weight"):
                return state_dict[key].shape[1] in _FLUX2_VEC_IN_DIMS
            # Kohya LyCORIS
            elif key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
                layer_prefix = key.rsplit(".", 1)[0]
                in_dim = _lycoris_in_dim(state_dict, layer_prefix)
                if in_dim is not None:
                    return in_dim in _FLUX2_VEC_IN_DIMS

    # Kohya format: the shared modulations exist only in FLUX.2 (FLUX.1 modulates per block), and a single block's
    # `linear1` fuses q, k, v and the MLP input, so its width gives the hidden size and the MLP ratio (FLUX.1's is
    # hidden_size * (3 + _FLUX1_MLP_RATIO)). This covers LoRAs that train no double block and no embedder.
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if key.startswith(("lora_unet_double_stream_modulation_", "lora_unet_single_stream_modulation_")):
            return True
        if key.startswith("lora_unet_single_blocks_") and "_linear1." in key:
            in_dim = out_dim = None
            if key.endswith("lora_down.weight"):
                in_dim = state_dict[key].shape[1]
            elif key.endswith("lora_up.weight"):
                out_dim = state_dict[key].shape[0]
            # Not elif: a whole `lokr_w1` is in both suffix lists and gives both widths.
            if key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
                in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
            if key.endswith(_LYCORIS_OUT_DIM_SUFFIXES):
                out_dim = _lycoris_out_dim(state_dict, key.rsplit(".", 1)[0])
            if in_dim is not None and in_dim != _FLUX1_HIDDEN_SIZE:
                return True
            if out_dim is not None and out_dim != _FLUX1_HIDDEN_SIZE * (3 + _FLUX1_MLP_RATIO):
                return True

    # Kohya format: layers outside the blocks. FLUX.2's 128 latent channels on `img_in` or `final_layer_linear`, or a
    # hidden-sized axis other than 3072 (Klein 9B), mark FLUX.2 for a LoRA that trains little else.
    # FLUX.1-shaped blocks in the same file veto this: a block that exists only in FLUX.1 settles the base.
    for layer, axis, width in _kohya_non_block_widths(state_dict):
        flux2_width = (_KOHYA_NON_BLOCK_HIDDEN_AXIS[layer] == axis and width != _FLUX1_HIDDEN_SIZE) or (
            _KOHYA_NON_BLOCK_LATENT_AXIS.get(layer) == axis and width == _FLUX2_LATENT_CHANNELS
        )
        if flux2_width and not _has_kohya_flux1_only_blocks(state_dict):
            return True

    # Kohya format: check transformer block dimensions (hidden_size and MLP ratio).
    # This handles LoRAs that only target transformer blocks (no txt_in/vector_in/context_embedder).
    # Klein 9B has hidden_size=4096 (vs 3072 for FLUX.1 and Klein 4B).
    # Klein 4B has same hidden_size as FLUX.1 (3072) but different mlp_ratio (6 vs 4).
    kohya_hidden_size: int | None = None
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if not key.startswith("lora_unet_"):
            continue

        # Check img_attn_proj hidden_size
        if "_img_attn_proj." in key and key.endswith("lora_down.weight"):
            kohya_hidden_size = state_dict[key].shape[1]
            if kohya_hidden_size != _FLUX1_HIDDEN_SIZE:
                return True
            break
        # LyCORIS variant
        elif "_img_attn_proj." in key and key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
            layer_prefix = key.rsplit(".", 1)[0]
            in_dim = _lycoris_in_dim(state_dict, layer_prefix)
            if in_dim is not None:
                if in_dim != _FLUX1_HIDDEN_SIZE:
                    return True
                kohya_hidden_size = in_dim
            break

    # Kohya format: hidden_size matches FLUX.1. Check MLP ratio to distinguish Klein 4B.
    # Klein 4B uses mlp_ratio=6 (ffn_dim=18432), FLUX.1 uses mlp_ratio=4 (ffn_dim=12288).
    if kohya_hidden_size == _FLUX1_HIDDEN_SIZE:
        for key in state_dict:
            if not isinstance(key, str):
                continue
            if key.startswith("lora_unet_") and "_img_mlp_0." in key and key.endswith("lora_up.weight"):
                ffn_dim = state_dict[key].shape[0]
                if ffn_dim != kohya_hidden_size * _FLUX1_MLP_RATIO:
                    return True
                break
            # LyCORIS variant
            if key.startswith("lora_unet_") and "_img_mlp_0." in key and key.endswith(_LYCORIS_OUT_DIM_SUFFIXES):
                layer_prefix = key.rsplit(".", 1)[0]
                out_dim = _lycoris_out_dim(state_dict, layer_prefix)
                if out_dim is not None and out_dim != kohya_hidden_size * _FLUX1_MLP_RATIO:
                    return True
                break

    return False


def flux2_lora_variant(state_dict: dict[str | int, Any]) -> Flux2VariantType | None:
    """Determine FLUX.2 variant (Klein 4B/9B or Dev) from a LoRA state dict.

    Detection is based on tensor dimensions that differ between variants:
    - hidden_size from attention projection: 3072 = Klein 4B, 4096 = Klein 9B, 6144 = Dev
    - context_in_dim from context embedder: 7680 = Klein 4B, 12288 = Klein 9B, 15360 = Dev
    - vec_in_dim from vector embedder: 2560 = Klein 4B, 4096 = Klein 9B, 5120 = Dev

    Returns None if the variant cannot be determined (e.g. LoRA only targets layers
    with identical dimensions across variants).
    """
    # Reverse-lookup helpers come from the shared FLUX.2 dimension table (single source of
    # truth shared with main.py's identification code). Aliased to the original local names
    # to keep the detection code below unchanged.
    _variant_from_context_dim = flux2_variant_from_context_dim
    _variant_from_vec_dim = flux2_variant_from_vec_dim
    _variant_from_hidden_size = flux2_variant_from_hidden_size

    # Check diffusers/PEFT format keys
    for prefix in ["transformer.", "base_model.model.", ""]:
        # Context embedder (txt_in) dimensions
        ctx_key_a = f"{prefix}context_embedder.lora_A.weight"
        if ctx_key_a in state_dict:
            return _variant_from_context_dim(state_dict[ctx_key_a].shape[1])

        # Vector embedder dimensions
        vec_key_a = f"{prefix}time_text_embed.text_embedder.linear_1.lora_A.weight"
        if vec_key_a in state_dict:
            return _variant_from_vec_dim(state_dict[vec_key_a].shape[1])

        # Attention projection hidden_size (Flux.1 diffusers naming)
        attn_key_a = f"{prefix}transformer_blocks.0.attn.to_out.0.lora_A.weight"
        if attn_key_a in state_dict:
            return _variant_from_hidden_size(state_dict[attn_key_a].shape[1])

        # Attention projection hidden_size (Flux2 diffusers naming)
        attn_key_a2 = f"{prefix}transformer_blocks.0.attn.to_add_out.lora_A.weight"
        if attn_key_a2 in state_dict:
            return _variant_from_hidden_size(state_dict[attn_key_a2].shape[1])

        # Fused QKV+MLP hidden_size (Flux2 diffusers naming)
        fused_key_a = f"{prefix}single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight"
        if fused_key_a in state_dict:
            return _variant_from_hidden_size(state_dict[fused_key_a].shape[1])

    # Check BFL PEFT/LyCORIS format (diffusion_model.* or base_model.model.* prefix with BFL names)
    _bfl_prefixes = ("diffusion_model.", "base_model.model.")
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if not key.startswith(_bfl_prefixes):
            continue

        # BFL PEFT: context embedder (txt_in)
        if "txt_in" in key and key.endswith("lora_A.weight"):
            return _variant_from_context_dim(state_dict[key].shape[1])

        # BFL PEFT: vector embedder (vector_in)
        if "vector_in" in key and key.endswith("lora_A.weight"):
            return _variant_from_vec_dim(state_dict[key].shape[1])

        # BFL PEFT: attention projection
        if key.endswith(".img_attn.proj.lora_A.weight"):
            return _variant_from_hidden_size(state_dict[key].shape[1])

        # BFL LyCORIS: context embedder (txt_in)
        if "txt_in" in key and key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
            in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
            if in_dim is not None:
                return _variant_from_context_dim(in_dim)

        # BFL LyCORIS: vector embedder (vector_in)
        if "vector_in" in key and key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
            in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
            if in_dim is not None:
                return _variant_from_vec_dim(in_dim)

        # BFL LyCORIS: attention projection
        if key.endswith(_BFL_LYCORIS_ATTN_IN_SUFFIXES):
            in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
            if in_dim is not None:
                return _variant_from_hidden_size(in_dim)

    # Check kohya format
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if key.startswith("lora_unet_txt_in.") or key.startswith("lora_unet_context_embedder."):
            if key.endswith("lora_down.weight"):
                return _variant_from_context_dim(state_dict[key].shape[1])
            # Kohya LyCORIS
            elif key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
                in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
                if in_dim is not None:
                    return _variant_from_context_dim(in_dim)
        if key.startswith("lora_unet_vector_in.") or key.startswith("lora_unet_time_text_embed_text_embedder_"):
            if key.endswith("lora_down.weight"):
                return _variant_from_vec_dim(state_dict[key].shape[1])
            # Kohya LyCORIS
            elif key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
                in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
                if in_dim is not None:
                    return _variant_from_vec_dim(in_dim)

    # Kohya format: check transformer block dimensions (hidden_size from img_attn_proj).
    # This handles LoRAs that only target transformer blocks (no txt_in/vector_in/context_embedder).
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if not key.startswith("lora_unet_"):
            continue

        # Check img_attn_proj hidden_size
        if "_img_attn_proj." in key and key.endswith("lora_down.weight"):
            return _variant_from_hidden_size(state_dict[key].shape[1])
        # LyCORIS variant
        elif "_img_attn_proj." in key and key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
            in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
            if in_dim is not None:
                return _variant_from_hidden_size(in_dim)

    # No double block: the hidden size is also the input width of a single block's fused `linear1` and of the shared
    # modulations.
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if not key.startswith("lora_unet_") or not (
            "_single_blocks_" in key and "_linear1." in key or "_stream_modulation_" in key
        ):
            continue
        if key.endswith("lora_down.weight"):
            return _variant_from_hidden_size(state_dict[key].shape[1])
        elif key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
            in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
            if in_dim is not None:
                return _variant_from_hidden_size(in_dim)

    # SimpleTuner's LyCORIS flat keys: the flattened names resolve to the very modules the dotted checks above
    # spell out, so read the same in-dimension off them (#10174). Without this the flat path records no variant,
    # and a Klein 9B file is then offered for Klein 4B, where every layer misses.
    if lycoris_flat_family(state_dict) == "flux2":
        for key in state_dict:
            if not isinstance(key, str) or not key.endswith(_LYCORIS_IN_DIM_SUFFIXES):
                continue
            split = split_lycoris_flat_key(key)
            if split is None:
                continue
            module = resolve_lycoris_flat_module("flux2", split[0])
            if module is None or not module.endswith(_FLUX2_HIDDEN_SIZE_MODULE_TAILS):
                continue
            in_dim = _lycoris_in_dim(state_dict, key.rsplit(".", 1)[0])
            if in_dim is None:
                continue
            # A tail whose input is not the hidden size (the single block's `to_out` takes the fused attention and
            # MLP width) is no evidence either way, so the loop keeps looking rather than settling on it.
            variant = _variant_from_hidden_size(in_dim)
            if variant is not None:
                return variant

    # Layers outside the blocks: their hidden-sized axis.
    for layer, axis, width in _kohya_non_block_widths(state_dict):
        if _KOHYA_NON_BLOCK_HIDDEN_AXIS[layer] == axis:
            return _variant_from_hidden_size(width)

    return None
