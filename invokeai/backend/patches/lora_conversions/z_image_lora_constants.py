"""Which keys a Z-Image LoRA may hold, shared by its identification and its conversion.

Z-Image LoRAs patch the S3-DiT transformer, and sometimes its Qwen3 text encoder. InvokeAI runs the diffusers
`ZImageTransformer2DModel` and a `Qwen3ForCausalLM`, so a layer applies only where a key names one of their Linears
(`Z_IMAGE_TRANSFORMER_LINEARS`, `Z_IMAGE_QWEN3_LINEARS`). The layouts that do:

- the transformer's diffusers module paths under `diffusion_model.` (ai-toolkit, ComfyUI conversions), `transformer.`
  (diffusers, OneTrainer) or either under PEFT's `base_model.model.`, with `lora_A`/`lora_B` or `lora_down`/`lora_up`,
  an optional per-layer `alpha` and an optional DoRA magnitude;
- Z-Image's original (ComfyUI) module names, which the diffusers transformer renames: `attention.qkv` (the three
  projections fused, cut in rows into `to_q`, `to_k` and `to_v`), `attention.out`, `x_embedder` and `final_layer`;
- kohya's `lora_unet__` and musubi-tuner's `lora_unet_` + the module path with its dots written as underscores, in
  either spelling (`lora_unet__layers_0_attention_to_q`, `lora_unet_layers_0_attention_qkv`);
- the text encoder under `text_encoder.` (or `base_model.model.text_encoder.`), with or without the `model.` its
  module paths start with in `Qwen3ForCausalLM` (`text_encoder.layers.0...` is `text_encoder.model.layers.0...`);
- the transformer's diffusers module paths with no prefix at all (`layers.0.attention.to_q`), which a file carries only
  when it was filed as a Z-Image LoRA by hand: they name no family, so identification does not recognize them.

Every key of a file is a layer of one of these, a key that is known and harmless (`bundle_emb`), or a reason to refuse
the file: applying the rest would make a partial LoRA that passes for a whole one. LoKr/LoHa/diff layers in any
spelling, a fused `attention.qkv` with a `dora_scale` per input column (which does not split by rows), a layer named
both fused and split, and other keys under no prefix are refused.

Every layer is also held to the shape of the weight it updates in the released models, by identification and by the
conversion alike: a layer of another width is refused, not applied in part.

The module imports no patch layers: the model identification imports it, and the layers import the model manager's
loaders, which import the identification.
"""

import re
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from invokeai.backend.patches.lora_conversions.dora_magnitude_keys import DORA_MAGNITUDE_SUFFIX_TO_VALUE_KEY
from invokeai.backend.patches.lora_conversions.lora_key_parse import (
    BUNDLED_EMBEDDING,
    LoRAKeys,
    is_bundled_embedding,
    layer_fits_weight,
    lora_layer_value_sets,
    tensor_shape,
)

# Prefix for Z-Image transformer (S3-DiT architecture) LoRA layers
Z_IMAGE_LORA_TRANSFORMER_PREFIX = "lora_transformer-"

# Prefix for Qwen3 text encoder LoRA layers
Z_IMAGE_LORA_QWEN3_PREFIX = "lora_qwen3-"

# The released transformer (`ZImageTransformer2DModel`, as `model_loaders/z_image.py` builds it): width 3840, 30 layers
# and 2 refiners per stream, a 2560-wide caption embedding, 256 timestep channels, 16 latent channels in 2x2 patches.
_DIM = 3840
_FFN = 10240
_ADALN_IN = 256
_ADALN_OUT = 4 * _DIM
_CAPTION = 2560
_PATCH_IN = 2 * 2 * 16
_TIMESTEP_HIDDEN = 1024
_STACK_DEPTHS = {"layers": 30, "noise_refiner": 2, "context_refiner": 2}


def _block_linears(*, modulated: bool) -> dict[str, tuple[int, int]]:
    linears = {
        **dict.fromkeys(("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0"), (_DIM, _DIM)),
        "feed_forward.w1": (_FFN, _DIM),
        "feed_forward.w3": (_FFN, _DIM),
        "feed_forward.w2": (_DIM, _FFN),
    }
    if modulated:
        linears["adaLN_modulation.0"] = (_ADALN_OUT, _ADALN_IN)
    return linears


# Every Linear of the transformer in diffusers' names, with its weight's (out_features, in_features). The context
# refiner is the one stack without modulation.
Z_IMAGE_TRANSFORMER_LINEARS: dict[str, tuple[int, int]] = {
    **{
        f"{stack}.{index}.{leaf}": shape
        for stack, depth in _STACK_DEPTHS.items()
        for index in range(depth)
        for leaf, shape in _block_linears(modulated=stack != "context_refiner").items()
    },
    "all_x_embedder.2-1": (_DIM, _PATCH_IN),
    "all_final_layer.2-1.linear": (_PATCH_IN, _DIM),
    "all_final_layer.2-1.adaLN_modulation.1": (_DIM, _ADALN_IN),
    "t_embedder.mlp.0": (_TIMESTEP_HIDDEN, _ADALN_IN),
    "t_embedder.mlp.2": (_ADALN_IN, _TIMESTEP_HIDDEN),
    "cap_embedder.1": (_DIM, _CAPTION),
}

# The text encoder, Qwen3-4B (`Qwen3ForCausalLM`, whose layers sit under `model.`): 36 layers, 2560 wide, 32 query and
# 8 key/value heads of 128, and a 9728-wide gated MLP.
_QWEN3_HIDDEN = 2560
_QWEN3_HEADS = 32 * 128
_QWEN3_KV = 8 * 128
_QWEN3_MLP = 9728
Z_IMAGE_QWEN3_LINEARS: dict[str, tuple[int, int]] = {
    f"model.layers.{index}.{leaf}": shape
    for index in range(36)
    for leaf, shape in {
        "self_attn.q_proj": (_QWEN3_HEADS, _QWEN3_HIDDEN),
        "self_attn.k_proj": (_QWEN3_KV, _QWEN3_HIDDEN),
        "self_attn.v_proj": (_QWEN3_KV, _QWEN3_HIDDEN),
        "self_attn.o_proj": (_QWEN3_HIDDEN, _QWEN3_HEADS),
        "mlp.gate_proj": (_QWEN3_MLP, _QWEN3_HIDDEN),
        "mlp.up_proj": (_QWEN3_MLP, _QWEN3_HIDDEN),
        "mlp.down_proj": (_QWEN3_HIDDEN, _QWEN3_MLP),
    }.items()
}

# Longest first, so `base_model.model.transformer.` is not read as part of a module name.
_TRANSFORMER_PREFIXES = (
    "base_model.model.transformer.diffusion_model.",
    "base_model.model.transformer.",
    "transformer.diffusion_model.",
    "transformer.",
    "diffusion_model.",
)
_TEXT_ENCODER_PREFIXES = ("base_model.model.text_encoder.", "text_encoder.")
# kohya's `lora_unet__` and musubi-tuner's `lora_unet_`, longest first.
_KOHYA_PREFIXES = ("lora_unet__", "lora_unet_")


def _original_name(module: str) -> str:
    """The name Z-Image's original (ComfyUI) checkpoint gives a module of the diffusers transformer
    (`_convert_z_image_gguf_to_diffusers` in `model_loaders/z_image.py` is the way back)."""
    return (
        module.replace(".attention.to_out.0", ".attention.out")
        .replace("all_x_embedder.2-1", "x_embedder")
        .replace("all_final_layer.2-1.", "final_layer.")
    )


# A block's attention fused as the original checkpoint holds it: `layers.0.attention.qkv` and the Linears it is cut
# into, in rows of the same width each.
_FUSED_QKV: dict[str, tuple[str, str, str]] = {
    f"{block}.attention.qkv": (f"{block}.attention.to_q", f"{block}.attention.to_k", f"{block}.attention.to_v")
    for stack, depth in _STACK_DEPTHS.items()
    for block in (f"{stack}.{index}" for index in range(depth))
}

# Every module name a LoRA may use, dotted, and the table entry or fused module it is.
_SPELLINGS: dict[str, str] = {
    **{module: module for module in (*Z_IMAGE_TRANSFORMER_LINEARS, *_FUSED_QKV)},
    **{_original_name(module): module for module in Z_IMAGE_TRANSFORMER_LINEARS if _original_name(module) != module},
}
# The same in kohya's names: the dots written as underscores.
_KOHYA_SPELLINGS = {spelling.replace(".", "_"): module for spelling, module in _SPELLINGS.items()}
_STACKS = "|".join(_STACK_DEPTHS)

# Each recognized parameter name and the value key the layer classes read. DoRA magnitudes come in two orientations
# (see `DoRALayer`): LyCORIS's `dora_scale` may index either axis, PEFT's and ai-toolkit's the output dim.
_PARAM_VALUE_KEYS = {
    "lora_A.weight": "lora_down.weight",
    "lora_B.weight": "lora_up.weight",
    "lora_down.weight": "lora_down.weight",
    "lora_up.weight": "lora_up.weight",
    "alpha": "alpha",
    **{suffix.removeprefix("."): value_key for suffix, value_key in DORA_MAGNITUDE_SUFFIX_TO_VALUE_KEY.items()},
}
# Other adapter kinds' parameters in dotted names, which the layer classes read but Z-Image's conversion does not map.
_OTHER_KIND_SUFFIXES = tuple(
    f".{param}"
    for param in (
        "diff",
        *("lokr_w1", "lokr_w2", "lokr_w1_a", "lokr_w1_b", "lokr_w2_a", "lokr_w2_b", "lokr_t2"),
        *("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b", "hada_t1", "hada_t2"),
    )
)

# Low-rank layers only, with an optional alpha and an optional DoRA magnitude.
_LAYERS = frozenset(layer for layer in lora_layer_value_sets() if "lora_down.weight" in layer)

# Where a file names the S3-DiT's stacks: what makes a state dict Z-Image's. The names alone, no shapes, and only the
# transformer's: Qwen3-4B is FLUX.2 Klein 4B's text encoder too, so a text-encoder-only file is not Z-Image's.
_STACK_PREFIXES = tuple(f"{prefix}{stack}." for prefix in _TRANSFORMER_PREFIXES for stack in _STACK_DEPTHS)
_KOHYA_STACK = re.compile(rf"lora_unet__?(?:{_STACKS})_\d+_")


def names_z_image_module(keys: Iterable[str | int]) -> bool:
    """Whether a key names one of Z-Image's transformer stacks (`layers`, `context_refiner`, `noise_refiner`) under a
    prefix its LoRAs use, or in kohya's or musubi-tuner's spelling.

    Says which family a file belongs to, not whether it applies: `read_z_image_lora_keys` decides that.
    """
    return any(isinstance(key, str) and (key.startswith(_STACK_PREFIXES) or _KOHYA_STACK.match(key)) for key in keys)


# Why a key keeps a file from applying in full. Shown in the install queue, so plain text.
NOT_A_LORA_PARAMETER = (
    "are not LoRA parameters InvokeAI applies (a full weight, a bias or norm weight, or another adapter kind)"
)
OTHER_LAYER_KIND = (
    "belong to LoKr, LoHa or full-diff layers, which InvokeAI does not convert for Z-Image (it applies low-rank "
    "layers, with an optional alpha or DoRA magnitude)"
)
NO_Z_IMAGE_LINEAR = (
    "name no Linear layer of Z-Image's transformer or its Qwen3 text encoder (another model's, a norm's, "
    "or a block they do not have)"
)
NO_KNOWN_PREFIX = (
    "are not under a prefix Z-Image LoRAs use (diffusion_model., transformer., text_encoder., lora_unet_) and do not "
    "name a module of the diffusers transformer"
)
NAMED_TWICE = (
    "name one layer more than once (under two prefixes or spellings, as both lora_A/B and lora_down/up, or as both "
    "the fused attention.qkv and attention.to_q/to_k/to_v)"
)
NOT_ONE_LAYER = "do not make exactly one complete layer (half a pair, a lone alpha or magnitude, two kinds at once)"
WRONG_SHAPE = "do not update a weight of the shape the Z-Image layer they name has"
FUSED_COLUMN_MAGNITUDE = (
    "give the fused attention.qkv a DoRA dora_scale with one entry per input column, which does not split into the "
    "query, key and value layers (one per output row, as (11520, 1) or (11520,), does)"
)


def _split_param(key: str) -> tuple[str, str] | None:
    """`(layer name, value key)` of a key with a recognized LoRA parameter name."""
    for param, value_key in _PARAM_VALUE_KEYS.items():
        if key.endswith("." + param):
            return key[: -len(param) - 1], value_key
    return None


def _without_prefix(name: str, prefixes: tuple[str, ...]) -> str | None:
    return next((name[len(prefix) :] for prefix in prefixes if name.startswith(prefix)), None)


class _Target(NamedTuple):
    layer_key: str
    # The patch keys of the Linears the layer updates: its own, or for the fused attention.qkv the three it is cut into.
    updates: tuple[str, ...]
    shape: tuple[int, int]


def _target(name: str) -> _Target | str:
    """The patch layer a layer name addresses, or why it addresses none."""
    if (module := _without_prefix(name, _TEXT_ENCODER_PREFIXES)) is not None:
        module = module if module.startswith("model.") else f"model.{module}"
        if (shape := Z_IMAGE_QWEN3_LINEARS.get(module)) is not None:
            layer_key = f"{Z_IMAGE_LORA_QWEN3_PREFIX}{module}"
            return _Target(layer_key, (layer_key,), shape)
        return NO_Z_IMAGE_LINEAR
    if (module := _without_prefix(name, _TRANSFORMER_PREFIXES)) is not None:
        module = _SPELLINGS.get(module)
    elif (flat := _without_prefix(name, _KOHYA_PREFIXES)) is not None:
        module = _KOHYA_SPELLINGS.get(flat)
    elif name in Z_IMAGE_TRANSFORMER_LINEARS:
        module = name
    else:
        return NO_KNOWN_PREFIX
    if module is None:
        return NO_Z_IMAGE_LINEAR
    layer_key = f"{Z_IMAGE_LORA_TRANSFORMER_PREFIX}{module}"
    if module in _FUSED_QKV:
        rows, columns = Z_IMAGE_TRANSFORMER_LINEARS[_FUSED_QKV[module][0]]
        return _Target(layer_key, split_qkv_keys(layer_key), (3 * rows, columns))
    return _Target(layer_key, (layer_key,), Z_IMAGE_TRANSFORMER_LINEARS[module])


def is_fused_qkv(layer_key: str) -> bool:
    """Whether a patch layer key from `LoRAKeys.layers` is a block's fused `attention.qkv`, which the conversion cuts
    into the three Linears of `split_qkv_keys`."""
    return layer_key.removeprefix(Z_IMAGE_LORA_TRANSFORMER_PREFIX) in _FUSED_QKV


def split_qkv_keys(layer_key: str) -> tuple[str, str, str]:
    """The patch keys of the `to_q`, `to_k` and `to_v` Linears a fused `attention.qkv` layer updates."""
    q, k, v = _FUSED_QKV[layer_key.removeprefix(Z_IMAGE_LORA_TRANSFORMER_PREFIX)]
    return (
        f"{Z_IMAGE_LORA_TRANSFORMER_PREFIX}{q}",
        f"{Z_IMAGE_LORA_TRANSFORMER_PREFIX}{k}",
        f"{Z_IMAGE_LORA_TRANSFORMER_PREFIX}{v}",
    )


def _fits(tensors: Mapping[str, Any], shape: tuple[int, int], fused: bool) -> bool:
    """Whether a layer's values update a weight of this shape. On a fused qkv a `dora_scale` per output row fits as
    `(out, 1)` or 1-D `(out,)`: on that non-square weight `DoRALayer` reads the 1-D one per row, and the split hands its
    thirds on as per-row magnitudes."""
    if fused and tensor_shape(tensors.get("dora_scale")) == (shape[0],):
        tensors = {**tensors, "dora_scale": tensors["dora_scale"].reshape(-1, 1)}
    return layer_fits_weight(tensors, shape, fused=fused)


def read_z_image_lora_keys(state_dict: Mapping[str | int, Any]) -> LoRAKeys:
    """Sort a Z-Image LoRA's keys into layers, ignored keys and the keys that keep it from applying in full.

    A key is refused when it is no LoRA parameter or belongs to another adapter kind, names a module this transformer
    and text encoder have no Linear for, sits under no prefix Z-Image LoRAs use and names no module of the transformer,
    names its layer as another key does under another prefix or spelling (a block's attention as both `qkv` and `to_q`
    too), or belongs to a layer that is not exactly one complete low-rank layer with an optional alpha and DoRA
    magnitude, or whose update, DoRA magnitude or alpha does not fit the weight of the Linear it names (a refused layer
    is not a mapped one). A fused `attention.qkv` is one layer of 3 x 3840 rows, cut into its three Linears by the
    conversion.
    """
    refused: dict[str, str] = {}
    ignored: dict[str, str] = {}
    modules: dict[str, dict[str, list[str]]] = {}
    # The names each layer is reached by: one layer under two prefixes or spellings is refused.
    names: dict[str, set[str]] = {}
    targets: dict[str, _Target] = {}
    # The layers with a LoKr, LoHa or full-diff parameter.
    other_kind: set[str] = set()
    for key in state_dict:
        if is_bundled_embedding(key):
            ignored[str(key)] = BUNDLED_EMBEDDING
            continue
        if not isinstance(key, str):
            refused[str(key)] = NOT_A_LORA_PARAMETER
            continue
        split = _split_param(key)
        if split is None:
            if suffix := next((s for s in _OTHER_KIND_SUFFIXES if key.endswith(s)), None):
                refused[key] = OTHER_LAYER_KIND
                # The rest of that layer (its alpha) is refused for the same reason.
                if isinstance(target := _target(key.removesuffix(suffix)), _Target):
                    other_kind.add(target.layer_key)
            else:
                refused[key] = NOT_A_LORA_PARAMETER
            continue
        name, value_key = split
        target = _target(name)
        if isinstance(target, str):
            refused[key] = target
            continue
        targets[target.layer_key] = target
        modules.setdefault(target.layer_key, {}).setdefault(value_key, []).append(key)
        names.setdefault(target.layer_key, set()).add(name)

    # Two layers that update one Linear: a block's fused attention.qkv and its attention.to_q, say.
    updated_by: dict[str, set[str]] = {}
    for layer_key, target in targets.items():
        for update in target.updates:
            updated_by.setdefault(update, set()).add(layer_key)
    overlapping = {layer_key for layer_keys in updated_by.values() if len(layer_keys) > 1 for layer_key in layer_keys}

    layers: dict[str, dict[str, str]] = {}
    for layer_key, values in modules.items():
        sources = [key for spellings in values.values() for key in spellings]
        tensors = {value_key: state_dict[spellings[0]] for value_key, spellings in values.items()}
        shape = targets[layer_key].shape
        fused = is_fused_qkv(layer_key)
        if layer_key in other_kind:
            refused.update(dict.fromkeys(sources, OTHER_LAYER_KIND))
        elif len(names[layer_key]) > 1 or layer_key in overlapping or any(len(s) > 1 for s in values.values()):
            refused.update(dict.fromkeys(sources, NAMED_TWICE))
        elif frozenset(values) not in _LAYERS:
            refused.update(dict.fromkeys(sources, NOT_ONE_LAYER))
        elif not _fits(tensors, shape, fused):
            # A dora_scale per input column fits the whole weight but cannot be cut into rows.
            column_magnitude = fused and layer_fits_weight(tensors, shape)
            refused.update(dict.fromkeys(sources, FUSED_COLUMN_MAGNITUDE if column_magnitude else WRONG_SHAPE))
        else:
            layers[layer_key] = {value_key: spellings[0] for value_key, spellings in values.items()}
    return LoRAKeys(layers=layers, refused=refused, ignored=ignored)
