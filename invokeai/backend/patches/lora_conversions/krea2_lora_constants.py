"""Krea-2 LoRA prefix constants, kohya key-reconstruction helpers, the LoRA and Control LoRA detectors.

The prefixes namespace LoRA patch keys when applying them to Krea-2 models.

The reconstruction helpers and the detectors live here rather than in ``krea2_lora_conversion_utils`` so that
identifying a file (``lora_families``, and the explicit-base override in ``model_manager.configs.lora``) does not
import the converter.
"""

import re
from collections.abc import Callable
from typing import Any

from invokeai.backend.patches.lora_conversions.kohya_key_utils import (
    INDEX_PLACEHOLDER,
    ParsingTree,
    insert_periods_into_kohya_key,
    kohya_module_path_is_leaf,
)

# Prefix for Krea-2 transformer (Krea2Transformer2DModel) LoRA layers.
KREA2_LORA_TRANSFORMER_PREFIX = "lora_transformer-"

# Prefix for Krea-2 Qwen3-VL text encoder LoRA layers.
KREA2_LORA_QWEN3VL_PREFIX = "lora_qwen3vl-"

# LyCORIS LoKr weight keys: the Kronecker operands ``lokr_w1`` / ``lokr_w2``, each optionally factored further into
# an ``_a``/``_b`` pair, plus the optional Tucker core ``lokr_t2``. Identification (below) and the converter's suffix
# map both derive from this one list so they cannot drift apart.
LOKR_WEIGHT_KEYS = ("lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b", "lokr_t2")


# --- Kohya / LyCORIS (flattened) -> native key mapping ---------------------------------------------------------
# sd-scripts and LyCORIS flatten the module path (``path.replace(".", "_")``) and prefix it with
# ``lora_unet_``, e.g. ``lora_unet_blocks_6_attn_wv.lora_down.weight``. Flattening is lossy — nothing in the key
# records where a '_' used to be a '.' — so we reconstruct the dotted path against the native module vocabulary
# below and accept it only if it lands on a leaf. A key we cannot reconstruct with certainty is left untouched
# rather than rewritten into a plausible-looking key that matches no module.
KREA2_KOHYA_PREFIX = "lora_unet_"

# Native Krea-2 transformer/text-fusion block leaves. Only the Linears are listed: the non-Linear natives
# (``mod.lin``, ``prenorm``/``postnorm``, ``attn.qknorm.*``, ``last.norm``/``last.modulation``) have no Linear
# counterpart in the diffusers layout — ``mod.lin`` for instance is folded into the ``scale_shift_table``
# parameter — so an adapter targeting them cannot be applied, and renaming it anyway would turn "unsupported"
# into a silent no-op.
_NATIVE_KREA2_BLOCK_SUBTREE: ParsingTree = {
    "attn": {"wq": {}, "wk": {}, "wv": {}, "wo": {}, "gate": {}},
    "mlp": {"gate": {}, "up": {}, "down": {}},
}

# Parsing tree for the native (ComfyUI) Krea-2 module layout, i.e. the keys the renames in
# ``krea2_lora_conversion_utils`` understand. Walking it resolves the flattened form's only real ambiguity — ``layerwise_blocks`` / ``refiner_blocks`` are
# the native components that themselves contain an underscore.
_KREA2_NATIVE_KOHYA_PARSING_TREE: ParsingTree = {
    "blocks": {INDEX_PLACEHOLDER: _NATIVE_KREA2_BLOCK_SUBTREE},
    "txtfusion": {
        "layerwise_blocks": {INDEX_PLACEHOLDER: _NATIVE_KREA2_BLOCK_SUBTREE},
        "refiner_blocks": {INDEX_PLACEHOLDER: _NATIVE_KREA2_BLOCK_SUBTREE},
        "projector": {},
    },
    "first": {},
    # Literal indices rather than INDEX_PLACEHOLDER: these are ``nn.Sequential`` stages, and only the
    # positions listed in the converter's ``_NATIVE_KREA2_TOP_LEVEL_RENAMES`` hold a Linear — the rest are
    # activations with no weights. Accepting any index would rewrite e.g. ``lora_unet_tmlp_1`` into ``tmlp.1.*``, which the
    # native pass then does not recognize, leaving a half-converted key instead of the untouched original.
    "tmlp": {"0": {}, "2": {}},
    "tproj": {"1": {}},
    "txtmlp": {"1": {}, "3": {}},
    "last": {"linear": {}},
}


def unflatten_kohya_krea2_module_path(flat_path: str) -> str | None:
    """Reconstruct a dotted native Krea-2 module path from its kohya-flattened form.

    Returns ``None`` when the reconstruction is not a native module path the converter can map, in which case
    the caller must leave the key alone.
    """
    try:
        module_path = insert_periods_into_kohya_key(flat_path, _KREA2_NATIVE_KOHYA_PARSING_TREE)
    except ValueError:
        # Tokens left over: not a native Krea-2 module path.
        return None
    return module_path if kohya_module_path_is_leaf(module_path, _KREA2_NATIVE_KOHYA_PARSING_TREE) else None


def split_kohya_krea2_key(key: str | int) -> tuple[str, str, str] | None:
    """Split a kohya/LyCORIS key into (flattened module path, separator, weight suffix).

    Returns ``None`` for anything not in the kohya layout, including the non-string keys that ``.pt`` /
    ``.ckpt`` sources can carry. The flattened module path runs up to the first '.'; the weight suffix
    (``lora_down.weight``, ``alpha``, ...) follows it. Some writers emit a doubled separator after the
    prefix, hence the ``lstrip``. Every caller splits through here so the converter's per-module gate, the
    rewrite it guards, and identification can never disagree about which module a key belongs to.
    """
    if not isinstance(key, str) or not key.startswith(KREA2_KOHYA_PREFIX):
        return None
    flat_path, dot, weight_suffix = key[len(KREA2_KOHYA_PREFIX) :].lstrip("_").partition(".")
    return flat_path, dot, weight_suffix


def is_kohya_krea2_lora_key(key: str | int) -> bool:
    """True if ``key`` is a kohya-flattened key naming a Krea-2 module the converter can reconstruct.

    The explicit Krea-2 override (``model_manager.configs.lora``) uses this instead of matching ``lora_unet_<module>``
    prefixes. That spelling is not Krea-2's alone: Wan writes ``lora_unet_blocks_<idx>_...`` and Anima
    ``lora_unet_[llm_adapter_]blocks_<idx>_...``, so a prefix match sweeps their kohya LoRAs into the
    explicit Krea-2 override, where they install and then silently no-op at generation time. Reconstructing
    the path against the native Krea-2 module vocabulary rejects them - ``self_attn``, ``cross_attn`` and
    ``mlp_layer0`` are not leaves in it - while still accepting the doubled-separator spelling that the
    converter tolerates but no ``lora_unet_`` prefix spells out.
    """
    split = split_kohya_krea2_key(key)
    return split is not None and unflatten_kohya_krea2_module_path(split[0]) is not None


# --- Krea-2 Control LoRA (https://github.com/Tanmaypatil123/Krea-2-controlnet) ---------------------------------
# Native module names, block LoRAs as ``<module>.A`` (down) / ``<module>.B`` (up), and the input projection
# ``first`` widened to take ``[noisy latent tokens | control latent tokens]``: twice the packed latent width.
KREA2_CONTROL_LORA_INPUT_WIDTH = 2 * 64
KREA2_HIDDEN_SIZE = 6144
KREA2_CONTROL_LORA_PROJECTION_KEYS = ("first.weight", "first.bias")
_KREA2_CONTROL_LORA_BLOCK_KEY = re.compile(
    r"blocks\.[0-9]+\.(?:"
    + "|".join(re.escape(f"{group}.{leaf}") for group, leaves in _NATIVE_KREA2_BLOCK_SUBTREE.items() for leaf in leaves)
    + r")\.[AB]"
)


def is_krea2_control_lora_state_dict(state_dict: dict[str | int, Any]) -> bool:
    """True only for a ``[6144, 128]`` ``first`` projection plus complete A/B pairs on block Linears, nothing else."""
    weight = state_dict.get("first.weight")
    bias = state_dict.get("first.bias")
    if weight is None or bias is None:
        return False
    if tuple(weight.shape) != (KREA2_HIDDEN_SIZE, KREA2_CONTROL_LORA_INPUT_WIDTH) or tuple(bias.shape) != (
        KREA2_HIDDEN_SIZE,
    ):
        return False
    modules: dict[str, set[str]] = {}
    for key in state_dict:
        if key in KREA2_CONTROL_LORA_PROJECTION_KEYS:
            continue
        if not isinstance(key, str) or _KREA2_CONTROL_LORA_BLOCK_KEY.fullmatch(key) is None:
            return False
        modules.setdefault(key[:-2], set()).add(key[-1])
    return bool(modules) and all(halves == {"A", "B"} for halves in modules.values())


def has_krea2_lora_keys(state_dict: dict[str | int, Any]) -> bool:
    """True if the state dict targets Krea-2's distinctive modules.

    Covers both the diffusers naming (``text_fusion`` / ``time_mod_proj``) and the native/ComfyUI naming
    (``txtfusion``, or the gated attention ``attn.wq`` + ``attn.gate`` unique to Krea-2's single-stream
    blocks) so native-format LoRAs are recognized as Krea-2 rather than falling through to another base.
    """
    str_keys = [k for k in state_dict.keys() if isinstance(k, str)]
    if any(("text_fusion" in k or "txtfusion" in k or "time_mod_proj" in k) for k in str_keys):
        return True
    # Native gated attention identifies a transformer-only Krea-2 LoRA that lacks the text-fusion stage.
    return any(".attn.wq." in k for k in str_keys) and any(".attn.gate." in k for k in str_keys)


# Each LoRA weight half must be accompanied by its partner half. An orphaned half installs successfully
# but crashes later during LoRA conversion, so we reject it at identification time.
_LORA_PAIR_PARTNERS = {
    "lora_A.weight": "lora_B.weight",
    "lora_B.weight": "lora_A.weight",
    "lora_down.weight": "lora_up.weight",
    "lora_up.weight": "lora_down.weight",
}


def lora_weight_keys_are_all_paired(
    state_dict: dict[str | int, Any], key_filter: Callable[[str], bool] | None = None
) -> bool:
    """True if *every* lora_A/lora_B/lora_down/lora_up weight (optionally restricted to the keys `key_filter`
    accepts) has its partner half present. Returns True when there are no such weights at all (nothing to
    invalidate)."""
    string_keys = {key for key in state_dict if isinstance(key, str)}
    for key in string_keys:
        if key_filter is not None and not key_filter(key):
            continue
        for suffix, partner_suffix in _LORA_PAIR_PARTNERS.items():
            if key.endswith(suffix):
                if f"{key[: -len(suffix)]}{partner_suffix}" not in string_keys:
                    return False
                break
    return True


def has_complete_lora_pair(state_dict: dict[str | int, Any], key_filter: Callable[[str], bool] | None = None) -> bool:
    """True if at least one complete lora_A/B (or lora_down/up) pair exists, optionally restricted to the
    keys `key_filter` accepts.

    Note this only requires a *complete* pair to exist; it does not by itself reject dangling halves
    elsewhere — callers pair it with :func:`lora_weight_keys_are_all_paired` (over the whole state dict)
    to also reject orphaned halves anywhere.
    """
    string_keys = {key for key in state_dict if isinstance(key, str)}
    for key in string_keys:
        if key_filter is not None and not key_filter(key):
            continue
        for suffix, partner_suffix in _LORA_PAIR_PARTNERS.items():
            if key.endswith(suffix) and f"{key[: -len(suffix)]}{partner_suffix}" in string_keys:
                return True
    return False


# LyCORIS LoKr layers carry Kronecker operands instead of a lora_A/B (or lora_down/up) pair. `LoKRLayer` needs
# both operands, each exactly once: whole (`lokr_w1` / `lokr_w2`) or factored into a complete `_a`/`_b` pair.
# A module missing an operand, holding half a factored pair, or spelling one operand both ways installs fine
# but fails when the layer is built at generation time — the LoKr counterpart of an orphaned lora_A/B half —
# so completeness is checked per module, like the A/B pairing.
_LOKR_WEIGHT_SUFFIXES = tuple(f".{key}" for key in LOKR_WEIGHT_KEYS)


def _lokr_suffixes_by_module(
    state_dict: dict[str | int, Any], key_filter: Callable[[str], bool] | None = None
) -> dict[str, set[str]]:
    """Group the LoKr weight keys (optionally restricted to the keys `key_filter` accepts) by module path."""
    suffixes_by_module: dict[str, set[str]] = {}
    for key in state_dict:
        if not isinstance(key, str) or not key.endswith(_LOKR_WEIGHT_SUFFIXES):
            continue
        if key_filter is not None and not key_filter(key):
            continue
        module_path, _, suffix = key.rpartition(".")
        suffixes_by_module.setdefault(module_path, set()).add(suffix)
    return suffixes_by_module


def _lokr_operand_is_complete(suffixes: set[str], operand: str) -> bool:
    """True if a LoKr operand (`lokr_w1` or `lokr_w2`) is present exactly once: whole, or as a full `_a`/`_b` pair."""
    whole = operand in suffixes
    factored = suffixes & {f"{operand}_a", f"{operand}_b"}
    return (whole and not factored) or (not whole and len(factored) == 2)


def _lokr_module_is_complete(suffixes: set[str]) -> bool:
    return _lokr_operand_is_complete(suffixes, "lokr_w1") and _lokr_operand_is_complete(suffixes, "lokr_w2")


def has_complete_lokr_layer(state_dict: dict[str | int, Any], key_filter: Callable[[str], bool] | None = None) -> bool:
    """True if at least one complete LoKr module exists, optionally restricted to the keys `key_filter` accepts.

    Like :func:`has_complete_lora_pair`, this does not reject incomplete modules elsewhere — callers pair it
    with :func:`lokr_layers_are_all_complete`.
    """
    return any(
        _lokr_module_is_complete(suffixes) for suffixes in _lokr_suffixes_by_module(state_dict, key_filter).values()
    )


def lokr_layers_are_all_complete(state_dict: dict[str | int, Any]) -> bool:
    """True if *every* LoKr module in the state dict is complete. Returns True when there are none."""
    return all(_lokr_module_is_complete(suffixes) for suffixes in _lokr_suffixes_by_module(state_dict).values())


# Dotted layouts the converter understands for an explicit Krea-2 override (a transformer-only or
# text-encoder-only LoRA that lacks the auto-detection text_fusion/time_mod_proj keys still installs under
# an explicit base). The kohya/LyCORIS layout is deliberately absent - see `key_is_supported_krea2_layout`.
_KREA2_SUPPORTED_LORA_PREFIXES = (
    "transformer.transformer_blocks.",
    "transformer_blocks.",
    # The converter also supports the `diffusion_model.` transformer layout
    # (see krea2_lora_conversion_utils.lora_model_from_krea2_state_dict).
    "diffusion_model.transformer_blocks.",
    "diffusion_model.blocks.",
    "diffusion_model.txtfusion.",
    "diffusion_model.first.",
    "diffusion_model.tmlp.",
    "diffusion_model.tproj.",
    "diffusion_model.txtmlp.",
    "diffusion_model.last.linear.",
    "base_model.model.transformer.transformer_blocks.",
    # The fal / Krea trainer's PEFT keys on the native module names.
    "base_model.model.blocks.",
    "base_model.model.txtfusion.",
    "base_model.model.first.",
    "base_model.model.tmlp.",
    "base_model.model.tproj.",
    "base_model.model.txtmlp.",
    "base_model.model.last.linear.",
    "text_encoder.",
    "base_model.model.text_encoder.",
)


def key_is_supported_krea2_layout(key: str) -> bool:
    """True if `key` names a module in a layout the Krea-2 converter can map.

    The dotted layouts are matched by prefix. The kohya/LyCORIS layout is not, because its `lora_unet_`
    spelling is shared: Wan writes `lora_unet_blocks_<idx>_...` and Anima `lora_unet_[llm_adapter_]blocks_
    <idx>_...`, so per-module prefixes such as `lora_unet_blocks_` still sweep those files into the explicit
    Krea-2 override, where they install and then silently no-op at generation time. Asking the converter's
    own un-flattener whether the flattened path reconstructs to a Krea-2 module leaf rejects them, and as a
    bonus accepts the doubled-separator spelling (`lora_unet__blocks_...`) that the converter tolerates but
    no prefix spelled out (review 4888833569, notes 2 and 3).
    """
    return key.startswith(_KREA2_SUPPORTED_LORA_PREFIXES) or is_kohya_krea2_lora_key(key)
