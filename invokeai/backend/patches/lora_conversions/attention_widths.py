"""The input widths a LoRA's attention layers state, which tell transformers that share layer names apart."""

import re
from typing import Any

# A block's own attention projections, dotted or Kohya-flattened. Anchored to the block: LTX-2's
# `audio_to_video_attn.to_q` is as wide and would match the bare `attn.to_q`.
_BLOCK_ATTENTION_PROJECTION = re.compile(r"transformer_blocks[._]\d+[._]attn[._]to_(?:[qkv]|out[._]0)[._]")
_LOKR_FACTOR = re.compile(r"\.(lokr_w[12])(?:_b)?$")


# The parameters that carry a layer's input width as their second dimension: the input-side matrix of a low-rank
# (or DoRA) layer, either of LoHA's, and a full diff, which is the whole weight update.
_INPUT_WIDTH_PARAMS = (".lora_A.weight", ".lora_down.weight", ".hada_w1_b", ".hada_w2_b", ".diff")


def attention_in_features(
    state_dict: dict[str | int, Any], projection: re.Pattern[str] = _BLOCK_ATTENTION_PROJECTION
) -> tuple[dict[str, int], dict[str, int]]:
    """The input width of each attention projection a LoRA targets (those whose key `projection` finds), by layer
    path: the widths its layers state directly, and those of its LoKR layers.

    A low-rank, LoHA or full layer carries the width on one of its matrices; a LoKR weight is the Kronecker product
    of two factors, so its input width is the product of theirs (each given whole, or as the second matrix of a
    pair). A layer that carries no width (a lone DoRA magnitude, half a pair) is absent.
    """
    direct: dict[str, int] = {}
    lokr: dict[str, dict[str, int]] = {}
    for key, value in state_dict.items():
        if not isinstance(key, str) or projection.search(key) is None:
            continue
        shape = getattr(value, "shape", ())
        if len(shape) != 2:
            continue
        if suffix := next((s for s in _INPUT_WIDTH_PARAMS if key.endswith(s)), None):
            direct[key[: -len(suffix)]] = shape[1]
        elif factor := _LOKR_FACTOR.search(key):
            lokr.setdefault(key[: factor.start()], {})[factor.group(1)] = shape[1]
    factored = {layer: f["lokr_w1"] * f["lokr_w2"] for layer, f in lokr.items() if len(f) == 2}
    return direct, factored
