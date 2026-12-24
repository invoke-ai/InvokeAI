"""The captured Ideogram 4.6 header layouts as state dicts a conversion can run over.

Real extents are billions of elements, so each tensor is on the meta device -- the keys, shapes and dtypes of the
released files, and nothing else. The one exception is the nf4 `quant_state` blob, which the qkv split reads: it is
rebuilt as the JSON bitsandbytes writes, from the module's shape.
"""

import json
import re
from typing import Any

import torch
from diffusers import Ideogram46Transformer2DModel

from tests.backend.model_manager.load.state_dicts import (
    ideogram46_bf16_shard1_keys,
    ideogram46_bf16_shard2_keys,
    ideogram46_comfy_bf16_keys,
    ideogram46_comfy_int8_convrot_keys,
    ideogram46_fp8_shard1_keys,
    ideogram46_fp8_shard2_keys,
    ideogram46_nf4_shard1_keys,
    ideogram46_nf4_shard2_keys,
)

DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "I8": torch.int8,
    "F8_E4M3": torch.float8_e4m3fn,
    "I64": torch.int64,
}
HIDDEN = 4608

COMFY_BF16 = [ideogram46_comfy_bf16_keys]
COMFY_INT8 = [ideogram46_comfy_int8_convrot_keys]
BF16_FOLDER = [ideogram46_bf16_shard1_keys, ideogram46_bf16_shard2_keys]
NF4_FOLDER = [ideogram46_nf4_shard1_keys, ideogram46_nf4_shard2_keys]
FP8_FOLDER = [ideogram46_fp8_shard1_keys, ideogram46_fp8_shard2_keys]


def released_model() -> Ideogram46Transformer2DModel:
    """The released geometry (diffusers' defaults, which the bf16 folder's config equals) on the meta device."""
    with torch.device("meta"):
        return Ideogram46Transformer2DModel()


def _nf4_blob(shape: list[int]) -> torch.Tensor:
    state = {"quant_type": "nf4", "blocksize": 64, "dtype": "bfloat16", "shape": shape}
    return torch.tensor(list(json.dumps(state).encode("utf-8")), dtype=torch.uint8)


def _fused_shape(module: str) -> list[int]:
    """The weight shape an nf4 blob has to name, for the original layout's modules."""
    if module.endswith(".attention.qkv"):
        return [3 * HIDDEN, HIDDEN]
    if module.endswith(".attention.o"):
        return [HIDDEN, HIDDEN]
    return list(released_model().get_submodule(module).weight.shape)


def state_dict_of(fixtures: list) -> dict[str, torch.Tensor]:
    """The merged shards as meta tensors (real ones where a split has to read the bytes)."""
    state_dict: dict[str, torch.Tensor] = {}
    for fixture in fixtures:
        for key, (shape, dtype) in fixture.state_dict_keys.items():
            if key.endswith(".quant_state.bitsandbytes__nf4"):
                module = key.removesuffix(".weight.quant_state.bitsandbytes__nf4")
                state_dict[key] = _nf4_blob(_fused_shape(module))
            else:
                state_dict[key] = torch.empty(shape, dtype=DTYPES[dtype], device="meta")
    return state_dict


def block_indices(keys: Any) -> set[int]:
    return {int(m[1]) for key in keys if (m := re.match(r"layers\.(\d+)\.", key))}


def model_keys_for(blocks: set[int]) -> set[str]:
    """The released model's parameter names, restricted to the blocks a subset fixture captured."""
    return {
        key
        for key in released_model().state_dict()
        if not key.startswith("layers.") or int(key.split(".")[1]) in blocks
    }
