"""Convert an Ideogram 4.6 LoRA into a ``ModelPatchRaw`` for diffusers' ``Ideogram46Transformer2DModel``.

That transformer keeps ``attention.to_q`` / ``to_k`` / ``to_v`` / ``to_out.0`` apart. A split file (diffusers'
training script) converts one-to-one. An ai-toolkit file trains the fused ``attention.qkv``: a low-rank pair there is
exact as three pairs that share ``down`` and take a third of ``up``'s rows each, and ``attention.o`` becomes
``attention.to_out.0``.
"""

from collections.abc import Mapping
from typing import Dict

import torch

from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict
from invokeai.backend.patches.lora_conversions.ideogram4_lora_constants import (
    group_ideogram4_lora_layers,
    strip_ideogram4_prefix,
)
from invokeai.backend.patches.lora_conversions.ideogram46_lora_constants import (
    IDEOGRAM46_LORA_TRANSFORMER_PREFIX,
    ideogram46_lora_refusal,
)
from invokeai.backend.patches.lora_conversions.peft_adapter_utils import peft_scale
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

_PROJECTIONS = ("to_q", "to_k", "to_v")


def lora_model_from_ideogram46_state_dict(
    state_dict: Dict[str, torch.Tensor], metadata: Mapping[str, str] | None = None
) -> ModelPatchRaw:
    """Convert an Ideogram 4.6 LoRA state dict into a ``ModelPatchRaw`` over the diffusers transformer's modules.

    A low-rank layer's ``alpha`` in the file sets its scale. One without takes the scale PEFT gives it where the header
    holds diffusers' PEFT config (``lora_adapter_metadata``, via ``peft_scale``: diffusers' trainer writes ``lora_alpha``
    there, not as tensors), and 1 otherwise (its alpha is its rank), as ComfyUI applies it.
    """
    refusal = ideogram46_lora_refusal(state_dict)
    if refusal is not None:
        raise ValueError(f"Ideogram 4.6 LoRA cannot be applied: {refusal}")

    scale = peft_scale(metadata, family="Ideogram 4.6")
    layers: dict[str, BaseLayerPatch] = {}
    for layer_path, values in group_ideogram4_lora_layers(state_dict).items():
        path = strip_ideogram4_prefix(layer_path)
        values = _normalize_lora_param_names(values)
        if scale is not None and "alpha" not in values and "lora_down.weight" in values:
            # The layer classes scale by alpha / rank.
            values["alpha"] = torch.tensor(scale * values["lora_down.weight"].shape[0])
        if path.endswith(".attention.qkv"):
            head = path.removesuffix(".qkv")
            for name, part in zip(_PROJECTIONS, _split_fused_low_rank(values), strict=True):
                layers[f"{IDEOGRAM46_LORA_TRANSFORMER_PREFIX}{head}.{name}"] = any_lora_layer_from_state_dict(part)
            continue
        if path.endswith(".attention.o"):
            path = path.removesuffix(".o") + ".to_out.0"
        layers[f"{IDEOGRAM46_LORA_TRANSFORMER_PREFIX}{path}"] = any_lora_layer_from_state_dict(values)
    return ModelPatchRaw(layers=layers)


def _split_fused_low_rank(values: dict[str, torch.Tensor]) -> list[dict[str, torch.Tensor]]:
    """The three per-projection layers a fused low-rank ``qkv`` layer equals: shared ``down``, a third of ``up`` each."""
    up = values["lora_up.weight"]
    if up.shape[0] % 3:
        raise ValueError(
            f"fused attention.qkv LoRA has {up.shape[0]} output rows, which is not three equal projections"
        )
    rows = up.shape[0] // 3
    parts = []
    for i in range(3):
        part = {k: v for k, v in values.items() if k != "lora_up.weight"}
        part["lora_up.weight"] = up[i * rows : (i + 1) * rows]
        parts.append(part)
    return parts


def _normalize_lora_param_names(values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map PEFT ``lora_A``/``lora_B`` onto the ``lora_down``/``lora_up`` names the layer factory reads."""
    if "lora_A.weight" not in values:
        return values
    normalized = {k: v for k, v in values.items() if k not in ("lora_A.weight", "lora_B.weight")}
    normalized["lora_down.weight"] = values["lora_A.weight"]
    normalized["lora_up.weight"] = values["lora_B.weight"]
    return normalized
