"""Z-Image LoRAs onto the diffusers `ZImageTransformer2DModel` and its Qwen3 text encoder; which keys a file may hold is
`z_image_lora_constants`."""

from typing import Dict

import torch

from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict
from invokeai.backend.patches.lora_conversions.flux_bfl_peft_lora_conversion_utils import split_qkv_layer_patch
from invokeai.backend.patches.lora_conversions.lora_key_parse import describe_refusal
from invokeai.backend.patches.lora_conversions.z_image_lora_constants import (
    is_fused_qkv,
    read_z_image_lora_keys,
    split_qkv_keys,
)
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger(__name__)


def lora_model_from_z_image_state_dict(
    state_dict: Dict[str, torch.Tensor], alpha: float | None = None, *, name: str | None = None
) -> ModelPatchRaw:
    """Convert a Z-Image LoRA state dict to a ModelPatchRaw.

    The layers are those `read_z_image_lora_keys` maps: the transformer's, keyed `Z_IMAGE_LORA_TRANSFORMER_PREFIX` +
    its module path, and the Qwen3 text encoder's, keyed `Z_IMAGE_LORA_QWEN3_PREFIX` + its module path. A block's fused
    `attention.qkv` becomes the `to_q`, `to_k` and `to_v` layers: the rows of `lora_up` (and of a per-row DoRA
    magnitude) are cut in thirds, `lora_down` and `alpha` are shared. That is exact for any rank, a block-diagonal
    `lora_up` of rank 3r with alpha 3a (musubi-tuner's conversion) included, where each third scales by a / r.

    Args:
        state_dict: The LoRA state dict
        name: The LoRA's name, put first in the warning about keys left out.
        alpha: The alpha value for LoRA scaling of a layer stored as PEFT's `lora_A`/`lora_B` without an `alpha` of its
            own. A file's `alpha` always wins; every other layer without one uses its rank as alpha.

    Keys that keep the file from applying in full are left out with a warning; the layers that fit are applied.

    Returns:
        A ModelPatchRaw containing the LoRA layers
    """
    keys = read_z_image_lora_keys(state_dict)
    if keys.refused:
        # Identification refuses these files at install, so one reaches here only through a record that predates that
        # check. Applying the layers that fit keeps its generations as they were; the log says what is left out.
        applied = (
            f"Only the {len(keys.layers)} layer(s) that fit are applied."
            if keys.layers
            else "No layer fits, so the LoRA has no effect."
        )
        logger.warning(f"{f'LoRA {name!r}: ' if name else ''}{describe_refusal('Z-Image', keys.refused)} {applied}")

    layers: dict[str, BaseLayerPatch] = {}
    for layer_key, sources in keys.layers.items():
        values = {value_key: state_dict[key] for value_key, key in sources.items()}
        if alpha is not None and "alpha" not in values and sources["lora_down.weight"].endswith(".lora_A.weight"):
            values["alpha"] = torch.tensor(alpha)
        layer = any_lora_layer_from_state_dict(values)
        if is_fused_qkv(layer_key):
            q_key, k_key, v_key = split_qkv_keys(layer_key)
            # The parse admits only low-rank and per-row DoRA layers on qkv, so nothing is left unsplittable and the
            # splitter's unknown-type path cannot be reached.
            layers.update(split_qkv_layer_patch(layer, q_key=q_key, k_key=k_key, v_key=v_key, unsplittable=[]))
        else:
            layers[layer_key] = layer
    return ModelPatchRaw(layers=layers)
