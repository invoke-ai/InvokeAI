"""A tiny Z-Image transformer and random LoRAs for it, for the region LoRA tests."""

import re

import torch
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.lora_conversions.z_image_lora_constants import Z_IMAGE_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from tests.fixtures.sequence_regional_lora import random_lora

# The time embedding and the modulations.
_TIME_LAYER = re.compile(r"t_embedder|adaLN_modulation")


def tiny_z_image_transformer() -> ZImageTransformer2DModel:
    """The real transformer at toy width, with two main blocks: regional attention masks the first and not the second.

    Every parameter is drawn from N(0, 0.1), the pad tokens included, which start uninitialized.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformer = ZImageTransformer2DModel(
            in_channels=16,
            dim=64,
            n_layers=2,
            n_refiner_layers=1,
            n_heads=2,
            n_kv_heads=2,
            cap_feat_dim=32,
            axes_dims=[8, 12, 12],
            axes_lens=[128, 32, 32],
        ).eval()
        for param in transformer.parameters():
            torch.nn.init.normal_(param, std=0.1)
    apply_custom_layers_to_model(transformer)
    return transformer


def z_image_linear_names(transformer: torch.nn.Module, *, time_layers: bool = False) -> list[str]:
    return [
        name
        for name, module in transformer.named_modules()
        if isinstance(module, torch.nn.Linear) and (time_layers or not _TIME_LAYER.search(name))
    ]


def random_z_image_lora(transformer: torch.nn.Module, seed: int, names: list[str] | None = None) -> ModelPatchRaw:
    """A random LoRA on the named linears, by default all but the time layers."""
    names = z_image_linear_names(transformer) if names is None else names
    return random_lora(transformer, Z_IMAGE_LORA_TRANSFORMER_PREFIX, seed, names)
