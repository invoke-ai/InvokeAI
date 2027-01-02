"""A tiny Krea-2 transformer and random LoRAs for it, for the region LoRA tests."""

import re

import torch
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.lora_conversions.krea2_lora_constants import KREA2_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from tests.fixtures.sequence_regional_lora import random_lora

_TIME_LAYER = re.compile(r"^(time_embed|time_mod_proj)")


def tiny_krea2_transformer() -> Krea2Transformer2DModel:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformer = Krea2Transformer2DModel(
            in_channels=64,
            num_layers=2,
            attention_head_dim=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=16,
            timestep_embed_dim=8,
            text_hidden_dim=8,
            num_text_layers=12,
            text_num_attention_heads=2,
            text_num_key_value_heads=2,
            text_intermediate_size=16,
            num_layerwise_text_blocks=1,
            num_refiner_text_blocks=1,
            axes_dims_rope=(2, 2, 4),
        ).eval()
    apply_custom_layers_to_model(transformer)
    return transformer


def krea2_linear_names(transformer: torch.nn.Module, *, time_layers: bool = False) -> list[str]:
    return [
        name
        for name, module in transformer.named_modules()
        if isinstance(module, torch.nn.Linear) and (time_layers or not _TIME_LAYER.search(name))
    ]


def random_krea2_lora(transformer: torch.nn.Module, seed: int, names: list[str] | None = None) -> ModelPatchRaw:
    """A random LoRA on the named linears, by default all but the time layers."""
    names = krea2_linear_names(transformer) if names is None else names
    return random_lora(transformer, KREA2_LORA_TRANSFORMER_PREFIX, seed, names)
