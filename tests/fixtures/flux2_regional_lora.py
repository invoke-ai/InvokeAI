"""A tiny FLUX.2 transformer for the region LoRA tests."""

import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)


def tiny_flux2() -> Flux2Transformer2DModel:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformer = Flux2Transformer2DModel(
            in_channels=128,
            num_layers=2,
            num_single_layers=2,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            timestep_guidance_channels=8,
            axes_dims_rope=(2, 2, 2, 2),
            guidance_embeds=False,
        ).eval()
    apply_custom_layers_to_model(transformer)
    return transformer
