"""A tiny FLUX.1 transformer for the region LoRA tests."""

import torch

from invokeai.backend.flux.model import Flux, FluxParams
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)


def tiny_flux() -> Flux:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformer = Flux(
            FluxParams(
                in_channels=64,
                vec_in_dim=8,
                context_in_dim=8,
                hidden_size=16,
                mlp_ratio=2.0,
                num_heads=2,
                depth=2,
                depth_single_blocks=2,
                axes_dim=[2, 2, 4],
                theta=10_000,
                qkv_bias=True,
                guidance_embed=False,
            )
        ).eval()
    apply_custom_layers_to_model(transformer)
    return transformer
