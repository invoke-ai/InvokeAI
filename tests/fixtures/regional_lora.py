"""A tiny SDXL-like UNet and random LoRAs for it, for the region LoRA tests."""

import re

import torch
from diffusers import UNet2DConditionModel

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.dora_layer import DoRALayer
from invokeai.backend.patches.layers.lokr_layer import LoKRLayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

LORA_PREFIX = "lora_unet_"
CROSS_ATTENTION_DIM = 16

# Self- and cross-attention, feed-forward, the transformer projections and the convolutions; no time embeddings.
_IMAGE_LAYERS = re.compile(
    r"(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.0\.proj|ff\.net\.2|attentions\.\d+\.proj_(in|out)"
    r"|resnets\.\d+\.(conv1|conv2|conv_shortcut)|(down|up)samplers\.0\.conv)$"
)


def tiny_sdxl_unet() -> UNet2DConditionModel:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        unet = UNet2DConditionModel(
            block_out_channels=(32, 64),
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            layers_per_block=1,
            cross_attention_dim=CROSS_ATTENTION_DIM,
            attention_head_dim=4,
            use_linear_projection=True,
            norm_num_groups=8,
            addition_embed_type="text_time",
            addition_time_embed_dim=8,
            projection_class_embeddings_input_dim=6 * 8 + 16,
        )
    unet.eval()
    apply_custom_layers_to_model(unet)
    return unet


def _layer(module: torch.nn.Module, kind: str, generator: torch.Generator) -> BaseLayerPatch:
    def random(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator) * 0.2

    out_features, in_features = module.weight.shape[:2]
    if isinstance(module, torch.nn.Conv2d):
        return LoRALayer(
            up=random(out_features, 2, 1, 1),
            mid=None,
            down=random(2, in_features, *module.kernel_size),
            alpha=None,
            bias=None,
        )
    if kind == "dora":
        return DoRALayer(
            up=random(out_features, 2),
            down=random(2, in_features),
            dora_scale=module.weight.detach().norm(dim=1, keepdim=True) * 1.3,
            alpha=None,
            bias=None,
            magnitude_is_out_dim=True,
        )
    if kind == "lokr":
        return LoKRLayer(
            w1=random(2, 2),
            w1_a=None,
            w1_b=None,
            w2=random(out_features // 2, in_features // 2),
            w2_a=None,
            w2_b=None,
            t2=None,
            alpha=None,
            bias=None,
        )
    return LoRALayer(up=random(out_features, 2), mid=None, down=random(2, in_features), alpha=None, bias=None)


def random_lora(unet: torch.nn.Module, seed: int, kind: str = "lora", include: str | None = None) -> ModelPatchRaw:
    """A LoRA with flattened SDXL keys. `kind` is the layer type on the linears; `include` narrows the modules."""
    generator = torch.Generator().manual_seed(seed)
    pattern = re.compile(include) if include else _IMAGE_LAYERS
    layers = {
        LORA_PREFIX + name.replace(".", "_"): _layer(module, kind, generator)
        for name, module in unet.named_modules()
        if pattern.search(name)
    }
    assert layers
    return ModelPatchRaw(layers)
