"""A tiny Anima transformer, random LoRAs and a LLLite for it, for the region LoRA tests."""

import torch

from invokeai.backend.anima.anima_transformer import AnimaTransformer, LLMAdapter, MiniTrainDIT
from invokeai.backend.anima.control_net_lllite import AnimaControlNetLLLite
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.lora_conversions.anima_lora_constants import ANIMA_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from tests.fixtures.sequence_regional_lora import random_lora

# Without a token axis, or not run by the transformer pass.
_NO_TOKENS = ("adaln_modulation", "t_embedder", "llm_adapter")

HIDDEN = 32
CONTEXT = 16


class _TinyAnima(AnimaTransformer):
    """Anima with an LLM adapter small enough for a test: the released one alone has over 100M parameters."""

    def __init__(self, **kwargs) -> None:
        MiniTrainDIT.__init__(self, **kwargs)
        self.llm_adapter = LLMAdapter(vocab_size=32, dim=CONTEXT, num_layers=1, num_heads=2)


def tiny_anima_transformer(num_blocks: int = 2) -> AnimaTransformer:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformer = _TinyAnima(
            max_img_h=64,
            max_img_w=64,
            model_channels=HIDDEN,
            num_blocks=num_blocks,
            num_heads=2,
            mlp_ratio=2.0,
            crossattn_emb_channels=CONTEXT,
            use_adaln_lora=True,
            adaln_lora_dim=4,
        ).eval()
    apply_custom_layers_to_model(transformer)
    return transformer


def anima_linear_names(transformer: torch.nn.Module, *, all_layers: bool = False) -> list[str]:
    return [
        name
        for name, module in transformer.named_modules()
        if isinstance(module, torch.nn.Linear) and (all_layers or not any(part in name for part in _NO_TOKENS))
    ]


def random_anima_lora(transformer: torch.nn.Module, seed: int, names: list[str] | None = None) -> ModelPatchRaw:
    """A random LoRA on the named linears, by default every one a region can limit."""
    names = anima_linear_names(transformer) if names is None else names
    return random_lora(transformer, ANIMA_LORA_TRANSFORMER_PREFIX, seed, names)


def tiny_lllite(names: list[str]) -> AnimaControlNetLLLite:
    """A LLLite on the named modules of `tiny_anima_transformer`, with weights that change their inputs."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        lllite = AnimaControlNetLLLite(
            [(name, HIDDEN) for name in names], cond_emb_dim=8, mlp_dim=8, cond_dim=8, cond_resblocks=0
        ).eval()
        for module in lllite.lllite_modules:
            torch.nn.init.normal_(module.up.weight, std=0.3)
    return lllite.requires_grad_(False)
