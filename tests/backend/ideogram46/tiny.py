"""Small real diffusers modules for the Ideogram 4.6 tests: the released module tree at a size a CPU test can run."""

import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Ideogram46Transformer2DModel
from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import Ideogram46Pipeline

from invokeai.backend.ideogram4.latent_norm import get_latent_norm

# 13 tapped layers of a hidden size 2.
TAP_HIDDEN = 2
TEXT_DIM = 13 * TAP_HIDDEN

TINY_TRANSFORMER = {
    "in_channels": 128,
    "ref_in_channels": 512,
    "num_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "adaln_dim": 16,
    "llm_features_dim": TEXT_DIM,
    "mrope_section": (4, 2, 2),
}


def tiny_transformer(seed: int = 0) -> Ideogram46Transformer2DModel:
    torch.manual_seed(seed)
    model = Ideogram46Transformer2DModel(**TINY_TRANSFORMER).eval()
    # The released model's modulation and output heads start at values that make a random tiny model's velocity tiny;
    # re-draw every parameter so each step moves the sample and a wrong step shows.
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.2)
    return model


def tiny_vae(seed: int = 0, stats: tuple[torch.Tensor, torch.Tensor] | None = None) -> AutoencoderKLFlux2:
    """The FLUX.2 autoencoder at 16 channels a stage: four blocks (8x), 32 latent channels, as released.

    Its batch-norm statistics are Ideogram's unless `stats` (shift, scale) is given: the released Ideogram 4.6 VAE
    carries them (checked against its weights, max difference 1e-7), the pipeline normalizes with them, and InvokeAI uses
    the constants so a standalone FLUX.2 VAE works too.
    """
    torch.manual_seed(seed)
    vae = AutoencoderKLFlux2(
        block_out_channels=(16, 16, 16, 16),
        layers_per_block=1,
        latent_channels=32,
        norm_num_groups=4,
        sample_size=64,
    ).eval()
    shift, scale = stats if stats is not None else get_latent_norm()
    with torch.no_grad():
        vae.bn.running_mean.copy_(shift)
        vae.bn.running_var.copy_(scale**2 - vae.config.batch_norm_eps)
    return vae


def tiny_pipeline(transformer: Ideogram46Transformer2DModel | None = None, vae: AutoencoderKLFlux2 | None = None):
    pipe = Ideogram46Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=1.0),
        min_image_side=16,
        vae=vae or tiny_vae(),
        text_encoder=None,
        tokenizer=_StubTokenizer(),
        transformer=transformer or tiny_transformer(),
    )
    return pipe


class _StubTokenizer:
    """One token per character: what the pipeline needs of a tokenizer is the ids and their count."""

    def __call__(self, text: str, return_tensors: str, add_special_tokens: bool):
        assert return_tensors == "pt" and add_special_tokens is False
        return {"input_ids": torch.tensor([[ord(c) % 50 for c in text]])}


def stub_hidden_states(_encoder, token_ids: torch.Tensor, attention_mask: torch.Tensor, _pos: torch.Tensor):
    """Stands in for the Qwen3-VL encoder pass: 13 tapped hidden states derived from the token ids."""
    table = torch.randn(50, TAP_HIDDEN * 13, generator=torch.Generator().manual_seed(7))
    stacked = table[token_ids.clamp(min=0)]  # (B, L, 26)
    return list(stacked.view(*token_ids.shape, 13, TAP_HIDDEN).unbind(dim=2))
