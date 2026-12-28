"""Fixed-seed outputs of the diffusers MiniMax H3 models, so an upgrade cannot change what a seed renders unnoticed.

The numbers were taken from the copies InvokeAI carried before diffusers shipped these classes. If one moves beyond the
tolerance, existing seeds render differently: find out why before updating it.
"""

import math

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Transformer3DModel
from PIL import Image

from invokeai.backend.minimax_h3.denoise import denoise
from invokeai.backend.minimax_h3.reference_conditioning import (
    encode_reference_audio,
    encode_reference_image,
    encode_reference_video,
)
from invokeai.backend.minimax_h3.sampling import build_denoise_state

CPU = torch.device("cpu")
# In units of the output's rms. Conditioning rows are rounded to fp16, which lands differently for a few values per platform.
TOLERANCE = 1e-4


def _assert_reference(x: torch.Tensor, expected: float) -> None:
    """Compare a fixed random projection of `x`: any change in value, sign or position moves it."""
    flat = x.flatten().double()
    weights = torch.randn(flat.numel(), dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    projection = math.fsum((flat * weights).tolist()) / math.sqrt(flat.numel())
    assert projection == pytest.approx(expected, abs=TOLERANCE * flat.square().mean().sqrt().item())


@pytest.fixture(scope="module")
def video_vae() -> AutoencoderKLMiniMaxH3:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        vae = AutoencoderKLMiniMaxH3(
            latent_channels=24,
            block_out_channels=(8,) * 6,
            norm_num_groups=4,
            layers_per_block=1,
            decoder_num_layers=2,
            decoder_num_attention_heads=2,
            decoder_attention_head_dim=16,
            latents_mean=tuple(0.05 * i for i in range(24)),
            latents_std=tuple(0.5 + 0.05 * i for i in range(24)),
        ).eval()
        # The decoder starts with its residual branches gated off and its register tokens at zero.
        with torch.no_grad():
            for parameter in vae.decoder.parameters():
                if not parameter.any():
                    parameter.normal_()
    return vae


@pytest.fixture(scope="module")
def audio_vae() -> AutoencoderKLMiniMaxH3Audio:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        return AutoencoderKLMiniMaxH3Audio(
            encoder_dim=2,
            latent_dim=64,
            num_attention_heads=2,
            decoder_dim=128,
            latents_mean=[0.01 * i for i in range(32)],
            latents_std=[0.5 + 0.05 * i for i in range(32)],
        ).eval()


def test_an_image_larger_than_a_tile_encodes_to_the_same_rows(video_vae: AutoencoderKLMiniMaxH3) -> None:
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (320, 384, 3), dtype=np.uint8))

    rows, shape = encode_reference_image(video_vae, image, CPU)

    assert shape == (1, 20, 24)
    _assert_reference(rows, 0.6730197870004914)


def test_a_video_encodes_to_the_same_rows(video_vae: AutoencoderKLMiniMaxH3) -> None:
    frames = np.random.default_rng(0).integers(0, 256, (22, 64, 64, 3), dtype=np.uint8)

    rows, shape = encode_reference_video(video_vae, frames, CPU)

    assert shape == (7, 4, 4)
    _assert_reference(rows, -1.6819556121343477)


def test_video_latents_decode_to_the_same_frames(video_vae: AutoencoderKLMiniMaxH3) -> None:
    # Two temporal chunks and more than one tile, so both cross-fades are in the result.
    latents = torch.randn(1, 24, 12, 18, 2, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        decoded = video_vae.decode(latents, return_dict=False)[0]

    assert decoded.shape == (1, 3, 39, 288, 32)
    _assert_reference(decoded, -0.14924500757861534)


def test_audio_encodes_and_decodes_to_the_same_values(audio_vae: AutoencoderKLMiniMaxH3Audio) -> None:
    generator = torch.Generator().manual_seed(0)
    waveform = torch.rand(2, 8000, generator=generator) - 0.5
    latents = torch.randn(2, 32, 10, generator=generator)

    rows = encode_reference_audio(audio_vae, waveform, CPU)
    with torch.no_grad():
        decoded = audio_vae.decode(latents, return_dict=False)[0]

    assert rows.shape == (20, 32)
    _assert_reference(rows, 0.3402877042888169)
    assert decoded.shape[-1] == 8000
    _assert_reference(decoded, -0.28703362966969587)


def test_a_denoise_with_a_keyframe_ends_on_the_same_latents() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        transformer = MiniMaxH3Transformer3DModel(
            num_attention_heads=2,
            attention_head_dim=16,
            hidden_size=32,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=64,
            in_channels=24,
            audio_in_channels=32,
            patch_size=(1, 2, 2),
            text_dim=8,
            freq_dim=16,
            time_embed_hidden_dim=32,
            time_embed_dim=16,
            rope_freq_dim=2,
        ).eval()
    generator = torch.Generator().manual_seed(1)
    state = build_denoise_state(
        text_token_tags=torch.tensor([1, 1, 0]),
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=8,
        num_inference_steps=5,
        seed=42,
        device=CPU,
        keyframe_anchors=("first",),
        clean_condition_rows=torch.randn(4, 96, generator=generator),
    )

    video, audio = denoise(transformer, state, torch.randn(1, 3, 8, generator=generator))

    _assert_reference(video, -0.3929501479154073)
    _assert_reference(audio, -0.0864453741581285)
