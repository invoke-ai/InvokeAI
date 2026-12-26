from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Image
from diffusers.image_processor import VaeImageProcessor
from diffusers.modular_pipelines import PipelineState
from diffusers.modular_pipelines.minimax_h3_image.decoders import MiniMaxH3ImageDecodeStep
from PIL import Image

from invokeai.backend.minimax_h3_image.vae import (
    decode_latents_to_uint8,
    denormalize_latents,
    encode_image_to_latents,
    image_to_vae_pixels,
    normalize_latents,
    resize_lanczos,
    vae_output_to_uint8,
)


@pytest.fixture(scope="module")
def vae() -> AutoencoderKLMiniMaxH3Image:
    torch.manual_seed(0)
    return AutoencoderKLMiniMaxH3Image(
        latent_channels=6,
        block_out_channels=(8,) * 6,
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        decoder_num_register_tokens=2,
        latents_mean=(0.1, -0.2, 0.3, 0.0, 0.5, -0.4),
        latents_std=(1.5, 0.8, 1.2, 1.0, 0.7, 2.0),
    ).eval()


def test_pixels_are_cropped_to_whole_cells_and_imagenet_normalized():
    image = Image.new("RGB", (100, 70), (255, 0, 51))

    pixels = image_to_vae_pixels(image)

    assert pixels.shape == (1, 3, 64, 96)
    assert pixels.dtype == torch.float32
    expected = [(1.0 - 0.485) / 0.229, (0.0 - 0.456) / 0.224, (0.2 - 0.406) / 0.225]
    assert torch.allclose(pixels[0, :, 0, 0], torch.tensor(expected), atol=1e-6)


def test_cropping_keeps_the_top_left_corner():
    array = np.zeros((40, 40, 3), dtype=np.uint8)
    array[:32, :32, 0] = 200
    array[32:, :, 0] = 100

    pixels = image_to_vae_pixels(Image.fromarray(array))

    assert pixels.shape == (1, 3, 32, 32)
    assert torch.allclose(pixels[0, 0], torch.full((32, 32), (200 / 255 - 0.485) / 0.229))


def test_latent_normalization_round_trips(vae):
    latents = torch.randn(1, 6, 4, 6)

    normalized = normalize_latents(latents, vae.config)

    assert torch.allclose(normalized[0, 0], (latents[0, 0] - 0.1) / 1.5)
    assert torch.allclose(denormalize_latents(normalized, vae.config), latents, atol=1e-6)


@pytest.mark.parametrize("output_size", [None, (96, 64), (48, 40)])
def test_decode_equals_the_reference_decode_step(vae, output_size):
    latents = torch.randn(1, 6, 4, 6, generator=torch.Generator().manual_seed(3))
    components = SimpleNamespace(
        _execution_device=torch.device("cpu"),
        vae=vae,
        pixel_mean=(0.485, 0.456, 0.406),
        pixel_std=(0.229, 0.224, 0.225),
        image_processor=VaeImageProcessor(vae_scale_factor=16, do_normalize=False),
    )
    state = PipelineState()
    state.set("latents", latents)
    state.set("output_type", "pil")
    if output_size is not None:
        state.set("output_height", output_size[0])
        state.set("output_width", output_size[1])
    with torch.no_grad():
        _, state = MiniMaxH3ImageDecodeStep()(components, state)
        (expected,) = state.get("images")

        pixels = decode_latents_to_uint8(vae, latents)
    image = Image.fromarray(pixels[0].permute(1, 2, 0).numpy())
    if output_size is not None:
        image = resize_lanczos(image, *output_size)

    assert pixels.dtype == torch.uint8
    assert pixels.shape == (1, 3, 64, 96)
    assert image.size == expected.size
    assert np.array_equal(np.array(image), np.array(expected))


def test_uint8_quantization_truncates_and_clamps():
    # A decoded value v maps to v * std + mean; pick values landing just under, on and beyond the 8-bit levels.
    levels = torch.tensor([0.5 - 0.4 / 255, 0.5 + 0.6 / 255, -1.0, 2.0])
    sample = ((levels - 0.485) / 0.229).view(1, 1, 2, 2).expand(1, 3, 2, 2).clone()
    sample[:, 1:] = ((levels - 0.456) / 0.224).view(1, 1, 2, 2)
    sample[:, 2] = ((levels - 0.406) / 0.225).view(1, 2, 2)

    pixels = vae_output_to_uint8(sample)

    assert pixels[0, 0].flatten().tolist() == [127, 128, 0, 255]
    assert pixels.dtype == torch.uint8


def test_encoding_an_image_is_deterministic_and_normalized(vae):
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (70, 100, 3), dtype=np.uint8))

    latents = encode_image_to_latents(vae, image)

    assert latents.shape == (1, 6, 4, 6)
    assert latents.dtype == torch.float32
    assert torch.equal(latents, encode_image_to_latents(vae, image))
    with torch.no_grad():
        mode = vae.encode(image_to_vae_pixels(image), return_dict=False)[0].mode()
    assert torch.allclose(denormalize_latents(latents, vae.config), mode, atol=1e-5)


def test_resize_returns_the_same_image_at_the_target_size():
    image = Image.new("RGB", (64, 32))

    assert resize_lanczos(image, 32, 64) is image
    assert resize_lanczos(image, 16, 16).size == (16, 16)
