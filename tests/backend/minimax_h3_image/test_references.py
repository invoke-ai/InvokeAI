import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3Scheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.modular_pipelines import PipelineState
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import (
    MiniMaxH3ImageEditPrepareLatentsStep,
    MiniMaxH3ImagePrepareLatentsStep,
)
from diffusers.modular_pipelines.minimax_h3_image.before_encoder import MiniMaxH3ImageEditResizeStep
from diffusers.modular_pipelines.minimax_h3_image.encoders import MiniMaxH3ImageEditVaeEncoderStep
from PIL import Image

from invokeai.backend.minimax_h3_image.packing import pack_latents
from invokeai.backend.minimax_h3_image.references import draw_generation_inputs, prepare_references

CPU = torch.device("cpu")


def _tiny_vae() -> AutoencoderKLMiniMaxH3Image:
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


def _image(width: int, height: int, seed: int = 0) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def _reference_components(vae=None) -> SimpleNamespace:
    """The members of the modular pipeline the reference blocks read."""
    return SimpleNamespace(
        _execution_device=CPU,
        vae=vae,
        vae_spatial_compression_ratio=16,
        vae_latent_channels=vae.config.latent_channels if vae is not None else 24,
        patch_size=(1, 2, 2),
        canvas_multiple=32,
        pixel_mean=(0.485, 0.456, 0.406),
        pixel_std=(0.229, 0.224, 0.225),
        reference_noise_aug=0.999,
        scheduler=MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity"),
        image_processor=VaeImageProcessor(vae_scale_factor=16, do_normalize=False),
        config=SimpleNamespace(
            reference_min_short_edge=1024,
            reference_max_short_edge=2048,
            vision_min_short_edge=1024,
            vision_max_short_edge=1024,
        ),
    )


@pytest.mark.parametrize(
    ("size", "vae_size", "vision_size"),
    [
        ((1024, 1024), (1024, 1024), (1024, 1024)),  # within both bounds: untouched
        ((1500, 1100), (1500, 1100), (1408, 1024)),  # vision short edge forced to 1024
        ((3000, 2200), (2784, 2048), (1408, 1024)),  # VAE clamped down to 2048
        ((512, 800), (1024, 1600), (1024, 1600)),  # both scaled up to 1024
        ((600, 300), (2048, 1024), (2048, 1024)),
    ],
)
def test_references_are_resized_per_consumer(size, vae_size, vision_size):
    # The sizes are the reference's arithmetic done by hand: scale to the nearer short-edge bound, round to 32.
    (prepared,) = prepare_references([_image(*size)])

    assert prepared.vae_image.size == vae_size
    assert prepared.vision_image.size == vision_size
    assert min(prepared.vision_image.size) == 1024


def test_references_are_resized_like_the_reference_resize_step():
    images = [_image(1500, 1100, 1), _image(512, 800, 2), _image(1024, 1024, 3)]
    state = PipelineState()
    state.set("image", images)
    _, state = MiniMaxH3ImageEditResizeStep()(_reference_components(), state)

    prepared = prepare_references(images)

    for mine, vae_image, vision_image in zip(
        prepared, state.get("reference_images"), state.get("vision_images"), strict=True
    ):
        assert np.array_equal(np.array(mine.vae_image), np.array(vae_image))
        assert np.array_equal(np.array(mine.vision_image), np.array(vision_image))


def test_references_apply_the_exif_orientation_and_convert_to_rgb():
    image = Image.new("L", (1200, 1100), 7)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90 degrees clockwise: the upright image is 1100 x 1200
    image.info["exif"] = exif.tobytes()
    image = Image.open(_save(image))

    (prepared,) = prepare_references([image])

    assert prepared.vae_image.mode == "RGB"
    assert prepared.vae_image.size == (1100, 1200)


def _save(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=image.info["exif"])
    buffer.seek(0)
    return buffer


def test_references_are_bounded():
    with pytest.raises(ValueError, match="At most 16"):
        prepare_references([_image(64, 64)] * 17)
    with pytest.raises(ValueError, match="at least 32"):
        prepare_references([_image(31, 2000)])


@pytest.mark.parametrize("num_references", [0, 1, 3])
def test_generation_inputs_equal_the_reference_blocks_for_the_same_seed(num_references):
    vae = _tiny_vae()
    sizes = [(100, 70), (48, 48), (130, 64)][:num_references]
    images = [_image(w, h, seed=i) for i, (w, h) in enumerate(sizes)]
    latent_height, latent_width = 6, 10

    # The reference blocks, in pipeline order, off one generator.
    components = _reference_components(vae)
    state = PipelineState()
    state.set("generator", torch.Generator().manual_seed(1234))
    state.set("reference_images", images)
    state.set("latent_height", latent_height)
    state.set("latent_width", latent_width)
    if images:
        _, state = MiniMaxH3ImageEditVaeEncoderStep()(components, state)
    _, state = MiniMaxH3ImagePrepareLatentsStep()(components, state)
    expected_grids = [tuple(latents.shape[-2:]) for latents in state.get("reference_latents") or []]
    expected_rows = None
    if images:
        state.set("num_reference_rows", sum(h // 2 * (w // 2) for h, w in expected_grids))
        target_rows = state.get("latents")
        _, state = MiniMaxH3ImageEditPrepareLatentsStep()(components, state)
        expected_rows = state.get("latents")[: state.get("num_reference_rows")]
        assert torch.equal(state.get("latents")[state.get("num_reference_rows") :], target_rows)

    result = draw_generation_inputs(vae, images, latent_height, latent_width, torch.Generator().manual_seed(1234), CPU)

    assert result.reference_grids == expected_grids
    if images:
        assert torch.equal(result.reference_rows, expected_rows)
    else:
        assert result.reference_rows.shape == (0, 24)
    target = state.get("latents")[state.get("num_reference_rows") or 0 :]
    assert torch.equal(pack_latents(result.target_noise), target)


def test_generation_inputs_depend_on_the_draw_order():
    """The target noise follows the reference posteriors on the generator: it changes with the references."""
    vae = _tiny_vae()
    image = _image(64, 64)

    with_reference = draw_generation_inputs(vae, [image], 4, 4, torch.Generator().manual_seed(7), CPU)
    without_reference = draw_generation_inputs(vae, [], 4, 4, torch.Generator().manual_seed(7), CPU)

    assert not torch.equal(with_reference.target_noise, without_reference.target_noise)
    again = draw_generation_inputs(vae, [image], 4, 4, torch.Generator().manual_seed(7), CPU)
    assert torch.equal(again.target_noise, with_reference.target_noise)
    assert torch.equal(again.reference_rows, with_reference.reference_rows)
