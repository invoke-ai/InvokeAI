"""The packed `[text][reference latents][image]` sequence against `Ideogram46Pipeline`'s own construction of it."""

import pytest
import torch
from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import Ideogram46Pipeline
from PIL import Image

from invokeai.backend.ideogram46.layout import (
    LATENT_DIM,
    build_ids,
    check_image_size,
    check_reference_token_count,
    denormalize_packed,
    normalize_packed,
    pack_latents,
    pack_reference_latents,
    prepare_reference_image,
    snap_reference_size,
    unpack_latents,
)
from tests.backend.ideogram46.tiny import tiny_pipeline

CPU = torch.device("cpu")


@pytest.mark.parametrize(
    "reference_grids",
    [[], [(4, 4)], [(2, 6), (5, 3)], [(1, 1), (3, 2), (4, 4)]],
    ids=["text-only", "one-reference", "two-references", "three-references"],
)
def test_the_ids_are_the_pipelines_for_one_sample(reference_grids: list[tuple[int, int]]) -> None:
    num_text, grid_h, grid_w = 7, 3, 5
    cond_len = num_text + sum(h * w for h, w in reference_grids)

    position_ids, indicator = build_ids(num_text, reference_grids, grid_h, grid_w, CPU)
    ref_position_ids, ref_segment_ids, ref_indicator = Ideogram46Pipeline._prepare_ids(
        [num_text], [reference_grids], grid_h, grid_w, cond_len, CPU
    )

    torch.testing.assert_close(position_ids, ref_position_ids, rtol=0, atol=0)
    torch.testing.assert_close(indicator, ref_indicator, rtol=0, atol=0)
    # One sample has no padding, so the pipeline drops the segment mask and so does the node.
    assert (ref_segment_ids == 1).all()


def test_packing_round_trips() -> None:
    z = torch.randn(1, 32, 6, 10)
    packed = pack_latents(z)

    assert packed.shape == (1, 3 * 5, LATENT_DIM)
    torch.testing.assert_close(unpack_latents(packed, 3, 5), z, rtol=0, atol=0)


def test_normalization_round_trips_in_the_packed_channel_order() -> None:
    x = torch.randn(1, 12, LATENT_DIM)

    torch.testing.assert_close(denormalize_packed(normalize_packed(x)), x, rtol=1e-5, atol=1e-5)


def test_reference_latents_are_the_pipelines_encode() -> None:
    """The pipeline's `_encode_reference_image` on a real (tiny) FLUX.2 VAE, against the same VAE's un-normalized latents
    packed here. The VAE carries Ideogram's statistics, as the released one is assumed to."""
    pipe = tiny_pipeline()
    image = Image.fromarray((torch.rand(64, 96, 3) * 255).byte().numpy(), mode="RGB")
    assert image.size == (96, 64)  # a multiple of the 32 pixels one reference token covers

    expected, expected_grid = pipe._encode_reference_image(image, CPU)

    pixels = pipe.image_processor.preprocess(image)
    z = pipe.vae.encode(pixels.to(pipe.vae.dtype)).latent_dist.mode()
    packed, grid = pack_reference_latents(z)

    assert grid == expected_grid == (2, 3)
    torch.testing.assert_close(packed, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("size", [(1024, 1024), (1000, 700), (4096, 4096), (9000, 3000), (31, 31), (5000, 5000)])
def test_the_reference_size_snap_is_the_pipelines(size: tuple[int, int]) -> None:
    assert snap_reference_size(size) == tiny_pipeline()._snap_reference_size(size)


def test_a_reference_is_resized_to_the_snapped_size_and_an_unusable_one_is_refused() -> None:
    image = Image.new("RGB", (1000, 700))

    assert prepare_reference_image(image, 0).size == snap_reference_size((1000, 700))
    with pytest.raises(ValueError, match="Reference image 1"):
        prepare_reference_image(Image.new("RGB", (100, 100)), 1)  # snaps to 96, below the 256 minimum
    with pytest.raises(ValueError, match="aspect ratio"):
        prepare_reference_image(Image.new("RGB", (4000, 320)), 0)


def test_the_reference_token_cap_is_the_pipelines() -> None:
    assert check_reference_token_count([(1024, 1024)] * 20) == 20480
    with pytest.raises(ValueError, match="exceeding"):
        check_reference_token_count([(1024, 1024)] * 21)


def test_output_sizes_follow_the_pipelines_limits() -> None:
    pipe = tiny_pipeline()
    pipe.register_to_config(min_image_side=256)  # the released value; the tiny pipeline lowers it
    for width, height in [
        (1024, 1024),
        (256, 1536),
        (4096, 4096),
        (200, 1024),
        (2048, 8192),
        (4224, 4224),
        (256, 2048),
    ]:
        try:
            pipe._check_image_size("x", width, height)
            reference_ok = True
        except ValueError:
            reference_ok = False
        try:
            check_image_size("x", width, height)
            ok = True
        except ValueError:
            ok = False
        assert ok == reference_ok, (width, height)
