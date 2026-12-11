import math

import pytest
import torch
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import (
    build_image_packed_sequence,
    get_image_canvas_size,
)
from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import (
    MINIMAX_H3_IMAGE_TAG,
    MINIMAX_H3_TEXT_TAG,
)

from invokeai.backend.minimax_h3_image.constants import IMAGE_TAG, TEXT_TAG
from invokeai.backend.minimax_h3_image.packing import (
    build_layout,
    generation_canvas_size,
    latent_size,
    pack_latents,
    unpack_latents,
)


def test_tags_equal_the_checkpoint_contract():
    assert (IMAGE_TAG, TEXT_TAG) == (MINIMAX_H3_IMAGE_TAG, MINIMAX_H3_TEXT_TAG)


@pytest.mark.parametrize(
    "reference_grids",
    [
        [],
        [(64, 96)],
        [(64, 64), (128, 64), (64, 190), (32, 256)] * 4,  # 16 references of different aspect ratios
    ],
)
def test_layout_matches_the_reference_for_zero_one_and_sixteen_references(reference_grids):
    # Vision rows of the first reference are image-tagged inside the text.
    text_tags = torch.tensor([TEXT_TAG] * 3 + [IMAGE_TAG] * 4 + [TEXT_TAG] * 5)

    layout = build_layout(text_tags, reference_grids, latent_height=48, latent_width=80)
    position_ids, token_tags, image_indices, text_indices, num_reference_rows = build_image_packed_sequence(
        text_tags, reference_grids, 48, 80, (1, 2, 2), 0
    )

    assert layout.position_ids.dtype == torch.float64
    assert torch.equal(layout.position_ids, position_ids)
    assert torch.equal(layout.token_tags, token_tags)
    assert torch.equal(layout.image_indices, image_indices)
    assert torch.equal(layout.text_indices, text_indices)
    assert layout.num_reference_rows == num_reference_rows == sum(h // 2 * (w // 2) for h, w in reference_grids)
    assert layout.transformer_kwargs().keys() == {"position_ids", "token_tags", "image_indices", "text_indices"}


def test_the_transformer_gets_float32_positions_with_the_values_of_the_reference_layout():
    # MPS has no float64, so the positions must not reach the device as the reference's float64.
    text_tags = torch.full((4,), TEXT_TAG)
    layout = build_layout(text_tags, [(8, 6)], latent_height=8, latent_width=10)

    position_ids = layout.transformer_kwargs()["position_ids"]

    assert position_ids.dtype == torch.float32
    # Fractional rope positions round to float32, which is what the rotary embedding computes in anyway.
    torch.testing.assert_close(position_ids.double(), layout.position_ids, rtol=1e-6, atol=1e-5)


def test_rotary_time_runs_text_then_references_then_target():
    text_tags = torch.full((5,), TEXT_TAG)

    layout = build_layout(text_tags, [(4, 4), (6, 2)], latent_height=8, latent_width=8)

    time = layout.position_ids[:, 0]
    assert time[:5].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert set(time[5:9].tolist()) == {5.0}  # first reference: 2 x 2 rows
    assert set(time[9:12].tolist()) == {6.0}  # second reference: 3 x 1 rows
    assert set(time[12:].tolist()) == {7.0}  # the generated image
    assert layout.num_reference_rows == 7


def test_pack_and_unpack_round_trip_and_row_layout():
    latents = torch.randn(1, 24, 6, 10)

    rows = pack_latents(latents)

    assert rows.shape == (3 * 5, 24 * 4)
    assert torch.equal(unpack_latents(rows, 6, 10, 24), latents)
    # Rows are row-major over the 2x2 patch grid; a row holds channel-major 2x2 patches.
    assert torch.equal(rows[1].view(24, 2, 2), latents[0, :, 0:2, 2:4])
    assert torch.equal(rows[5].view(24, 2, 2), latents[0, :, 2:4, 0:2])


def test_unpack_drops_nothing_but_leading_rows_are_the_callers_to_slice():
    latents = torch.randn(1, 4, 4, 4)
    rows = torch.cat([torch.zeros(3, 16), pack_latents(latents)])

    assert torch.equal(unpack_latents(rows[3:], 4, 4, 4), latents)


@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [
        (2048, 2048, (2048, 2048)),
        (1024, 1024, (2048, 2048)),
        (512, 512, (2048, 2048)),
        (1024, 768, (2368, 1760)),
        (4096, 4096, (4096, 4096)),
        (3000, 3000, (3008, 3008)),  # above the minimum area: only rounded to the grid
        (100, 1000, (640, 6464)),
        (1, 1, (2048, 2048)),
    ],
)
def test_generation_canvas_size_table(height, width, expected):
    size = generation_canvas_size(height, width)

    assert size == expected
    assert size == get_image_canvas_size(height, width, 2048 * 2048, 32)
    assert all(side % 32 == 0 and side >= 32 for side in size)
    if height * width < 2048 * 2048:
        assert math.isclose(size[0] / size[1], height / width, rel_tol=0.05) or min(size) <= 64


def test_generation_canvas_size_rejects_empty_images():
    with pytest.raises(ValueError):
        generation_canvas_size(0, 512)


def test_latent_size_requires_the_canvas_grid():
    assert latent_size(2048, 1024) == (128, 64)
    with pytest.raises(ValueError):
        latent_size(2040, 1024)
