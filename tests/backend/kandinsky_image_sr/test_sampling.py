import json
import re
from pathlib import Path

import pytest
import torch

from invokeai.backend.kandinsky_image_sr.sampling import (
    CREATIVITY_TIMESTEPS,
    DEFAULT_CREATIVITY,
    MAX_CREATIVITY,
    UPSCALE_FACTORS,
    boundary_aware_window,
    pad_to_min_tile,
    plan_tile_grid,
    resolve_timestep,
    tile_positions,
)

STRIPPED_MODELS = Path(__file__).parents[2] / "model_identification" / "stripped_models"


def _released_folder() -> Path:
    """The stripped fixture of the released Diffusers folder, which keeps its `model_index.json` and transformer
    config as published."""
    for metadata in STRIPPED_MODELS.glob("*/__test_metadata__.json"):
        expected = json.loads(metadata.read_text(encoding="utf-8")).get("expected_config_attrs", {})
        if expected.get("type") == "kandinsky_image_sr" and expected.get("format") == "diffusers":
            return metadata.parent
    raise AssertionError("no stripped fixture of the Kandinsky ImageSR Diffusers folder")


RELEASED = _released_folder()
RELEASED_BAKED_TIMESTEPS = json.loads((RELEASED / "transformer" / "config.json").read_text())["baked_timesteps"]
RELEASED_DEFAULTS = json.loads((RELEASED / "model_index.json").read_text())["one_step_t_by_factor"]


@pytest.mark.parametrize("upscale_factor", UPSCALE_FACTORS)
def test_every_creativity_level_is_baked_and_each_changes_more_than_the_last(upscale_factor: int) -> None:
    levels = [resolve_timestep(upscale_factor, level, RELEASED_BAKED_TIMESTEPS) for level in range(MAX_CREATIVITY + 1)]
    assert all(earlier < later for earlier, later in zip(levels, levels[1:], strict=False))


@pytest.mark.parametrize("upscale_factor", UPSCALE_FACTORS)
def test_the_default_level_is_the_released_bundles_default_timestep(upscale_factor: int) -> None:
    default = RELEASED_DEFAULTS[str(upscale_factor)]
    assert resolve_timestep(upscale_factor, DEFAULT_CREATIVITY, RELEASED_BAKED_TIMESTEPS) == default


@pytest.mark.parametrize(("upscale_factor", "creativity"), [(4, -1), (4, 9), (3, 4), (8, 4)])
def test_out_of_range_factor_or_creativity_is_refused(upscale_factor: int, creativity: int) -> None:
    with pytest.raises(ValueError):
        resolve_timestep(upscale_factor, creativity, RELEASED_BAKED_TIMESTEPS)


def test_a_preset_the_model_has_no_table_row_for_is_refused() -> None:
    with pytest.raises(ValueError, match="not baked"):
        resolve_timestep(4, 4, [0.15, 0.2])


def test_the_last_tile_is_moved_back_to_end_at_the_edge() -> None:
    assert tile_positions(100, 32, 24) == [0, 24, 48, 68]
    assert tile_positions(32, 32, 24) == [0]


@pytest.mark.parametrize(("height", "width", "upscale_factor"), [(256, 256, 4), (700, 530, 2), (1024, 3001, 1)])
def test_tiles_cover_every_input_pixel_and_stay_inside(height: int, width: int, upscale_factor: int) -> None:
    grid = plan_tile_grid(height, width, upscale_factor)
    covered = torch.zeros(height, width, dtype=torch.bool)
    for row, col in grid.cells:
        top, left = grid.tops[row], grid.lefts[col]
        assert top + grid.input_tile <= height and left + grid.input_tile <= width
        covered[top : top + grid.input_tile, left : left + grid.input_tile] = True
    assert bool(covered.all())


def test_blending_weights_leave_no_output_pixel_unweighted() -> None:
    grid = plan_tile_grid(700, 530, 2)
    assert len(grid.tops) >= 2 and len(grid.lefts) >= 2
    weights = torch.zeros(700 * 2, 530 * 2)
    for row, col in grid.cells:
        top, left = grid.tops[row] * 2, grid.lefts[col] * 2
        weights[top : top + grid.tile_size, left : left + grid.tile_size] += grid.window(row, col)
    assert float(weights.min()) > 0.05


def test_a_lone_tile_is_weighted_one_everywhere() -> None:
    grid = plan_tile_grid(256, 256, 4)
    assert grid.cells == [(0, 0)]
    assert torch.equal(grid.window(0, 0), torch.ones(grid.tile_size, grid.tile_size))


def test_the_window_does_not_follow_torchs_default_dtype() -> None:
    """The default is process-wide, and another thread's model load changes it while it builds its model."""
    edges = {"top": False, "bottom": False, "left": False, "right": False}
    control = boundary_aware_window(64, 48, **edges)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        window = boundary_aware_window(64, 48, **edges)
    finally:
        torch.set_default_dtype(previous)
    assert window.dtype == torch.float32
    torch.testing.assert_close(window, control, rtol=0, atol=0)


def test_padding_replicates_the_last_row_and_column_and_records_the_original_size() -> None:
    image = torch.arange(18, dtype=torch.float32).reshape(1, 3, 2, 3)
    padded, height, width = pad_to_min_tile(image, 4)
    assert (height, width) == (2, 3)
    assert padded.shape == (1, 3, 4, 4)
    assert torch.equal(padded[:, :, :2, :3], image)
    assert torch.equal(padded[:, :, 3, :3], image[:, :, 1, :])
    assert torch.equal(padded[:, :, :2, 3], image[:, :, :, 2])


@pytest.mark.parametrize(
    ("baked", "message"),
    [
        # The FP8 file: the union of the x2 and x4 rows and the x1 rows they share, plus x1's 0.1.
        (
            [t for factor in (2, 4) for t in CREATIVITY_TIMESTEPS[factor]] + [0.1],
            "It bakes x1 at creativity 5-8, x2 at every creativity level, x4 at every creativity level.",
        ),
        ([0.07, 0.244, 0.38], "It bakes x1 at creativity 5, x2 at creativity 0, x4 at creativity 4, 8."),
        ([0.2, 0.25], "It bakes none of the creativity levels."),
    ],
)
def test_an_unbaked_timestep_names_what_the_model_can_run(baked: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        resolve_timestep(1, 0, baked)
    assert "x1, creativity 0" in str(error.value)
