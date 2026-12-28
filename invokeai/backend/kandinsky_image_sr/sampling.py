"""Tile layout, blending windows and timestep selection of Kandinsky ImageSR 2.0's tiled one-step inference.

Ported from kandinskylab's `kandinsky-image-sr` at f09333ebc068dc95ce40e315b87899269d17b6f0 (MIT; the license text
is in `transformer.py`): `tiling.py`, and the creativity presets and tile geometry of `pipeline.py`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

UPSCALE_FACTORS = (1, 2, 4)

TILE_SIZE = 1024
"""Output tile side in pixels: the baked transformer's 128x128 latent at the VAE's 8x."""

LATENT_SCALE = 8
LATENT_CHANNELS = 16
LATENT_SIZE = TILE_SIZE // LATENT_SCALE
"""The FLUX.1 VAE's latent of one tile: 16 channels at 8x down, the only latent the baked transformer accepts."""

TILE_OVERLAP = 0.25
"""Overlap of neighbouring input tiles, as a fraction of the input tile side."""

# The calibrated flow timesteps per upscale factor, one per creativity level 0..8. The x1 row is the recalibrated
# one: the released bundle records 0.05 (its level 4) as the x1 default in `model_index.json`, which is what makes the
# reference pipeline pick this row over the first x1 bundle's presets.
CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_CREATIVITY = 4
MAX_CREATIVITY = 8

TIMESTEP_TOLERANCE = 1e-6
"""How far a timestep may lie from a baked one and still select its table row, as in the reference pipeline."""


def resolve_timestep(upscale_factor: int, creativity: int, baked_timesteps: Sequence[float]) -> float:
    """The flow timestep a creativity level runs at for `upscale_factor`.

    Raises:
        ValueError: The factor or level is out of range, or the model has no table row for the timestep.
    """
    if upscale_factor not in CREATIVITY_TIMESTEPS:
        raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor}")
    if not 0 <= creativity <= MAX_CREATIVITY:
        raise ValueError(f"creativity must be an integer from 0 to {MAX_CREATIVITY}, got {creativity}")
    timestep = CREATIVITY_TIMESTEPS[upscale_factor][creativity]
    if not any(abs(timestep - float(baked)) <= TIMESTEP_TOLERANCE for baked in baked_timesteps):
        raise ValueError(
            f"timestep {timestep} (x{upscale_factor}, creativity {creativity}) is not baked into this model. "
            f"It bakes {_baked_levels(baked_timesteps)}."
        )
    return timestep


def _baked_levels(baked_timesteps: Sequence[float]) -> str:
    """Which upscale factors and creativity levels a model's baked timesteps cover, such as "x1 at creativity 5-8, x2
    at every creativity level, x4 at every creativity level"."""
    parts = []
    for factor, timesteps in CREATIVITY_TIMESTEPS.items():
        levels = [
            level
            for level, timestep in enumerate(timesteps)
            if any(abs(timestep - float(baked)) <= TIMESTEP_TOLERANCE for baked in baked_timesteps)
        ]
        if not levels:
            continue
        if len(levels) == len(timesteps):
            parts.append(f"x{factor} at every creativity level")
        else:
            runs: list[list[int]] = []
            for level in levels:
                if runs and level == runs[-1][1] + 1:
                    runs[-1][1] = level
                else:
                    runs.append([level, level])
            spans = ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)
            parts.append(f"x{factor} at creativity {spans}")
    return ", ".join(parts) or "none of the creativity levels"


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    """Tile starts along an axis of `length`: every `stride`, the last one moved back to end at the edge."""
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    """`image` `(N, C, H, W)` replicate-padded at the bottom and right to at least `tile` per side, with its original
    height and width."""
    _, _, height, width = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate"), height, width


def boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: torch.device | None = None,
) -> torch.Tensor:
    """A float32 Hann window for blending one output tile, flattened to 1 on the halves that face the image's
    edges."""
    # With integer positions the window would take torch's default dtype, which is process-wide.
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height, device=device, dtype=torch.float32) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device, dtype=torch.float32) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


@dataclass(frozen=True)
class TileGrid:
    """Where the tiles of a padded input lie, and where their outputs go."""

    upscale_factor: int
    tile_size: int
    """Output tile side."""
    tops: tuple[int, ...]
    """Input row of each tile row."""
    lefts: tuple[int, ...]
    """Input column of each tile column."""

    @property
    def input_tile(self) -> int:
        return self.tile_size // self.upscale_factor

    @property
    def cells(self) -> list[tuple[int, int]]:
        """(row, column) of every tile, row by row."""
        return [(row, col) for row in range(len(self.tops)) for col in range(len(self.lefts))]

    def window(self, row: int, col: int) -> torch.Tensor:
        """The blending window of the tile at (row, column), `(tile_size, tile_size)`."""
        return boundary_aware_window(
            self.tile_size,
            self.tile_size,
            top=row == 0,
            bottom=row == len(self.tops) - 1,
            left=col == 0,
            right=col == len(self.lefts) - 1,
        )


def plan_tile_grid(
    height: int, width: int, upscale_factor: int, tile_size: int = TILE_SIZE, overlap: float = TILE_OVERLAP
) -> TileGrid:
    """The tiles covering a padded input of `height` x `width`, each at least one input tile per side."""
    if upscale_factor not in UPSCALE_FACTORS:
        raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor}")
    input_tile = tile_size // upscale_factor
    if height < input_tile or width < input_tile:
        raise ValueError(f"pad the input to at least {input_tile}px per side first (pad_to_min_tile)")
    stride = max(1, int(input_tile * (1.0 - overlap)))
    return TileGrid(
        upscale_factor=upscale_factor,
        tile_size=tile_size,
        tops=tuple(tile_positions(height, input_tile, stride)),
        lefts=tuple(tile_positions(width, input_tile, stride)),
    )
