"""Packed-sequence layout of MiniMax-H3-Image: ``[text | reference images | generated image]``.

Thin wrappers over diffusers' ``build_image_packed_sequence`` / ``patchify_video_latents`` (the reference
implementation of the layout) with the checkpoint's patch and tag constants bound, plus the inverse patchify that
the reference inlines in its after-denoise step.
"""

from dataclasses import dataclass

import torch
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import (
    build_image_packed_sequence,
    get_image_canvas_size,
    patchify_video_latents,
)

from invokeai.backend.minimax_h3_image.constants import (
    DIMENSION_GRID,
    IMAGE_TAG,
    MIN_GENERATION_AREA,
    PATCH_SIZE,
    VAE_SCALE_FACTOR,
)


@dataclass
class PackedLayout:
    """The structural description of the packed sequence, in the transformer's argument names."""

    position_ids: torch.Tensor
    """``(S, 3)`` float64 rotary coordinates."""
    token_tags: torch.Tensor
    """``(S,)`` modality tag of every row."""
    image_indices: torch.Tensor
    """Sequence positions of the image rows, reference rows first."""
    text_indices: torch.Tensor
    num_reference_rows: int

    def transformer_kwargs(self) -> dict[str, torch.Tensor]:
        """The layout as transformer arguments. The positions are float32 so that a caller can move them to any device
        (MPS has no float64); the rotary embedding computes in float32 regardless, so the values do not change."""
        return {
            "position_ids": self.position_ids.to(torch.float32),
            "token_tags": self.token_tags,
            "image_indices": self.image_indices,
            "text_indices": self.text_indices,
        }


def generation_canvas_size(height: int, width: int) -> tuple[int, int]:
    """The ``(height, width)`` canvas an image of ``height x width`` is generated on.

    An image below 2048 x 2048 pixels is generated larger at the same aspect ratio, both sides scaled by
    ``sqrt(2048 * 2048 / (height * width))``, and resized back after decoding. Either way both sides round to
    the nearest multiple of 32 (at least 32).
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got {height}x{width}.")
    return get_image_canvas_size(height, width, MIN_GENERATION_AREA, DIMENSION_GRID)


def latent_size(canvas_height: int, canvas_width: int) -> tuple[int, int]:
    """The ``(height, width)`` of the generated latents of a canvas, which must be multiples of 32."""
    if canvas_height % DIMENSION_GRID or canvas_width % DIMENSION_GRID:
        raise ValueError(f"The canvas must be a multiple of {DIMENSION_GRID}, got {canvas_height}x{canvas_width}.")
    return canvas_height // VAE_SCALE_FACTOR, canvas_width // VAE_SCALE_FACTOR


def build_layout(
    text_token_tags: torch.Tensor,
    reference_grids: list[tuple[int, int]],
    latent_height: int,
    latent_width: int,
) -> PackedLayout:
    """Build the layout of text rows, reference rows (one latent grid each, in packed order) and generated rows."""
    position_ids, token_tags, image_indices, text_indices, num_reference_rows = build_image_packed_sequence(
        text_token_tags, reference_grids, latent_height, latent_width, PATCH_SIZE, IMAGE_TAG
    )
    return PackedLayout(position_ids, token_tags, image_indices, text_indices, num_reference_rows)


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """Pack ``(1, C, H, W)`` latents (one frame) into ``(H/2 * W/2, C * 4)`` transformer rows, row-major."""
    return patchify_video_latents(latents[:, :, None], PATCH_SIZE)


def unpack_latents(rows: torch.Tensor, latent_height: int, latent_width: int, channels: int) -> torch.Tensor:
    """The inverse of :func:`pack_latents`: ``(H/2 * W/2, C * 4)`` rows to ``(1, C, H, W)`` latents."""
    _, patch_h, patch_w = PATCH_SIZE
    rows = rows.reshape(-1, latent_height // patch_h, latent_width // patch_w, channels, patch_h, patch_w)
    rows = rows.permute(0, 3, 1, 4, 2, 5)
    return rows.reshape(-1, channels, latent_height, latent_width).contiguous()
