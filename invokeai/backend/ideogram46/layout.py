"""The packed ``[text][reference latents][image]`` sequence, for one sample.

Mirrors ``Ideogram46Pipeline._prepare_ids`` and ``_encode_reference_image(s)`` for a batch of one, where nothing is
left-padded and the attention needs no segment mask.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from invokeai.backend.ideogram4.latent_norm import get_latent_norm
from invokeai.backend.ideogram4.sampling_utils import AE_SCALE_FACTOR, PATCH_SIZE

# Packed latent width: 32 VAE channels x a 2x2 patch.
LATENT_DIM = 128
AE_CHANNELS = LATENT_DIM // PATCH_SIZE**2
# Reference images are patchified coarser, 4x4, into fewer and wider tokens.
REFERENCE_PATCH_SIZE = 4
REFERENCE_LATENT_DIM = AE_CHANNELS * REFERENCE_PATCH_SIZE**2
PIXELS_PER_IMAGE_TOKEN = AE_SCALE_FACTOR * PATCH_SIZE
PIXELS_PER_REFERENCE_TOKEN = AE_SCALE_FACTOR * REFERENCE_PATCH_SIZE

# Sizes the model supports, for the output image and each reference image (the pipeline's class attributes).
MIN_IMAGE_SIDE = 256
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 4096 * 4096
MAX_ASPECT_RATIO = 6.0
MAX_REFERENCE_TOKENS = 20480
MAX_REFERENCE_PIXELS = 4096 * 4096


def check_image_size(name: str, width: int, height: int) -> None:
    """Raise if a ``width x height`` is outside the sizes the model supports."""
    if (
        min(width, height) < MIN_IMAGE_SIDE
        or max(width, height) > MAX_IMAGE_SIDE
        or width * height > MAX_IMAGE_PIXELS
        or max(width, height) > MAX_ASPECT_RATIO * min(width, height)
    ):
        raise ValueError(
            f"{name} is {width}x{height} (width x height), outside the sizes Ideogram 4.6 supports: each side from "
            f"{MIN_IMAGE_SIDE} to {MAX_IMAGE_SIDE} pixels, at most {MAX_IMAGE_PIXELS} pixels in total and an aspect "
            f"ratio of at most {MAX_ASPECT_RATIO:g}:1."
        )


def snap_reference_size(size: tuple[int, int]) -> tuple[int, int]:
    """A reference image's ``(width, height)`` snapped down to the reference token grid, within ``MAX_REFERENCE_PIXELS``."""
    width, height = size
    scale = min(1.0, math.sqrt(MAX_REFERENCE_PIXELS / float(width * height)))
    step = PIXELS_PER_REFERENCE_TOKEN
    return (
        max(step, int(width * scale) // step * step),
        max(step, int(height * scale) // step * step),
    )


def prepare_reference_image(image: Image.Image, index: int) -> Image.Image:
    """The RGB reference image at its snapped size, or an error naming it if the model cannot take it."""
    image = image.convert("RGB")
    target = snap_reference_size(image.size)
    check_image_size(f"Reference image {index} ({image.size[0]}x{image.size[1]} before resizing)", *target)
    return image if target == image.size else image.resize(target, Image.Resampling.BICUBIC)


def check_reference_token_count(sizes: list[tuple[int, int]]) -> int:
    """The packed token count of reference images at these snapped sizes; raises beyond ``MAX_REFERENCE_TOKENS``."""
    step = PIXELS_PER_REFERENCE_TOKEN
    tokens = sum((w // step) * (h // step) for w, h in sizes)
    if tokens > MAX_REFERENCE_TOKENS:
        raise ValueError(
            f"{len(sizes)} reference image(s) need {tokens} tokens at sizes {sizes}, exceeding the "
            f"{MAX_REFERENCE_TOKENS} the model takes. Use fewer or smaller reference images."
        )
    return tokens


def pack_latents(z: torch.Tensor) -> torch.Tensor:
    """``(B, 32, 2h, 2w)`` VAE latents as ``(B, h*w, 128)`` tokens, channels ordered ``(patch row, patch col, channel)``."""
    b, c, lh, lw = z.shape
    z = z.view(b, c, lh // PATCH_SIZE, PATCH_SIZE, lw // PATCH_SIZE, PATCH_SIZE)
    return z.permute(0, 2, 4, 3, 5, 1).reshape(b, (lh // PATCH_SIZE) * (lw // PATCH_SIZE), PATCH_SIZE**2 * c)


def unpack_latents(x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """The inverse of :func:`pack_latents`: ``(B, h*w, 128)`` tokens as ``(B, 32, 2h, 2w)``."""
    b = x.shape[0]
    x = x.reshape(b, grid_h, grid_w, PATCH_SIZE, PATCH_SIZE, AE_CHANNELS)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(b, AE_CHANNELS, grid_h * PATCH_SIZE, grid_w * PATCH_SIZE)


def latent_norm(device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-channel ``(shift, scale)`` of packed latents: ``normalized = (latents - shift) / scale``.

    Ideogram's own statistics, in the packed channel order of :func:`pack_latents`. The FLUX.2 VAE a standalone install
    uses carries different batch-norm statistics in its own channel order, so they are not read from the VAE.
    """
    shift, scale = get_latent_norm()
    return (shift, scale) if device is None else (shift.to(device), scale.to(device))


def normalize_packed(x: torch.Tensor) -> torch.Tensor:
    shift, scale = latent_norm(x.device)
    return (x - shift.to(x.dtype)) / scale.to(x.dtype)


def denormalize_packed(x: torch.Tensor) -> torch.Tensor:
    shift, scale = latent_norm(x.device)
    return x * scale.to(x.dtype) + shift.to(x.dtype)


def pack_reference_latents(z: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """One reference image's un-normalized ``(1, 32, 2h, 2w)`` latents as ``(tokens, 512)`` plus its token grid.

    Normalized with the same statistics as the generated image, laid out in the 2x2 patch order the statistics are
    stored in, then re-patchified 4x4.
    """
    z = z.to(torch.float32)
    _, ae, latent_h, latent_w = z.shape
    shift, scale = latent_norm(z.device)
    shift = shift.view(PATCH_SIZE, PATCH_SIZE, ae).permute(2, 0, 1)
    scale = scale.view(PATCH_SIZE, PATCH_SIZE, ae).permute(2, 0, 1)
    tiles = (1, latent_h // PATCH_SIZE, latent_w // PATCH_SIZE)
    z = (z - shift.repeat(tiles)) / scale.repeat(tiles)

    grid_h, grid_w = latent_h // REFERENCE_PATCH_SIZE, latent_w // REFERENCE_PATCH_SIZE
    z = z.view(1, ae, grid_h, REFERENCE_PATCH_SIZE, grid_w, REFERENCE_PATCH_SIZE)
    return z.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, REFERENCE_LATENT_DIM), (grid_h, grid_w)


def reference_position_ids(grids: list[tuple[int, int]], start_position: int) -> torch.Tensor:
    """``(t, h, w)`` positions of the reference tokens, anchored just past the text tokens.

    Reproduces Qwen-VL mRoPE over a ``[vision_start, image tokens] * n`` sequence: each reference's grid starts one
    position past the previous block (the vision_start token consumes it), and the run is translated so the first
    reference lands on ``start_position``.
    """
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + offset)
        next_start = offset + max(grid_h, grid_w)
    position_ids = torch.cat(blocks, dim=0)
    return position_ids - int(position_ids.min()) + start_position


def build_ids(
    num_text_tokens: int,
    reference_grids: list[tuple[int, int]],
    grid_h: int,
    grid_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``position_ids`` ``(1, L, 3)`` and ``indicator`` ``(1, L)`` of the packed ``[text][references][image]`` sequence."""
    from diffusers.models.transformers.transformer_ideogram4_6 import (
        IMAGE_POSITION_OFFSET,
        INPUT_IMAGE_LATENT_INDICATOR,
        LLM_TOKEN_INDICATOR,
        OUTPUT_IMAGE_INDICATOR,
    )

    num_ref = sum(h * w for h, w in reference_grids)
    cond_len = num_text_tokens + num_ref
    num_image_tokens = grid_h * grid_w

    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    image_pos = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

    position_ids = torch.zeros(1, cond_len + num_image_tokens, 3, dtype=torch.long)
    indicator = torch.zeros(1, cond_len + num_image_tokens, dtype=torch.long)
    text_pos = torch.arange(num_text_tokens)
    position_ids[0, :num_text_tokens] = torch.stack([text_pos, text_pos, text_pos], dim=1)
    indicator[0, :num_text_tokens] = LLM_TOKEN_INDICATOR
    if num_ref:
        position_ids[0, num_text_tokens:cond_len] = reference_position_ids(
            reference_grids, start_position=num_text_tokens
        )
        indicator[0, num_text_tokens:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
    position_ids[0, cond_len:] = image_pos
    indicator[0, cond_len:] = OUTPUT_IMAGE_INDICATOR
    return position_ids.to(device), indicator.to(device)
