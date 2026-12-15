"""Tiled one-step super-resolution with Kandinsky ImageSR 2.0, in three phases, and how each phase calls its model.

The reference pipeline runs encode, transformer and decode per tile. Here every tile is encoded first, then every
latent goes through the transformer, then every corrected latent is decoded, so the caller can hold just one model
on the device per phase. Each tile still meets the same operations in the same order, so the result is the
reference's: latents, corrected latents and the blended output wait on the CPU in float32 between phases.

`encode_tile`, `predict_tile` and `decode_tile` are the reference's calling conventions for the VAE and the
transformer: the latent is the VAE's mode times its scaling factor, with no shift, and the decode runs under the
reference's autocast.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from PIL import Image

from invokeai.backend.kandinsky_image_sr.sampling import (
    TILE_OVERLAP,
    TILE_SIZE,
    TileGrid,
    pad_to_min_tile,
    plan_tile_grid,
)
from invokeai.backend.util.vae_working_memory import vae_compute_dtype

TileFunction = Callable[[torch.Tensor], torch.Tensor]
Phase = Literal["Encoding", "Upscaling", "Decoding"]


def padded_output_size(height: int, width: int, upscale_factor: int, tile_size: int = TILE_SIZE) -> tuple[int, int]:
    """The height and width of the canvas `upscale_tiles` assembles for a `height` x `width` input: the input padded
    to at least one input tile per side, times the factor. The output is cropped from it."""
    input_tile = tile_size // upscale_factor
    return max(height, input_tile) * upscale_factor, max(width, input_tile) * upscale_factor


def upscale_tiles(
    image: Image.Image,
    upscale_factor: int,
    timestep: float,
    encode: AbstractContextManager[TileFunction],
    predict: AbstractContextManager[TileFunction],
    decode: AbstractContextManager[TileFunction],
    on_tile: Callable[[Phase, int, int], None] = lambda phase, step, total: None,
    tile_size: int = TILE_SIZE,
    overlap: float = TILE_OVERLAP,
) -> torch.Tensor:
    """Super-resolve `image` to `(1, 3, H * f, W * f)` float32 in [0, 1] on the CPU.

    `encode`, `predict` and `decode` are entered one after another, each for all tiles; each yields the function
    run per tile:

    - encode: a `(1, 3, tile_size, tile_size)` tile in [-1, 1], contiguous, to its latent (`encode_tile`);
    - predict: that latent to the transformer's flow prediction at `timestep`, same shape (`predict_tile`);
    - decode: a corrected latent to the VAE's output image, nominally in [-1, 1] (`decode_tile`).

    The input is freed once every tile is encoded. `on_tile(phase, step, total)` is called before each tile of each
    phase, `step` counting from 0 over all three phases and `total` being three times the tile count; it may raise
    to stop the run.
    """
    input_tile = tile_size // upscale_factor
    padded, height, width = pad_to_min_tile(pil_to_tensor(image), input_tile)
    grid = plan_tile_grid(padded.shape[-2], padded.shape[-1], upscale_factor, tile_size, overlap)
    cells = grid.cells
    total = 3 * len(cells)

    latents: list[torch.Tensor] = []
    with encode as encode_function:
        for step, cell in enumerate(cells):
            on_tile("Encoding", step, total)
            latents.append(encode_function(_input_tile(padded, grid, cell) * 2.0 - 1.0).float().cpu())
    out_height, out_width = padded.shape[-2] * upscale_factor, padded.shape[-1] * upscale_factor
    del padded

    corrected: list[torch.Tensor] = []
    with predict as predict_function:
        for index, lq in enumerate(latents):
            on_tile("Upscaling", len(cells) + index, total)
            prediction = predict_function(lq).float().cpu()
            corrected.append(lq - timestep * prediction)
    del latents

    accumulator = torch.zeros(1, 3, out_height, out_width)
    weights = torch.zeros(1, 1, out_height, out_width)
    with decode as decode_function:
        for index, (row, col) in enumerate(cells):
            on_tile("Decoding", 2 * len(cells) + index, total)
            pixels = (decode_function(corrected[index]).float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5
            corrected[index] = torch.empty(0)
            window = grid.window(row, col)[None, None]
            top, left = grid.tops[row] * upscale_factor, grid.lefts[col] * upscale_factor
            accumulator[:, :, top : top + tile_size, left : left + tile_size] += pixels * window
            weights[:, :, top : top + tile_size, left : left + tile_size] += window

    accumulator.div_(weights.clamp_min_(1e-6))
    return accumulator[:, :, : height * upscale_factor, : width * upscale_factor]


def _input_tile(padded: torch.Tensor, grid: TileGrid, cell: tuple[int, int]) -> torch.Tensor:
    """The input tile at `cell`, brought to the output tile size by bicubic upsampling, in [0, 1].

    Contiguous, as the reference's batching (`torch.cat`) hands its tiles to the VAE: an x1 tile is otherwise a
    channels-last slice of the image, on which the VAE's convolutions round differently."""
    row, col = cell
    top, left = grid.tops[row], grid.lefts[col]
    tile = padded[:, :, top : top + grid.input_tile, left : left + grid.input_tile]
    if grid.upscale_factor != 1:
        tile = F.interpolate(tile, size=(grid.tile_size, grid.tile_size), mode="bicubic", align_corners=False)
    return tile.clamp(0.0, 1.0).contiguous()


def encode_tile(vae: AutoencoderKL, pixels: torch.Tensor, device: torch.device) -> torch.Tensor:
    """The latent of a `(1, 3, H, W)` tile in [-1, 1], in float32: the VAE's mode times its scaling factor. No shift:
    the transformer was trained on this latent, not on the FLUX.1 denoisers' shifted one."""
    latent_dist = vae.encode(pixels.to(device=device, dtype=vae_compute_dtype(vae))).latent_dist
    return latent_dist.mode().float() * float(vae.config.scaling_factor)


def predict_tile(
    transformer: torch.nn.Module, latent: torch.Tensor, timestep: float, device: torch.device
) -> torch.Tensor:
    """The baked transformer's flow prediction for a `(1, C, H, W)` latent at `timestep`, `(1, C, H, W)`.

    The transformer takes the latent as one channels-last frame `(1, 1, H, W, C)` in bf16, under bf16 autocast."""
    hidden_states = latent.to(device).permute(0, 2, 3, 1).unsqueeze(1).to(torch.bfloat16)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        prediction = transformer(hidden_states, timestep)
    return prediction.squeeze(1).permute(0, 3, 1, 2)


def decode_tile(vae: AutoencoderKL, latent: torch.Tensor, device: torch.device) -> torch.Tensor:
    """The VAE's output image for a latent from `encode_tile` (corrected), under `vae_decode_autocast`."""
    dtype = vae_compute_dtype(vae)
    scaled = (latent.to(device) / float(vae.config.scaling_factor)).to(dtype)
    with vae_decode_autocast(device, dtype):
        return vae.decode(scaled, return_dict=False)[0]


def vae_decode_autocast(device: torch.device, vae_dtype: torch.dtype) -> AbstractContextManager[object]:
    """The autocast the reference pipeline decodes under, since the model was evaluated with it: the VAE's half
    precision on CUDA and MPS, bf16 on the CPU, and none for a float32 VAE or on other devices. It encodes without."""
    half = (torch.float16, torch.bfloat16)
    if (device.type == "cpu" and vae_dtype == torch.bfloat16) or (device.type in ("cuda", "mps") and vae_dtype in half):
        return torch.autocast(device.type, dtype=vae_dtype)
    return nullcontext()


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """An image as `(1, 3, H, W)` float32 in [0, 1], in the reference's layout: a channels-last view."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """A `(1, 3, H, W)` float tensor in [0, 1] as an 8-bit RGB image, truncated to 8 bits as the reference does.
    Scales `tensor` in place."""
    array = tensor.squeeze(0).mul_(255.0).clamp_(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(array)
