"""Pixel and latent transforms around the MiniMax-H3-Image VAE.

The VAE works on ImageNet-normalized RGB (not ``[-1, 1]``) and on latents normalized per channel with
``latents_mean`` / ``latents_std`` of its config rather than a scaling factor.

The VAE tiles encode and decode by default (256 px tiles, 64 px overlap) and the released images are the blended-tile
ones, so the nodes never change the tiling. That is what shapes the working memory (`estimate_minimax_h3_image_vae_working_memory`):
one tile's activations, which do not grow with the image, plus the per-pixel buffers the tiles are assembled in.
"""

from collections.abc import Mapping
from typing import Literal, cast

import numpy as np
import torch
from PIL import Image

from invokeai.backend.minimax_h3_image.constants import (
    MIN_GENERATION_AREA,
    PIXEL_MEAN,
    PIXEL_STD,
    REFERENCE_MIN_SHORT_EDGE,
    VAE_SCALE_FACTOR,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.working_memory.estimate import FeatureValue, WorkingMemoryEstimate, WorkingMemoryTerm
from invokeai.backend.working_memory.fit import Line
from invokeai.backend.working_memory.spec import EstimatorSpec, register


def _channel_stats(values, device: torch.device | None) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device).view(1, -1, 1, 1)


def image_to_vae_pixels(image: Image.Image, device: torch.device | None = None) -> torch.Tensor:
    """``(1, 3, H, W)`` float32 ImageNet-normalized pixels, cropped at the top left to whole 16-pixel cells."""
    pixels = torch.from_numpy(np.array(image.convert("RGB"))).to(device).permute(2, 0, 1)[None]
    pixels = pixels[
        ...,
        : pixels.shape[-2] // VAE_SCALE_FACTOR * VAE_SCALE_FACTOR,
        : pixels.shape[-1] // VAE_SCALE_FACTOR * VAE_SCALE_FACTOR,
    ]
    return (pixels.to(torch.float32).div(255.0) - _channel_stats(PIXEL_MEAN, device)) / _channel_stats(
        PIXEL_STD, device
    )


def normalize_latents(latents: torch.Tensor, vae_config) -> torch.Tensor:
    """``(latents - latents_mean) / latents_std`` with the statistics of the VAE config."""
    mean = _channel_stats(vae_config.latents_mean, latents.device)
    std = _channel_stats(vae_config.latents_std, latents.device)
    return (latents - mean) / std


def denormalize_latents(latents: torch.Tensor, vae_config) -> torch.Tensor:
    """The inverse of :func:`normalize_latents`: ``latents * latents_std + latents_mean``."""
    mean = _channel_stats(vae_config.latents_mean, latents.device)
    std = _channel_stats(vae_config.latents_std, latents.device)
    return latents * std + mean


def encode_image_to_latents(vae, image: Image.Image, device: torch.device | None = None) -> torch.Tensor:
    """Encode an image (for img2img/inpaint) into normalized ``(1, C, H/16, W/16)`` float32 latents.

    Uses the posterior mode, not a sample: the canvas image is not noise-augmented and a mode draws nothing from
    the request's generator, so the seed's noise is the same with and without an init image. References, which
    the released recipe samples, use :func:`~invokeai.backend.minimax_h3_image.references.draw_generation_inputs`.
    """
    pixels = image_to_vae_pixels(image, device)
    latents = vae.encode(pixels, return_dict=False)[0].mode().to(torch.float32)
    return normalize_latents(latents, vae.config)


def vae_output_to_uint8(sample: torch.Tensor) -> torch.Tensor:
    """Revert the ImageNet normalization of a decoded batch and quantize to uint8 ``(B, 3, H, W)`` by truncation.

    The released pipeline truncates to 8 bits where image processors round, so rounding here would shift
    pixels by one.
    """
    image = (
        sample.float() * _channel_stats(PIXEL_STD, sample.device) + _channel_stats(PIXEL_MEAN, sample.device)
    ).clamp(0, 1)
    return (image * 255).clamp(0, 255).to(torch.uint8)


def decode_latents_to_uint8(vae, latents: torch.Tensor) -> torch.Tensor:
    """Denormalize ``(1, C, H, W)`` generated latents, decode them and return uint8 ``(1, 3, H*16, W*16)`` pixels."""
    sample = vae.decode(denormalize_latents(latents, vae.config), return_dict=False)[0]
    return vae_output_to_uint8(sample)


def resize_lanczos(image: Image.Image, height: int, width: int) -> Image.Image:
    """Resize an 8-bit image with Lanczos, which is how the reference returns a larger-canvas image to its size."""
    if image.size == (width, height):
        return image
    return image.resize((width, height), Image.Resampling.LANCZOS)


# Bytes of peak reserved memory per pixel of the image (`k_<line>`) and per operation (`b_<line>`: one tile's
# activations and the kernels' workspaces), for the lines of `_LINES`. The decoder is a ViT over a tile's 16x16 latent
# grid, so its activations are small and what grows is the buffers the tiles are assembled in; the encoder is the H3
# video encoder pinned to float32, whatever dtype the rest of the VAE loads in, so it has one line. The coefficients
# ship in `backend/working_memory/data/minimax_h3_image_vae.json`.
_LINES = ("decode_bf16", "decode_fp32", "encode_fp32")
_DECODE_DTYPES = {2: "bf16", 4: "fp32"}


def _line(features: Mapping[str, FeatureValue]) -> Line | None:
    operation, dtype = features.get("operation"), features.get("dtype")
    height, width = features.get("height"), features.get("width")
    if not (
        isinstance(operation, str) and isinstance(dtype, str) and isinstance(height, int) and isinstance(width, int)
    ):
        return None
    # The app decodes no image below the model's minimum area (a smaller one is generated larger and resized) and
    # encodes none with a short edge below a reference's: a measurement below those bounds its estimate from below
    # only, since the sizes the app runs need less per pixel than the allocator's fixed steps at a few hundred MiB.
    caps = (
        height * width >= MIN_GENERATION_AREA
        if operation == "decode"
        else min(height, width) >= REFERENCE_MIN_SHORT_EDGE
    )
    return Line(f"{operation}_{dtype}", height * width, True, f"{operation}-{dtype}-{height}x{width}", caps=caps)


def _terms(features: Mapping[str, FeatureValue], values: Mapping[str, float]) -> tuple[WorkingMemoryTerm, ...]:
    line = _line(features)
    assert line is not None, "an estimate's features always place it on a line"
    return (
        WorkingMemoryTerm.fitted("tile_activations", f"b_{line.suffix}", 1, values),
        WorkingMemoryTerm.fitted("image_buffers", f"k_{line.suffix}", line.size, values),
    )


MINIMAX_H3_IMAGE_VAE_SPEC = register(
    EstimatorSpec(
        id="vae.minimax_h3_image",
        version=1,
        coefficients=frozenset(f"{part}_{line}" for part in ("k", "b") for line in _LINES),
        # cuDNN's native allocator holds up to 1.9x what cudaMallocAsync does for the same decode, more than one line
        # can cover within the upper bound, so the lines are measured per convolution backend and allocator.
        platform_keys=("conv_backend", "allocator"),
        terms=_terms,
        line=_line,
    )
)


def estimate_minimax_h3_image_vae_working_memory(
    operation: Literal["encode", "decode"],
    vae: torch.nn.Module,
    pixel_height: int,
    pixel_width: int,
    device: torch.device | None = None,
) -> WorkingMemoryEstimate:
    """The working memory an encode or decode of a `pixel_height` x `pixel_width` image needs, for
    `model_on_device(working_memory=...)`.

    A decode is priced in the dtype of the decoder's output head (2 bytes bf16/fp16, 4 bytes fp32); an encode always in
    float32, which the encoder is pinned to. `device` is the one the operation runs on, by default the execution device.
    """
    if operation == "encode":
        dtype = "fp32"
    else:
        width = cast(torch.Tensor, vae.decoder.proj_out.weight).element_size()
        if width not in _DECODE_DTYPES:
            raise ValueError(f"The MiniMax-H3-Image decoder has no working-memory line for {width}-byte elements.")
        dtype = _DECODE_DTYPES[width]
    features: dict[str, FeatureValue] = {
        "operation": operation,
        "height": pixel_height,
        "width": pixel_width,
        "dtype": dtype,
    }
    return MINIMAX_H3_IMAGE_VAE_SPEC.estimate(features, device or TorchDevice.choose_torch_device())
