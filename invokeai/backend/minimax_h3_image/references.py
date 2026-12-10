"""Reference images of MiniMax-H3-Image edits: resizing for the two consumers and the generator-ordered draw of every
random tensor of a request.

Reproduces ``MiniMaxH3ImageEditResizeStep``, ``MiniMaxH3ImageEditVaeEncoderStep`` and the noise draws of the
prepare-latents steps.
"""

from dataclasses import dataclass

import torch
from diffusers.modular_pipelines.minimax_h3_image.before_encoder import bound_short_edge
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image, ImageOps

from invokeai.backend.minimax_h3_image.constants import (
    DIMENSION_GRID,
    MAX_REFERENCES,
    PATCH_SIZE,
    REFERENCE_MAX_SHORT_EDGE,
    REFERENCE_MIN_SHORT_EDGE,
    VISION_SHORT_EDGE,
)
from invokeai.backend.minimax_h3_image.packing import pack_latents
from invokeai.backend.minimax_h3_image.sampling import noise_reference
from invokeai.backend.minimax_h3_image.vae import image_to_vae_pixels, normalize_latents


@dataclass
class PreparedReference:
    vae_image: Image.Image
    """For the VAE: its own size within a 1024..2048 short edge, otherwise scaled to the nearer bound."""
    vision_image: Image.Image
    """For the text encoder's vision tower: a 1024 short edge exactly."""


def _resize(image: Image.Image, min_short_edge: int, max_short_edge: int) -> Image.Image:
    size = bound_short_edge(*image.size, min_short_edge, max_short_edge, DIMENSION_GRID)
    return image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)


def prepare_references(images: list[Image.Image]) -> list[PreparedReference]:
    """Prepare reference images upright (EXIF orientation applied), RGB, and resized once per consumer.

    References are never resized to the generated image's size.
    """
    if len(images) > MAX_REFERENCES:
        raise ValueError(f"At most {MAX_REFERENCES} reference images are supported, got {len(images)}.")
    prepared = []
    for image in images:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if min(image.size) < DIMENSION_GRID:
            raise ValueError(
                f"A reference image needs at least {DIMENSION_GRID} pixels on each side, got {image.size}."
            )
        prepared.append(
            PreparedReference(
                vae_image=_resize(image, REFERENCE_MIN_SHORT_EDGE, REFERENCE_MAX_SHORT_EDGE),
                vision_image=_resize(image, VISION_SHORT_EDGE, VISION_SHORT_EDGE),
            )
        )
    return prepared


@dataclass
class GenerationInputs:
    target_noise: torch.Tensor
    """``(1, C, latent_height, latent_width)`` float32 noise of the generated image."""
    reference_rows: torch.Tensor
    """``(num_reference_rows, C * 4)`` noised, packed reference rows in packed order; zero rows without references."""
    reference_grids: list[tuple[int, int]]
    """The ``(latent_height, latent_width)`` of every reference, for the packed layout."""


@torch.no_grad()
def draw_generation_inputs(
    vae,
    reference_images: list[Image.Image],
    latent_height: int,
    latent_width: int,
    generator: torch.Generator | None,
    device: torch.device,
) -> GenerationInputs:
    """Encode the references and draw the request's noise from one generator in the reference's order.

    The order is part of what a seed means: every reference's posterior sample (in reference order), then the
    generated image's noise, then every reference's augmentation noise. Drawing in any other order, or the
    posteriors off another generator, changes the image for the same seed. ``vae`` and ``device`` must agree.

    Each reference latent is the posterior sample rounded through float16, cropped to whole patches and
    normalized, then noised to ``t = 0.999``.
    """
    patch_h, patch_w = PATCH_SIZE[1:]
    reference_latents = []
    for image in reference_images:
        posterior = vae.encode(image_to_vae_pixels(image, device), return_dict=False)[0]
        latents = posterior.sample(generator=generator).to(torch.float16).float()
        latents = latents[..., : latents.shape[-2] // patch_h * patch_h, : latents.shape[-1] // patch_w * patch_w]
        reference_latents.append(normalize_latents(latents, vae.config))

    target_noise = randn_tensor(
        (1, vae.config.latent_channels, 1, latent_height, latent_width),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )[:, :, 0]
    reference_noise = [
        randn_tensor(latents.shape, generator=generator, device=device, dtype=torch.float32)
        for latents in reference_latents
    ]

    rows = [
        pack_latents(noise_reference(latents, noise))
        for latents, noise in zip(reference_latents, reference_noise, strict=True)
    ]
    reference_rows = (
        torch.cat(rows) if rows else torch.empty((0, vae.config.latent_channels * patch_h * patch_w), device=device)
    )
    return GenerationInputs(
        target_noise=target_noise,
        reference_rows=reference_rows,
        reference_grids=[tuple(latents.shape[-2:]) for latents in reference_latents],
    )
