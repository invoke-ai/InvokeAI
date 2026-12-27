from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Literal

import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from PIL import Image

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import ImageField, Input, InputField, WithBoard, WithMetadata
from invokeai.app.invocations.model import ModelIdentifierField, VAEField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.flux.util import is_flux_family_vae, is_rgb_vae_config
from invokeai.backend.kandinsky_image_sr.sampling import (
    DEFAULT_CREATIVITY,
    LATENT_CHANNELS,
    LATENT_SIZE,
    MAX_CREATIVITY,
    TILE_SIZE,
    resolve_timestep,
)
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.kandinsky_image_sr.upscale import (
    Phase,
    TileFunction,
    decode_tile,
    encode_tile,
    padded_output_size,
    predict_tile,
    raise_for_other_vae_scale,
    tensor_to_pil,
    upscale_tiles,
)
from invokeai.backend.kandinsky_image_sr.working_memory import estimate_transformer_working_memory
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.taxonomy import ModelFormat, ModelType, SubModelType
from invokeai.backend.util.vae_tiling_scope import scoped_vae_tiling
from invokeai.backend.util.vae_working_memory import estimate_vae_working_memory_flux

# PIL's default `Image.MAX_IMAGE_PIXELS`: the bound that stays when something turns PIL's own check off.
_DEFAULT_MAX_IMAGE_PIXELS = 89_478_485


@invocation(
    "kandinsky_image_sr_upscale",
    title="Kandinsky ImageSR Upscale",
    tags=["upscale", "image", "super-resolution", "kandinsky"],
    category="upscale",
    version="1.0.0",
)
class KandinskyImageSRUpscaleInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Upscale an image 2x or 4x, or enhance it at its size (1x), with Kandinsky ImageSR 2.0's one-step diffusion."""

    image: ImageField = InputField(description="The image to upscale.")
    model: ModelIdentifierField = InputField(
        title="Kandinsky ImageSR Model",
        description="The Kandinsky ImageSR model: the Diffusers folder, or a single-file transformer (GGUF, INT8 ConvRot or FP8).",
        ui_model_type=ModelType.KandinskyImageSR,
    )
    vae: VAEField | None = InputField(
        default=None,
        description="A FLUX.1 VAE. Required by the single-file builds, which hold only the transformer; a "
        "Diffusers model uses its own VAE unless one is connected here.",
        input=Input.Connection,
    )
    upscale_factor: Literal[1, 2, 4] = InputField(
        default=4, description="Output size over input size. 1 enhances the image at its own size."
    )
    creativity: int = InputField(
        default=DEFAULT_CREATIVITY,
        ge=0,
        le=MAX_CREATIVITY,
        description="How much detail the model may invent: 0 stays closest to the input, 8 changes the most.",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name, mode="RGB")
        self._raise_for_canvas_size(image)

        vae_info = self._load_vae(context)
        transformer_info = context.models.load(
            self.model.model_copy(update={"submodel_type": SubModelType.Transformer})
        )
        transformer = transformer_info.model
        if not isinstance(transformer, KandinskyImageSRBakedTransformer3DModel):
            raise TypeError(f"Expected the Kandinsky ImageSR transformer, got {type(transformer).__name__}.")
        timestep = resolve_timestep(self.upscale_factor, self.creativity, transformer.baked_timesteps)

        def on_tile(phase: Phase, step: int, total: int) -> None:
            if context.util.is_canceled():
                raise CanceledException
            tiles = total // 3
            context.util.signal_progress(f"{phase} tile {step % tiles + 1}/{tiles}", step / total)

        output = upscale_tiles(
            image,
            self.upscale_factor,
            timestep,
            encode=_vae_phase(vae_info, "encode"),
            predict=_transformer_phase(transformer_info, timestep),
            decode=_vae_phase(vae_info, "decode"),
            on_tile=on_tile,
        )
        # The last check ran before the final tile's decode, which can be long, and the conversion is not short either.
        result = tensor_to_pil(output)
        if context.util.is_canceled():
            raise CanceledException
        image_dto = context.images.save(image=result)
        return ImageOutput.build(image_dto)

    def _raise_for_canvas_size(self, image: Image.Image) -> None:
        """Refuse a run whose canvas would exceed what an image may have. The canvas, not the result, bounds the work:
        an input narrower than one tile is padded to it, so a thin strip would otherwise run thousands of tiles.

        The bound is PIL's `MAX_IMAGE_PIXELS`, which InvokeAI keeps: a larger result warns as a decompression bomb
        whenever it is opened again, and one twice that size does not open at all. A node pack can turn that check off
        (`None`); PIL's default then still bounds the work."""
        limit = Image.MAX_IMAGE_PIXELS or _DEFAULT_MAX_IMAGE_PIXELS
        height, width = padded_output_size(image.height, image.width, self.upscale_factor)
        if height * width <= limit:
            return
        advice = (
            "Use a smaller input." if self.upscale_factor == 1 else "Use a lower upscale factor or a smaller input."
        )
        if (height, width) == (image.height * self.upscale_factor, image.width * self.upscale_factor):
            size = f"A {width}x{height} result"
        else:
            size = (
                f"Kandinsky ImageSR works on at least {TILE_SIZE // self.upscale_factor}px per side, so this "
                f"{image.width}x{image.height} image needs a {width}x{height} canvas, which"
            )
        raise ValueError(f"{size} is larger than the {limit:,} pixels an image may have. {advice}")

    def _load_vae(self, context: InvocationContext) -> LoadedModel:
        """The connected VAE, or else the Diffusers folder's own, checked before the transformer is loaded."""
        if self.vae is not None:
            identifier = self.vae.vae
        elif context.models.get_config(self.model).format is ModelFormat.Diffusers:
            identifier = self.model.model_copy(update={"submodel_type": SubModelType.VAE})
        else:
            raise ValueError(
                f"{self.model.name} holds only the Kandinsky ImageSR transformer. Connect a FLUX.1 VAE to the node."
            )
        vae_info = context.models.load(identifier)
        if not is_flux_family_vae(vae_info.model):
            raise ValueError(
                f"{identifier.name} is not a FLUX.1 VAE: its latents are scaled and shifted differently. Kandinsky "
                "ImageSR works in the FLUX.1 latent space; connect the FLUX.1 VAE (FLUX.1-schnell_ae)."
            )
        # A single decoded channel would be broadcast over red, green and blue.
        config = vae_info.model.config
        if not is_rgb_vae_config(config):
            raise ValueError(
                f"{identifier.name} has in_channels {config.get('in_channels')!r} and out_channels "
                f"{config.get('out_channels')!r}, not 3 and 3. Kandinsky ImageSR works on RGB images; connect the "
                "FLUX.1 VAE (FLUX.1-schnell_ae)."
            )
        # A tiny autoencoder can carry the FLUX.1 constants, and the VAE phases call an `AutoencoderKL`.
        if not isinstance(vae_info.model, AutoencoderKL):
            raise ValueError(
                f"{identifier.name} loads as {type(vae_info.model).__name__}, not as an AutoencoderKL. Connect the "
                "FLUX.1 VAE (FLUX.1-schnell_ae)."
            )
        try:
            raise_for_other_vae_scale(config)
        except ValueError as e:
            raise ValueError(f"{identifier.name} {e}. Connect the FLUX.1 VAE (FLUX.1-schnell_ae).") from None
        return vae_info


@contextmanager
def _vae_phase(vae_info: LoadedModel, operation: Literal["encode", "decode"]) -> Iterator[TileFunction]:
    """The VAE locked on its device, untiled, for `encode_tile` or `decode_tile` one tile per call."""
    side = TILE_SIZE if operation == "encode" else LATENT_SIZE
    channels = 3 if operation == "encode" else LATENT_CHANNELS
    device = vae_info.compute_device
    estimate = estimate_vae_working_memory_flux(
        operation, image_tensor=torch.empty(1, channels, side, side, device="meta"), vae=vae_info.model, device=device
    )
    with vae_info.model_on_device(working_memory=estimate) as (_, vae):
        assert isinstance(vae, AutoencoderKL)
        with scoped_vae_tiling(vae, None):
            yield partial(encode_tile if operation == "encode" else decode_tile, vae, device=device)


@contextmanager
def _transformer_phase(transformer_info: LoadedModel, timestep: float) -> Iterator[TileFunction]:
    """The transformer locked on its device, for `predict_tile` one latent per call."""
    device = transformer_info.compute_device
    estimate = estimate_transformer_working_memory(transformer_info.model, device)
    with transformer_info.model_on_device(working_memory=estimate) as (_, transformer):
        assert isinstance(transformer, KandinskyImageSRBakedTransformer3DModel)
        yield partial(predict_tile, transformer, timestep=timestep, device=device)
