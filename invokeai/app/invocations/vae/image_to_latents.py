from collections.abc import Callable
from contextlib import nullcontext
from functools import singledispatchmethod
from typing import Literal

import einops
import torch
from diffusers.models.attention_processor import (
    AttnProcessor2_0,
    LoRAAttnProcessor2_0,
    LoRAXFormersAttnProcessor,
    XFormersAttnProcessor,
)
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    Input,
    InputField,
)
from invokeai.app.invocations.model import BaseModelType, VAEField
from invokeai.app.invocations.primitives import LatentsOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.stable_diffusion.diffusers_pipeline import image_resized_to_grid_as_tensor
from invokeai.backend.stable_diffusion.vae_tiling import patch_vae_tiling_params
from invokeai.backend.util.sd_vae_precision import raise_on_float16_overflow, run_with_float16_fallback
from invokeai.backend.util.vae_working_memory import SD_VAE_TILE_OVERLAP_FACTOR, estimate_vae_working_memory_sd15_sdxl

"""
SDXL VAE color compensation values determined experimentally to reduce color drift.
If more reliable values are found in the future (e.g. individual color channels), they can be updated.
SD1.5, TAESD, TAESDXL VAEs distort in less predictable ways, so no compensation is offered at this time.
"""
COMPENSATION_OPTIONS = Literal["None", "SDXL"]
COLOR_COMPENSATION_MAP = {"None": [1, 0], "SDXL": [1.015, -0.002]}


@invocation(
    "i2l",
    title="Image to Latents - SD1.5, SDXL",
    tags=["latents", "image", "vae", "i2l"],
    category="latents",
    version="1.2.0",
)
class ImageToLatentsInvocation(BaseInvocation):
    """Encodes an image into latents."""

    image: ImageField = InputField(
        description="The image to encode",
    )
    vae: VAEField = InputField(
        description=FieldDescriptions.vae,
        input=Input.Connection,
    )
    tiled: bool = InputField(default=False, description=FieldDescriptions.tiled)
    # NOTE: tile_size = 0 is a special value. We use this rather than `int | None`, because the workflow UI does not
    # offer a way to directly set None values.
    tile_size: int = InputField(default=0, multiple_of=8, description=FieldDescriptions.vae_tile_size)
    fp32: bool = InputField(default=False, description=FieldDescriptions.fp32)
    color_compensation: COMPENSATION_OPTIONS = InputField(
        default="None",
        description="Apply VAE scaling compensation when encoding images (reduces color drift).",
    )

    @classmethod
    def vae_encode(
        cls,
        vae_info: LoadedModel,
        upcast: bool,
        tiled: bool,
        image_tensor: torch.Tensor,
        tile_size: int = 0,
    ) -> torch.Tensor:
        """Encode `image_tensor` with the SD1.5/SDXL VAE `vae_info`. A VAE that overflows in fp16 is rerun in the
        fallback dtype on this same `vae_info`: a caller that holds one cannot give the rerun a fresh load, so a model
        dropped from the cache meanwhile (no RAM copy to restore it from) is reused with its rounded weights. Nodes use
        `vae_encode_from`, which loads the VAE for each attempt."""
        return cls.vae_encode_from(lambda: vae_info, upcast, tiled, image_tensor, tile_size)

    @classmethod
    def vae_encode_from(
        cls,
        load: Callable[[], LoadedModel],
        upcast: bool,
        tiled: bool,
        image_tensor: torch.Tensor,
        tile_size: int = 0,
    ) -> torch.Tensor:
        """Encode `image_tensor` with the SD1.5/SDXL VAE `load()` returns, loading it again for the rerun of an fp16
        overflow (`run_with_float16_fallback`): the estimate prices the dtype the rerun casts to, which may need more
        than fp16 did. `load` is called once per attempt, and the caller keeps no reference to what it returned."""
        return run_with_float16_fallback(
            load,
            "encode",
            upcast,
            lambda vae_info, run_dtype: cls._vae_encode_once(vae_info, run_dtype, tiled, image_tensor, tile_size),
        )

    @classmethod
    def _vae_encode_once(
        cls,
        vae_info: LoadedModel,
        run_dtype: torch.dtype,
        tiled: bool,
        image_tensor: torch.Tensor,
        tile_size: int,
    ) -> torch.Tensor:
        """One encode in `run_dtype`. Raises `Float16Overflow` when an fp16 encode is not
        finite."""
        assert isinstance(vae_info.model, (AutoencoderKL, AutoencoderTiny)), "VAE must be of type SD-1.5 or SDXL"
        estimated_working_memory = estimate_vae_working_memory_sd15_sdxl(
            operation="encode",
            image_tensor=image_tensor,
            vae=vae_info.model,
            tile_size=tile_size if tiled else None,
            run_dtype=run_dtype,
            device=vae_info.compute_device,
        )
        with vae_info.model_on_device(working_memory=estimated_working_memory) as (_, vae):
            assert isinstance(vae, (AutoencoderKL, AutoencoderTiny)), "VAE must be of type SD-1.5 or SDXL"
            orig_dtype = vae.dtype
            # The dtype the estimate above priced.
            vae.to(dtype=run_dtype)
            if run_dtype == torch.float32:
                use_torch_2_0_or_xformers = hasattr(vae.decoder, "mid_block") and isinstance(
                    vae.decoder.mid_block.attentions[0].processor,
                    (
                        AttnProcessor2_0,
                        XFormersAttnProcessor,
                        LoRAXFormersAttnProcessor,
                        LoRAAttnProcessor2_0,
                    ),
                )
                # if xformers or torch_2_0 is used attention block does not need
                # to be in float32 which can save lots of memory
                if use_torch_2_0_or_xformers:
                    vae.post_quant_conv.to(orig_dtype)
                    vae.decoder.conv_in.to(orig_dtype)
                    vae.decoder.mid_block.to(orig_dtype)
                # else:
                #    latents = latents.float()

            if tiled:
                vae.enable_tiling()
            else:
                vae.disable_tiling()

            tiling_context = nullcontext()
            if tile_size > 0:
                tiling_context = patch_vae_tiling_params(
                    vae,
                    tile_sample_min_size=tile_size,
                    tile_overlap_factor=SD_VAE_TILE_OVERLAP_FACTOR,
                )

            # The VAE's intended compute device, as in `l2i`: a cpu_only VAE is not on the session device, and the
            # current parameter residency is not it either under partial loading (see #9373).
            image_tensor = image_tensor.to(device=vae_info.compute_device, dtype=vae.dtype)
            with torch.inference_mode(), tiling_context:
                latents = ImageToLatentsInvocation._encode_to_tensor(vae, image_tensor)
                raise_on_float16_overflow(latents, run_dtype)

            latents = vae.config.scaling_factor * latents
            latents = latents.to(dtype=orig_dtype)

        return latents

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LatentsOutput:
        image = context.images.get_pil(self.image.image_name)

        image_tensor = image_resized_to_grid_as_tensor(image.convert("RGB"))

        if (
            self.color_compensation != "None"
            and context.models.get_config(self.vae.vae).base == BaseModelType.StableDiffusionXL
        ):
            scale, bias = COLOR_COMPENSATION_MAP[self.color_compensation]
            image_tensor = image_tensor * scale + bias

        if image_tensor.dim() == 3:
            image_tensor = einops.rearrange(image_tensor, "c h w -> 1 c h w")

        context.util.signal_progress("Running VAE encoder")
        latents = self.vae_encode_from(
            load=lambda: context.models.load(self.vae.vae),
            upcast=self.fp32,
            tiled=self.tiled or context.config.get().force_tiled_decode,
            image_tensor=image_tensor,
            tile_size=self.tile_size,
        )

        latents = latents.to("cpu")
        name = context.tensors.save(tensor=latents)
        return LatentsOutput.build(latents_name=name, latents=latents, seed=None)

    @singledispatchmethod
    @staticmethod
    def _encode_to_tensor(vae: AutoencoderKL, image_tensor: torch.FloatTensor) -> torch.FloatTensor:
        assert isinstance(vae, torch.nn.Module)
        image_tensor_dist = vae.encode(image_tensor).latent_dist
        latents: torch.Tensor = image_tensor_dist.mode().to(dtype=vae.dtype)
        return latents

    @_encode_to_tensor.register
    @staticmethod
    def _(vae: AutoencoderTiny, image_tensor: torch.FloatTensor) -> torch.FloatTensor:
        assert isinstance(vae, torch.nn.Module)
        latents: torch.FloatTensor = vae.encode(image_tensor).latents
        return latents
