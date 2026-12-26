from contextlib import nullcontext

import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny
from PIL import Image

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    Input,
    InputField,
    LatentsField,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.model import VAEField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.stable_diffusion.extensions.seamless import SeamlessExt
from invokeai.backend.stable_diffusion.vae_tiling import patch_vae_tiling_params
from invokeai.backend.util.sd_vae_precision import raise_on_float16_overflow, run_with_float16_fallback
from invokeai.backend.util.vae_working_memory import SD_VAE_TILE_OVERLAP_FACTOR, estimate_vae_working_memory_sd15_sdxl


@invocation(
    "l2i",
    title="Latents to Image - SD1.5, SDXL",
    tags=["latents", "image", "vae", "l2i"],
    category="latents",
    version="1.3.2",
)
class LatentsToImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Generates an image from latents."""

    latents: LatentsField = InputField(
        description=FieldDescriptions.latents,
        input=Input.Connection,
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

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ImageOutput:
        # The node returns the first image only, so decode only the first sample: the VAE and its working-memory
        # estimate see a batch of one however many samples the latents carry.
        latents = context.tensors.load(self.latents.latents_name)[:1]

        use_tiling = self.tiled or context.config.get().force_tiled_decode

        # Latents that are not finite already (a NaN from the denoise) give a black image in any dtype: they say nothing
        # about the VAE, which must neither be rerun nor remembered as overflowing in float16.
        latents_finite = bool(torch.isfinite(latents).all())
        if not latents_finite:
            context.logger.warning(
                "The latents given to the VAE are not finite (NaN or inf), so the image will be black. The denoise "
                "that made them produced them; the VAE is not at fault."
            )
        # A VAE that overflows in fp16 is rerun whole, estimate and window included, in the fallback dtype
        # (`sd_vae_precision`): the estimate prices the dtype the rerun casts to, which may need more than fp16 did.
        # Every attempt loads the VAE itself, and none is kept here: the rerun must not find the first one alive.
        image = run_with_float16_fallback(
            lambda: context.models.load(self.vae.vae),
            "decode",
            self.fp32,
            lambda vae_info, run_dtype: self._decode(context, latents, vae_info, run_dtype, use_tiling, latents_finite),
        )

        image_dto = context.images.save(image=image)

        return ImageOutput.build(image_dto)

    def _decode(
        self,
        context: InvocationContext,
        latents: torch.Tensor,
        vae_info: LoadedModel,
        run_dtype: torch.dtype,
        use_tiling: bool,
        latents_finite: bool,
    ) -> Image.Image:
        """One decode of the latents in `run_dtype`. Raises `Float16Overflow` when an fp16 decode of finite latents is
        not finite."""
        assert isinstance(vae_info.model, (AutoencoderKL, AutoencoderTiny))
        estimated_working_memory = estimate_vae_working_memory_sd15_sdxl(
            operation="decode",
            image_tensor=latents,
            vae=vae_info.model,
            tile_size=self.tile_size if use_tiling else None,
            run_dtype=run_dtype,
            device=vae_info.compute_device,
        )
        with (
            SeamlessExt.static_patch_model(vae_info.model, self.vae.seamless_axes),
            vae_info.model_on_device(working_memory=estimated_working_memory) as (_, vae),
        ):
            context.util.signal_progress("Running VAE decoder")
            assert isinstance(vae, (AutoencoderKL, AutoencoderTiny))
            # Use the VAE's intended compute device (CUDA/MPS, or CPU if configured cpu_only). Do NOT infer it from
            # current param residency: partial loading may have temporarily offloaded all weights to RAM, which would
            # wrongly place the latents (and thus the whole decode) on the CPU (see #9373).
            device = vae_info.compute_device
            latents = latents.to(device)
            # `run_dtype` is fp32 when asked, and on the CPU (e.g. when the VAE is configured cpu_only): fp16 conv does
            # run on CPU with the pinned torch, but it's much slower than fp32 there. Otherwise the server's half
            # precision, fp16 or bf16, and bf16 for a VAE known to overflow in fp16. The estimate above priced it.
            vae.to(dtype=run_dtype)
            latents = latents.to(dtype=run_dtype)

            if use_tiling:
                vae.enable_tiling()
            else:
                vae.disable_tiling()

            tiling_context = nullcontext()
            if self.tile_size > 0:
                tiling_context = patch_vae_tiling_params(
                    vae,
                    tile_sample_min_size=self.tile_size,
                    tile_overlap_factor=SD_VAE_TILE_OVERLAP_FACTOR,
                )

            # clear memory as vae decode can request a lot
            MemoryManager.reclaim_unused_memory(collect_cycles=False)

            with torch.inference_mode(), tiling_context:
                # copied from diffusers pipeline
                latents = latents / vae.config.scaling_factor
                image = vae.decode(latents, return_dict=False)[0]
                if latents_finite:
                    raise_on_float16_overflow(image, run_dtype)
                image = (image / 2 + 0.5).clamp(0, 1)  # denormalize
                # we always cast to float32 as this does not cause significant overhead and is compatible with bfloat16
                np_image = image.cpu().permute(0, 2, 3, 1).float().numpy()

                image = VaeImageProcessor.numpy_to_pil(np_image)[0]

        MemoryManager.reclaim_unused_memory(collect_cycles=False)
        return image
