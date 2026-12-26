from contextlib import nullcontext

import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny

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
from invokeai.app.invocations.vae.precise_io import precise_decode_raster, save_decoded_image
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.stable_diffusion.extensions.seamless import SeamlessExt
from invokeai.backend.stable_diffusion.vae_tiling import patch_vae_tiling_params
from invokeai.backend.util.vae_working_memory import (
    SD_VAE_TILE_OVERLAP_FACTOR,
    estimate_vae_working_memory_sd15_sdxl,
    sd_vae_run_dtype,
)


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

        vae_info = context.models.load(self.vae.vae)
        assert isinstance(vae_info.model, (AutoencoderKL, AutoencoderTiny))
        estimated_working_memory = estimate_vae_working_memory_sd15_sdxl(
            operation="decode",
            image_tensor=latents,
            vae=vae_info.model,
            tile_size=self.tile_size if use_tiling else None,
            fp32=self.fp32,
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
            # fp32 when asked, and on the CPU (e.g. when the VAE is configured cpu_only): fp16 conv does run on CPU with
            # the pinned torch, but it's much slower than fp32 there, and SD/SDXL VAE has known fp16 overflow issues
            # that produce black images — fp32 avoids both. fp16 otherwise. The estimate above priced the same rule.
            run_dtype = sd_vae_run_dtype("decode", self.fp32, device)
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
                unit_image = image / 2 + 0.5  # denormalize
                # we always cast to float32 as this does not cause significant overhead and is compatible with bfloat16
                np_image = unit_image.clamp(0, 1).cpu().permute(0, 2, 3, 1).float().numpy()
                legacy = VaeImageProcessor.numpy_to_pil(np_image)[0]
                # The unclamped output keeps what the gallery PNG clips (overshoot), at the decode precision.
                raster = precise_decode_raster(context, unit_image)
                # Nothing from the decode stays on the device past the model block (the cache empties below).
                del image, unit_image, latents, np_image

        MemoryManager.reclaim_unused_memory(collect_cycles=False)

        image_dto = save_decoded_image(context, legacy, raster)

        return ImageOutput.build(image_dto)
