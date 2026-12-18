import torch

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import FieldDescriptions, Input, InputField, LatentsField, WithBoard, WithMetadata
from invokeai.app.invocations.model import VAEField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.qwen_image_2_1.vae import (
    SPATIAL_SCALE,
    choose_tile_size,
    estimate_working_memory,
    tile_size_for_the_room_left,
    to_image,
)
from invokeai.backend.util.qwen_image_vae import patch_qwen_image_vae_tiling


@invocation(
    "qwen_image_2_1_l2i",
    title="Latents to Image - Qwen-Image-2.1",
    tags=["latents", "image", "vae", "l2i", "qwen_image_2_1"],
    category="latents",
    version="1.0.0",
    classification=Classification.Prototype,
)
class QwenImage21LatentsToImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Decodes Qwen-Image-2.1 latents into an image. Opaque results are saved as RGB, transparent ones as RGBA."""

    latents: LatentsField = InputField(description=FieldDescriptions.latents, input=Input.Connection)
    vae: VAEField = InputField(description=FieldDescriptions.vae, input=Input.Connection)
    tiled: bool = InputField(default=False, description=FieldDescriptions.tiled)
    # 0 means "pick for the image and the device": the largest of 1024/768/512 that fits. Small tiles leave visible
    # seams.
    tile_size: int = InputField(default=0, ge=0, multiple_of=16, description=FieldDescriptions.vae_tile_size)

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ImageOutput:
        latents = context.tensors.load(self.latents.latents_name)
        if latents.dim() == 5:
            latents = latents.squeeze(2)
        height, width = latents.shape[-2] * SPATIAL_SCALE, latents.shape[-1] * SPATIAL_SCALE

        vae_info = context.models.load(self.vae.vae)
        device = vae_info.compute_device
        config = context.config.get()
        element_size = next(vae_info.model.parameters()).element_size()
        tiled = self.tiled or config.force_tiled_decode
        auto_tile = config.auto_tiled_decode
        tile_size = choose_tile_size(
            "decode",
            height,
            width,
            element_size,
            vae_info,
            tiled=tiled,
            tile_size=self.tile_size,
            auto_tile=auto_tile,
        )
        working_memory = estimate_working_memory("decode", height, width, tile_size, element_size, device)

        with vae_info.model_on_device(working_memory=working_memory) as (_, vae):
            tile_size = tile_size_for_the_room_left(
                "decode",
                height,
                width,
                element_size,
                vae_info,
                tile_size,
                tiled=tiled,
                tile_size=self.tile_size,
                auto_tile=auto_tile,
            )
            context.util.signal_progress("Running VAE")
            # Denormalized in the VAE's dtype, as the pipeline does: the latents cast first, the float32 statistics
            # cast to them, so a bf16 decode reads the same input as the pipeline's. The device is the VAE's
            # configured one, not the residency of its weights, which partial loading may have moved to the CPU.
            z = latents.to(device=device, dtype=vae.dtype).unsqueeze(2)
            mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device, z.dtype)
            std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(device, z.dtype)
            z = z * std + mean
            MemoryManager.reclaim_unused_memory(collect_cycles=False)
            with torch.inference_mode(), patch_qwen_image_vae_tiling(vae, tile_size, SPATIAL_SCALE):
                decoded = vae.decode(z, return_dict=False)[0][0, :, 0]
            image = to_image(decoded)

        MemoryManager.reclaim_unused_memory(collect_cycles=False)
        return ImageOutput.build(context.images.save(image=image))
