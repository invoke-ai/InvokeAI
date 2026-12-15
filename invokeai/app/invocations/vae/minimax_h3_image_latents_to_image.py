import torch
from PIL import Image

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import FieldDescriptions, Input, InputField, LatentsField, WithBoard, WithMetadata
from invokeai.app.invocations.model import VAEField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.minimax_h3_image.constants import VAE_SCALE_FACTOR
from invokeai.backend.minimax_h3_image.vae import decode_latents_to_uint8, estimate_minimax_h3_image_vae_working_memory
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager


@invocation(
    "minimax_h3_image_l2i",
    title="Latents to Image - MiniMax-H3-Image",
    tags=["latents", "image", "vae", "l2i", "minimax"],
    category="latents",
    version="1.0.0",
    classification=Classification.Prototype,
)
class MiniMaxH3ImageLatentsToImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Decodes MiniMax-H3-Image latents into an image. The VAE tiles by itself."""

    latents: LatentsField = InputField(description=FieldDescriptions.latents, input=Input.Connection)
    vae: VAEField = InputField(description=FieldDescriptions.vae, input=Input.Connection)

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ImageOutput:
        latents = context.tensors.load(self.latents.latents_name)
        vae_info = context.models.load(self.vae.vae)
        channels = vae_info.model.config.latent_channels
        if latents.dim() != 4 or latents.shape[0] != 1 or latents.shape[1] != channels:
            raise ValueError(
                f"MiniMax-H3-Image latents must be shaped (1, {channels}, H/{VAE_SCALE_FACTOR}, "
                f"W/{VAE_SCALE_FACTOR}); got {tuple(latents.shape)}."
            )
        height, width = latents.shape[-2] * VAE_SCALE_FACTOR, latents.shape[-1] * VAE_SCALE_FACTOR

        device = vae_info.compute_device
        working_memory = estimate_minimax_h3_image_vae_working_memory("decode", vae_info.model, height, width, device)

        with vae_info.model_on_device(working_memory=working_memory) as (_, vae):
            context.util.signal_progress("Running VAE decode")
            with torch.inference_mode():
                pixels = decode_latents_to_uint8(vae, latents.to(device))
            image = Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())

        MemoryManager.reclaim_unused_memory(collect_cycles=False)
        return ImageOutput.build(context.images.save(image=image))
