import torch
from PIL import Image as PILImage

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    Input,
    InputField,
    LatentsField,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.model import VAEField
from invokeai.app.invocations.primitives import LatentsOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.minimax_h3_image.constants import DIMENSION_GRID
from invokeai.backend.minimax_h3_image.vae import encode_image_to_latents, estimate_minimax_h3_image_vae_working_memory
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager


@invocation(
    "minimax_h3_image_i2l",
    title="Image to Latents - MiniMax-H3-Image",
    tags=["image", "latents", "vae", "i2l", "minimax"],
    category="image",
    version="1.0.0",
    classification=Classification.Prototype,
)
class MiniMaxH3ImageImageToLatentsInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Encodes an image into MiniMax-H3-Image latents, normalized with the VAE's per-channel statistics.

    An image whose sides are not multiples of 32 (the VAE's 16x compression times the transformer's 2x2 patches) is
    resized, crop-free, down to the next multiple, as the other families' encode nodes do. The VAE tiles by itself.
    """

    image: ImageField = InputField(description="The image to encode.")
    vae: VAEField = InputField(description=FieldDescriptions.vae, input=Input.Connection)

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LatentsOutput:
        image = context.images.get_pil(self.image.image_name)
        width, height = image.width // DIMENSION_GRID * DIMENSION_GRID, image.height // DIMENSION_GRID * DIMENSION_GRID
        if width == 0 or height == 0:
            raise ValueError(
                f"MiniMax-H3-Image encodes images of at least {DIMENSION_GRID}x{DIMENSION_GRID}; this one is {image.size}."
            )
        if (width, height) != image.size:
            image = image.resize((width, height), resample=PILImage.Resampling.LANCZOS)

        vae_info = context.models.load(self.vae.vae)
        device = vae_info.compute_device
        working_memory = estimate_minimax_h3_image_vae_working_memory("encode", vae_info.model, height, width, device)

        with vae_info.model_on_device(working_memory=working_memory) as (_, vae):
            context.util.signal_progress("Running VAE encode")
            with torch.inference_mode():
                latents = encode_image_to_latents(vae, image, device).cpu()

        MemoryManager.reclaim_unused_memory(collect_cycles=False)
        name = context.tensors.save(tensor=latents)
        return LatentsOutput(latents=LatentsField(latents_name=name, seed=None), width=width, height=height)
