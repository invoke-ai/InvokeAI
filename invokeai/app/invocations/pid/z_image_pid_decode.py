"""Z-Image PiD decode invocation.

Z-Image shares FLUX.1's 16-channel VAE, so the FLUX-trained PiD decoder
(``PiD_res2k_sr4x_official_flux_distill_4step``) is the correct choice for
Z-Image latents. This node replaces the regular Z-Image VAE decode with a
PiD super-resolution decode (4x scale, ~256×256 latent → 2048×2048 image
by default).

Z-Image normalizes its latents with the FLUX VAE constants, so the stored latent is already in the
FLUX-normalized space the FLUX decoder was trained on (``scale * (raw - shift)``, what the upstream
tokenizer encodes to) and goes to PiD unchanged.
"""

import torch
from einops import rearrange
from PIL import Image

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    Input,
    InputField,
    LatentsField,
    UIComponent,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.model import Gemma2EncoderField, PiDDecoderField, VAEField
from invokeai.app.invocations.pid._caption import encode_pid_caption
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.pid._src.networks.pid_net import PidNet
from invokeai.backend.pid.decode import (
    PiDDecodeConfig,
    PiDDecoder,
    assert_pid_decoder_matches_base,
    estimate_pid_decode_working_memory,
)


@invocation(
    "z_image_pid_decode",
    title="Latents to Image - Z-Image + PiD (4x SR)",
    tags=["latents", "image", "pid", "z-image", "upscale"],
    category="latents",
    version="1.0.1",
    classification=Classification.Prototype,
)
class ZImagePiDDecodeInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Decode a Z-Image latent with the PiD pixel-diffusion decoder.

    Produces a 4x super-resolved image in a single pass (Z-Image decoder is
    trained on FLUX.1 latents; ``sr_scale=4`` with the FLUX VAE's 8x spatial
    down-factor gives a 32x linear scale from latent to pixel).
    """

    latents: LatentsField = InputField(description=FieldDescriptions.latents, input=Input.Connection)
    prompt: str = InputField(
        description="Text prompt the latent was generated from. PiD conditions on it.",
        ui_component=UIComponent.Textarea,
    )
    gemma2_encoder: Gemma2EncoderField = InputField(
        title="Gemma-2 Encoder",
        description="Gemma-2 caption encoder. Required by PiD.",
        input=Input.Connection,
    )
    pid_decoder: PiDDecoderField = InputField(
        title="PiD Decoder",
        description="PiD FLUX decoder checkpoint.",
        input=Input.Connection,
    )
    vae: VAEField | None = InputField(
        default=None,
        title="VAE",
        description="Not used: PiD decodes the normalized latent directly. Kept so existing workflows "
        "that connect a VAE stay valid.",
        input=Input.Connection,
    )
    num_inference_steps: int = InputField(
        default=4,
        ge=1,
        le=4,
        description="Number of PiD distill steps. The released checkpoints are distilled for 4; the "
        "student schedule has only 4 transitions, so higher counts cannot add sampling steps.",
    )
    seed: int = InputField(default=0, description="Seed for the PiD decoder's noise.")

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> ImageOutput:
        # Fail fast if the connected decoder is for a different backbone. Z-Image has no dedicated PiD
        # decoder and reuses the FLUX one, so this node's backbone is FLUX and a FLUX decoder is required.
        assert_pid_decoder_matches_base(
            context.models.get_config(self.pid_decoder.decoder).base,
            BaseModelType.Flux,
            node_title="Z-Image PiD Decode",
        )

        latents = context.tensors.load(self.latents.latents_name)

        # 1) Encode caption with Gemma-2.
        caption_embs, caption_mask = encode_pid_caption(context, self.gemma2_encoder, self.prompt)

        # 2) Run PiD decode (the loader already returns a live PidNet).
        pid_info = context.models.load(self.pid_decoder.decoder)
        # Read once: the estimate and the decode must agree, or the cache reserves headroom for a
        # peak that will not happen (or too little for one that will).
        pid_memory_optimization = context.config.get().pid_memory_optimization
        estimated_working_memory = estimate_pid_decode_working_memory(
            latents,
            BaseModelType.Flux,
            pid_memory_optimization,
            pid_net=pid_info.model,
        )
        with pid_info.model_on_device(working_mem_bytes=estimated_working_memory) as (_, pid_net):
            if not isinstance(pid_net, PidNet):
                raise TypeError(f"Expected PidNet for PiD decoder, got {type(pid_net).__name__}.")
            device = pid_info.compute_device
            dtype = next(iter(pid_net.parameters())).dtype

            latent = latents.to(device=device, dtype=dtype)
            caption_embs = caption_embs.to(device=device, dtype=dtype)

            context.util.signal_progress("Running PiD decoder")
            decoder = PiDDecoder(pid_net, backbone=BaseModelType.Flux)
            x0 = decoder.decode(
                latent=latent,
                caption_embs=caption_embs,
                caption_mask=caption_mask,
                config=PiDDecodeConfig(
                    num_inference_steps=self.num_inference_steps,
                    seed=self.seed,
                    pid_memory_optimization=pid_memory_optimization,
                ),
                is_canceled=context.util.is_canceled,
            )
            context.logger.info(
                f"PiD output stats: shape={tuple(x0.shape)} dtype={x0.dtype} "
                f"raw[min={x0.min().item():.3f} max={x0.max().item():.3f} "
                f"mean={x0.mean().item():.3f} std={x0.float().std().item():.3f}] "
                f"nan_count={int(torch.isnan(x0).sum().item())} "
                f"inf_count={int(torch.isinf(x0).sum().item())}"
            )

        MemoryManager.reclaim_unused_memory(collect_cycles=False)

        # x0 is [B, 3, H, W] in [-1, 1]; convert the first item to a PIL image.
        img = rearrange(x0[0].clamp(-1, 1), "c h w -> h w c")
        img_pil = Image.fromarray((127.5 * (img + 1.0)).byte().cpu().numpy())

        # The sampler's last poll is behind us: a canceled session must not put an image in the gallery.
        if context.util.is_canceled():
            raise CanceledException
        image_dto = context.images.save(image=img_pil)
        return ImageOutput.build(image_dto)
