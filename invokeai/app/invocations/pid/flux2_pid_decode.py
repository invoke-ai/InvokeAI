"""FLUX.2 Klein PiD decode invocation.

Replaces the regular FLUX.2 VAE decode with the PiD pixel-diffusion super-res
decoder (``PiD_res2k[to4k]_sr4x_official_flux2_distill_4step``). Produces a 4x
super-resolved image from a FLUX.2 latent in a single 4-step distill pass. The
4B and 9B FLUX.2 Klein variants share the same 32-channel VAE, so this one node
covers both.

Latent layout and normalization (the important difference from the FLUX.1 node):

* ``flux2_denoise`` stores an *unpacked* ``(B, 32, H/8, W/8)`` latent that is
  already **BN-denormalized** - the raw latent the FLUX.2 VAE's conv decoder
  consumes.
* PiD's FLUX.2 backbone was trained on what the upstream FLUX.2 tokenizer encodes
  to: the 2x2-patchified ``(B, 128, H/16, W/16)`` latent, **BN-normalized** with
  the VAE's running statistics. ``pack_flux2_latent_for_pid`` restores that, so
  this node needs the FLUX.2 VAE for its BatchNorm statistics.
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
from invokeai.backend.flux2.latent_norm import load_vae_bn_stats
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.pid._src.networks.pid_net import PidNet
from invokeai.backend.pid.decode import (
    PiDDecodeConfig,
    PiDDecoder,
    assert_pid_decoder_matches_base,
    estimate_pid_decode_working_memory,
    pack_flux2_latent_for_pid,
)


@invocation(
    "flux2_pid_decode",
    title="Latents to Image - FLUX.2 + PiD (4x SR)",
    tags=["latents", "image", "pid", "flux2", "klein", "upscale"],
    category="latents",
    version="1.1.0",
    classification=Classification.Prototype,
)
class Flux2PiDDecodeInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Decode a FLUX.2 Klein latent with the PiD pixel-diffusion decoder.

    Produces a 4x super-resolved image in a single pass. The stored FLUX.2 latent
    is patchified from ``(B, 32, H/8, W/8)`` to ``(B, 128, H/16, W/16)`` and
    BN-normalized with the VAE's statistics, the form PiD's FLUX.2 backbone expects.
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
        description="PiD FLUX.2 decoder checkpoint.",
        input=Input.Connection,
    )
    vae: VAEField = InputField(
        title="VAE",
        description="FLUX.2 VAE. Its BatchNorm statistics normalize the latent the way PiD was trained on.",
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
        # Fail fast if the connected decoder is for a different backbone (the base-agnostic loader lets
        # the Nodes editor wire any PiD decoder into this FLUX.2-specific node).
        assert_pid_decoder_matches_base(
            context.models.get_config(self.pid_decoder.decoder).base,
            BaseModelType.Flux2,
            node_title="FLUX.2 PiD Decode",
        )

        latents = context.tensors.load(self.latents.latents_name)

        # 1) Patchify and BN-normalize the stored latent into the form PiD's FLUX.2 backbone was trained on.
        bn_stats = load_vae_bn_stats(context.models.load(self.vae.vae))
        if bn_stats is None:
            raise ValueError(
                "FLUX.2 PiD decode needs the FLUX.2 VAE's BatchNorm statistics to normalize the latent, "
                "but the connected VAE has none. Connect the FLUX.2 VAE."
            )
        packed = pack_flux2_latent_for_pid(latents, *bn_stats)
        context.logger.info(
            f"FLUX.2 PiD decode: stored latent shape={tuple(latents.shape)} -> packed for PiD "
            f"shape={tuple(packed.shape)} (expect [B, 128, H/16, W/16]) dtype={packed.dtype}"
        )

        # 2) Encode caption with Gemma-2.
        caption_embs, caption_mask = encode_pid_caption(context, self.gemma2_encoder, self.prompt)

        # 3) Run PiD decode (the loader already returns a live PidNet).
        pid_info = context.models.load(self.pid_decoder.decoder)
        # The working-memory estimate scales with the OUTPUT pixel count, so it must see the PACKED latent
        # (spatial H/16), not the unpacked one - otherwise it over-reserves by 4x.
        # Read once: the estimate and the decode must agree, or the cache reserves headroom for a
        # peak that will not happen (or too little for one that will).
        pid_memory_optimization = context.config.get().pid_memory_optimization
        estimated_working_memory = estimate_pid_decode_working_memory(
            packed,
            BaseModelType.Flux2,
            pid_memory_optimization,
            pid_net=pid_info.model,
        )
        with pid_info.model_on_device(working_mem_bytes=estimated_working_memory) as (_, pid_net):
            if not isinstance(pid_net, PidNet):
                raise TypeError(f"Expected PidNet for PiD decoder, got {type(pid_net).__name__}.")
            device = pid_info.compute_device
            dtype = next(iter(pid_net.parameters())).dtype

            latent = packed.to(device=device, dtype=dtype)
            caption_embs = caption_embs.to(device=device, dtype=dtype)

            context.util.signal_progress("Running PiD decoder")
            decoder = PiDDecoder(pid_net, backbone=BaseModelType.Flux2)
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

        MemoryManager.reclaim_unused_memory(collect_cycles=False)

        img = rearrange(x0[0].clamp(-1, 1), "c h w -> h w c")
        img_pil = Image.fromarray((127.5 * (img + 1.0)).byte().cpu().numpy())
        # The sampler's last poll is behind us: a canceled session must not put an image in the gallery.
        if context.util.is_canceled():
            raise CanceledException
        image_dto = context.images.save(image=img_pil)
        return ImageOutput.build(image_dto)
