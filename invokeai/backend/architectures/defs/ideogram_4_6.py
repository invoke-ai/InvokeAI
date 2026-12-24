"""What the ideogram-4-6 architecture declares."""

from invokeai.backend.architectures.facets.conditioning import ConditioningFacet
from invokeai.backend.architectures.facets.default_settings import DefaultSettingsFacet
from invokeai.backend.architectures.facets.features import FeaturesFacet, NegativePrompt
from invokeai.backend.architectures.facets.latent_space import FLUX2_32, LatentSpaceFacet
from invokeai.backend.architectures.facets.modality import ModalityFacet
from invokeai.backend.architectures.facets.vae import VaeCompatibility, VaeFacet
from invokeai.backend.architectures.registry import register
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Ideogram46ConditioningInfo

register(
    BaseModelType.Ideogram46,
    # Ideogram 4.6 decodes with the FLUX.2 autoencoder, so it shares that latent space and its previews.
    LatentSpaceFacet(FLUX2_32),
    ConditioningFacet(Ideogram46ConditioningInfo),
    # Diffusers' `Ideogram46Pipeline` defaults: 12 steps and no classifier-free guidance (one transformer pass per
    # step). The pipeline's own default size is 2048x2048; 1024x1024 is the starting size every architecture here
    # offers, and the model takes anything up to 4096x4096 pixels in total.
    DefaultSettingsFacet(
        {None: MainModelDefaultSettings(scheduler="euler", steps=12, cfg_scale=1.0, width=1024, height=1024)}
    ),
    VaeFacet(
        frozenset(
            {
                # The same 32-channel autoencoder as FLUX.2 and Ideogram 4. No VAE config class produces
                # `ideogram-4-6`: the released file identifies as a FLUX.2 VAE.
                VaeCompatibility(BaseModelType.Flux2),
            }
        )
    ),
    # Reference images turn txt2img into an edit natively; img2img, inpaint and outpaint are InvokeAI's usual
    # flow-matching start-latents and mask paths, which the diffusers pipeline does not offer.
    ModalityFacet(frozenset({"txt2img", "img2img", "inpaint", "outpaint"}), metadata_slug="ideogram46"),
    FeaturesFacet(
        # The released model runs without guidance: one pass per step, no negative prompt. Above 1.0 the node adds the
        # pipeline's negative-prompt pass for weights (a LoRA trained with caption dropout) that were trained for it.
        negative_prompt=NegativePrompt(visible=True, usage="cfg-gated"),
        # VAE downscale 8 x patch size 2. `ideogram46_denoise.width` / `.height` use the same `multiple_of`.
        dimension_grid=16,
        guidance_label="CFG",
        guidance_max=20.0,
        scheduler_set="flow",
        # The pipeline caps the packed reference tokens, not the number of images (`max_reference_tokens` 20480, i.e. 20
        # references at 1024x1024). Five matches FLUX.2 and Qwen-Image: more references only lengthen the attended
        # sequence, and the node raises when the token cap is reached anyway.
        max_reference_images=5,
    ),
)
