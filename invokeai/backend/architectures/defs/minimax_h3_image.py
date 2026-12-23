"""What the minimax-h3-image architecture declares."""

from invokeai.backend.architectures.facets.conditioning import ConditioningFacet
from invokeai.backend.architectures.facets.default_settings import DefaultSettingsFacet
from invokeai.backend.architectures.facets.features import FeaturesFacet, InstructionEditFacet, NegativePrompt
from invokeai.backend.architectures.facets.latent_space import MINIMAX_H3_24, LatentSpaceFacet
from invokeai.backend.architectures.facets.modality import ModalityFacet
from invokeai.backend.architectures.registry import register
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import MiniMaxH3ImageConditioningInfo

register(
    BaseModelType.MiniMaxH3Image,
    # The image model ships its own `vae_diffusers`, but its latents_mean/std equal the video VAE's and the encoder is
    # the same network, so both bases share one latent space (24 channels, 16x spatial compression).
    LatentSpaceFacet(MINIMAX_H3_24),
    ConditioningFacet(MiniMaxH3ImageConditioningInfo),
    # The reference pipeline's defaults. Guidance is distilled in and the 6-step sigma grid is fixed, so there is no
    # scheduler to choose and cfg_scale 1.0 only records "no guidance".
    DefaultSettingsFacet({None: MainModelDefaultSettings(steps=6, cfg_scale=1.0, width=2048, height=2048)}),
    ModalityFacet(frozenset({"txt2img", "img2img", "inpaint", "outpaint", "edit"}), metadata_slug="minimax_h3_image"),
    # No negative prompt and no guidance slider: the denoise node has no CFG, no guidance input and no scheduler input.
    FeaturesFacet(
        negative_prompt=NegativePrompt(visible=False, usage="never"),
        # The numbers of `invokeai.backend.minimax_h3_image.constants` (DIMENSION_GRID, MAX_DIMENSION, MAX_REFERENCES),
        # which a declaration module may not import; a test pins them against it.
        dimension_grid=32,
        max_dimension=6272,
        scheduler_set=None,
        max_reference_images=16,
        reference_images_require_vision_tower=False,
        # The reference pipeline's edit: the source is reference #1 ("Picture 1"), denoising starts from noise.
        instruction_edit=InstructionEditFacet(requires_variant=None, img2img_start=False),
    ),
)
