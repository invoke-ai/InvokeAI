"""What the SenseNova architecture declares."""

from invokeai.backend.architectures.facets.conditioning import ConditioningFacet
from invokeai.backend.architectures.facets.default_settings import DefaultSettingsFacet
from invokeai.backend.architectures.facets.features import FeaturesFacet, NegativePrompt
from invokeai.backend.architectures.facets.latent_space import SENSENOVA_RGB, LatentSpaceFacet
from invokeai.backend.architectures.facets.modality import ModalityFacet
from invokeai.backend.architectures.registry import register
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo

register(
    BaseModelType.SenseNova,
    LatentSpaceFacet(SENSENOVA_RGB),
    ConditioningFacet(SenseNovaConditioningInfo),
    DefaultSettingsFacet({None: MainModelDefaultSettings(steps=50, cfg_scale=4.0, width=1024, height=1024)}),
    ModalityFacet(frozenset({"txt2img", "img2img"}), metadata_slug="sensenova"),
    FeaturesFacet(
        negative_prompt=NegativePrompt(visible=False, usage="never"),
        dimension_grid=32,
        guidance_label="CFG",
        max_reference_images=4,
    ),
)
