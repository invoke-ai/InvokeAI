"""Class for ControlNet model loading in InvokeAI."""

from pathlib import Path
from typing import Optional

from diffusers import ControlNetModel

from invokeai.backend.model_manager.configs.controlnet import ControlNet_Checkpoint_Config_Base
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders.generic_diffusers import GenericDiffusersLoader
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.stable_diffusion.bundled_diffusers_configs import bundled_diffusers_config


@ModelLoaderRegistry.register(
    base=BaseModelType.StableDiffusion1, type=ModelType.ControlNet, format=ModelFormat.Diffusers
)
@ModelLoaderRegistry.register(
    base=BaseModelType.StableDiffusion1, type=ModelType.ControlNet, format=ModelFormat.Checkpoint
)
@ModelLoaderRegistry.register(
    base=BaseModelType.StableDiffusion2, type=ModelType.ControlNet, format=ModelFormat.Diffusers
)
@ModelLoaderRegistry.register(
    base=BaseModelType.StableDiffusion2, type=ModelType.ControlNet, format=ModelFormat.Checkpoint
)
@ModelLoaderRegistry.register(
    base=BaseModelType.StableDiffusionXL, type=ModelType.ControlNet, format=ModelFormat.Diffusers
)
@ModelLoaderRegistry.register(
    base=BaseModelType.StableDiffusionXL, type=ModelType.ControlNet, format=ModelFormat.Checkpoint
)
class ControlNetLoader(GenericDiffusersLoader):
    """Class to load ControlNet models."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if isinstance(config, ControlNet_Checkpoint_Config_Base):
            with bundled_diffusers_config(Path(config.path)) as staged_config:
                if staged_config is not None:
                    result = ControlNetModel.from_single_file(
                        config.path, torch_dtype=self._torch_dtype, config=str(staged_config), local_files_only=True
                    )
                else:
                    # Unlike the pipeline loader, diffusers' model-level loader never falls back to a download once
                    # `local_files_only` is set, so an unbundled type keeps diffusers' default lookup.
                    result = ControlNetModel.from_single_file(config.path, torch_dtype=self._torch_dtype)
            result = self._apply_fp8_layerwise_casting(result, config, submodel_type)
            return result
        else:
            return super()._load_model(config, submodel_type)
