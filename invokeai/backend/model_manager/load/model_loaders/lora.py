"""Class for LoRA model loading in InvokeAI."""

from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, diffusers_lora_weight_file
from invokeai.backend.model_manager.omi.omi import convert_from_omi
from invokeai.backend.model_manager.taxonomy import (
    AnyModel,
    BaseModelType,
    ModelFormat,
    ModelType,
    SubModelType,
)
from invokeai.backend.patches.lora_conversions.lora_families import (
    LoRALoad,
    lora_family_for,
    raise_if_registered_by_an_earlier_version,
)
from invokeai.backend.patches.lora_conversions.lycoris_flat_lora_constants import lycoris_flat_family
from invokeai.backend.patches.lora_conversions.lycoris_flat_lora_conversion_utils import (
    lora_model_from_lycoris_flat_state_dict,
)
from invokeai.backend.patches.lora_conversions.peft_adapter_utils import normalize_peft_adapter_names


@ModelLoaderRegistry.register(base=BaseModelType.Flux, type=ModelType.LoRA, format=ModelFormat.OMI)
@ModelLoaderRegistry.register(base=BaseModelType.StableDiffusionXL, type=ModelType.LoRA, format=ModelFormat.OMI)
@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.LoRA, format=ModelFormat.Diffusers)
@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.LoRA, format=ModelFormat.LyCORIS)
@ModelLoaderRegistry.register(base=BaseModelType.Flux, type=ModelType.ControlLoRa, format=ModelFormat.LyCORIS)
@ModelLoaderRegistry.register(base=BaseModelType.Flux, type=ModelType.ControlLoRa, format=ModelFormat.Diffusers)
@ModelLoaderRegistry.register(base=BaseModelType.Krea2, type=ModelType.ControlLoRa, format=ModelFormat.LyCORIS)
class LoRALoader(ModelLoader):
    """Class to load LoRA models."""

    def _load_model(
        self,
        config: AnyModelConfig,
        submodel_type: Optional[SubModelType] = None,
    ) -> AnyModel:
        if submodel_type is not None:
            raise ValueError("There are no submodels in a LoRA model.")
        model_path = Path(config.path)

        # Load the state dict from the model file.
        if model_path.suffix == ".safetensors":
            state_dict = load_file(model_path.absolute().as_posix(), device="cpu")
        else:
            state_dict = torch.load(model_path, map_location="cpu")

        # Strip 'bundle_emb' keys - these are unused and currently cause downstream errors.
        # To revisit later to determine if they're needed/useful.
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("bundle_emb")}

        # Normalize PEFT named-adapter keys (e.g. `lora_A.default.weight` → `lora_A.weight`)
        # so the downstream format detectors and converters see canonical PEFT keys.
        state_dict = normalize_peft_adapter_names(state_dict)

        # At the time of writing, we support the OMI standard for base models Flux and SDXL
        if config.format == ModelFormat.OMI and config.base in [
            BaseModelType.StableDiffusionXL,
            BaseModelType.Flux,
        ]:
            state_dict = convert_from_omi(state_dict, config.base)  # type: ignore

        # SimpleTuner's LyCORIS flattens the model's own module names behind `lycoris_` (#10174); map them back and
        # hand each family its own converter. State dicts this layout does not claim (SD 3's flat spelling, which
        # SD 3's converter resolves already, and every other format) go to the family registered for the config.
        if lycoris_flat_family(state_dict) is not None:
            model = lora_model_from_lycoris_flat_state_dict(state_dict, base=config.base)
        else:
            # By the stored base, not by what the file reads as now: a file can be registered under a base on purpose.
            raise_if_registered_by_an_earlier_version(state_dict, config.name, config.base)
            family = lora_family_for(config.type, config.base)
            if family is None:
                raise ValueError(f"Unsupported LoRA base model: {config.base}")
            load = LoRALoad(
                name=config.name,
                base=config.base,
                format=config.format,
                read_metadata=lambda: ModelOnDisk(model_path).metadata(),
            )
            model = family.convert(state_dict, load)

        # Preserve native SenseNova adapter precision. FP16 conversion
        # can underflow small BF16 values before patch application.
        # LayerPatcher handles compute precision separately.
        if config.base != BaseModelType.SenseNova:
            model.to(dtype=self._torch_dtype)

        return model

    def _get_model_path(self, config: AnyModelConfig) -> Path:
        model_path = self._app_config.models_path / config.path

        if config.format == ModelFormat.Diffusers:
            model_path = diffusers_lora_weight_file(model_path) or model_path

        return model_path.resolve()
