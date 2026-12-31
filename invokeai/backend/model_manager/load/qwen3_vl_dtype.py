"""Consumer-specific dtype and cache policy for shared standalone Qwen3-VL components."""

from typing import Optional

import torch

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.taxonomy import BaseModelType, SubModelType
from invokeai.backend.util.devices import TorchDevice


class Qwen3VLModelLoader(ModelLoader):
    # Dense weights and packed GGUF compute metadata both depend on this dtype. The base cache
    # variant includes it, so families share only when their effective loading policies agree.
    _bfloat16_safe = True

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if self.model_family is BaseModelType.Krea2 and submodel_type in (
            None,
            SubModelType.TextEncoder,
            SubModelType.VisionEncoder,
        ):
            return TorchDevice.choose_krea2_text_encoder_dtype(device)
        return super()._select_model_dtype(config, submodel_type, device)
