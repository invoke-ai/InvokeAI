"""Loader for the object detectors: Grounding DINO as a `GroundingDinoPipeline`, RF-DETR and D-FINE as a
`DetrObjectDetector`.

All run in float32 on every device. MPS runs on the CPU, as the other detection and segmentation wrappers do.
"""

from pathlib import Path
from typing import Optional

import torch
from torch import nn
from transformers import (
    AutoImageProcessor,
    DFineForObjectDetection,
    PreTrainedModel,
    RfDetrForInstanceSegmentation,
    RfDetrForObjectDetection,
)
from transformers.models.d_fine.modeling_d_fine import replace_batch_norm

from invokeai.backend.image_util.grounding_dino.grounding_dino_pipeline import load_grounding_dino
from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from invokeai.backend.image_util.object_detection.loading import from_pretrained_complete
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.identification_utils import get_config_dict_or_raise
from invokeai.backend.model_manager.configs.object_detector import ObjectDetector_Diffusers_Config, weight_files
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType

_DETR_CLASSES: dict[str, type[PreTrainedModel]] = {
    "DFineForObjectDetection": DFineForObjectDetection,
    "RfDetrForInstanceSegmentation": RfDetrForInstanceSegmentation,
    "RfDetrForObjectDetection": RfDetrForObjectDetection,
}
# The eps `DFineFrozenBatchNorm2d` has built in.
_FROZEN_BATCH_NORM_EPS = 1e-5


@torch.no_grad()
def freeze_batch_norms(model: nn.Module) -> None:
    """Replace D-FINE's trainable `BatchNorm2d` layers with its frozen ones, which compute the same in eval mode.

    The trainable ones fail in float32 on some AMD GPUs (`miopenStatusUnknownError`)."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            # Moves a difference in eps into the variance, where the frozen layer adds its own eps.
            module.running_var.add_(module.eps - _FROZEN_BATCH_NORM_EPS)
    replace_batch_norm(model)


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.ObjectDetector, format=ModelFormat.Diffusers)
class ObjectDetectorLoader(ModelLoader):
    _fixed_dtype = torch.float32

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        # The model as it will be held: the weights that are loaded, in float32 whatever they are stored as.
        mod = ModelOnDisk(model_path)
        return sum(
            tensor.numel() * (self._fixed_dtype if tensor.is_floating_point() else tensor.dtype).itemsize
            for file in weight_files(model_path)
            for tensor in mod.header_state_dict(file).values()
        )

    def _get_execution_device(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None
    ) -> Optional[torch.device]:
        if self._torch_device.type == "mps":
            return torch.device("cpu")
        return super()._get_execution_device(config, submodel_type)

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, ObjectDetector_Diffusers_Config):
            raise ValueError(f"Expected an ObjectDetector_Diffusers_Config, got {type(config).__name__}.")
        if submodel_type is not None:
            raise ValueError(f"An object detector has no submodels. Received: {submodel_type.value}")
        model_path = Path(config.path)
        if config.detector == "grounding_dino":
            return load_grounding_dino(model_path)

        architecture = get_config_dict_or_raise(model_path / "config.json")["architectures"][0]
        model = from_pretrained_complete(_DETR_CLASSES[architecture], model_path)
        if config.detector == "d_fine":
            freeze_batch_norms(model)
        # Naming the file keeps transformers from reading config.json in the system encoding to find it, which fails on
        # Windows for some non-ASCII class names.
        image_processor = AutoImageProcessor.from_pretrained(
            model_path, local_files_only=True, image_processor_filename="preprocessor_config.json"
        )
        return DetrObjectDetector(model, image_processor)
