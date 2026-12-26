"""Loader for SAM 3: the detector as a `Sam3Model`, and its `Sam3Processor`.

The model is held in bfloat16 where the device has it and in float32 otherwise (CPU bfloat16 is emulated and slow).
MPS runs on the CPU, as the other SAM wrappers do: the MPS kernels of the SAM family are unreliable.
"""

from pathlib import Path
from typing import Optional

import torch
from torch import nn
from transformers import Sam3Model, Sam3Processor

from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.sam3 import SAM3_Diffusers_Config, stored_detector_tensors
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.util.devices import TorchDevice

# The embeddings whose `.weight` SAM 3 reads directly instead of calling the module (`geometry_encoder.cls_embed`,
# `detr_decoder.query_embed`, `.reference_points`, `.presence_token`). The model cache wraps `nn.Embedding` in a layer
# that streams the weight to the compute device during the module's own forward; a direct read would meet a CPU weight
# next to CUDA activations whenever the model is only partly in VRAM.
_DIRECTLY_READ_EMBEDDINGS = (
    "geometry_encoder.cls_embed",
    "detr_decoder.query_embed",
    "detr_decoder.reference_points",
    "detr_decoder.presence_token",
)


class _ResidentEmbedding(nn.Embedding):
    """An embedding the cache does not wrap (it replaces exact `nn.Embedding` types only), so that its weight counts as
    required and stays on the compute device with the rest of the model's non-streamed weights."""


def keep_directly_read_embeddings_resident(model: Sam3Model) -> None:
    for name in _DIRECTLY_READ_EMBEDDINGS:
        embedding = model.get_submodule(name)
        if type(embedding) is not nn.Embedding:
            raise TypeError(f"Expected {name} to be an nn.Embedding, got {type(embedding).__name__}.")
        embedding.__class__ = _ResidentEmbedding


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.SAM3, format=ModelFormat.Diffusers)
class SAM3Loader(ModelLoader):
    """Loads the SAM 3 model, or its processor as the `Processor` submodel."""

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        # The processor is a few small files; the generic sizing would charge it the whole model.
        if submodel_type is SubModelType.Processor:
            return 0
        # The model as it will be held: the detector's tensors in the loaded dtype, not the file with the video
        # tracker that is never loaded.
        tensors = stored_detector_tensors(ModelOnDisk(model_path))
        itemsize = self._decision(config, submodel_type).dtype.itemsize
        return sum(tensor.numel() for tensor in tensors.values()) * itemsize

    def _get_execution_device(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None
    ) -> Optional[torch.device]:
        if self._torch_device.type == "mps":
            return torch.device("cpu")
        return super()._get_execution_device(config, submodel_type)

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if device.type == "cpu":
            return torch.float32
        return TorchDevice.choose_bfloat16_safe_dtype(device)

    def _cache_key_variant(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> str:
        # The dtype depends on the device; only devices that build the same weights share a CPU copy.
        if submodel_type is SubModelType.Processor:
            return ""
        return str(self._decision(config, submodel_type).dtype).removeprefix("torch.")

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, SAM3_Diffusers_Config):
            raise ValueError(f"Expected a SAM3_Diffusers_Config, got {type(config).__name__}.")
        model_path = Path(config.path)
        match submodel_type:
            case None:
                model, info = Sam3Model.from_pretrained(
                    model_path,
                    local_files_only=True,
                    use_safetensors=True,
                    dtype=self._decision(config, submodel_type).dtype,
                    output_loading_info=True,
                )
                if info["missing_keys"]:
                    missing = sorted(info["missing_keys"])
                    raise ValueError(
                        f"{config.name} lacks {len(missing)} SAM 3 tensor(s), e.g. {missing[:3]}: "
                        "loading it would initialize them at random."
                    )
                keep_directly_read_embeddings_resident(model)
                return model
            case SubModelType.Processor:
                return Sam3Processor.from_pretrained(model_path, local_files_only=True)
        raise ValueError(
            f"Only the model and its Processor can be loaded from a SAM 3 model. Received: {submodel_type.value}"
        )
