"""Loader for BiRefNet background removal models: the Hugging Face folder and the single safetensors file.

The network is built from the weights' own names and shapes (`invokeai.backend.birefnet.checkpoint`), not from the
record, so a stale or hand-edited record cannot build the wrong backbone. The weights are loaded strictly.
"""

from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file

from invokeai.backend.birefnet.checkpoint import (
    backbone_from_state_dict,
    build_birefnet,
    checked_position_indices,
    normalize_keys,
)
from invokeai.backend.birefnet.frozen_batch_norm import freeze_batch_norms
from invokeai.backend.model_manager.configs.birefnet import BiRefNet_Checkpoint_Config, BiRefNet_Diffusers_Config
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType


def _weights_file(path: Path) -> Path:
    """The file a BiRefNet is read from: `path` itself, or the one `.safetensors` file of a folder."""
    if not path.is_dir():
        return path
    weight_files = sorted(path.glob("*.safetensors"))
    if len(weight_files) != 1:
        raise ValueError(f"A BiRefNet folder needs exactly one .safetensors file; {path} has {len(weight_files)}.")
    return weight_files[0]


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.BiRefNet, format=ModelFormat.Diffusers)
@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.BiRefNet, format=ModelFormat.Checkpoint)
class BiRefNetLoader(ModelLoader):
    """Builds the BiRefNet a checkpoint holds: float32 on the CPU or where float32 is configured, float16 otherwise."""

    # `load_file` maps the weights in both layouts; Windows checks commit for that before the read.
    _safetensors_readers = {None: "mmap"}

    def get_size_fs(
        self, config: AnyModelConfig, model_path: Path, submodel_type: Optional[SubModelType] = None
    ) -> int:
        # The default sizing of a folder counts files by the record's variant and can find none, which would leave
        # this load without room in the cache and without the commit check.
        return _weights_file(model_path).stat().st_size

    def _get_execution_device(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None
    ) -> Optional[torch.device]:
        # The deformable convolutions have no MPS kernel, so MPS runs the model on the CPU, as the SAM wrappers do.
        if self._torch_device.type == "mps":
            return torch.device("cpu")
        return super()._get_execution_device(config, submodel_type)

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        # float32 on the CPU (float16 is emulated and slow there, and bfloat16 is fast only with native support), and
        # where float32 is configured. Otherwise float16, also when bfloat16 is configured: the model cards test the
        # releases in float16, and bfloat16 measured unstable on an ambiguous input at 2048 px (on the HR release one
        # image flipped more than half its pixels by over 8 levels where float16 stayed within 1.0 of float32).
        if device.type == "cpu" or self._torch_dtype == torch.float32:
            return torch.float32
        return torch.float16

    def _cache_key_variant(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> str:
        # The dtype depends on the device; only devices that build the same weights share a CPU copy.
        return str(self._decision(config, submodel_type).dtype).removeprefix("torch.")

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if submodel_type is not None:
            raise ValueError("Unexpected submodel requested for a BiRefNet model.")
        if not isinstance(config, (BiRefNet_Diffusers_Config, BiRefNet_Checkpoint_Config)):
            raise ValueError(f"Unexpected config type {type(config).__name__} for the BiRefNet loader.")

        state_dict = normalize_keys(load_file(_weights_file(Path(config.path)), device="cpu"))
        spec = backbone_from_state_dict(state_dict)
        state_dict = checked_position_indices(spec, state_dict)
        with torch.device("meta"):
            model = build_birefnet(spec)
        model.load_state_dict(state_dict, strict=True, assign=True)
        # After the strict load, so that identification and the load see the network's own names. MIOpen's batch-norm
        # kernel fails on some ROCm builds; in eval it is an elementwise affine transform, which this runs instead.
        freeze_batch_norms(model)
        # `.to(dtype)` casts the floating-point tensors only: the integer buffers keep their dtype.
        dtype = self._decision(config, submodel_type).dtype
        return model.to(dtype).eval().requires_grad_(False)
