"""Loaders for Kandinsky ImageSR 2.0.

- Diffusers folder: `transformer` (the vendored baked transformer) and `vae` (the FLUX.1 `AutoencoderKL`). The
  generic loader cannot resolve the transformer: `model_index.json` names kandinskylab's own package for it.
- GGUF and INT8 ConvRot single files: the transformer only, built from the config the file embeds
  (`kandinsky_image_sr/checkpoint.py`). Their VAE is a separately installed FLUX.1 VAE.

The transformer is held in bf16, except the modules its class keeps in float32 (the output modulation and the
time and cross-attention tables), as diffusers' `_keep_in_fp32_modules` does for the folder: the baked forward runs
only under bf16 autocast, so no other dtype would run.
"""

from pathlib import Path
from typing import Optional

import torch
from diffusers import AutoencoderKL

from invokeai.backend.kandinsky_image_sr.checkpoint import (
    build_empty_transformer,
    keeps_float32,
    transformer_config_from_metadata,
)
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_Diffusers_Config,
    KandinskyImageSR_GGUF_Config,
)
from invokeai.backend.model_manager.load.load_default import ModelLoader, _model_declared_skip_patterns
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import AnyModel, BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.loaders import gguf_sd_loader, unpack_ggml_at_load
from invokeai.backend.quantization.int8_convrot import (
    extract_int8_convrot_markers,
    install_int8_convrot_layers,
    reject_unmarked_int8_weights,
)
from invokeai.backend.util.devices import TorchDevice

_ARCHITECTURE = "Kandinsky ImageSR"


class _KandinskyImageSRLoader(ModelLoader):
    """The dtype policy shared by every layout: the transformer in bf16, a VAE in the configured dtype but float16."""

    def _select_model_dtype(
        self, config: AnyModelConfig, submodel_type: Optional[SubModelType], device: torch.device
    ) -> torch.dtype:
        if submodel_type is SubModelType.VAE:
            return TorchDevice.dtype_avoiding_float16(self._torch_dtype, device)
        return torch.bfloat16

    def _cache_key_variant(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> str:
        # The VAE's dtype depends on the device; only devices that build the same weights share a CPU copy.
        return str(self._decision(config, submodel_type).dtype).removeprefix("torch.")


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.KandinskyImageSR, format=ModelFormat.Diffusers)
class KandinskyImageSRDiffusersLoader(_KandinskyImageSRLoader):
    """Loads the transformer or the VAE of a Kandinsky ImageSR Diffusers folder."""

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, KandinskyImageSR_Diffusers_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for the Kandinsky ImageSR loader.")
        model_path = Path(config.path)
        dtype = self._decision(config, submodel_type).dtype
        match submodel_type:
            case SubModelType.Transformer:
                return KandinskyImageSRBakedTransformer3DModel.from_pretrained(
                    model_path / "transformer", torch_dtype=dtype, local_files_only=True
                )
            case SubModelType.VAE:
                return AutoencoderKL.from_pretrained(model_path / "vae", torch_dtype=dtype, local_files_only=True)
            case _:
                raise ValueError(
                    f"A Kandinsky ImageSR model has a transformer and a VAE, not {submodel_type!r}. Load one of those."
                )


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.KandinskyImageSR, format=ModelFormat.GGUFQuantized)
class KandinskyImageSRGGUFLoader(_KandinskyImageSRLoader):
    """Loads a GGUF Kandinsky ImageSR transformer. Its quantized block Linears stay packed and dequantize per
    forward; every other tensor is unpacked at load."""

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, KandinskyImageSR_GGUF_Config):
            raise ValueError(f"Unexpected config type {type(config).__name__} for the Kandinsky ImageSR GGUF loader.")
        _raise_unless_transformer(submodel_type)
        model_path = Path(config.path)
        model_config = transformer_config_from_metadata(ModelOnDisk(model_path).metadata())
        sd = gguf_sd_loader(model_path, compute_dtype=torch.bfloat16)
        model = build_empty_transformer(model_config, sd.keys())
        # Decoded to float32 before the unpack below, which would round them through bf16.
        for key in [key for key in sd if keeps_float32(key)]:
            value = sd[key]
            if isinstance(value, GGMLTensor):
                sd[key] = value.get_dequantized_tensor(torch.float32)
        unpack_ggml_at_load(
            sd, model, _model_declared_skip_patterns(model), self._ram_cache.memory_manager.admit_construction
        )
        model.load_state_dict(sd, strict=True, assign=True)
        return model


@ModelLoaderRegistry.register(base=BaseModelType.Any, type=ModelType.KandinskyImageSR, format=ModelFormat.Checkpoint)
class KandinskyImageSRCheckpointLoader(_KandinskyImageSRLoader):
    """Loads a single-file Kandinsky ImageSR transformer: the INT8 ConvRot build keeps its block Linears in int8 as
    `Int8ConvrotLinear`; dense tensors take the transformer's dtypes."""

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        if not isinstance(config, KandinskyImageSR_Checkpoint_Config):
            raise ValueError(
                f"Unexpected config type {type(config).__name__} for the Kandinsky ImageSR single-file loader."
            )
        _raise_unless_transformer(submodel_type)
        model_path = Path(config.path)
        model_config = transformer_config_from_metadata(ModelOnDisk(model_path).metadata())
        sd = load_safetensors_checkpoint(model_path)
        model = build_empty_transformer(model_config, sd.keys())
        markers = extract_int8_convrot_markers(sd)
        reject_unmarked_int8_weights(sd, markers, _ARCHITECTURE, model)
        # `install_int8_convrot_layers` casts every dense tensor to bf16; these keep their float32. A marked layer's
        # tensors stay for it to decode.
        float32 = {
            key: sd.pop(key)
            for key in [key for key in sd if keeps_float32(key) and key.rsplit(".", 1)[0] not in markers]
        }
        install_int8_convrot_layers(
            model,
            sd,
            markers,
            torch.bfloat16,
            architecture=_ARCHITECTURE,
            reserve=self._ram_cache.memory_manager.admit_construction,
            skip_patterns=_model_declared_skip_patterns(model),
            extra_reserved_bytes=sum(tensor.nelement() * 4 for tensor in float32.values()),
        )
        sd.update({key: tensor.to(torch.float32) for key, tensor in float32.items()})
        model.load_state_dict(sd, strict=True, assign=True)
        return model


def _raise_unless_transformer(submodel_type: Optional[SubModelType]) -> None:
    if submodel_type not in (None, SubModelType.Transformer):
        raise ValueError(
            f"A single-file Kandinsky ImageSR model holds only the transformer, not {submodel_type!r}; "
            "its VAE is a separately installed FLUX.1 VAE."
        )
