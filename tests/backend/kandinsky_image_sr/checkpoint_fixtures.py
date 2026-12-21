"""Tiny, real Kandinsky ImageSR transformer files in the layouts the published builds use.

The GGUF and the INT8 ConvRot safetensors both hold the transformer alone under its Diffusers state-dict names, with
the transformer config embedded as JSON. As in the releases: the GGUF stores the block Linear weights as Q8_0, the
tensors the class keeps in float32 as F32 and everything else as F16; the INT8 file stores the same block Linears as
int8 with a float32 `weight_scale` and a `comfy_quant` marker each, and the rest as bf16 or float32. The GGUF also
stores one float32 weight as Q8_0 (`QUANTIZED_FLOAT32_WEIGHT`), which no release does, so that a loader decoding it
through bf16 shows.

Every width is a multiple of 32 (the Q8_0 block) and of the 64-wide rotation groups. Every tensor is random, so no
zero-initialised table can make a comparison vacuous.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import gguf
import numpy as np
import torch
from gguf.quants import dequantize, quantize
from safetensors.torch import save_file

from invokeai.backend.kandinsky_image_sr.checkpoint import (
    GGUF_ARCHITECTURE,
    TRANSFORMER_CONFIG_KEY,
    keeps_float32,
)
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_GGUF_Config,
)
from invokeai.backend.model_manager.load.model_loaders.kandinsky_image_sr import (
    KandinskyImageSRCheckpointLoader,
    KandinskyImageSRGGUFLoader,
)
from invokeai.backend.model_manager.taxonomy import SubModelType
from tests.fixtures.loader_seams import admission_cache

TINY_CONFIG = {
    "in_visual_dim": 2,
    "out_visual_dim": 2,
    "time_dim": 32,
    "patch_size": [1, 2, 2],
    "model_dim": 64,
    "ff_dim": 128,
    "num_visual_blocks": 2,
    "axes_dims": [16, 8, 8],
    "visual_cond": False,
    "attention_type": "regular",
    "baked_timesteps": [0.1, 0.2],
    "baked_latent_size": 4,
    "baked_visual_modulation": True,
}

CONVROT_GROUP_SIZE = 64

QUANTIZED_FLOAT32_WEIGHT = "out_layer.modulation.out_layer.weight"

INT8_MARKER = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}


def embedded_config(config: dict = TINY_CONFIG) -> str:
    """The config as the releases embed it: sorted JSON without diffusers' `_` keys."""
    return json.dumps(config, sort_keys=True)


def quantizable_weights(config: dict = TINY_CONFIG) -> set[str]:
    """The Linear weights the releases quantize: those in the blocks, outside the float32 modules."""
    with torch.device("meta"):
        model = KandinskyImageSRBakedTransformer3DModel.from_config(config)
    return {
        f"{name}.weight"
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.startswith("visual_transformer_blocks.")
        and not keeps_float32(f"{name}.weight")
    }


def tiny_state_dict(config: dict = TINY_CONFIG, seed: int = 0) -> dict[str, torch.Tensor]:
    """A float32 state dict for `config`, every tensor random at a scale the forward stays finite at."""
    with torch.device("meta"):
        model = KandinskyImageSRBakedTransformer3DModel.from_config(config)
    generator = torch.Generator().manual_seed(seed)
    state_dict: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        noise = torch.randn(tensor.shape, generator=generator)
        if name.endswith("_norm.weight"):
            state_dict[name] = 1 + 0.1 * noise
        elif tensor.dim() >= 2 and not name.endswith("_table"):
            state_dict[name] = noise / np.sqrt(tensor.shape[-1])
        else:
            state_dict[name] = 0.1 * noise
    return state_dict


def write_gguf(
    path: Path, config: dict = TINY_CONFIG, *, architecture: str = GGUF_ARCHITECTURE
) -> dict[str, torch.Tensor]:
    """Write a GGUF the way the release is packed; return what each tensor holds once read back, in float32."""
    quantized = quantizable_weights(config)
    writer = gguf.GGUFWriter(str(path), architecture)
    writer.add_string(TRANSFORMER_CONFIG_KEY, embedded_config(config))
    stored: dict[str, torch.Tensor] = {}
    for name, tensor in tiny_state_dict(config).items():
        data = tensor.numpy()
        if name in quantized or name == QUANTIZED_FLOAT32_WEIGHT:
            raw = quantize(data, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            held = dequantize(raw, gguf.GGMLQuantizationType.Q8_0)
        elif keeps_float32(name):
            writer.add_tensor(name, data)
            held = data
        else:
            writer.add_tensor(name, data.astype(np.float16))
            held = data.astype(np.float16).astype(np.float32)
        stored[name] = torch.from_numpy(np.ascontiguousarray(held)).reshape(tensor.shape)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return stored


def int8_state_dict(config: dict = TINY_CONFIG, marker: dict = INT8_MARKER) -> dict[str, torch.Tensor]:
    """The INT8 ConvRot build's tensors: random int8 codes and positive scales for the quantized Linears, the
    float32 modules in float32, the rest in bf16."""
    generator = torch.Generator().manual_seed(1)
    quantized = quantizable_weights(config)
    state_dict: dict[str, torch.Tensor] = {}
    for name, tensor in tiny_state_dict(config).items():
        if name in quantized:
            layer = name.removesuffix(".weight")
            state_dict[name] = torch.randint(-127, 128, tensor.shape, generator=generator, dtype=torch.int8)
            state_dict[f"{layer}.weight_scale"] = 0.01 + 0.01 * torch.rand(tensor.shape[0], 1, generator=generator)
            state_dict[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
        else:
            state_dict[name] = tensor if keeps_float32(name) else tensor.to(torch.bfloat16)
    return state_dict


def write_int8(
    path: Path, state_dict: dict[str, torch.Tensor] | None = None, *, metadata: dict[str, str] | None = None
) -> dict[str, torch.Tensor]:
    """Write the INT8 ConvRot layout with the embedded config (or `metadata`); return the tensors written."""
    tensors = int8_state_dict() if state_dict is None else state_dict
    save_file(
        tensors, str(path), metadata={TRANSFORMER_CONFIG_KEY: embedded_config()} if metadata is None else metadata
    )
    return tensors


def load_transformer(path: Path) -> KandinskyImageSRBakedTransformer3DModel:
    """A tiny GGUF or safetensors file through the loader its format takes, outside the model cache."""
    gguf_file = path.suffix == ".gguf"
    loader = object.__new__(KandinskyImageSRGGUFLoader if gguf_file else KandinskyImageSRCheckpointLoader)
    loader._logger = MagicMock()
    loader._ram_cache = admission_cache()
    config_class = KandinskyImageSR_GGUF_Config if gguf_file else KandinskyImageSR_Checkpoint_Config
    model = loader._load_model(config_class.model_construct(path=str(path), name="tiny"), SubModelType.Transformer)
    assert isinstance(model, KandinskyImageSRBakedTransformer3DModel)
    return model
