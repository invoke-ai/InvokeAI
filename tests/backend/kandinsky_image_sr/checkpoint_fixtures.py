"""Tiny, real Kandinsky ImageSR transformer files in the layouts the published builds use.

The GGUF and the INT8 ConvRot safetensors both hold the transformer alone under its Diffusers state-dict names, with
the transformer config embedded as JSON. As in the releases: the GGUF stores the block Linear weights as Q8_0, the
tensors the class keeps in float32 as F32 and everything else as F16; the INT8 file stores the same block Linears as
int8 with a float32 `weight_scale` and a `comfy_quant` marker each, and the rest as bf16 or float32. The GGUF also
stores one float32 weight as Q8_0 (`QUANTIZED_FLOAT32_WEIGHT`), which no release does, so that a loader decoding it
through bf16 shows.

The FP8 file is in the table layout of the ComfyUI-Kandinsky-Image-SR-2-0 nodes: the config under its own metadata key (`kandinsky_image_sr_config`, with
`baked_modulation` and `weight_quantization`), each block's modulation as one `[timesteps, 9 * model_dim]` table, the
output modulation baked into `out_layer.modulation.table`, and the block Linears in float8_e4m3fn with a scalar float32
`weight_scale` and a `comfy_quant` marker each.

Every width is a multiple of 32 (the Q8_0 block) and of the 64-wide rotation groups. Every tensor is random, so no
zero-initialised table can make a comparison vacuous.
"""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import gguf
import numpy as np
import torch
from diffusers import AutoencoderKL
from gguf.quants import dequantize, quantize
from safetensors.torch import load_file, save_file

from invokeai.backend.flux.util import get_flux_vae_diffusers_config
from invokeai.backend.kandinsky_image_sr.checkpoint import (
    GGUF_ARCHITECTURE,
    TABLE_LAYOUT_CONFIG_KEY,
    TRANSFORMER_CONFIG_KEY,
    keeps_float32,
)
from invokeai.backend.kandinsky_image_sr.sampling import LATENT_CHANNELS, LATENT_SIZE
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

# The released latent contract (16 channels, 128x128 per tile) in 16x16 patches, so a tile is 64 tokens.
TINY_CONFIG = {
    "in_visual_dim": LATENT_CHANNELS,
    "out_visual_dim": LATENT_CHANNELS,
    "time_dim": 32,
    "patch_size": [1, 16, 16],
    "model_dim": 64,
    "ff_dim": 128,
    "num_visual_blocks": 2,
    "axes_dims": [16, 8, 8],
    "visual_cond": False,
    "attention_type": "regular",
    "baked_timesteps": [0.1, 0.15],
    "baked_latent_size": LATENT_SIZE,
    "baked_visual_modulation": True,
}

BAKED_OUT_CONFIG = {**TINY_CONFIG, "baked_out_modulation": True}
"""`TINY_CONFIG` as the FP8 file's transformer: the output modulation baked as well."""

TABLE_LAYOUT_CONFIG = {
    **{key: value for key, value in TINY_CONFIG.items() if key != "baked_visual_modulation"},
    "baked_modulation": True,
    "weight_quantization": "float8_e4m3fn",
}
"""The config as the FP8 file embeds it."""

FP8_MARKER = {"format": "float8_e4m3fn", "full_precision_matrix_mult": True}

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
    path: Path,
    config: dict = TINY_CONFIG,
    *,
    architecture: str = GGUF_ARCHITECTURE,
    quantize_float32: bool = True,
    replace: dict[str, tuple[np.ndarray, gguf.GGMLQuantizationType]] | None = None,
) -> dict[str, torch.Tensor]:
    """Write a GGUF the way the release is packed; return what each tensor holds once read back, in float32. A tensor
    in `replace` is written as that array and type instead, and left out of the result."""
    quantized = quantizable_weights(config)
    writer = gguf.GGUFWriter(str(path), architecture)
    writer.add_string(TRANSFORMER_CONFIG_KEY, embedded_config(config))
    stored: dict[str, torch.Tensor] = {}
    for name, tensor in tiny_state_dict(config).items():
        data = tensor.numpy()
        if replace and name in replace:
            array, qtype = replace[name]
            raw_shape = array.shape if array.dtype == np.uint8 else None
            writer.add_tensor(name, array, raw_shape=raw_shape, raw_dtype=qtype)
            continue
        if name in quantized or (quantize_float32 and name == QUANTIZED_FLOAT32_WEIGHT):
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


def mark_layer(
    tensors: dict[str, torch.Tensor], layer: str, marker: dict = INT8_MARKER, *, codes: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mark `layer` in an `int8_state_dict` as quantized: random int8 codes (left dense with `codes=False`, as a
    repack that kept the marker would) with a per-row scale for a 2-D weight and a per-tensor one otherwise, and the
    marker. Returns the weight and scale now in `tensors`."""
    shape = tensors[f"{layer}.weight"].shape
    generator = torch.Generator().manual_seed(2)
    if codes:
        tensors[f"{layer}.weight"] = torch.randint(-127, 128, shape, generator=generator, dtype=torch.int8)
    scale = 0.01 + 0.01 * torch.rand(shape[0], 1, generator=generator) if len(shape) == 2 else torch.tensor(0.02)
    tensors[f"{layer}.weight_scale"] = scale
    tensors[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    return tensors[f"{layer}.weight"], scale


def write_int8(
    path: Path, state_dict: dict[str, torch.Tensor] | None = None, *, metadata: dict[str, str] | None = None
) -> dict[str, torch.Tensor]:
    """Write the INT8 ConvRot layout with the embedded config (or `metadata`); return the tensors written."""
    tensors = int8_state_dict() if state_dict is None else state_dict
    save_file(
        tensors, str(path), metadata={TRANSFORMER_CONFIG_KEY: embedded_config()} if metadata is None else metadata
    )
    return tensors


def table_layout_state_dict(config: dict = BAKED_OUT_CONFIG, marker: dict = FP8_MARKER) -> dict[str, torch.Tensor]:
    """The FP8 file's tensors for `config` (a baked-output one): random float8 block Linears with a scalar scale and a
    marker each, the float32 modules in float32, the rest in bf16, and every block's modulation as a `[timesteps,
    9 * model_dim]` table of bf16-representable values whose three thirds differ."""
    generator = torch.Generator().manual_seed(2)
    quantized = quantizable_weights(config)
    model_dim = config["model_dim"]
    state_dict: dict[str, torch.Tensor] = {}
    for name, tensor in tiny_state_dict(config).items():
        if name in quantized:
            layer = name.removesuffix(".weight")
            state_dict[name] = (4 * torch.randn(tensor.shape, generator=generator)).to(torch.float8_e4m3fn)
            state_dict[f"{layer}.weight_scale"] = torch.tensor(0.01 + 0.01 * torch.rand((), generator=generator).item())
            state_dict[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
        elif name.endswith(".visual_modulation_table"):
            rows = len(config["baked_timesteps"])
            table = torch.randn(rows, 9 * model_dim, generator=generator).to(torch.bfloat16).to(torch.float32)
            state_dict[name.removesuffix("_table") + ".table"] = table
        else:
            state_dict[name] = tensor if keeps_float32(name) else tensor.to(torch.bfloat16)
    return state_dict


def write_table_layout(
    path: Path, state_dict: dict[str, torch.Tensor] | None = None, *, metadata: dict[str, str] | None = None
) -> dict[str, torch.Tensor]:
    """Write the FP8 file's layout with the embedded config (or `metadata`); return the tensors written."""
    tensors = table_layout_state_dict() if state_dict is None else state_dict
    save_file(
        tensors,
        str(path),
        metadata={TABLE_LAYOUT_CONFIG_KEY: json.dumps(TABLE_LAYOUT_CONFIG)} if metadata is None else metadata,
    )
    return tensors


def tiny_vae() -> AutoencoderKL:
    """The FLUX.1 VAE's architecture at a width of 32 channels, the least its 32 norm groups take."""
    with torch.random.fork_rng():
        torch.manual_seed(3)
        return AutoencoderKL(**{**get_flux_vae_diffusers_config(), "block_out_channels": [32] * 4})


def write_pipeline(root: Path, config: dict = TINY_CONFIG) -> Path:
    """A Diffusers pipeline folder as the release is laid out, its transformer and a tiny FLUX.1-shaped VAE saved by
    `save_pretrained`. Returns `root`."""
    model = KandinskyImageSRBakedTransformer3DModel.from_config(config)
    model.load_state_dict(tiny_state_dict(config), assign=True)
    model.save_pretrained(root / "transformer", safe_serialization=True)
    # `save_pretrained` writes every constructor argument; the release's config has no `baked_out_modulation`, which
    # only the table layout may set.
    config_file = root / "transformer" / "config.json"
    saved = json.loads(config_file.read_text(encoding="utf-8"))
    del saved["baked_out_modulation"]
    config_file.write_text(json.dumps(saved), encoding="utf-8")
    tiny_vae().save_pretrained(root / "vae", safe_serialization=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "KandinskyImageSRPipeline", "transformer": ["kandinsky_image_sr", "X"]})
    )
    return root


def rewrite_pipeline_weights(root: Path, edit: Callable[[dict[str, torch.Tensor]], None]) -> None:
    """Apply `edit` to the tensors of a `write_pipeline` folder's transformer file, in place."""
    file = root / "transformer" / "diffusion_pytorch_model.safetensors"
    tensors = load_file(file)
    edit(tensors)
    save_file(tensors, str(file), metadata={"format": "pt"})


def write_shards(transformer: Path, weights: dict[str, torch.Tensor]) -> dict[str, str]:
    """Split `weights` over two shard files and write the index naming them; returns the index's `weight_map`."""
    names = sorted(weights)
    shards = {"part-1.safetensors": names[::2], "part-2.safetensors": names[1::2]}
    for shard, keys in shards.items():
        save_file({key: weights[key] for key in keys}, str(transformer / shard))
    weight_map = {key: shard for shard, keys in shards.items() for key in keys}
    index = transformer / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return weight_map


def shard_pipeline(root: Path) -> dict[str, str]:
    """Re-save a `write_pipeline` folder's transformer as two shards with their index; returns the `weight_map`."""
    transformer = root / "transformer"
    (transformer / "diffusion_pytorch_model.safetensors").unlink()
    return write_shards(transformer, tiny_state_dict())


def make_loader(path: Path) -> KandinskyImageSRGGUFLoader | KandinskyImageSRCheckpointLoader:
    """The loader `path`'s format takes, without an app: its cache records admissions, its decisions run on the CPU."""
    loader = object.__new__(KandinskyImageSRGGUFLoader if path.suffix == ".gguf" else KandinskyImageSRCheckpointLoader)
    loader._logger = MagicMock()
    loader._ram_cache = admission_cache()
    loader._torch_device = torch.device("cpu")
    loader._torch_dtype = torch.bfloat16
    return loader


def load_transformer(path: Path) -> KandinskyImageSRBakedTransformer3DModel:
    """A tiny GGUF or safetensors file through the loader its format takes, outside the model cache."""
    config_class = KandinskyImageSR_GGUF_Config if path.suffix == ".gguf" else KandinskyImageSR_Checkpoint_Config
    config = config_class.model_construct(path=str(path), name="tiny")
    model = make_loader(path)._load_model(config, SubModelType.Transformer)
    assert isinstance(model, KandinskyImageSRBakedTransformer3DModel)
    return model
