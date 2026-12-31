"""Configs for Kandinsky ImageSR 2.0, the one-step super-resolution model.

Four layouts: the Diffusers folder (transformer and FLUX.1 VAE), and three single files holding only the transformer:
a GGUF, an INT8 ConvRot safetensors and the FP8 safetensors of the ComfyUI-Kandinsky-Image-SR-2-0 nodes. Each single
file embeds the transformer's config (see `kandinsky_image_sr/checkpoint.py`) and is claimed by that alone -- a GGUF
by its `general.architecture`, a safetensors file by one of two metadata keys -- and then held to the state dict the
config describes, which is what the loader builds. Everything is read from headers; no tensor data is loaded (the
`comfy_quant` markers aside).

What a file may hold is decided by the `raise_for_unloadable_*` functions, which identification and the loaders share:
files change after install, and a tensor in a dtype the loader does not expect is cast as it is, with no error. So
integer codes load unscaled and every value they feed changes.
"""

import json
from abc import ABC
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Literal, Self

import torch
from diffusers import AutoencoderKL
from pydantic import BaseModel, Field

from invokeai.backend.flux.util import is_flux_family_vae_config, is_rgb_vae_config
from invokeai.backend.kandinsky_image_sr.checkpoint import (
    GGUF_ARCHITECTURE,
    TABLE_LAYOUT_CONFIG_KEY,
    TABLE_LAYOUT_QUANTIZATION,
    TRANSFORMER_CONFIG_KEY,
    check_marked_layer,
    expected_state_dict_shapes,
    is_table_layout,
    transformer_config,
    transformer_config_from_metadata,
    transformer_config_from_table_layout,
    translate_table_layout,
)
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.kandinsky_image_sr.upscale import raise_for_other_vae_scale
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    common_config_paths,
    get_class_name_from_config_dict_or_raise,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
)
from invokeai.backend.model_manager.configs.main import _raise_for_undecodable_int8_weights
from invokeai.backend.model_manager.model_on_disk import (
    ModelOnDisk,
    StateDict,
    read_safetensors_header,
    read_shard_index_weight_map,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.quantization.fp8_scaled import (
    COMFY_QUANT_SUFFIX,
    float_scale_layout_problem,
    parse_quantization_metadata,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.utils import has_ggml_decoder
from invokeai.backend.quantization.int8_convrot import (
    accepted_convrot_formats,
    full_precision_matmul_hint,
    int8_precision_hints,
)

PIPELINE_CLASS_NAME = "KandinskyImageSRPipeline"
TRANSFORMER_CLASS_NAME = KandinskyImageSRBakedTransformer3DModel.__name__

_WEIGHT_SCALE_SUFFIX = ".weight_scale"
# What a tensor may be stored as, unless it is a marked layer's codes or marker: the releases' BF16 and F32, and F16.
_DENSE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# The FLUX.1 VAE's config fields that change what it computes without changing a tensor's shape, at their published
# values, which are also diffusers' defaults.
_VAE_UNSHAPED_FIELDS = {"act_fn": "silu", "norm_num_groups": 32}
# Its blocks. Other block types hold the same tensors but do not run in an autoencoder. diffusers' default is a single
# block, so a config has to name them.
_VAE_BLOCK_TYPES = {"down_block_types": ["DownEncoderBlock2D"] * 4, "up_block_types": ["UpDecoderBlock2D"] * 4}


class KandinskyImageSR_Config_Base(ABC, BaseModel):
    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.KandinskyImageSR] = Field(default=ModelType.KandinskyImageSR)


class KandinskyImageSR_Diffusers_Config(Diffusers_Config_Base, KandinskyImageSR_Config_Base, Config_Base):
    """A Kandinsky ImageSR Diffusers folder: the baked transformer and its VAE."""

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)
        class_name = get_class_name_from_config_dict_or_raise(common_config_paths(mod.path))
        if class_name == TRANSFORMER_CLASS_NAME:
            # The transformer's own folder, as the TorchAO FP8 build ships: recognized, so refused with the reason.
            try:
                transformer_config(_json_object(mod.path / "config.json"))
                reason = "it holds the transformer alone, without its VAE"
            except (OSError, ValueError) as e:
                reason = str(e)
            raise InvalidMatchError(
                f"{mod.path.name} is a Kandinsky ImageSR transformer folder, which cannot be installed: {reason}. "
                "Install the kandinskylab/Kandinsky-ImageSR-2.0 folder, or its GGUF or INT8 ConvRot build."
            )
        if class_name != PIPELINE_CLASS_NAME:
            raise NotAMatchError(f"invalid class name from config: {class_name}")

        try:
            raise_for_unloadable_transformer_folder(mod)
            raise_for_unloadable_vae_folder(mod)
        except (OSError, ValueError) as e:
            # A read error too: left to propagate, the folder would be registered as an unknown model, without it.
            raise InvalidMatchError(f"{mod.path.name}: the model cannot be loaded: {e}") from None

        repo_variant = override_fields.pop("repo_variant", None) or cls._get_repo_variant_or_raise(mod)
        return cls(**override_fields, repo_variant=repo_variant)


class KandinskyImageSR_GGUF_Config(Checkpoint_Config_Base, KandinskyImageSR_Config_Base, Config_Base):
    """A GGUF-quantized Kandinsky ImageSR transformer. Pair it with a FLUX.1 VAE."""

    format: Literal[ModelFormat.GGUFQuantized] = Field(default=ModelFormat.GGUFQuantized)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        if mod.path.suffix.lower() != ".gguf":
            raise NotAMatchError("not a GGUF file")
        metadata = mod.metadata()
        if metadata.get("general.architecture") != GGUF_ARCHITECTURE:
            raise NotAMatchError(f"general.architecture is not {GGUF_ARCHITECTURE}")

        _raise_invalid_unless_loadable_file(mod)
        return cls(**override_fields)


class KandinskyImageSR_Checkpoint_Config(Checkpoint_Config_Base, KandinskyImageSR_Config_Base, Config_Base):
    """A single-file Kandinsky ImageSR transformer in safetensors: the INT8 ConvRot build, or the FP8 build
    (float8_e4m3fn weights with per-layer scales, baked modulation tables; x2 and x4 at every creativity level, x1 at
    creativity 5 to 8). Pair it with a FLUX.1 VAE."""

    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        if mod.path.suffix.lower() != ".safetensors":
            raise NotAMatchError("not a safetensors file")
        metadata = mod.metadata()
        if TRANSFORMER_CONFIG_KEY not in metadata and not is_table_layout(metadata):
            raise NotAMatchError(f"no {TRANSFORMER_CONFIG_KEY} or {TABLE_LAYOUT_CONFIG_KEY} metadata")

        _raise_invalid_unless_loadable_file(mod)
        return cls(**override_fields)


def _json_object(path: Path) -> dict[str, Any]:
    """A JSON file holding an object. A missing file, or one that parses as anything else, is a `ValueError`; a file
    that cannot be read raises the `OSError` reading it raised."""
    if not path.is_file():
        raise ValueError(f"there is no {path.parent.name}/{path.name}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
        raise ValueError(f"{path.name} is not valid JSON ({e})") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return parsed


def raise_for_unloadable_transformer_folder(mod: ModelOnDisk) -> None:
    """Raise `ValueError` unless what `from_pretrained` reads from the pipeline folder's `transformer` folder is
    exactly the state dict its config builds, in floating point. Identification and the loader share it.

    `from_pretrained` leaves a missing table (a persistent buffer) at its initial zeros, and for a sharded folder it
    takes the missing keys from the index's `weight_map` rather than from the shards, while loading every tensor each
    shard holds. So each shard's header has to hold exactly the keys the index assigns to it. It casts every tensor to
    the model's dtypes, so the dtypes are checked too. The block count is checked before anything is built from the
    config. Headers only, no tensor data."""
    folder = mod.path / "transformer"
    config = transformer_config(_json_object(folder / "config.json"))
    tensors = _folder_tensors(mod, folder)
    expected = expected_state_dict_shapes(config, tensors)
    problem = _state_dict_mismatch("the transformer folder", _shapes(tensors), expected)
    if problem:
        raise ValueError(problem)
    _raise_for_dtypes("the transformer folder", tensors)


def raise_for_unloadable_vae_folder(mod: ModelOnDisk) -> None:
    """Raise `ValueError` unless the pipeline folder has a `vae` folder holding, as safetensors, exactly the tensors of
    the `AutoencoderKL` its config builds, in floating point. Identification and the loader share it. Headers only.

    `from_pretrained` only warns about a missing tensor, leaving its parameter uninitialized, and about one the model
    does not have, so that a config describing a smaller model than the weights decodes wrong. It casts whatever a
    tensor holds. This VAE is the FLUX.1 VAE, so the fields no weight can contradict are held to its values, and the
    model the config builds has to encode RGB into the FLUX.1 latent space and decode it to RGB, at the transformer's
    scale."""
    folder = mod.path / "vae"
    # The pipeline always includes its VAE, so a folder without it is an incomplete copy.
    if not folder.is_dir():
        raise ValueError(
            "the folder is incomplete: it has no vae folder, which the Kandinsky ImageSR pipeline includes"
        )
    config = _json_object(folder / "config.json")
    if config.get("quantization_config") is not None:
        raise ValueError("the VAE is quantized, which is not supported")
    for field, published in _VAE_UNSHAPED_FIELDS.items():
        value = config.get(field, published)
        # By type too: 32.0 groups pass a comparison and fail in the first run.
        if type(value) is not type(published) or value != published:
            raise ValueError(f"its vae config has {field} {config[field]!r}, the FLUX.1 VAE has {published!r}")
    tensors = _folder_tensors(mod, folder)
    # A few bytes can declare a million layers, or thousands of blocks, each holding tensors the weights would have to
    # provide.
    layers, channels = config.get("layers_per_block", 1), config.get("block_out_channels")
    blocks = len(channels) if isinstance(channels, list) else 1
    if isinstance(layers, int) and max(layers, 1) * blocks > len(tensors):
        raise ValueError(
            f"its vae config declares {layers} layers per block in {blocks} block(s), more than its weights hold"
        )
    for field, published in _VAE_BLOCK_TYPES.items():
        types = config.get(field)
        # diffusers reads a `UNetRes` prefix as the same block.
        if not isinstance(types, list) or [str(name).removeprefix("UNetRes") for name in types] != published:
            raise ValueError(f"its vae config has {field} {types!r}, the FLUX.1 VAE has {published}")
    try:
        with torch.device("meta"):
            model = AutoencoderKL.from_config(config)
    except Exception as e:
        raise ValueError(f"its vae config does not build an AutoencoderKL ({e})") from None
    # Of the built model's config, which has diffusers' defaults for what the file leaves out.
    built = model.config
    # The test the upscale node puts to the loaded VAE.
    if not is_flux_family_vae_config(built):
        raise ValueError(
            f"its vae config has latent_channels {built['latent_channels']!r}, scaling_factor "
            f"{built['scaling_factor']!r} and shift_factor {built['shift_factor']!r}, not the FLUX.1 VAE's latent space"
        )
    # The node would broadcast a single decoded channel over red, green and blue.
    if not is_rgb_vae_config(built):
        raise ValueError(
            f"its vae config has in_channels {built['in_channels']!r} and out_channels {built['out_channels']!r}, "
            "an RGB VAE has 3 and 3"
        )
    try:
        raise_for_other_vae_scale(built)
    except ValueError as e:
        raise ValueError(f"the VAE its vae config describes {e}") from None
    expected = {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}
    problem = _state_dict_mismatch("the vae folder", _shapes(tensors), expected, model="VAE")
    if problem:
        raise ValueError(problem)
    _raise_for_dtypes("the vae folder", tensors)


def _folder_tensors(mod: ModelOnDisk, folder: Path) -> StateDict:
    """The header tensors `from_pretrained` reads from a component folder: those of the shards the index assigns
    tensors to, or else of `diffusion_pytorch_model.safetensors`."""
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    if not index.is_file():
        name = "diffusion_pytorch_model.safetensors"
        if not (folder / name).is_file():
            raise ValueError(f"the {folder.name} folder has no {name}")
        return _shard_tensors(mod, folder / name)
    if not isinstance(_json_object(index).get("metadata"), dict):
        raise ValueError(f"{index.name} has no metadata object")
    assigned: dict[str, set[str]] = {}
    for key, shard in read_shard_index_weight_map(index).items():
        assigned.setdefault(shard, set()).add(key)
    tensors: StateDict = {}
    for shard, keys in sorted(assigned.items()):
        if Path(shard).name != shard or not (folder / shard).is_file():
            raise ValueError(f"{index.name} names a shard that is not in the folder")
        # diffusers reads a shard as safetensors only by this exact (case-sensitive) extension, else with `torch.load`.
        if shard.split(".")[-1] != "safetensors":
            raise ValueError(f"{index.name} names {shard!r}, which diffusers would not read as safetensors")
        held = _shard_tensors(mod, folder / shard)
        if held.keys() != keys:
            missing, extra = sorted(keys - held.keys()), sorted(held.keys() - keys)
            raise ValueError(
                f"{shard} does not hold exactly the tensors {index.name} assigns to it: "
                f"missing {missing[:2]}, extra {extra[:2]}"
            )
        tensors.update(held)
    return tensors


def _shard_tensors(mod: ModelOnDisk, path: Path) -> StateDict:
    try:
        return mod.header_state_dict(path)
    except ValueError as e:
        reason = str(e)
    except (RuntimeError, TypeError) as e:
        # What torch raises for a header shape no tensor can have, without naming the tensor.
        impossible = next(
            (
                f"{key!r} has the shape {info['shape']}"
                for key, info in read_safetensors_header(path).items()
                if not all(isinstance(size, int) and size >= 0 for size in info["shape"])
            ),
            None,
        )
        reason = impossible or str(e)
    raise ValueError(f"{path.name} is not readable safetensors ({reason})")


def raise_for_unloadable_transformer_file(mod: ModelOnDisk) -> dict[str, Any]:
    """Raise `ValueError` unless a GGUF or safetensors file holds exactly the transformer its embedded config
    describes, every tensor in a dtype its loader reads as written. Identification and the loaders share it. Returns
    that config, so that a loader builds from what was checked; its `baked_out_modulation` is true for the FP8 build's
    table layout and for no other file.

    A table-layout file is held to the transformer under the names `translate_table_layout` gives its tensors. Its
    marked layers hold float8_e4m3fn codes where an int8 build's hold int8 codes.

    Read from the header, and from a safetensors file's `comfy_quant` markers. A file that cannot be read raises the
    `OSError` reading it raised."""
    gguf_file = mod.path.suffix.lower() == ".gguf"
    tensors = mod.header_state_dict()
    metadata = mod.header_metadata()
    table_layout = not gguf_file and is_table_layout(metadata)
    if table_layout:
        if TRANSFORMER_CONFIG_KEY in metadata:
            raise ValueError(
                f"it carries both {TRANSFORMER_CONFIG_KEY} and {TABLE_LAYOUT_CONFIG_KEY} metadata, "
                "so it is not clear which layout it is in"
            )
        config = transformer_config_from_table_layout(metadata)
        tensors = translate_table_layout(tensors, config)
    else:
        config = transformer_config_from_metadata(metadata)
    expected = expected_state_dict_shapes(config, tensors.keys())
    # Each quantized layer of a safetensors file carries its scale and marker beside the weight the model has.
    layers = {
        key[: -len(COMFY_QUANT_SUFFIX)]
        for key in tensors
        if not gguf_file and isinstance(key, str) and key.endswith(COMFY_QUANT_SUFFIX)
    }
    sidecars = {f"{layer}{suffix}" for layer in layers for suffix in (COMFY_QUANT_SUFFIX, _WEIGHT_SCALE_SUFFIX)}
    problem = _state_dict_mismatch("the file", _shapes(tensors, exclude=sidecars), expected)
    if problem:
        raise ValueError(problem)
    missing = sorted((sidecars | {f"{layer}.weight" for layer in layers}) - tensors.keys())
    if missing:
        raise ValueError(f"a marked layer lacks its {missing[0]!r}")
    _raise_for_dtypes(
        "the file",
        tensors,
        layers,
        code_dtype=torch.float8_e4m3fn if table_layout else torch.int8,
        int8_weights_explained_by_markers=not gguf_file and not table_layout,
    )
    if gguf_file:
        return config
    # Markers are read from the file, a seek each. Read once, here, and handed to the int8 check below, which
    # takes markers it cannot read for missing ones.
    markers = mod.comfy_quant_markers()
    if table_layout:
        for layer in sorted(layers):
            # The loader decodes by dtype and scale, but takes the full-precision hint from the marker: one it cannot
            # read loses the hint without a word.
            declared = markers.get(layer, {}).get("format")
            if declared is None:
                raise ValueError(f"'{layer}': its quantization marker cannot be read, or names no format")
            if declared != TABLE_LAYOUT_QUANTIZATION:
                raise ValueError(
                    f"'{layer}': its quantization marker declares {declared!r}, not {TABLE_LAYOUT_QUANTIZATION!r}"
                )
            # A scale the loader cannot apply would otherwise install and fail at load.
            problem = float_scale_layout_problem(tensors[f"{layer}.weight"], tensors[f"{layer}{_WEIGHT_SCALE_SUFFIX}"])
            if problem:
                # The cold load's message ends the sentence itself.
                raise ValueError(f"'{layer}': {problem.removesuffix('.')}")
        return config
    # What the loader decodes: int8_tensorwise, rotated or not.
    try:
        _raise_for_undecodable_int8_weights(
            mod,
            tensors,
            accepted_convrot_formats(accept_int4=False),
            read_header=False,
            markers=markers,
            what="Kandinsky ImageSR transformer",
            supported="Only the int8_tensorwise (INT8 ConvRot) build is supported.",
        )
    except InvalidMatchError as e:
        raise ValueError(str(e)) from None
    # A `full_precision_matrix_mult` that is not a boolean, in the header or in a marker, is refused here: the loader
    # would raise for it only after reading the weights.
    int8_precision_hints(parse_quantization_metadata(metadata))
    # The marked layers the int8 linears cannot be built from (a scale that is not per tensor or per row, a rotation
    # that does not fit the layer's width) would otherwise install and fail at load.
    for layer in sorted(layers):
        weight, scale = tensors[f"{layer}.weight"], tensors[f"{layer}{_WEIGHT_SCALE_SUFFIX}"]
        check_marked_layer(layer, markers.get(layer, {}), weight, scale)
        full_precision_matmul_hint(layer, markers.get(layer, {}))
    return config


def _raise_invalid_unless_loadable_file(mod: ModelOnDisk) -> None:
    """A file that claims to be Kandinsky ImageSR but cannot be loaded is refused rather than left to the next
    config."""
    try:
        raise_for_unloadable_transformer_file(mod)
    except (OSError, ValueError) as e:
        raise InvalidMatchError(f"{mod.path.name} is a Kandinsky ImageSR file, but cannot be loaded: {e}") from None


def _raise_for_dtypes(
    where: str,
    tensors: StateDict,
    layers: Collection[str] = (),
    *,
    code_dtype: torch.dtype = torch.int8,
    int8_weights_explained_by_markers: bool = False,
) -> None:
    """Raise `ValueError` for a tensor stored as anything but what is read as written: codes of `code_dtype` and a
    uint8 marker for the marked `layers`, a GGML block quantization that can be decoded in a GGUF, and float16,
    bfloat16 or float32 for everything else, `weight_scale` included.

    `int8_weights_explained_by_markers` leaves an int8 `.weight` outside `layers` to the marker check, which names the
    format it is missing or declares."""
    for key, tensor in tensors.items():
        if isinstance(tensor, GGMLTensor):
            qtype = tensor._ggml_quantization_type
            # The integer and float64 storage types are GGML tensor types too. Those have no decoder, and nor do some
            # block quantizations.
            if not has_ggml_decoder(qtype):
                raise ValueError(
                    f"{where}: {key!r} is stored as {qtype.name}, not F32, F16, BF16 or a block quantization that "
                    "can be decoded"
                )
            continue
        layer, _, name = str(key).rpartition(".")
        if layer in layers and name == "weight":
            if tensor.dtype is not code_dtype:
                expected = str(code_dtype).removeprefix("torch.")
                raise ValueError(f"{where}: {key!r} has a quantization marker but is {tensor.dtype}, not {expected}")
        elif layer in layers and f".{name}" == COMFY_QUANT_SUFFIX:
            if tensor.dtype is not torch.uint8:
                raise ValueError(f"{where}: the marker {key!r} is stored as {tensor.dtype}, not uint8")
        elif tensor.dtype not in _DENSE_DTYPES and not (
            int8_weights_explained_by_markers and name == "weight" and tensor.dtype is torch.int8
        ):
            raise ValueError(f"{where}: {key!r} is stored as {tensor.dtype}, not float16, bfloat16 or float32")


def _shapes(state_dict: StateDict, exclude: Collection[str] = ()) -> dict[str, tuple[int, ...]]:
    return {str(key): tuple(tensor.shape) for key, tensor in state_dict.items() if key not in exclude}


def _state_dict_mismatch(
    name: str,
    shapes: Mapping[str, tuple[int, ...]],
    expected: Mapping[str, tuple[int, ...]],
    *,
    model: str = "transformer",
) -> str | None:
    """Why the tensors are not exactly the `model`'s, or None if they are."""
    missing = sorted(expected.keys() - shapes.keys())
    unexpected = sorted(shapes.keys() - expected.keys())
    if missing or unexpected:
        return (
            f"{name} does not hold the {model} its config describes: "
            f"{len(missing)} missing tensor(s) (e.g. {missing[:2]}), {len(unexpected)} unexpected (e.g. {unexpected[:2]})"
        )
    for key, shape in expected.items():
        if shapes[key] != shape:
            return f"{name}: {key!r} is {shapes[key]}, the config describes {shape}"
    return None
