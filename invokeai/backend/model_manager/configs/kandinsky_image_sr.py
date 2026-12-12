"""Configs for Kandinsky ImageSR 2.0, the one-step super-resolution model.

Four layouts: the Diffusers folder (transformer and FLUX.1 VAE), and three single files holding only the transformer,
a GGUF, an INT8 ConvRot safetensors and the FP8 safetensors of the ComfyUI-Kandinsky-Image-SR-2-0 nodes, each with the transformer's config embedded (see
`kandinsky_image_sr/checkpoint.py`). The single files are claimed by that embedded config alone -- a GGUF by its
`general.architecture`, a safetensors file by one of two metadata keys -- and then held to the state dict the config
describes, which is what the loader builds. Everything is read from headers; no tensor data is loaded except the
INT8 build's quantization markers, which are read from the file.
"""

import json
from abc import ABC
from typing import Any, Literal, Self

import torch
from pydantic import BaseModel, Field

from invokeai.backend.kandinsky_image_sr.checkpoint import (
    GGUF_ARCHITECTURE,
    TABLE_LAYOUT_CONFIG_KEY,
    TRANSFORMER_CONFIG_KEY,
    expected_state_dict_shapes,
    is_table_layout,
    raise_for_block_count,
    transformer_config,
    transformer_config_from_metadata,
    transformer_config_from_table_layout,
    translate_table_layout,
)
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    common_config_paths,
    get_class_name_from_config_dict_or_raise,
    get_config_dict_or_raise,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
)
from invokeai.backend.model_manager.configs.main import _raise_for_undecodable_int8_weights
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, StateDict
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.quantization.fp8_scaled import COMFY_QUANT_SUFFIX
from invokeai.backend.quantization.int8_convrot import accepted_convrot_formats

PIPELINE_CLASS_NAME = "KandinskyImageSRPipeline"
TRANSFORMER_CLASS_NAME = KandinskyImageSRBakedTransformer3DModel.__name__

_WEIGHT_SCALE_SUFFIX = ".weight_scale"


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
                transformer_config(get_config_dict_or_raise(mod.path / "config.json"))
                reason = "it holds the transformer alone, without its VAE"
            except (NotAMatchError, ValueError) as e:
                reason = str(e)
            raise InvalidMatchError(
                f"{mod.path.name} is a Kandinsky ImageSR transformer folder, which cannot be installed: {reason}. "
                "Install the kandinskylab/Kandinsky-ImageSR-2.0 folder, or its GGUF or INT8 ConvRot build."
            )
        if class_name != PIPELINE_CLASS_NAME:
            raise NotAMatchError(f"invalid class name from config: {class_name}")

        # Nothing is built here; the block count is held to the weights so that the loader's `from_pretrained` never
        # builds the blocks a config declares beyond them.
        try:
            config = transformer_config(get_config_dict_or_raise(mod.path / "transformer" / "config.json"))
            raise_for_block_count(config, _transformer_weight_names(mod))
        except (NotAMatchError, ValueError) as e:
            raise InvalidMatchError(f"{mod.path.name}: the transformer cannot be loaded: {e}") from None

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

        state_dict = mod.load_state_dict()
        expected = _expected_shapes_or_raise(mod, metadata, state_dict)
        _raise_for_state_dict_mismatch(mod, state_dict, expected)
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
        table_layout = is_table_layout(metadata)
        if TRANSFORMER_CONFIG_KEY not in metadata and not table_layout:
            raise NotAMatchError(f"no {TRANSFORMER_CONFIG_KEY} or {TABLE_LAYOUT_CONFIG_KEY} metadata")
        if table_layout and TRANSFORMER_CONFIG_KEY in metadata:
            raise InvalidMatchError(
                f"{mod.path.name} carries both {TRANSFORMER_CONFIG_KEY} and {TABLE_LAYOUT_CONFIG_KEY} metadata, "
                "so it is not clear which layout it is in"
            )
        if table_layout:
            _raise_for_unloadable_table_layout(mod, metadata)
        else:
            _raise_for_unloadable_int8(mod, metadata)
        return cls(**override_fields)


def _raise_for_unloadable_int8(mod: ModelOnDisk, metadata: dict[str, Any]) -> None:
    state_dict = mod.load_state_dict()
    expected = _expected_shapes_or_raise(mod, metadata, state_dict)
    layers, weights = _without_sidecars(mod, state_dict, expected)
    for key, tensor in weights.items():
        marked = key.endswith(".weight") and key[: -len(".weight")] in layers
        if marked and tensor.dtype is not torch.int8:
            raise InvalidMatchError(f"{mod.path.name}: {key!r} has a quantization marker but is {tensor.dtype}")
        if not marked and not tensor.is_floating_point() and tensor.dtype is not torch.int8:
            raise InvalidMatchError(f"{mod.path.name}: {key!r} is stored as {tensor.dtype}")
    # What the loader decodes: int8_tensorwise, rotated or not. Markers are read from the file, a seek each.
    _raise_for_undecodable_int8_weights(
        mod,
        state_dict,
        accepted_convrot_formats(accept_int4=False),
        read_header=False,
        what="Kandinsky ImageSR transformer",
        supported="Only the int8_tensorwise (INT8 ConvRot) build is supported.",
    )


def _raise_for_unloadable_table_layout(mod: ModelOnDisk, metadata: dict[str, Any]) -> None:
    """Refuse the FP8 file the loader cannot build, by what its header says."""
    name = mod.path.name
    try:
        config = transformer_config_from_table_layout(metadata)
        state_dict = translate_table_layout(mod.load_state_dict(), config)
        expected = expected_state_dict_shapes(config, state_dict.keys())
    except ValueError as e:
        raise InvalidMatchError(f"{name} is a Kandinsky ImageSR file, but {e}") from None
    layers, weights = _without_sidecars(mod, state_dict, expected)
    for layer in layers:
        scale = state_dict[f"{layer}{_WEIGHT_SCALE_SUFFIX}"]
        if not scale.is_floating_point():
            raise InvalidMatchError(f"{name}: {layer + _WEIGHT_SCALE_SUFFIX!r} is stored as {scale.dtype}")
    for key, tensor in weights.items():
        marked = key.endswith(".weight") and key[: -len(".weight")] in layers
        if marked and tensor.dtype is not torch.float8_e4m3fn:
            raise InvalidMatchError(f"{name}: {key!r} has a quantization marker but is {tensor.dtype}")
        if not marked and (not tensor.is_floating_point() or tensor.dtype.itemsize == 1):
            unscaled = ", without a marker and a scale" if tensor.is_floating_point() else ""
            raise InvalidMatchError(f"{name}: {key!r} is stored as {tensor.dtype}{unscaled}")
    # A marker's own `format` is not read: the loader decodes a marked layer by its weight's dtype and its scale, both
    # checked above, and takes nothing from the marker but its full-precision hint.


def _without_sidecars(
    mod: ModelOnDisk, state_dict: StateDict, expected: dict[str, tuple[int, ...]]
) -> tuple[set[str], dict[str, Any]]:
    """The names of the layers that carry a marker, and the tensors beside their scales and markers, held to the
    transformer's own: each marked layer has the weight the model has plus a scale and a marker.

    Raises:
        InvalidMatchError: The tensors are not the transformer's, or a marked layer lacks its scale or marker.
    """
    layers = {
        key[: -len(COMFY_QUANT_SUFFIX)]
        for key in state_dict
        if isinstance(key, str) and key.endswith(COMFY_QUANT_SUFFIX)
    }
    sidecars = {f"{layer}{suffix}" for layer in layers for suffix in (COMFY_QUANT_SUFFIX, _WEIGHT_SCALE_SUFFIX)}
    weights = {key: tensor for key, tensor in state_dict.items() if key not in sidecars}
    _raise_for_state_dict_mismatch(mod, weights, expected)
    missing_sidecars = sorted(sidecars - state_dict.keys())
    if missing_sidecars:
        raise InvalidMatchError(f"{mod.path.name}: a marked layer lacks its {missing_sidecars[0]!r}")
    return layers, weights


def _transformer_weight_names(mod: ModelOnDisk) -> set[str]:
    """The tensor names of a folder's transformer weights, read from the shard index or the files' headers."""
    folder = mod.path / "transformer"
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index.name} has no weight_map")
        return set(weight_map)
    names: set[str] = set()
    for path in sorted(folder.glob("*.safetensors")):
        names.update(str(key) for key in mod.load_state_dict(path))
    return names


def _expected_shapes_or_raise(
    mod: ModelOnDisk, metadata: dict[str, Any], state_dict: StateDict
) -> dict[str, tuple[int, ...]]:
    """The state dict the embedded config describes. A file that claims to be Kandinsky ImageSR but cannot be built
    is refused rather than left to the next config."""
    try:
        return expected_state_dict_shapes(transformer_config_from_metadata(metadata), state_dict.keys())
    except ValueError as e:
        raise InvalidMatchError(f"{mod.path.name} is a Kandinsky ImageSR file, but {e}") from None


def _raise_for_state_dict_mismatch(
    mod: ModelOnDisk, state_dict: StateDict, expected: dict[str, tuple[int, ...]]
) -> None:
    """Refuse a file whose tensors are not exactly the transformer's: the loader loads strictly."""
    missing = sorted(expected.keys() - state_dict.keys())
    unexpected = sorted(str(key) for key in state_dict.keys() - expected.keys())
    if missing or unexpected:
        raise InvalidMatchError(
            f"{mod.path.name} does not hold the transformer its config describes: "
            f"{len(missing)} missing tensor(s) (e.g. {missing[:2]}), {len(unexpected)} unexpected (e.g. {unexpected[:2]})"
        )
    for key, shape in expected.items():
        actual = tuple(state_dict[key].shape)
        if actual != shape:
            raise InvalidMatchError(f"{mod.path.name}: {key!r} is {actual}, the config describes {shape}")
