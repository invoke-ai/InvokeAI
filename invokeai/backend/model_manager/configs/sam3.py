"""Config for SAM 3, Meta's text-promptable segmentation model, as a Hugging Face folder.

`facebook/sam3` ships a `Sam3VideoModel` (detector and video tracker); the loader builds the detector alone as a
`Sam3Model`, which `from_pretrained` fills from the folder's `detector_model.*` weights and leaves the tracker's out.
A folder is claimed when its config names one of those two classes, and then held to what the loader needs: its
processor files, and every tensor of the detector, unquantized, in the safetensors files `from_pretrained` opens.
`from_pretrained` would initialize a missing tensor at random and convert integer weights to floats without a word, so
a folder with either is refused here. Only headers are read.
"""

import json
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import Field
from transformers import AutoConfig, Sam3Model

from invokeai.backend.model_manager.configs.base import Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    get_config_dict_or_raise,
    raise_for_override_fields,
    raise_if_not_dir,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType

SAM3_MODEL_TYPES = frozenset({"sam3_video", "sam3"})
SAM3_ARCHITECTURES = frozenset({"Sam3VideoModel", "Sam3Model"})

# The detector's prefix in a `Sam3VideoModel` checkpoint (`detector_model.`). A standalone `Sam3Model` checkpoint has
# none. The tracker's tensors (`Sam3Model._keys_to_ignore_on_load_unexpected`) are left out.
DETECTOR_PREFIX = f"{Sam3Model.base_model_prefix}."

_PROCESSOR_CONFIG_FILES = ("processor_config.json", "preprocessor_config.json")
_SAFETENSORS_WEIGHTS = "model.safetensors"
_SAFETENSORS_INDEX = "model.safetensors.index.json"
# What the detector's floating point tensors may be stored as. Anything else is a quantized or packed format.
_WEIGHT_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})


class SAM3_Diffusers_Config(Diffusers_Config_Base, Config_Base):
    """A SAM 3 Hugging Face folder: the model, its processor and its tokenizer."""

    type: Literal[ModelType.SAM3] = Field(default=ModelType.SAM3)
    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    format: Literal[ModelFormat.Diffusers] = Field(default=ModelFormat.Diffusers)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)

        config = get_config_dict_or_raise(mod.path / "config.json")
        architectures = config.get("architectures")
        architecture = architectures[0] if isinstance(architectures, list) and architectures else None
        if config.get("model_type") not in SAM3_MODEL_TYPES or architecture not in SAM3_ARCHITECTURES:
            raise NotAMatchError("not a SAM 3 config")

        name = mod.path.name
        if config.get("quantization_config") is not None or (mod.path / "quantization_config.json").is_file():
            raise InvalidMatchError(f"{name} is a quantized SAM 3 folder, which is not supported")
        _raise_for_missing_processor_files(name, mod.path)
        try:
            _raise_for_unusable_tensors(mod)
        except ValueError as e:
            raise InvalidMatchError(f"{name} is a SAM 3 folder, but {e}") from None

        repo_variant = override_fields.pop("repo_variant", None) or cls._get_repo_variant_or_raise(mod)
        return cls(**override_fields, repo_variant=repo_variant)


def _raise_for_missing_processor_files(name: str, folder: Path) -> None:
    """`Sam3Processor.from_pretrained` needs the image processor's settings and a tokenizer that pads: its
    `tokenizer.json` with the file that names the padding token (`tokenizer_config.json` or `special_tokens_map.json`),
    or `vocab.json` and `merges.txt` with the `tokenizer_config.json` that names the tokenizer class."""
    if not any((folder / file).is_file() for file in _PROCESSOR_CONFIG_FILES):
        raise InvalidMatchError(f"{name} is a SAM 3 folder without its processor_config.json")

    def has(*files: str) -> bool:
        return all((folder / file).is_file() for file in files)

    has_tokenizer = (has("tokenizer.json") and (has("tokenizer_config.json") or has("special_tokens_map.json"))) or (
        has("vocab.json", "merges.txt", "tokenizer_config.json")
    )
    if not has_tokenizer:
        raise InvalidMatchError(
            f"{name} is a SAM 3 folder without a usable tokenizer: it needs tokenizer.json with tokenizer_config.json "
            "(or special_tokens_map.json), or vocab.json and merges.txt with tokenizer_config.json"
        )


def _raise_for_unusable_tensors(mod: ModelOnDisk) -> None:
    """Raise `ValueError` unless the folder's weights hold every tensor of the detector, unquantized, in its shape."""
    expected = _detector_tensors(mod.path)
    stored = stored_detector_tensors(mod)
    missing = sorted(expected.keys() - stored.keys())
    if missing:
        raise ValueError(f"{len(missing)} of its {len(expected)} detector tensors are missing (e.g. {missing[:2]})")
    for key, tensor in expected.items():
        found = stored[key]
        if tensor.is_floating_point() and found.dtype not in _WEIGHT_DTYPES:
            stored_as = str(found.dtype).removeprefix("torch.")
            raise ValueError(f"{key!r} is stored as {stored_as}: quantized weights are not supported")
        if found.shape != tensor.shape:
            raise ValueError(f"{key!r} is {tuple(found.shape)}, its config describes {tuple(tensor.shape)}")


def _detector_tensors(folder: Path) -> dict[str, torch.Tensor]:
    """The tensors `Sam3Model` has for the folder's config, built on the meta device.

    `torch.device("meta")` is thread-local. `accelerate.init_empty_weights` would patch `nn.Module.register_parameter`
    for the whole process, and a model moved to the GPU on another thread meanwhile would have its weights assigned
    to `meta` (see `_ModelLoadReadWriteLock`); identification does not run under that lock."""
    try:
        model_config = AutoConfig.from_pretrained(folder, local_files_only=True)
        with torch.device("meta"):
            model = Sam3Model(model_config)
    except Exception as e:
        raise ValueError(f"its config cannot be built ({type(e).__name__}: {e})") from None
    return dict(model.state_dict())


def stored_detector_tensors(mod: ModelOnDisk) -> dict[str, torch.Tensor]:
    """The detector's tensors in the folder's safetensors headers, under the names `Sam3Model` gives them.

    A video checkpoint holds them under `detector_model.`, beside the tracker's tensors, which are left out. A file
    without that prefix is a standalone `Sam3Model`."""
    tensors: dict[str, torch.Tensor] = {}
    for file in _weight_files(mod.path):
        try:
            state_dict = mod.load_state_dict(file)
        except (OSError, ValueError) as e:
            raise ValueError(f"{file.name} cannot be read ({e})") from None
        tensors.update({str(key): tensor for key, tensor in state_dict.items()})
    prefixed = {
        key.removeprefix(DETECTOR_PREFIX): tensor for key, tensor in tensors.items() if key.startswith(DETECTOR_PREFIX)
    }
    return prefixed or tensors


def _weight_files(folder: Path) -> list[Path]:
    """The safetensors files `from_pretrained` opens, in its order of preference: `model.safetensors`, else the shards
    that its index lists. Other safetensors files are never loaded."""
    single = folder / _SAFETENSORS_WEIGHTS
    if single.is_file():
        return [single]
    index = folder / _SAFETENSORS_INDEX
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            names = sorted(set(weight_map.values()))
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            raise ValueError(f"{_SAFETENSORS_INDEX} is not a shard index") from None
        files = [folder / name for name in names]
        absent = [file.name for file in files if not file.is_file()]
        if absent:
            raise ValueError(f"the shard {absent[0]} is missing")
        return files
    if any(folder.glob("*.safetensors")):
        raise ValueError(
            f"it has neither {_SAFETENSORS_WEIGHTS} nor {_SAFETENSORS_INDEX}, the only safetensors weights that are loaded"
        )
    raise ValueError(
        "it holds no safetensors weights. SAM 3.1 (facebook/sam3.1) ships only a .pt checkpoint, which is not "
        "supported: install facebook/sam3 instead"
    )
