"""Config for SAM 3, Meta's text-promptable segmentation model, as a Hugging Face folder.

`facebook/sam3` ships a `Sam3VideoModel` (detector and video tracker); the loader builds the detector alone as a
`Sam3Model`, which `from_pretrained` fills from the folder's `detector_model.*` weights and leaves the tracker's out.
A folder is claimed when its config names one of those two classes, and then held to what the loader needs: its
processor files, and every tensor of the detector in its safetensors headers. `from_pretrained` would initialize a
missing tensor at random without a word, so a folder that lacks one is refused here. Only headers are read.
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
_SAFETENSORS_INDEX = "model.safetensors.index.json"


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
        _raise_for_missing_processor_files(name, mod.path)
        try:
            _raise_for_missing_tensors(mod)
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


def _raise_for_missing_tensors(mod: ModelOnDisk) -> None:
    """Raise `ValueError` unless the folder's weights hold every tensor of the detector, in its shape."""
    expected = _detector_shapes(mod.path)
    stored = stored_detector_shapes(mod)
    missing = sorted(expected.keys() - stored.keys())
    if missing:
        raise ValueError(f"{len(missing)} of its {len(expected)} detector tensors are missing (e.g. {missing[:2]})")
    for key, shape in expected.items():
        if stored[key] != shape:
            raise ValueError(f"{key!r} is {stored[key]}, its config describes {shape}")


def _detector_shapes(folder: Path) -> dict[str, tuple[int, ...]]:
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
    return {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}


def stored_detector_shapes(mod: ModelOnDisk) -> dict[str, tuple[int, ...]]:
    """The detector's tensors in the folder's safetensors headers, under the names `Sam3Model` gives them.

    A video checkpoint holds them under `detector_model.`, beside the tracker's tensors, which are left out. A file
    without that prefix is a standalone `Sam3Model`."""
    shapes: dict[str, tuple[int, ...]] = {}
    for file in _weight_files(mod.path):
        try:
            state_dict = mod.load_state_dict(file)
        except (OSError, ValueError) as e:
            raise ValueError(f"{file.name} cannot be read ({e})") from None
        shapes.update({str(key): tuple(tensor.shape) for key, tensor in state_dict.items()})
    prefixed = {
        key.removeprefix(DETECTOR_PREFIX): shape for key, shape in shapes.items() if key.startswith(DETECTOR_PREFIX)
    }
    return prefixed or shapes


def _weight_files(folder: Path) -> list[Path]:
    """The safetensors files that hold the weights: the shards a sharded checkpoint's index lists, or the files of
    the folder."""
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
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise ValueError(
            "it holds no safetensors weights. SAM 3.1 (facebook/sam3.1) ships only a .pt checkpoint, which is not "
            "supported: install facebook/sam3 instead"
        )
    return files
