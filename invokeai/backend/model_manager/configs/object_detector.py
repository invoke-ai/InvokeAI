"""Config for object detectors in a Hugging Face folder: Grounding DINO, RF-DETR and D-FINE.

A folder is claimed when its `config.json` names one of these model types together with a matching architecture, and
then held to what the loader needs: the processor files and unquantized safetensors weights. Tensor names are not
compared with the model's, because transformers renames some on load; the loader refuses a folder that lacks a weight.
Only headers are read.
"""

from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import Field

from invokeai.backend.model_manager.configs.base import Config_Base, Diffusers_Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    get_config_dict_or_raise,
    raise_for_override_fields,
    raise_if_not_dir,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, read_shard_index_weight_map
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType

ObjectDetectorKind = Literal["grounding_dino", "rf_detr", "d_fine"]

# `model_type` of the config, then what it stands for and the architectures that go with it.
_DETECTORS: dict[str, tuple[ObjectDetectorKind, frozenset[str]]] = {
    "grounding-dino": ("grounding_dino", frozenset({"GroundingDinoForObjectDetection"})),
    "rf_detr": ("rf_detr", frozenset({"RfDetrForObjectDetection", "RfDetrForInstanceSegmentation"})),
    "d_fine": ("d_fine", frozenset({"DFineForObjectDetection"})),
}
_SAFETENSORS_WEIGHTS = "model.safetensors"
_SAFETENSORS_INDEX = "model.safetensors.index.json"
# What a weight may be stored as: the floating point types, and the int64 of counters and index tables. Anything else
# (int8, uint8, int4, fp8, ...) marks a quantized export.
_STORED_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int64})
_LISTED_CLASSES = 8


class ObjectDetector_Diffusers_Config(Diffusers_Config_Base, Config_Base):
    """An object detector's Hugging Face folder."""

    type: Literal[ModelType.ObjectDetector] = Field(default=ModelType.ObjectDetector)
    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    format: Literal[ModelFormat.Diffusers] = Field(default=ModelFormat.Diffusers)
    detector: ObjectDetectorKind = Field(description="The architecture of the detector.")
    labels: list[str] | None = Field(
        default=None,
        description="The classes the model detects, in its own order. None if it takes any text instead.",
    )

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)

        config = get_config_dict_or_raise(mod.path / "config.json")
        model_type = config.get("model_type")
        architectures = config.get("architectures")
        architecture = architectures[0] if isinstance(architectures, list) and architectures else None
        entry = _DETECTORS.get(model_type) if isinstance(model_type, str) else None
        if entry is None or not isinstance(architecture, str) or architecture not in entry[1]:
            raise NotAMatchError("not the config of a supported object detector")
        detector = entry[0]

        name = mod.path.name
        if config.get("quantization_config") is not None or (mod.path / "quantization_config.json").is_file():
            raise InvalidMatchError(
                f"{name} is a quantized object detector, which is not supported. Install the unquantized model."
            )
        _raise_for_missing_processor_files(name, mod.path, detector)
        _raise_for_unusable_weights(mod)
        labels = None if detector == "grounding_dino" else _labels(name, config)

        override_fields = dict(override_fields)
        override_fields["description"] = override_fields.get("description") or _description(labels)
        repo_variant = override_fields.pop("repo_variant", None) or cls._get_repo_variant_or_raise(mod)
        return cls(**{**override_fields, "detector": detector, "labels": labels, "repo_variant": repo_variant})


def _raise_for_missing_processor_files(name: str, folder: Path, detector: ObjectDetectorKind) -> None:
    # Grounding DINO's processor saves itself as processor_config.json since transformers 5.
    settings = ["preprocessor_config.json"]
    if detector == "grounding_dino":
        settings.append("processor_config.json")
    if not any((folder / file).is_file() for file in settings):
        raise InvalidMatchError(
            f"{name} is an object detector without its preprocessor_config.json. Download the whole model again."
        )
    if detector == "grounding_dino" and not any((folder / file).is_file() for file in ("tokenizer.json", "vocab.txt")):
        raise InvalidMatchError(
            f"{name} is a Grounding DINO without its tokenizer (tokenizer.json or vocab.txt). "
            "Download the whole model again."
        )


def _raise_for_unusable_weights(mod: ModelOnDisk) -> None:
    name = mod.path.name
    for file in weight_files(mod.path):
        try:
            tensors = mod.header_state_dict(file)
        except (OSError, ValueError) as e:
            raise InvalidMatchError(f"{file.name} of {name} cannot be read ({e}). Download it again.") from None
        for key, tensor in tensors.items():
            if tensor.dtype not in _STORED_DTYPES:
                stored_as = str(tensor.dtype).removeprefix("torch.")
                raise InvalidMatchError(
                    f"{name} stores {key!r} as {stored_as}: quantized weights are not supported. "
                    "Install the unquantized model."
                )


def weight_files(folder: Path) -> list[Path]:
    """The safetensors files `from_pretrained` opens: `model.safetensors`, else the shards its index lists."""
    name = folder.name
    single = folder / _SAFETENSORS_WEIGHTS
    if single.is_file():
        return [single]
    index = folder / _SAFETENSORS_INDEX
    if not index.is_file():
        others = sorted(file.name for file in folder.glob("*.safetensors"))
        if others:
            raise InvalidMatchError(
                f"{name} holds {', '.join(others)}, but only {_SAFETENSORS_WEIGHTS} (or the shards of "
                f"{_SAFETENSORS_INDEX}) is loaded: install the model with its {_SAFETENSORS_WEIGHTS}."
            )
        raise InvalidMatchError(
            f"{name} is an object detector without {_SAFETENSORS_WEIGHTS} (or {_SAFETENSORS_INDEX}). Pickled weights "
            "(.bin, .pth) are not loaded: install a version with safetensors weights."
        )
    try:
        weight_map = read_shard_index_weight_map(index)
    except (OSError, ValueError) as e:
        raise InvalidMatchError(f"The shard index of {name} cannot be read ({e}). Download it again.") from None
    files = [folder / shard for shard in sorted(set(weight_map.values()))]
    for file in files:
        if not file.is_file():
            raise InvalidMatchError(f"{name} lacks the shard {file.name}. Download the whole model again.")
    return files


def _labels(name: str, config: dict[str, Any]) -> list[str]:
    """The class names of `id2label` in index order, without the unused `N/A` numbers."""
    id2label = config.get("id2label")
    entries: list[tuple[int, Any]] = []
    if isinstance(id2label, dict):
        try:
            entries = sorted(((int(key), label) for key, label in id2label.items()), key=lambda entry: entry[0])
        except ValueError:
            entries = []
    # The model's outputs are numbered 0 to n-1, so a gap or another start would name the wrong classes.
    numbered = [number for number, _ in entries] == list(range(len(entries)))
    named = all(isinstance(label, str) and label.strip() for _, label in entries)
    labels = [label.strip() for _, label in entries if label.strip() != "N/A"] if numbered and named else []
    if not labels:
        raise InvalidMatchError(
            f"{name} does not name its classes: its config.json needs an id2label that maps the class numbers "
            "0, 1, 2, ... without gaps to names."
        )
    return labels


def _description(labels: list[str] | None) -> str:
    if labels is None:
        return "Detects what a text prompt describes."
    if len(labels) <= _LISTED_CLASSES:
        return f"Detects {', '.join(labels)}."
    return f"Detects {', '.join(labels[:5])} and {len(labels) - 5} more."
