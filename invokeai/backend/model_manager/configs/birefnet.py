"""Configs for BiRefNet, the background removal model (https://github.com/ZhengPeng7/BiRefNet).

Two layouts: the Hugging Face folder (`config.json` naming the `BiRefNet` architecture, one `*.safetensors`), and a
single `.safetensors` file of the same weights. Both are read from headers alone and are held to the exact state dict
of the network the loader builds (`invokeai.backend.birefnet.checkpoint`): a Swin-L or Swin-T backbone, every tensor
present, every shape and every floating-point/integer kind as the network has it. Float16, bfloat16 and float32
storage all qualify.

A single file is claimed only if it has every part of a BiRefNet (backbone, squeeze block and decoder); after that,
anything wrong with it is refused rather than left to the next config. A folder is claimed by its config.

The weights cannot say which resolution the model was trained at (BiRefNet_HR was trained at 2048, the others at
1024, and every release carries the same weights layout), so `resolution` comes from the name: see `_resolution`.
"""

import re
from abc import ABC
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import BaseModel, Field
from safetensors import SafetensorError

from invokeai.backend.birefnet.checkpoint import (
    ANCHOR_KEYS,
    BackboneSpec,
    MalformedCheckpointError,
    UnsupportedBackboneError,
    backbone_from_state_dict,
    clipped,
    has_birefnet_layout,
    normalize_keys,
    state_dict_problem,
    strip_wrapper_prefixes,
)
from invokeai.backend.model_manager.configs.backbone_names import name_components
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
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, read_safetensors_header
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.quantization.sdnq.detection import safetensors_have_sdnq_keys
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor

ARCHITECTURE = "BiRefNet"
DEFAULT_RESOLUTION = 1024
HIGH_RESOLUTION = 2048
# The sides a run accepts: the encoder works at 1/32 of the input, so a side must be a multiple of 32.
MIN_RESOLUTION = 256
MAX_RESOLUTION = 4096
RESOLUTION_STEP = 32

# A component that names BiRefNet and carries `HR` or `2K` as a whole token (`BiRefNet_HR`, `BiRefNet_HR-matting`,
# `BiRefNet_lite-2K`): the releases trained at 2048 (the lite 2K one runs at 2560x1440 upstream; 2048 is the square
# approximation). A component is split into segments at `/ \ : ? & =` (an HF source reads
# `ZhengPeng7/BiRefNet_HR::model.safetensors`, `...BiRefNet_HR:fp16` or a `.../BiRefNet_HR/resolve/main/...` URL), and one
# segment has to carry both; tokens are split by `_`, `-`, `.`, whitespace and parentheses only. So a `/hr/` path segment, `BiRefNet-HRSOD`
# or a folder named `2K` next to a file that names BiRefNet count for nothing.
_SEGMENT_SEPARATORS = re.compile(r"[/\\:?&=]")
_BIREFNET_NAME = re.compile(r"birefnet")
_HIGH_RESOLUTION_TOKEN = re.compile(r"(?:^|[_\-.\s()])(?:hr|2k)(?:$|[_\-.\s()])")


class BiRefNet_Config_Base(ABC, BaseModel):
    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.BiRefNet] = Field(default=ModelType.BiRefNet)
    resolution: int = Field(
        default=DEFAULT_RESOLUTION,
        ge=MIN_RESOLUTION,
        le=MAX_RESOLUTION,
        multiple_of=RESOLUTION_STEP,
        description="The side, in pixels, the model is run at by default: the one it was trained at.",
    )


class BiRefNet_Diffusers_Config(Diffusers_Config_Base, BiRefNet_Config_Base, Config_Base):
    """A BiRefNet Hugging Face folder."""

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)
        raise_for_override_fields(cls, override_fields)

        class_name = get_class_name_from_config_dict_or_raise(common_config_paths(mod.path))
        if class_name != ARCHITECTURE:
            raise NotAMatchError(f"invalid class name from config: {class_name}")

        weight_files = sorted(mod.path.glob("*.safetensors"))
        if len(weight_files) != 1:
            raise InvalidMatchError(
                f"{mod.path.name} is a BiRefNet folder, which needs exactly one .safetensors file; "
                f"it has {len(weight_files)}"
            )
        # The folder is claimed by its config, so a state dict that is not a supported BiRefNet is refused.
        state_dict = _state_dict(mod, weight_files[0], claimed=True)
        if not has_birefnet_layout(state_dict):
            raise InvalidMatchError(
                f"{weight_files[0].name} does not hold every part of a BiRefNet with a Swin backbone"
            )
        spec = _raise_unless_loadable(mod, weight_files[0], state_dict)

        override_fields = dict(override_fields)
        resolution = _resolution(mod, override_fields)
        override_fields["description"] = override_fields.get("description") or _description(
            mod, override_fields, resolution, spec.name
        )
        repo_variant = override_fields.pop("repo_variant", None) or cls._get_repo_variant_or_raise(mod)
        return cls(**override_fields, resolution=resolution, repo_variant=repo_variant)


class BiRefNet_Checkpoint_Config(Checkpoint_Config_Base, BiRefNet_Config_Base, Config_Base):
    """A single-file BiRefNet."""

    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        raise_for_override_fields(cls, override_fields)
        if mod.path.suffix.lower() != ".safetensors":
            raise NotAMatchError("not a safetensors file")
        # Claimed only by the names of every part of a BiRefNet; whatever is wrong with it after that is refused.
        state_dict = _state_dict(mod, mod.path, claimed=False)
        if not has_birefnet_layout(state_dict):
            raise NotAMatchError("the file does not hold every part of a BiRefNet with a Swin backbone")
        spec = _raise_unless_loadable(mod, mod.path, state_dict)

        override_fields = dict(override_fields)
        resolution = _resolution(mod, override_fields)
        override_fields["description"] = override_fields.get("description") or _description(
            mod, override_fields, resolution, spec.name
        )
        return cls(**override_fields, resolution=resolution)


_QUANTIZED = "has quantized weights or a stray '.scale' tensor, which are not supported"


def _names_a_birefnet(names: Iterable[object]) -> bool:
    """Whether the names, wrapper prefixes aside, include every part of a BiRefNet."""
    return ANCHOR_KEYS <= {strip_wrapper_prefixes(name) for name in names}


def _header_names(path: Path) -> Iterable[str]:
    """The tensor names a safetensors header declares, or none if it is not a safetensors header."""
    try:
        return read_safetensors_header(path).keys()
    except (OSError, ValueError):
        return ()


def _state_dict(mod: ModelOnDisk, path: Path, *, claimed: bool) -> dict[str, torch.Tensor]:
    """The weights' tensors by name, without the prefixes of a wrapped module.

    A file that cannot be read, or in which two names become one, is refused where it is known to be a BiRefNet: by
    the folder config (`claimed`) or by its tensor names. Otherwise nothing says it is one: the read error stands, and
    a repeated name is no match."""
    try:
        state_dict = mod.load_state_dict(path)
    except Exception as e:
        # Any error, not a list of them: a `.scale` next to a `.weight` sends the file to the SDNQ reader, which also
        # parses the `quantization_config.json` beside it and fails on a bad one with whatever its values lead to.
        # An error that escaped here would install a file that cannot load as an unknown model.
        if not claimed and not _names_a_birefnet(_header_names(path)):
            raise
        if safetensors_have_sdnq_keys([path]):
            raise InvalidMatchError(f"{path.name} {_QUANTIZED}") from None
        raise InvalidMatchError(f"{path.name} is damaged or incomplete and cannot be read: {clipped(e)}") from None
    try:
        return normalize_keys(state_dict)
    except ValueError as e:
        if claimed or _names_a_birefnet(state_dict):
            raise InvalidMatchError(f"{path.name}: {e}") from None
        raise NotAMatchError(f"{path.name}: {e}") from None


def _raise_unless_loadable(mod: ModelOnDisk, path: Path, state_dict: dict[str, torch.Tensor]) -> BackboneSpec:
    """Refuse weights that are not exactly a supported BiRefNet's state dict: the loader loads strictly."""
    # The generic reader folds a `.scale` next to a `.weight` into one quantized tensor, which the exact-key check
    # below would never see; the loader would then fail on the extra key.
    if any(isinstance(tensor, SDNQTensor) for tensor in state_dict.values()):
        raise InvalidMatchError(f"{path.name} {_QUANTIZED}")
    try:
        mod.raise_if_safetensors_incomplete(path)
    except (SafetensorError, OSError) as e:
        raise InvalidMatchError(f"{path.name} is incomplete, as a cut-short download is: {clipped(e)}") from None
    try:
        spec = backbone_from_state_dict(state_dict)
    except UnsupportedBackboneError as e:
        raise InvalidMatchError(f"{path.name} is a BiRefNet, but {e}") from None
    except MalformedCheckpointError as e:
        raise InvalidMatchError(f"{path.name} is not a complete BiRefNet: {e}") from None
    if problem := state_dict_problem(spec, state_dict):
        raise InvalidMatchError(f"{path.name} is not a complete {spec.name} BiRefNet: {problem}")
    return spec


# What each release is for, by the token its name carries; the first token of the list that a name has decides.
_PURPOSES = (
    ("matting", "Soft edges such as hair, fur and glass."),
    ("portrait", "Portraits."),
    ("dynamic", "Images of varying size."),
    ("lite", "Smaller and faster."),
    ("hr", "Large images with fine detail."),
    ("2k", "Large images with fine detail."),
)
GENERAL_PURPOSE = "General-purpose background removal."
_SEPARATORS = r"[_\-.\s()]"


def _purpose(mod: ModelOnDisk, override_fields: dict[str, Any]) -> str:
    """The sentence naming what the model is for, from the same name evidence and segments as `_resolution`."""
    for component in name_components(mod, override_fields):
        for segment in _SEGMENT_SEPARATORS.split(component.lower()):
            if not _BIREFNET_NAME.search(segment):
                continue
            for token, purpose in _PURPOSES:
                if re.search(rf"(?:^|{_SEPARATORS}){token}(?:$|{_SEPARATORS})", segment):
                    return purpose
    return GENERAL_PURPOSE


def _description(mod: ModelOnDisk, override_fields: dict[str, Any], resolution: int, backbone: str) -> str:
    """The purpose, then the facts the weights and the name give: `Portraits. 1024 px, Swin-L.`"""
    return f"{_purpose(mod, override_fields)} {resolution} px, Swin-{backbone.rsplit('_', 1)[-1].upper()}."


def _resolution(mod: ModelOnDisk, override_fields: dict[str, Any]) -> int:
    """2048 where a name evidence component (file, folder, install source) names BiRefNet and its HR or 2K release,
    else 1024."""
    for component in name_components(mod, override_fields):
        for segment in _SEGMENT_SEPARATORS.split(component.lower()):
            if _BIREFNET_NAME.search(segment) and _HIGH_RESOLUTION_TOKEN.search(segment):
                return HIGH_RESOLUTION
    return DEFAULT_RESOLUTION
