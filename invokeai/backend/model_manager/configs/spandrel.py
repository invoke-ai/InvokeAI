from pathlib import Path
from typing import (
    Literal,
    Self,
)

import torch
from pydantic import Field
from spandrel import MAIN_REGISTRY, canonicalize_state_dict
from typing_extensions import Any

from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    NotAMatchError,
    raise_for_override_fields,
    raise_if_not_file,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, read_safetensors_header
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
)
from invokeai.backend.spandrel_image_to_image_model import SpandrelImageToImageModel


def _spandrel_may_load(path: Path) -> bool:
    """Whether loading `path` with Spandrel can succeed, as far as can be told without reading tensor data.

    For safetensors this asks Spandrel's architecture detection about the header's keys. A file with no keys to ask
    about is always worth a load: another format, or a header `read_safetensors_header` cannot read.
    """
    if path.suffix.lower() != ".safetensors":
        return True
    try:
        header = read_safetensors_header(path)
    except ValueError:
        # safetensors reads header forms this reader refuses, so an unreadable header rules nothing out.
        return True
    # Detection reads key names only, so the values are placeholders and dtypes and shapes stay out of the check: a
    # tensor in a dtype with no meta tensor, such as F4, must not rule out a file Spandrel loads.
    state_dict = dict.fromkeys(header, torch.empty(0, device="meta"))
    # Twice, as `ModelLoader.load_from_file` does (on reading, then before detection): one pass is not idempotent.
    state_dict = canonicalize_state_dict(canonicalize_state_dict(state_dict))
    return any(arch.detect(state_dict) for arch in MAIN_REGISTRY.architectures("detection"))


class Spandrel_Checkpoint_Config(Config_Base):
    """Model config for Spandrel Image to Image models."""

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.SpandrelImageToImage] = Field(default=ModelType.SpandrelImageToImage)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    scale: int | None = Field(
        default=None,
        description="Native upscale factor of the model (1 = output is the input size). None for models installed "
        "before this field was recorded.",
    )

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        model = cls._load_spandrel_model(mod)

        args = dict(override_fields)
        if "scale" not in args:
            args["scale"] = model.scale
        return cls(**args)

    @classmethod
    def _load_spandrel_model(cls, mod: ModelOnDisk) -> SpandrelImageToImageModel:
        # Spandrel reads a safetensors file through a memory map, which on Windows briefly commits about twice the file
        # size, and reading a tensor while commit is short kills the process. A file identified without a preset type
        # reaches this point, large models of other types included, so the header is asked first, and a file whose keys
        # no architecture claims is not loaded.
        #
        # A claimed file is still loaded: detection can claim files the architecture cannot load, and `scale` comes from
        # the loaded model. `load_from_state_dict` cannot stand in with `meta` tensors, because some architectures
        # perform operations during initialization that do not support them.
        try:
            if _spandrel_may_load(mod.path):
                return SpandrelImageToImageModel.load_from_file(mod.path)
        except Exception as e:
            raise NotAMatchError("model does not match SpandrelImageToImage heuristics") from e
        raise NotAMatchError("no Spandrel architecture matches the model's state dict keys")
