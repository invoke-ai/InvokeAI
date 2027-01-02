from abc import ABC
from pathlib import Path
from typing import (
    Literal,
    Self,
)

import torch
from pydantic import BaseModel, Field
from typing_extensions import Any

from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    NotAMatchError,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
)
from invokeai.backend.moss_image.engrams import read_engram_header


def _why_not_an_engram_table_file(mod: ModelOnDisk, path: Path | None = None) -> str | None:
    """Why the file is not a standalone MOSS-TARD engram table, or None if it is one. Reads no tensor data.

    `path` names a file of a folder model; without it the model is the file.
    """
    path = path or mod.path
    try:
        state_dict = mod.load_state_dict(path)
    except Exception as e:
        return f"unable to read the tensors of {path}: {e}"
    # Only the table: a MOSS-TARD checkpoint also carries one, and is a main model.
    if len(state_dict) != 1:
        return "an engram table file holds one tensor"
    # Settled from the shape, so that the metadata of an ordinary embedding is not read.
    if getattr(next(iter(state_dict.values())), "ndim", None) != 3:
        return "an engram table is [artists, tokens, dim]"
    tensors = {key: tensor for key, tensor in state_dict.items() if isinstance(key, str)}
    try:
        read_engram_header(tensors, mod.metadata(path), path.name)
    except ValueError as e:
        return f"not a MOSS-TARD engram table: {e}"
    return None


class TI_Config_Base(ABC, BaseModel):
    type: Literal[ModelType.TextualInversion] = Field(default=ModelType.TextualInversion)

    @classmethod
    def _validate_base(cls, mod: ModelOnDisk, path: Path | None = None) -> None:
        expected_base = cls.model_fields["base"].default
        recognized_base = cls._get_base_or_raise(mod, path)
        if expected_base is not recognized_base:
            raise NotAMatchError(f"base is {recognized_base}, not {expected_base}")

    @classmethod
    def _file_looks_like_embedding(cls, mod: ModelOnDisk, path: Path | None = None) -> bool:
        try:
            p = path or mod.path

            if not p.exists():
                return False

            if p.is_dir():
                return False

            if p.name in [f"learned_embeds.{s}" for s in mod.weight_files()]:
                return True

            state_dict = mod.load_state_dict(p)

            # Heuristic: textual inversion embeddings have these keys
            if any(key in {"string_to_param", "emb_params", "clip_g"} for key in state_dict.keys()):
                return True

            # Heuristic: small state dict with all tensor values
            if (len(state_dict)) < 10 and all(isinstance(v, torch.Tensor) for v in state_dict.values()):
                return True

            return False
        except Exception:
            return False

    @classmethod
    def _get_base_or_raise(cls, mod: ModelOnDisk, path: Path | None = None) -> BaseModelType:
        p = path or mod.path

        try:
            state_dict = mod.load_state_dict(p)
        except Exception as e:
            raise NotAMatchError(f"unable to load state dict from {p}: {e}") from e

        try:
            if "string_to_token" in state_dict:
                token_dim = list(state_dict["string_to_param"].values())[0].shape[-1]
            elif "emb_params" in state_dict:
                token_dim = state_dict["emb_params"].shape[-1]
            elif "clip_g" in state_dict:
                token_dim = state_dict["clip_g"].shape[-1]
            else:
                token_dim = list(state_dict.values())[0].shape[0]
        except Exception as e:
            raise NotAMatchError(f"unable to determine token dimension from state dict in {p}: {e}") from e

        match token_dim:
            case 768:
                return BaseModelType.StableDiffusion1
            case 1024:
                return BaseModelType.StableDiffusion2
            case 1280:
                return BaseModelType.StableDiffusionXL
            case _:
                raise NotAMatchError(f"unrecognized token dimension {token_dim}")


class TI_File_Config_Base(TI_Config_Base):
    """Model config for textual inversion embeddings."""

    format: Literal[ModelFormat.EmbeddingFile] = Field(default=ModelFormat.EmbeddingFile)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if not cls._file_looks_like_embedding(mod):
            raise NotAMatchError("model does not look like a textual inversion embedding file")

        cls._validate_base(mod)

        # An engram table of 768, 1024 or 1280 artists passes for an SD embedding that wide. Asked after the base,
        # so only a config that would otherwise claim the file parses the artist list.
        if _why_not_an_engram_table_file(mod) is None:
            raise NotAMatchError("a MOSS-TARD engram table: its first axis counts artists, not a token's width")

        return cls(**override_fields)


class TI_File_SD1_Config(TI_File_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion1] = Field(default=BaseModelType.StableDiffusion1)


class TI_File_SD2_Config(TI_File_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion2] = Field(default=BaseModelType.StableDiffusion2)


class TI_File_SDXL_Config(TI_File_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusionXL] = Field(default=BaseModelType.StableDiffusionXL)


class TI_File_MossImage_Config(TI_Config_Base, Config_Base):
    """A standalone MOSS-TARD artist engram table (`MossTard_v1_engrams_only_bf16.safetensors`).

    Not a textual inversion in the SD sense, but the same slot: a table of text-encoder vectors a prompt calls up by
    name. One tensor `[artists, tokens, 4096]` with the artist names in the file's `vocab_json` metadata. The SD
    configs refuse such a file, alone or in a folder: they would read the number of artists as a token width.
    """

    base: Literal[BaseModelType.MossImage] = Field(default=BaseModelType.MossImage)
    format: Literal[ModelFormat.EmbeddingFile] = Field(default=ModelFormat.EmbeddingFile)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if reason := _why_not_an_engram_table_file(mod):
            raise NotAMatchError(reason)

        return cls(**override_fields)


class TI_Folder_Config_Base(TI_Config_Base):
    """Model config for textual inversion embeddings."""

    format: Literal[ModelFormat.EmbeddingFolder] = Field(default=ModelFormat.EmbeddingFolder)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)

        raise_for_override_fields(cls, override_fields)

        for p in mod.weight_files():
            if not cls._file_looks_like_embedding(mod, p):
                continue
            # A table is a model as a file, not as a folder's embedding. Skipped before the base check, which
            # would read its artist count as a width and settle the folder by it.
            if _why_not_an_engram_table_file(mod, p) is None:
                continue
            cls._validate_base(mod, p)
            return cls(**override_fields)

        raise NotAMatchError("model does not look like a textual inversion embedding folder")


class TI_Folder_SD1_Config(TI_Folder_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion1] = Field(default=BaseModelType.StableDiffusion1)


class TI_Folder_SD2_Config(TI_Folder_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusion2] = Field(default=BaseModelType.StableDiffusion2)


class TI_Folder_SDXL_Config(TI_Folder_Config_Base, Config_Base):
    base: Literal[BaseModelType.StableDiffusionXL] = Field(default=BaseModelType.StableDiffusionXL)
