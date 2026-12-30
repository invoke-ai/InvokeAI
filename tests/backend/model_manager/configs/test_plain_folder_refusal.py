"""A folder that merely holds model files is refused with a reason instead of becoming one Unknown model."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import FolderOfModelFilesError
from invokeai.backend.model_manager.configs.unknown import Unknown_Config


def _checkpoint_folder(path: Path) -> Path:
    path.mkdir()
    for name in ("a", "b", "c"):
        save_file({"model.diffusion_model.input_blocks.0.0.weight": torch.zeros(4, 4)}, path / f"{name}.safetensors")
    return path


def test_folder_of_checkpoints_is_refused_with_the_folder_reason(tmp_path: Path) -> None:
    result = ModelConfigFactory.from_model_on_disk(_checkpoint_folder(tmp_path / "pack"), allow_unknown=False)

    assert result.config is None
    assert len(result.invalid_matches) == 1
    assert isinstance(result.invalid_matches[0], FolderOfModelFilesError)
    # The reason states the fact; what to do about it is the caller's to add.
    assert str(result.invalid_matches[0]) == "it is a folder of model files, not one model Invoke recognizes."


@pytest.mark.parametrize("marker", ["config.json", "pytorch_lora_weights.safetensors"])
def test_folder_with_an_unrecognized_marker_file_still_falls_back_to_unknown(tmp_path: Path, marker: str) -> None:
    folder = _checkpoint_folder(tmp_path / "unsupported")
    (folder / marker).write_bytes(b"{}")

    result = ModelConfigFactory.from_model_on_disk(folder, allow_unknown=True)

    assert isinstance(result.config, Unknown_Config)


def test_folder_with_only_an_unrecognized_learned_embeds_bin_still_falls_back_to_unknown(tmp_path: Path) -> None:
    """Without other weights beside it: an embedding folder holding more weights is refused with its own reason."""
    (tmp_path / "learned_embeds.bin").write_bytes(b"{}")

    result = ModelConfigFactory.from_model_on_disk(tmp_path, allow_unknown=True)

    assert isinstance(result.config, Unknown_Config)
