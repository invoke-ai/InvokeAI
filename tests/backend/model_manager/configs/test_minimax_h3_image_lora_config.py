"""Which of the two MiniMax H3 LoRA configs claims a file, when an explicit base or the install location is involved.

The content cases (header, output-head shape, audio keys, file name) are in `lora_family_corpus.py`.
"""

from pathlib import Path
from typing import Any

import pytest

from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.configs.lora import (
    LoRA_LyCORIS_MiniMaxH3_Config,
    LoRA_LyCORIS_MiniMaxH3Image_Config,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType
from tests.backend.model_manager.configs.lora_family_corpus import _h3_turbo
from tests.backend.model_manager.configs.test_lora_family_corpus import _HeaderOnDisk

CONFIGS = (LoRA_LyCORIS_MiniMaxH3_Config, LoRA_LyCORIS_MiniMaxH3Image_Config)


def _claimants(path: Path, fields: dict[str, Any], metadata: dict[str, str] | None = None) -> list[BaseModelType]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    mod = _HeaderOnDisk(path, _h3_turbo(), metadata or {})
    base_fields = {
        "hash": "h",
        "path": str(path),
        "file_size": 0,
        "name": "lora",
        "source": str(path),
        "source_type": "path",
        **fields,
    }
    claimed = []
    for cls in CONFIGS:
        try:
            claimed.append(cls.from_model_on_disk(mod, dict(base_fields)).base)
        except NotAMatchError:
            pass
    return claimed


@pytest.mark.parametrize("base", [BaseModelType.MiniMaxH3, BaseModelType.MiniMaxH3Image])
def test_an_explicit_base_wins_over_the_header_and_the_name(tmp_path: Path, base: BaseModelType) -> None:
    other_signal = {"ss_base_model_version": "minimax_h3_image"} if base is BaseModelType.MiniMaxH3 else {}
    path = tmp_path / ("plain.safetensors" if base is BaseModelType.MiniMaxH3Image else "h3_image.safetensors")
    assert _claimants(path, {"base": base}, other_signal) == [base]


def test_the_folder_name_says_h3_image(tmp_path: Path) -> None:
    assert _claimants(tmp_path / "MiniMax H3 Image" / "lora.safetensors", {}) == [BaseModelType.MiniMaxH3Image]


def test_the_install_source_says_h3_image(tmp_path: Path) -> None:
    fields = {"source": "someone/h3-image-lora", "source_type": "hf_repo_id"}
    assert _claimants(tmp_path / "lora.safetensors", fields) == [BaseModelType.MiniMaxH3Image]


def test_a_file_without_any_signal_is_video(tmp_path: Path) -> None:
    assert _claimants(tmp_path / "lora.safetensors", {}) == [BaseModelType.MiniMaxH3]
