"""The Ideogram 4.6 starters download the pipeline and not the repositories' unused `magic_prompt_lora/`."""

from pathlib import Path

import pytest

from invokeai.app.services.model_install.model_install_common import HFModelSource
from invokeai.backend.model_manager.starter_models import STARTER_MODELS
from invokeai.backend.model_manager.starter_models.ideogram_4_6 import (
    ideogram_4_6_bf16,
    ideogram_4_6_fp8,
    ideogram_4_6_nf4,
)
from invokeai.backend.model_manager.util.select_hf_files import filter_files

_REPO_FILES = [
    "model_index.json",
    "README.md",
    "magic_prompt_lora/adapter_model.safetensors",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/tokenizer.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]


@pytest.mark.parametrize("starter", [ideogram_4_6_bf16, ideogram_4_6_fp8, ideogram_4_6_nf4])
def test_a_folder_starter_selects_the_pipeline_folders_only(starter) -> None:
    source = HFModelSource.model_validate(
        {"repo_id": starter.source.split("::")[0], "subfolder": starter.source.split("::")[1]}
    )
    files = [Path("repo") / name for name in _REPO_FILES]

    selected = {path.relative_to("repo").as_posix() for path in filter_files(files, None, None, source.subfolders)}

    assert selected == set(_REPO_FILES) - {"README.md", "magic_prompt_lora/adapter_model.safetensors"}


def test_the_starters_are_in_the_catalogue() -> None:
    assert {s.name for s in STARTER_MODELS if "Ideogram 4.6" in s.name} == {
        "Ideogram 4.6 dev",
        "Ideogram 4.6 dev (fp8)",
        "Ideogram 4.6 dev (nf4)",
        "Ideogram 4.6 dev (single file, bf16)",
        "Ideogram 4.6 dev (single file, int8)",
    }
