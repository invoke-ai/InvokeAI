"""Tests for textual-inversion file identification."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType


def test_single_token_with_one_dim_vector_is_sd1_embedding_file(tmp_path: Path) -> None:
    path = tmp_path / "cat-toy.safetensors"
    save_file({"<cat-toy>": torch.zeros(768)}, path)

    result = ModelConfigFactory.from_model_on_disk(path, allow_unknown=False)

    assert result.config is not None
    assert result.config.type == ModelType.TextualInversion
    assert result.config.format == ModelFormat.EmbeddingFile
    assert result.config.base == BaseModelType.StableDiffusion1


@pytest.mark.parametrize(
    "embedding",
    [
        {"<cat-toy>": torch.zeros(3, 768), "<dog-toy>": torch.zeros(3, 768)},
        {"<cat-toy>": torch.zeros(768, 4)},
        # Both leading axes are a known width, so reading either one as the width would match.
        {"<cat-toy>": torch.zeros(768, 768, 1, dtype=torch.float16)},
    ],
    ids=["two-tokens", "vectors-as-columns", "three-dim"],
)
def test_layouts_the_loader_would_misread_are_not_embedding_files(
    tmp_path: Path, embedding: dict[str, torch.Tensor]
) -> None:
    path = tmp_path / "not-an-embedding.safetensors"
    save_file(embedding, path)

    result = ModelConfigFactory.from_model_on_disk(path, allow_unknown=False)

    assert result.config is None
    ti_results = {name: r for name, r in result.details.items() if name.startswith("TI_File_")}
    assert ti_results
    assert all(isinstance(r, NotAMatchError) for r in ti_results.values())
