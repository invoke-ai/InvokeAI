"""Tests for textual-inversion folder identification."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.services.model_install import ModelInstallServiceBase
from invokeai.app.services.model_install.model_install_common import InvalidModelConfigException
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType


def _checkpoint() -> dict[str, torch.Tensor]:
    """A state dict with too many tensors for the embedding heuristic, whose first tensor would pass the base check."""
    return {f"block.{i}.weight": torch.zeros(768, 2) for i in range(12)}


def _write_concepts_folder(root: Path, embedding: dict[str, torch.Tensor]) -> None:
    torch.save(embedding, root / "learned_embeds.bin")
    (root / "token_identifier.txt").write_text("<cat-toy>", encoding="utf-8")
    (root / "type_of_concept.txt").write_text("object", encoding="utf-8")
    (root / "concept_images").mkdir()
    (root / "concept_images" / "0.jpeg").write_bytes(b"\xff\xd8\xff\xd9")


def _assert_not_embedding_folder(folder: Path) -> None:
    result = ModelConfigFactory.from_model_on_disk(folder, allow_unknown=False)

    assert result.config is None
    ti_results = {name: r for name, r in result.details.items() if name.startswith("TI_Folder_")}
    assert ti_results
    assert all(isinstance(r, NotAMatchError) for r in ti_results.values())


@pytest.mark.parametrize(
    ("embedding", "base"),
    [
        ({"<cat-toy>": torch.zeros(768)}, BaseModelType.StableDiffusion1),
        ({"<cat-toy>": torch.zeros(3, 768)}, BaseModelType.StableDiffusion1),
        ({"<cat-toy>": torch.zeros(1024)}, BaseModelType.StableDiffusion2),
        ({"clip_g": torch.zeros(1, 1280), "clip_l": torch.zeros(1, 768)}, BaseModelType.StableDiffusionXL),
    ],
    ids=["sd1", "sd1-vectors", "sd2", "sdxl"],
)
def test_sd_concepts_layout_is_embedding_folder(
    tmp_path: Path, embedding: dict[str, torch.Tensor], base: BaseModelType
) -> None:
    _write_concepts_folder(tmp_path, embedding)

    result = ModelConfigFactory.from_model_on_disk(tmp_path, allow_unknown=False)

    assert result.config is not None
    assert result.config.type == ModelType.TextualInversion
    assert result.config.format == ModelFormat.EmbeddingFolder
    assert result.config.base == base


def test_safetensors_twin_of_learned_embeds_is_allowed(tmp_path: Path) -> None:
    _write_concepts_folder(tmp_path, {"<cat-toy>": torch.zeros(768)})
    save_file({"<cat-toy>": torch.zeros(768)}, tmp_path / "learned_embeds.safetensors")

    result = ModelConfigFactory.from_model_on_disk(tmp_path, allow_unknown=False)

    assert result.config is not None
    assert result.config.format == ModelFormat.EmbeddingFolder
    assert result.config.base == BaseModelType.StableDiffusion1


@pytest.mark.parametrize("extra", ["other.ckpt", "extra/other.pt", "learned_embeds-steps-500.safetensors"])
def test_learned_embeds_next_to_another_weight_file_is_refused(tmp_path: Path, extra: str) -> None:
    _write_concepts_folder(tmp_path, {"<cat-toy>": torch.zeros(768)})
    (tmp_path / extra).parent.mkdir(exist_ok=True)
    torch.save(_checkpoint(), tmp_path / extra)

    result = ModelConfigFactory.from_model_on_disk(tmp_path)

    assert result.config is None
    assert len(result.invalid_matches) == 3  # the SD1, SD2 and SDXL folder classes
    assert all(extra in str(e) and "learned_embeds.bin" in str(e) for e in result.invalid_matches)


def test_folder_of_unrelated_files_with_an_embedding_looking_file_is_not_embedding_folder(tmp_path: Path) -> None:
    save_file({"emb_params": torch.zeros(4, 768)}, tmp_path / "a_embedding.safetensors")
    torch.save(_checkpoint(), tmp_path / "z_other_checkpoint.ckpt")
    (tmp_path / "notes.txt").write_text("my files", encoding="utf-8")

    _assert_not_embedding_folder(tmp_path)


def test_single_embedding_not_named_learned_embeds_is_not_embedding_folder(tmp_path: Path) -> None:
    torch.save({"<cat-toy>": torch.zeros(768)}, tmp_path / "my_embedding.pt")

    _assert_not_embedding_folder(tmp_path)


@pytest.mark.parametrize("vectors", [torch.zeros(768), torch.zeros(3, 768)], ids=["one-dim", "two-dim"])
def test_learned_embeds_safetensors_alone_is_refused_and_nothing_is_copied(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, vectors: torch.Tensor
) -> None:
    folder = tmp_path / "concept"
    folder.mkdir()
    save_file({"<cat-toy>": vectors}, folder / "learned_embeds.safetensors")
    mm2_installer.app_config.allow_unknown_models = True
    models_path = mm2_installer.app_config.models_path
    existing_paths = set(models_path.iterdir())

    with pytest.raises(InvalidModelConfigException, match="it is a folder of model files"):
        mm2_installer.install_path(folder)

    assert [p.name for p in folder.iterdir()] == ["learned_embeds.safetensors"]
    assert set(models_path.iterdir()) == existing_paths
    assert mm2_installer.record_store.all_models() == []


def test_learned_embeds_holding_a_checkpoint_is_not_embedding_folder(tmp_path: Path) -> None:
    torch.save(_checkpoint(), tmp_path / "learned_embeds.bin")

    _assert_not_embedding_folder(tmp_path)
