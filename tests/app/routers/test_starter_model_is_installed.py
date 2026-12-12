"""Legacy starter responses recognize compatible encoders. Catalog rows distinguish individual builds."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from invokeai.app.services.invoker import Invoker
from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Checkpoint_Config
from invokeai.backend.model_manager.starter_catalog import InstalledStarters
from invokeai.backend.model_manager.starter_models.common import (
    flux2_klein_qwen3_4b_encoder_fp4,
    flux2_klein_qwen3_8b_encoder_fp4,
    z_image_qwen3_encoder_fp4,
)
from invokeai.backend.model_manager.starter_models.types import StarterModel
from invokeai.backend.model_manager.taxonomy import Qwen3VariantType
from tests.app.routers.conftest import _auth
from tests.fixtures.model_roles import text_llm_qwen3_folder

FP4_ENCODER_STARTERS = [
    (z_image_qwen3_encoder_fp4, Qwen3VariantType.Qwen3_4B, Qwen3VariantType.Qwen3_8B),
    (flux2_klein_qwen3_4b_encoder_fp4, Qwen3VariantType.Qwen3_4B, Qwen3VariantType.Qwen3_8B),
    (flux2_klein_qwen3_8b_encoder_fp4, Qwen3VariantType.Qwen3_8B, Qwen3VariantType.Qwen3_4B),
]


def _installed_encoder(variant: Qwen3VariantType) -> Qwen3Encoder_Checkpoint_Config:
    return Qwen3Encoder_Checkpoint_Config.model_construct(
        key="installed",
        name=f"my {variant.value} encoder",
        source=f"D:/models/{variant.value}.safetensors",
        variant=variant,
    )


@pytest.mark.parametrize(
    ("starter", "size", "other_size"), FP4_ENCODER_STARTERS, ids=["z_image_4b", "klein_4b", "klein_8b"]
)
def test_an_fp4_encoder_starter_is_satisfied_by_an_installed_encoder_of_its_size_only(
    starter: StarterModel, size: Qwen3VariantType, other_size: Qwen3VariantType
) -> None:
    assert InstalledStarters([_installed_encoder(size)]).legacy_model(starter).is_installed
    assert not InstalledStarters([_installed_encoder(other_size)]).legacy_model(starter).is_installed


@pytest.mark.parametrize(
    ("starter", "size", "other_size"), FP4_ENCODER_STARTERS, ids=["z_image_4b", "klein_4b", "klein_8b"]
)
def test_a_qwen3_folder_installed_as_a_text_llm_satisfies_the_encoder_starter_of_its_size_only(
    starter: StarterModel, size: Qwen3VariantType, other_size: Qwen3VariantType
) -> None:
    assert InstalledStarters([text_llm_qwen3_folder("llm", size)]).legacy_model(starter).is_installed
    assert not InstalledStarters([text_llm_qwen3_folder("llm", other_size)]).legacy_model(starter).is_installed
    assert not InstalledStarters([text_llm_qwen3_folder("llm", None)]).legacy_model(starter).is_installed


def test_a_renamed_install_from_a_superseded_source_still_counts_as_installed() -> None:
    from invokeai.backend.model_manager.configs.main import Main_Checkpoint_Flux3_Config
    from invokeai.backend.model_manager.starter_models.flux3 import flux3_klein_single_file

    old_source = flux3_klein_single_file.previous_sources[0]
    assert old_source != flux3_klein_single_file.source
    renamed = Main_Checkpoint_Flux3_Config.model_construct(
        key="installed",
        name="my klein",
        source=old_source,
        base=flux3_klein_single_file.base,
        type=flux3_klein_single_file.type,
    )
    assert InstalledStarters([renamed]).legacy_model(flux3_klein_single_file).is_installed
    assert (
        not InstalledStarters([renamed.model_copy(update={"source": "D:/other.safetensors"})])
        .legacy_model(flux3_klein_single_file)
        .is_installed
    )


def test_starter_catalog_uses_active_workers_and_retains_legacy_models(
    client: TestClient, admin_token: str, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Device changes are saved immediately but take effect only upon restart.
    services = mock_invoker.services
    services.configuration.generation_devices = ["cuda:99"]
    services.configuration.models_dir = tmp_path
    (tmp_path / "llm" / "existing").mkdir(parents=True)
    monkeypatch.setattr(services, "session_processor", SimpleNamespace(generation_devices=(torch.device("cpu"),)))
    services.model_manager.store.search_by_attr.return_value = [text_llm_qwen3_folder("existing")]
    response = client.get("/api/v2/models/starter_models", headers=_auth(admin_token))
    assert response.status_code == 200
    data = response.json()
    assert data["starter_bundles"]
    assert data["catalog"]["devices"][0]["id"] == "cpu"
    assert data["catalog"]["offer"] is None
    model = next(m for m in data["starter_models"] if m["name"] == "Z-Image Turbo (int8)")
    assert [d["type"] for d in model["dependencies"]] == ["vae"]
    row = next(r for r in data["catalog"]["rows"] if r["name"] == "Z-Image Turbo")
    build = next(b for b in row["builds"] if b["source"] == model["source"])
    assert [f["installed_key"] for f in build["files"]] == [None, "existing", None]
    assert build["storage_format"] == "checkpoint"
    (tmp_path / "llm" / "existing").rmdir()
    refreshed = client.get("/api/v2/models/starter_models", headers=_auth(admin_token)).json()
    row = next(r for r in refreshed["catalog"]["rows"] if r["name"] == "Z-Image Turbo")
    repair = next(b for b in row["builds"] if b["source"] == model["source"])
    assert repair["files"][1]["installed_key"] is None and repair["files"][1]["missing_key"] == "existing"
    assert repair["download_bytes"] == 10_015_721_877
    assert client.get("/api/v2/models/starter_models?device=cuda:99", headers=_auth(admin_token)).status_code == 422


def test_hugging_face_picker_includes_gguf_and_reports_only_installable_sizes(
    client: TestClient, admin_token: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.backend.model_manager.metadata.fetch.huggingface import HuggingFaceMetadataFetch

    info = SimpleNamespace(
        id="org/repo",
        siblings=[
            SimpleNamespace(rfilename=name, size=size, lfs=None)
            for name, size in [("tiny.gguf", 2300000000), ("model.safetensors", 4486871032), ("README.md", 127)]
        ],
    )
    monkeypatch.setattr(HuggingFaceMetadataFetch, "_model_info", lambda self, repo, revision: info)
    response = client.get("/api/v2/models/hugging_face?hugging_face_repo=org/repo", headers=_auth(admin_token))
    assert response.status_code == 200
    prefix = "https://huggingface.co/org/repo/resolve/main/"
    sizes = {prefix + "tiny.gguf": 2300000000, prefix + "model.safetensors": 4486871032}
    assert response.json() == {"urls": list(sizes), "sizes": sizes, "is_diffusers": False}
