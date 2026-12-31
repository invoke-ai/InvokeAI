"""A standalone SDNQ VAE folder is unpacked with the `quantization_config.json` beside its weights."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.vae import VAE_Diffusers_Config_Base
from tests.backend.model_manager.load.test_sdnq_vae_dtype import _load, _packed_compute_dtypes, sdnq_vae_folder
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP

__all__ = ["sdnq_vae_folder"]


def test_the_loader_unpacks_what_is_identified(sdnq_vae_folder: Path) -> None:
    config = ModelConfigFactory.from_model_on_disk(sdnq_vae_folder, allow_unknown=False).config

    assert isinstance(config, VAE_Diffusers_Config_Base)
    assert _packed_compute_dtypes(_load(sdnq_vae_folder, type(config), torch.float32)) == {torch.float32}


@pytest.mark.parametrize("marker", ["{not json", JSON_NESTED_TOO_DEEP], ids=["text", "nested-too-deep"])
def test_an_sdnq_vae_whose_weights_cannot_be_unpacked_is_refused(sdnq_vae_folder: Path, marker: str) -> None:
    (sdnq_vae_folder / "quantization_config.json").write_text(marker)

    result = ModelConfigFactory.from_model_on_disk(sdnq_vae_folder)

    assert result.config is None
    assert "quantization_config.json" in str(result.invalid_matches[0])


def test_a_plain_vae_with_a_truncated_marker_beside_it_stays_accepted(sdnq_vae_folder: Path) -> None:
    weights = sdnq_vae_folder / "diffusion_pytorch_model.safetensors"
    save_file({k: v.float() for k, v in load_file(weights).items() if not k.endswith(".scale")}, str(weights))
    (sdnq_vae_folder / "quantization_config.json").write_text("{not json")

    config = ModelConfigFactory.from_model_on_disk(sdnq_vae_folder, allow_unknown=False).config

    assert isinstance(config, VAE_Diffusers_Config_Base)
    assert _packed_compute_dtypes(_load(sdnq_vae_folder, type(config), torch.float32)) == set()


@pytest.mark.parametrize("class_name", ["AutoencoderKLFlux2", "AutoencoderKLQwenImage21"])
def test_the_other_vae_folders_the_sdnq_path_reads_are_refused_too(sdnq_vae_folder: Path, class_name: str) -> None:
    (sdnq_vae_folder / "config.json").write_text(json.dumps({"_class_name": class_name}))
    (sdnq_vae_folder / "quantization_config.json").write_text("{not json")

    result = ModelConfigFactory.from_model_on_disk(sdnq_vae_folder)

    assert result.config is None
    assert "quantization_config.json" in str(result.invalid_matches[0])
