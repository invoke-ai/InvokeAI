"""Standalone four-channel VAEs load without a populated Hugging Face cache."""

from pathlib import Path

import accelerate
import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.vae import (
    VAE_Checkpoint_Config_Base,
    VAE_Checkpoint_SD1_Config,
    VAE_Checkpoint_SD2_Config,
    VAE_Checkpoint_SDXL_Config,
)
from invokeai.backend.model_manager.load.model_loaders.vae import VAELoader


@pytest.mark.parametrize(
    ("config_cls", "scaling_factor"),
    [
        (VAE_Checkpoint_SD1_Config, 0.18215),
        (VAE_Checkpoint_SD2_Config, 0.18215),
        (VAE_Checkpoint_SDXL_Config, 0.13025),
    ],
)
def test_standalone_sd_vae_loads_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_cls: type[VAE_Checkpoint_Config_Base], scaling_factor: float
) -> None:
    # No cache or network, even on machines that already have the SD 1.5 pipeline.
    def no_download(*args: object, **kwargs: object) -> None:
        pytest.fail("A standalone VAE should not need a Hub config")

    monkeypatch.setattr("diffusers.configuration_utils.hf_hub_download", no_download)
    with accelerate.init_empty_weights():
        reference = AutoencoderKL(
            block_out_channels=(128, 256, 512, 512),
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            layers_per_block=2,
        )
    path = tmp_path / "vae.safetensors"
    save_file({k: torch.ones(v.shape, dtype=torch.bfloat16) for k, v in reference.state_dict().items()}, path)

    loader = VAELoader.__new__(VAELoader)
    loader._torch_dtype = torch.bfloat16
    loader._torch_device = torch.device("cpu")
    model = loader._load_model(config_cls.model_construct(path=str(path), name="vae"))
    assert isinstance(model, AutoencoderKL)
    # diffusers infers this from the weights, not the YAML; the per-base config must leave it (and with it
    # the VAE's default tile size) as it was.
    assert model.config.sample_size == 512
    assert model.config.scaling_factor == scaling_factor
    assert all(p.dtype == torch.bfloat16 and not p.is_meta for p in model.parameters())
    assert torch.all(model.decoder.conv_out.weight == 1)
