"""Wan VAE single files in the original layout (ComfyUI repacks) load through the Wan registration.

Wan 2.2's 48-channel VAE nests each stage's layers one level deeper than Wan 2.1's
(`decoder.upsamples.<i>.upsamples.<j>`), a layout diffusers' `convert_wan_vae_to_diffusers` does not read.
The expected names are the ones in `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`'s `wan2.2_vae.safetensors`
and in diffusers' `AutoencoderKLWan` built with the TI2V-5B config.
"""

import accelerate
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan

from invokeai.backend.model_manager.load.model_loaders.vae import (
    _convert_original_wan_vae_to_diffusers,
    _wan_vae_init_kwargs_for,
)
from tests.backend.model_manager.load.state_dicts.wan22_vae_comfyui_keys import state_dict_keys


def test_wan22_original_layout_converts_to_diffusers_names() -> None:
    converted = _convert_original_wan_vae_to_diffusers({key: torch.zeros(1) for key in state_dict_keys})

    with accelerate.init_empty_weights():
        expected_model = AutoencoderKLWan(**_wan_vae_init_kwargs_for(48))

    assert set(converted.keys()) == set(expected_model.state_dict().keys())


def test_wan21_original_layout_still_converts_like_diffusers() -> None:
    """Wan 2.1's flat stages (`decoder.upsamples.<i>.residual`) are left to diffusers' converter."""
    converted = _convert_original_wan_vae_to_diffusers(
        {
            "decoder.upsamples.4.residual.0.gamma": torch.zeros(1),
            "encoder.downsamples.2.resample.1.weight": torch.zeros(1),
        }
    )

    assert set(converted) == {"decoder.up_blocks.1.resnets.0.norm1.gamma", "encoder.down_blocks.2.resample.1.weight"}
