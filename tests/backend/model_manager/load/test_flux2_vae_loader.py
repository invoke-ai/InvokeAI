"""The FLUX.2 VAE checkpoint loader builds the widths its tensors have and says so in the VAE's config, which decides
whether the VAE runs over row strips (`runs_in_strips`).

The checkpoints are state dicts of meta tensors at the real shapes: nothing is read or allocated.
"""

import logging
from collections.abc import Mapping, Sequence

import accelerate
import pytest
import torch
from diffusers import AutoencoderKLFlux2

from invokeai.backend.model_manager.configs.vae import VAE_Checkpoint_Flux2_Config
from invokeai.backend.model_manager.load.model_loaders import flux as flux_module
from invokeai.backend.model_manager.load.model_loaders.flux import flux2_vae_widths
from invokeai.backend.util.vae_strips import runs_in_strips

STOCK = (128, 256, 512, 512)
SMALL_DECODER = (96, 192, 384, 384)
WIDER_DECODER = (192, 384, 512, 512)


def _checkpoint(encoder: Sequence[int], decoder: Sequence[int]) -> dict[str, torch.Tensor]:
    """The tensors of a diffusers-named FLUX.2 VAE checkpoint with these widths, on the meta device."""
    with accelerate.init_empty_weights():
        model = AutoencoderKLFlux2(block_out_channels=encoder, decoder_block_out_channels=decoder)
    return dict(model.state_dict())


def _load(monkeypatch: pytest.MonkeyPatch, state_dict: dict[str, torch.Tensor]) -> AutoencoderKLFlux2:
    monkeypatch.setattr(flux_module, "load_file", lambda _path: state_dict)
    loader = object.__new__(flux_module.Flux2VAELoader)
    loader._torch_device = torch.device("cpu")
    loader._torch_dtype = torch.float32
    loader._logger = logging.getLogger(__name__)
    config = VAE_Checkpoint_Flux2_Config.model_construct(path="vae.safetensors", name="vae")
    return loader._load_model(config)


@pytest.mark.parametrize(
    ("decoder", "decoder_in_config", "strips"),
    [(STOCK, None, True), (SMALL_DECODER, SMALL_DECODER, True), (WIDER_DECODER, WIDER_DECODER, False)],
    ids=["stock", "small-decoder", "wider-decoder"],
)
def test_the_config_names_the_decoder_widths_the_checkpoint_has(
    monkeypatch: pytest.MonkeyPatch,
    decoder: tuple[int, ...],
    decoder_in_config: tuple[int, ...] | None,
    strips: bool,
) -> None:
    vae = _load(monkeypatch, _checkpoint(STOCK, decoder))

    assert tuple(vae.config.block_out_channels) == STOCK
    assert vae.config.decoder_block_out_channels == decoder_in_config
    assert vae.decoder.conv_in.out_channels == decoder[-1]
    assert vae.decoder.conv_norm_out.num_channels == decoder[0]
    assert runs_in_strips(vae, torch.device("cuda")) is strips


def test_a_wider_encoder_does_not_run_in_strips(monkeypatch: pytest.MonkeyPatch) -> None:
    vae = _load(monkeypatch, _checkpoint(WIDER_DECODER, STOCK))

    assert tuple(vae.config.block_out_channels) == WIDER_DECODER
    assert vae.config.decoder_block_out_channels == STOCK
    assert not runs_in_strips(vae, torch.device("cuda"))


@pytest.mark.parametrize(
    "names",
    [
        {"encoder.conv_norm_out.weight": "encoder", "decoder.conv_norm_out.weight": "decoder"},
        {"encoder.norm_out.weight": "encoder", "decoder.norm_out.weight": "decoder"},
    ],
    ids=["diffusers-names", "bfl-names"],
)
def test_the_widths_come_from_the_first_and_last_tensors_of_each_side(names: Mapping[str, str]) -> None:
    """The final norm of the encoder has its last level's width, the decoder's its first level's."""
    shapes = {"encoder.conv_in.weight": [128, 3, 3, 3], "decoder.conv_in.weight": [384, 32, 3, 3]}
    shapes |= {key: [512 if side == "encoder" else 96] for key, side in names.items()}

    assert flux2_vae_widths(shapes) == (STOCK, SMALL_DECODER)


def test_a_side_without_the_tensors_has_the_stock_widths() -> None:
    assert flux2_vae_widths({}) == (STOCK, STOCK)
    assert flux2_vae_widths({"decoder.conv_in.weight": [384, 32, 3, 3]}) == (STOCK, STOCK)
