"""The FLUX.2 VAE over row strips gives the whole pass's result within the budget of a strip, and `decode_latents` and
`encode_image` run the strips only where they run (`runs_in_strips`).

The VAEs are real `AutoencoderKLFlux2`s of a quarter of the stock width, in float32 on the CPU: the strips are the same
arithmetic at any width, and the comparison is exact to rounding. The strip budget is the module's `STRIP_ELEMENTS`,
set small enough that every layer takes several strips.
"""

from unittest.mock import patch

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.util import vae_strips
from invokeai.backend.util.vae_strips import (
    decode_in_strips,
    decode_latents,
    encode_image,
    encode_in_strips,
    runs_in_strips,
)

ONE_ROW = 1
A_FEW_ROWS = 6000
EVERYTHING = 10**9


def _vae(**config: object) -> AutoencoderKLFlux2:
    """A tiny FLUX.2 VAE with non-trivial norms: scale and shift of every group norm are random, so a wrong
    statistic or a dropped affine term changes the result."""
    options: dict[str, object] = {
        "block_out_channels": (32, 64, 64, 64),
        "layers_per_block": 2,
        "latent_channels": 32,
        "norm_num_groups": 8,
        "sample_size": 64,
    }
    with torch.random.fork_rng():
        torch.manual_seed(0)
        vae = AutoencoderKLFlux2(**{**options, **config}).eval()
        for module in vae.modules():
            if isinstance(module, torch.nn.GroupNorm):
                torch.nn.init.uniform_(module.weight, 0.5, 1.5)
                torch.nn.init.normal_(module.bias, std=0.2)
    return vae


def _image(batch: int = 1, height: int = 64, width: int = 64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(batch, 3, height, width, generator=generator)


def _latents(batch: int = 1, height: int = 8, width: int = 8) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2)
    return torch.randn(batch, 32, height, width, generator=generator)


def _whole_decode(vae: AutoencoderKLFlux2, latents: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return vae.decode(latents, return_dict=False)[0]


def _whole_encode(vae: AutoencoderKLFlux2, image: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return vae.encode(image, return_dict=False)[0].parameters


def _assert_decode_matches(vae: AutoencoderKLFlux2, latents: torch.Tensor) -> None:
    torch.testing.assert_close(decode_in_strips(vae, latents), _whole_decode(vae, latents), rtol=1e-4, atol=1e-4)


def _assert_encode_matches(vae: AutoencoderKLFlux2, image: torch.Tensor) -> None:
    torch.testing.assert_close(encode_in_strips(vae, image).parameters, _whole_encode(vae, image), rtol=1e-4, atol=1e-4)


@pytest.fixture(params=[ONE_ROW, A_FEW_ROWS, EVERYTHING], ids=["one-row", "few-rows", "everything"])
def strip_budget(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", request.param)
    return request.param


def test_decode_matches_the_whole_pass_at_every_strip_budget(strip_budget: int) -> None:
    _assert_decode_matches(_vae(), _latents())


def test_encode_matches_the_whole_pass_at_every_strip_budget(strip_budget: int) -> None:
    _assert_encode_matches(_vae(), _image())


def test_a_batch_matches_the_whole_pass(strip_budget: int) -> None:
    vae = _vae()
    _assert_decode_matches(vae, _latents(batch=2))
    _assert_encode_matches(vae, _image(batch=2))


def test_odd_latent_sizes_match_the_whole_pass(strip_budget: int) -> None:
    vae = _vae()
    _assert_decode_matches(vae, _latents(height=9, width=7))
    # The encoder halves 36 x 28 to 18 x 14 to 9 x 7, so the second downsampling starts at an odd height.
    _assert_encode_matches(vae, _image(height=36, width=28))


def test_a_small_decoder_matches_the_whole_pass(strip_budget: int) -> None:
    vae = _vae(decoder_block_out_channels=(16, 32, 32, 32))
    _assert_decode_matches(vae, _latents())
    _assert_encode_matches(vae, _image())


def test_a_vae_without_quant_convs_matches_the_whole_pass(strip_budget: int) -> None:
    vae = _vae(use_quant_conv=False, use_post_quant_conv=False)
    _assert_decode_matches(vae, _latents())
    _assert_encode_matches(vae, _image())


def test_activations_with_a_large_mean_keep_their_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    """A variance taken as a mean of squares minus a squared mean loses its digits where the mean dwarfs the spread."""
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", A_FEW_ROWS)
    vae = _vae()
    with torch.no_grad():
        vae.decoder.conv_in.bias.fill_(300.0)
        vae.encoder.conv_in.bias.fill_(300.0)
    _assert_decode_matches(vae, _latents())
    _assert_encode_matches(vae, _image())


def test_custom_layers_match_the_whole_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model cache wraps a VAE's layers; they read the convolution's padding, which a strip overrides."""
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", A_FEW_ROWS)
    vae = _vae()
    latents, image = _latents(), _image()
    expected_image, expected_latents = _whole_decode(vae, latents), _whole_encode(vae, image)
    apply_custom_layers_to_model(vae)

    torch.testing.assert_close(decode_in_strips(vae, latents), expected_image, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(encode_in_strips(vae, image).parameters, expected_latents, rtol=1e-4, atol=1e-4)


def _record_convolution_rows(vae: AutoencoderKLFlux2) -> list[tuple[str, torch.nn.Conv2d, torch.Size]]:
    """Every call of a 3x3 convolution the strips run, with the input it saw. The layers called whole are left out:
    the mid blocks, the decoder's input convolution and the encoder's output convolution, at an eighth of the
    resolution."""
    calls: list[tuple[str, torch.nn.Conv2d, torch.Size]] = []
    whole = ("mid_block", "decoder.conv_in", "encoder.conv_out")
    for name, module in vae.named_modules():
        if isinstance(module, torch.nn.Conv2d) and module.kernel_size == (3, 3) and not any(w in name for w in whole):
            module.register_forward_hook(
                lambda conv, args, _output, name=name: calls.append((name, conv, args[0].shape))
            )
    return calls


@pytest.mark.parametrize("budget", [ONE_ROW, A_FEW_ROWS])
def test_no_strip_exceeds_the_budget(budget: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A convolution sees the rows of its strip and one halo row on each side, never the whole image. A fallback to
    the whole pass, silent or not, fails this."""
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", budget)
    vae = _vae()
    calls = _record_convolution_rows(vae)

    decode_in_strips(vae, _latents(batch=2))
    encode_in_strips(vae, _image(batch=2))

    assert calls
    for name, conv, shape in calls:
        batch, _, rows, width = shape
        # An upsampling convolution sees the upsampled strip, two rows to each row of the source strip it was
        # budgeted for.
        rows_per_budgeted_row = 2 if "upsamplers" in name else 1
        channels = max(conv.in_channels, conv.out_channels)
        strip_rows = max(1, budget // (batch * channels * width * rows_per_budgeted_row**2)) * rows_per_budgeted_row
        assert rows - 2 <= strip_rows, f"{name} saw {rows - 2} rows plus its halo, a strip holds {strip_rows}"
    # Several strips per layer, not one.
    assert len(calls) > 2 * len({name for name, _, _ in calls})


def test_the_convolution_padding_is_restored_after_an_exception() -> None:
    vae = _vae()
    paddings = {name: module.padding for name, module in vae.named_modules() if isinstance(module, torch.nn.Conv2d)}

    def fail(_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("out of memory")

    vae.decoder.up_blocks[1].resnets[0].conv2.forward = fail
    with pytest.raises(RuntimeError, match="out of memory"):
        decode_in_strips(vae, _latents())

    assert {
        name: module.padding for name, module in vae.named_modules() if isinstance(module, torch.nn.Conv2d)
    } == paddings


def test_only_the_flux2_autoencoder_on_a_cuda_device_runs_in_strips() -> None:
    flux2 = _vae()
    assert runs_in_strips(flux2, torch.device("cuda"))
    assert runs_in_strips(flux2, torch.device("cuda", 1))
    for device in ("cpu", "mps", "xpu"):
        assert not runs_in_strips(flux2, torch.device(device))
    assert not runs_in_strips(torch.nn.Identity(), torch.device("cuda"))


MODULE = "invokeai.backend.util.vae_strips"


@pytest.fixture
def vae() -> AutoencoderKLFlux2:
    torch.manual_seed(0)
    return AutoencoderKLFlux2(
        block_out_channels=(32, 64, 64, 64), layers_per_block=1, latent_channels=32, norm_num_groups=8, sample_size=64
    ).eval()


@pytest.fixture
def latents() -> torch.Tensor:
    return torch.randn(1, 32, 24, 24, generator=torch.Generator().manual_seed(1))


@pytest.fixture
def image() -> torch.Tensor:
    return torch.randn(1, 3, 192, 192, generator=torch.Generator().manual_seed(2))


def _tiling_state(vae: AutoencoderKLFlux2) -> tuple:
    return (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size)


@torch.no_grad()
def test_an_untiled_decode_runs_in_strips_where_they_run(vae, latents) -> None:
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=True),
        patch(f"{MODULE}.decode_in_strips", wraps=decode_in_strips) as strips,
        patch.object(vae, "decode", wraps=vae.decode) as whole,
    ):
        decoded = decode_latents(vae, latents)

    strips.assert_called_once()
    whole.assert_not_called()
    torch.testing.assert_close(decoded, vae.decode(latents, return_dict=False)[0], rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_an_untiled_encode_runs_in_strips_where_they_run(vae, image) -> None:
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=True),
        patch(f"{MODULE}.encode_in_strips", wraps=encode_in_strips) as strips,
        patch.object(vae, "encode", wraps=vae.encode) as whole,
    ):
        distribution = encode_image(vae, image)

    strips.assert_called_once()
    whole.assert_not_called()
    torch.testing.assert_close(
        distribution.parameters, vae.encode(image, return_dict=False)[0].parameters, rtol=1e-4, atol=1e-4
    )


@torch.no_grad()
def test_the_whole_pass_runs_where_strips_do_not(vae, latents, image) -> None:
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=False),
        patch(f"{MODULE}.decode_in_strips") as decode_strips,
        patch(f"{MODULE}.encode_in_strips") as encode_strips,
    ):
        decoded = decode_latents(vae, latents)
        distribution = encode_image(vae, image)

    decode_strips.assert_not_called()
    encode_strips.assert_not_called()
    assert decoded.shape == (1, 3, 192, 192)
    assert distribution.parameters.shape == (1, 64, 24, 24)


@torch.no_grad()
def test_a_tiled_pass_is_diffusers_tiled_pass_even_where_strips_run(vae, latents, image) -> None:
    """Strips only replace the untiled pass: a tile size asks for tiles, and the strips' result is not a tiled one."""
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=True),
        patch(f"{MODULE}.decode_in_strips") as decode_strips,
        patch(f"{MODULE}.encode_in_strips") as encode_strips,
        patch.object(vae, "tiled_decode", wraps=vae.tiled_decode) as tiled_decode,
        patch.object(vae, "_tiled_encode", wraps=vae._tiled_encode) as tiled_encode,
    ):
        decode_latents(vae, latents, tile_size=128)
        encode_image(vae, image, tile_size=128)

    decode_strips.assert_not_called()
    encode_strips.assert_not_called()
    tiled_decode.assert_called_once()
    tiled_encode.assert_called_once()


@torch.no_grad()
def test_the_tiling_state_of_the_shared_vae_is_restored(vae, latents, image) -> None:
    before = _tiling_state(vae)

    decode_latents(vae, latents, tile_size=128)
    encode_image(vae, image, tile_size=128)
    decode_latents(vae, latents)

    assert _tiling_state(vae) == before


@torch.no_grad()
def test_an_untiled_pass_disables_tiling_the_vae_was_left_with(vae, latents) -> None:
    vae.enable_tiling()
    vae.tile_sample_min_size, vae.tile_latent_min_size = 128, 16
    seen = []
    real = vae.tiled_decode
    vae.tiled_decode = lambda *args, **kwargs: seen.append("tiled") or real(*args, **kwargs)

    with patch(f"{MODULE}.runs_in_strips", return_value=False):
        decode_latents(vae, latents)

    assert seen == []
    assert vae.use_tiling, "the state it was left with is restored"
