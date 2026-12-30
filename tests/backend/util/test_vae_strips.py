"""A VAE pass over row strips gives the whole pass's result within the budget of a strip, and the dispatch runs the
strips only where they run (`runs_in_strips`).

The VAEs are real ones of a quarter of the stock width on the CPU: the strips are the same arithmetic at any width, and
in float32 the comparison is exact to rounding. Most tests run an `AutoencoderKLFlux2`; an `AutoencoderKL` is built of
the same blocks, and its passes are compared at every strip budget too. The strip budget is the module's
`STRIP_ELEMENTS`, set small enough that every layer takes several strips.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from diffusers.configuration_utils import FrozenDict
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from invokeai.app.services.config.config_default import get_config
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.util import vae_strips
from invokeai.backend.util.vae_strips import (
    HELD_VALUES_PER_PIXEL,
    STRIP_ELEMENTS,
    StripsVae,
    decode,
    decode_in_strips,
    decode_latents,
    encode,
    encode_image,
    encode_in_strips,
    layers_run_in_strips,
    runs_in_strips,
)
from tests.fixtures.device_allocations import PeakDeviceBytes

OPERATIONS = ("decode", "encode")
ONE_ROW = 1
A_FEW_ROWS = 6000
EVERYTHING = 10**9


def _vae(cls: type[StripsVae] = AutoencoderKLFlux2, **config: object) -> StripsVae:
    """A tiny VAE with non-trivial norms: scale and shift of every group norm are random, so a wrong statistic or a
    dropped affine term changes the result."""
    options: dict[str, object] = {
        "down_block_types": ("DownEncoderBlock2D",) * 4,
        "up_block_types": ("UpDecoderBlock2D",) * 4,
        "block_out_channels": (32, 64, 64, 64),
        "layers_per_block": 2,
        "latent_channels": 32,
        "norm_num_groups": 8,
        "sample_size": 64,
    }
    with torch.random.fork_rng():
        torch.manual_seed(0)
        vae = cls(**{**options, **config}).eval()
        for module in vae.modules():
            if isinstance(module, torch.nn.GroupNorm):
                torch.nn.init.uniform_(module.weight, 0.5, 1.5)
                torch.nn.init.normal_(module.bias, std=0.2)
    return vae


def _image(batch: int = 1, height: int = 64, width: int = 64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(batch, 3, height, width, generator=generator)


def _latents(batch: int = 1, height: int = 8, width: int = 8, channels: int = 32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2)
    return torch.randn(batch, channels, height, width, generator=generator)


def _whole_decode(vae: StripsVae, latents: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return vae.decode(latents, return_dict=False)[0]


def _whole_encode(vae: StripsVae, image: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return vae.encode(image, return_dict=False)[0].parameters


def _assert_decode_matches(vae: StripsVae, latents: torch.Tensor) -> None:
    torch.testing.assert_close(decode_in_strips(vae, latents), _whole_decode(vae, latents), rtol=1e-4, atol=1e-4)


def _assert_encode_matches(vae: StripsVae, image: torch.Tensor) -> None:
    torch.testing.assert_close(encode_in_strips(vae, image).parameters, _whole_encode(vae, image), rtol=1e-4, atol=1e-4)


@pytest.fixture(params=[ONE_ROW, A_FEW_ROWS, EVERYTHING], ids=["one-row", "few-rows", "everything"])
def strip_budget(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", request.param)
    return request.param


def test_decode_matches_the_whole_pass_at_every_strip_budget(strip_budget: int) -> None:
    _assert_decode_matches(_vae(), _latents())


def test_encode_matches_the_whole_pass_at_every_strip_budget(strip_budget: int) -> None:
    _assert_encode_matches(_vae(), _image())


@pytest.mark.parametrize(
    "config",
    [
        {"latent_channels": 4},
        {"latent_channels": 16, "use_quant_conv": False, "use_post_quant_conv": False},
    ],
    ids=["sd", "sd3-flux1"],
)
def test_the_autoencoders_of_the_other_families_match_the_whole_pass(
    strip_budget: int, config: dict[str, object]
) -> None:
    vae = _vae(AutoencoderKL, **config)
    _assert_decode_matches(vae, _latents(height=9, width=7, channels=vae.config.latent_channels))
    _assert_encode_matches(vae, _image(height=72, width=56))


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
        vae.decoder.conv_in.bias.fill_(3000.0)
        vae.encoder.conv_in.bias.fill_(3000.0)
    _assert_decode_matches(vae, _latents())
    _assert_encode_matches(vae, _image())


def test_an_activation_without_variance_matches_the_whole_pass(strip_budget: int) -> None:
    """Only the norm's epsilon keeps the scale of a constant activation finite."""
    vae = _vae()
    with torch.no_grad():
        vae.encoder.conv_in.weight.zero_()
        vae.encoder.conv_in.bias.fill_(1.0)
    _assert_encode_matches(vae, _image())


def test_bf16_comes_as_close_to_float32_as_the_whole_pass(strip_budget: int) -> None:
    """The dtype the loaders use. The result is in it too."""
    vae, latents, image = _vae(), _latents(height=9, width=7), _image(height=72, width=56)
    exact = (_whole_decode(vae, latents), _whole_encode(vae, image))
    vae, latents, image = vae.to(torch.bfloat16), latents.bfloat16(), image.bfloat16()
    whole = (_whole_decode(vae, latents), _whole_encode(vae, image))
    strips = (decode_in_strips(vae, latents), encode_in_strips(vae, image).parameters)

    def error(result: torch.Tensor, reference: torch.Tensor) -> float:
        return (result.float() - reference).square().mean().sqrt().item()

    for operation, reference, whole_pass, result in zip(OPERATIONS, exact, whole, strips, strict=True):
        assert result.dtype is torch.bfloat16, operation
        assert error(result, reference) <= 1.25 * error(whole_pass, reference), operation


def test_a_norm_over_bf16_activations_is_the_float32_norm_of_them(strip_budget: int) -> None:
    """Statistics rounded to bf16 would move every value of the image alike, which a small mean error does not show."""
    generator = torch.Generator().manual_seed(3)
    x = (torch.randn(2, 32, 24, 16, generator=generator) * 3 + 40).bfloat16()
    norm = torch.nn.GroupNorm(8, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(32, generator=generator) + 0.5)
        norm.bias.copy_(torch.randn(32, generator=generator))

    scale, shift = vae_strips._scale_and_shift(norm, x)

    expected = torch.nn.functional.group_norm(x.float(), 8, norm.weight.float(), norm.bias.float(), norm.eps)
    torch.testing.assert_close(scale * x.float() + shift, expected, rtol=1e-4, atol=1e-4)


@contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def test_the_result_does_not_depend_on_the_default_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """Diffusers sets it for the whole process while it loads a model, on another GPU's thread too."""
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", A_FEW_ROWS)
    vae, latents, image = _vae(), _latents(height=9, width=7), _image(height=72, width=56)
    decoded, encoded = decode_in_strips(vae, latents), encode_in_strips(vae, image).parameters
    with _default_dtype(torch.bfloat16):
        assert torch.equal(decode_in_strips(vae, latents), decoded)
        assert torch.equal(encode_in_strips(vae, image).parameters, encoded)


def test_custom_layers_match_the_whole_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model cache wraps a VAE's layers; they read the convolution's padding, which a strip overrides."""
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", A_FEW_ROWS)
    vae = _vae()
    latents, image = _latents(), _image()
    expected_image, expected_latents = _whole_decode(vae, latents), _whole_encode(vae, image)
    apply_custom_layers_to_model(vae)

    torch.testing.assert_close(decode_in_strips(vae, latents), expected_image, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(encode_in_strips(vae, image).parameters, expected_latents, rtol=1e-4, atol=1e-4)


class _OneDevicePerOperation(TorchDispatchMode):
    """Refuses an operation on tensors of two devices, as a GPU does. The meta device runs some: a convolution of its
    activations with weights in RAM, for one."""

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        devices = {x.device for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)}
        assert len(devices) <= 1, f"{func} mixes {devices}"
        return func(*args, **kwargs)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_weights_the_cache_left_in_ram_meet_activations_on_the_gpu(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The meta device stands in for the GPU; the weights are in RAM."""
    monkeypatch.setattr(vae_strips, "STRIP_ELEMENTS", A_FEW_ROWS)
    gpu = torch.device("meta")
    with _default_dtype(dtype):
        vae = AutoencoderKLFlux2(block_out_channels=(32, 64, 64, 64), norm_num_groups=8)
    apply_custom_layers_to_model(vae, device_autocasting_enabled=True)
    with _OneDevicePerOperation():
        decoded = decode_in_strips(vae, torch.empty(1, 32, 9, 7, device=gpu, dtype=dtype))
        encoded = encode_in_strips(vae, torch.empty(1, 3, 72, 56, device=gpu, dtype=dtype)).parameters

    assert (decoded.device, decoded.dtype, decoded.shape) == (gpu, dtype, (1, 3, 72, 56))
    assert (encoded.device, encoded.dtype, encoded.shape) == (gpu, dtype, (1, 64, 9, 7))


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


STOCK_WIDTHS = (128, 256, 512, 512)
FOUR_LEVELS = {"down_block_types": ("DownEncoderBlock2D",) * 4, "up_block_types": ("UpDecoderBlock2D",) * 4}
"""`AutoencoderKL` defaults to one level."""
STRIPS_IN_FLIGHT = 8 * STRIP_ELEMENTS * torch.bfloat16.itemsize
SMALL_DECODER = {"decoder_block_out_channels": (96, 192, 384, 384)}
WIDER_DECODER = {"decoder_block_out_channels": (192, 384, 512, 512)}
WIDER_ENCODER = {"block_out_channels": (192, 384, 512, 512)}
WIDENING_DECODER = {"decoder_block_out_channels": (128, 256, 128, 512)}
"""No level wider than the stock one's, but the decoder widens from 128 to 256 channels on its way to the image."""


def _peak_of(
    config: dict[str, object], operation: str, height: int, width: int, cls: type[StripsVae] = AutoencoderKLFlux2
) -> int:
    """The peak bytes of the strip pass of a VAE of `config` in bf16, counted on the meta device."""
    meta, dtype = torch.device("meta"), torch.bfloat16
    with meta:
        # The meta device materializes the whole score matrix of the mid block's attention, which CUDA's kernel does
        # not and Invoke's ROCm path computes in chunks.
        vae = cls(
            **{**FOUR_LEVELS, "block_out_channels": STOCK_WIDTHS, "latent_channels": 32, **config},
            mid_block_add_attention=False,
        ).to(dtype)
    with PeakDeviceBytes(meta) as allocated:
        if operation == "decode":
            decode_in_strips(vae, torch.empty(1, 32, height // 8, width // 8, device=meta, dtype=dtype))
        else:
            encode_in_strips(vae, torch.empty(1, 3, height, width, device=meta, dtype=dtype))
    return allocated.peak


def _held(operation: str, height: int, width: int) -> int:
    return HELD_VALUES_PER_PIXEL[operation] * height * width * torch.bfloat16.itemsize


@pytest.mark.parametrize("cls", [AutoencoderKL, AutoencoderKLFlux2])
@pytest.mark.parametrize(("height", "width"), [(1024, 1024), (2048, 512)])
@pytest.mark.parametrize("operation", OPERATIONS)
def test_the_pass_holds_the_tensors_its_estimate_counts(
    operation: str, height: int, width: int, cls: type[StripsVae]
) -> None:
    """At the stock widths, counted on the meta device. A few strips of 16 MiB come on top; one more tensor of the
    image's size, 128 channels wide, would be 256 MiB."""
    held = _held(operation, height, width)
    assert held <= _peak_of({}, operation, height, width, cls) <= held + STRIPS_IN_FLIGHT


NARROWER = [
    (AutoencoderKLFlux2, SMALL_DECODER),
    (AutoencoderKLFlux2, {"block_out_channels": (96, 192, 384, 384)}),
    (
        AutoencoderKLFlux2,
        {"block_out_channels": (128, 256, 256, 256), "decoder_block_out_channels": (64, 128, 512, 512)},
    ),
    # The encoder's resnets widen at an eighth of the image's pixels or fewer, below what its first level holds.
    (AutoencoderKLFlux2, {"block_out_channels": (128, 64, 512, 512), "decoder_block_out_channels": STOCK_WIDTHS}),
    (AutoencoderKL, {"block_out_channels": (96, 192, 384, 384)}),
    (AutoencoderKL, {"block_out_channels": (128, 256, 256, 256)}),
]


@pytest.mark.parametrize(
    ("cls", "config"),
    NARROWER,
    ids=["small-decoder", "narrow-all", "narrow-mixed", "encoder-narrowing-midway", "kl-narrow-all", "kl-narrow-deep"],
)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_a_narrower_vae_runs_in_strips_and_holds_no_more_than_the_stock_estimate(
    operation: str, cls: type[StripsVae], config: dict[str, object]
) -> None:
    height = width = 1024
    assert layers_run_in_strips(_config_of(cls, config), cls)
    assert _peak_of(config, operation, height, width, cls) <= _held(operation, height, width) + STRIPS_IN_FLIGHT


@pytest.mark.parametrize(
    ("cls", "config", "operation"),
    [
        (AutoencoderKLFlux2, WIDER_DECODER, "decode"),
        (AutoencoderKLFlux2, WIDER_ENCODER, "encode"),
        (AutoencoderKLFlux2, WIDENING_DECODER, "decode"),
        (AutoencoderKL, WIDER_ENCODER, "decode"),
        (AutoencoderKL, WIDER_ENCODER, "encode"),
        (AutoencoderKL, {"block_out_channels": WIDENING_DECODER["decoder_block_out_channels"]}, "decode"),
    ],
    ids=["wider-decoder", "wider-encoder", "widening-decoder", "kl-wider-decode", "kl-wider-encode", "kl-widening"],
)
def test_a_vae_whose_strips_would_hold_more_than_the_estimate_counts_runs_the_whole_pass(
    cls: type[StripsVae], config: dict[str, object], operation: str
) -> None:
    """The reservation covers the stock widths' tensors only: the strip pass of a wider VAE needs more than that (at
    2048 px, 3.00 and 1.50 GiB for the decoder's two buffers against the 3.96 GiB the shipped estimate reserves), and
    a decoder resnet that widens takes a tensor for its shortcut, so such a VAE takes diffusers' pass, which is priced
    as such."""
    assert not layers_run_in_strips(_config_of(cls, config), cls)
    assert _peak_of(config, operation, 1024, 1024, cls) > _held(operation, 1024, 1024) + STRIPS_IN_FLIGHT


def _config_of(cls: type[StripsVae], config: dict[str, object]) -> dict[str, object]:
    """The `config` a VAE built from it records: what `vae.config` holds, defaults included."""
    with torch.device("meta"):
        return dict(cls(**{**FOUR_LEVELS, "block_out_channels": STOCK_WIDTHS, **config}).config)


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


@pytest.mark.parametrize("cls", [AutoencoderKL, AutoencoderKLFlux2])
def test_the_autoencoders_run_in_strips_on_a_cuda_device_only(cls: type[StripsVae]) -> None:
    vae = _vae(cls)
    assert runs_in_strips(vae, torch.device("cuda"))
    assert runs_in_strips(vae, torch.device("cuda", 1))
    for device in ("cpu", "mps", "xpu"):
        assert not runs_in_strips(vae, torch.device(device))


@pytest.mark.parametrize("cls", [torch.nn.Identity, AutoencoderTiny])
def test_a_vae_of_another_class_does_not_run_in_strips(cls: type[torch.nn.Module]) -> None:
    assert not runs_in_strips(cls(), torch.device("cuda"))


def test_a_pass_with_seamless_axes_does_not_run_in_strips() -> None:
    """Its convolutions wrap around the image: the rows above a strip are not its padding."""
    assert not runs_in_strips(_vae(AutoencoderKL), torch.device("cuda"), seamless=True)


@pytest.mark.parametrize("cls", [AutoencoderKL, AutoencoderKLFlux2])
@pytest.mark.parametrize(
    "config",
    [
        {"act_fn": "gelu"},
        {"up_block_types": ("AttnUpDecoderBlock2D", *("UpDecoderBlock2D",) * 3)},
        {"down_block_types": (*("DownEncoderBlock2D",) * 3, "AttnDownEncoderBlock2D")},
    ],
    ids=["activation", "up-block", "down-block"],
)
def test_a_vae_of_layers_the_strips_do_not_run_runs_diffusers_pass(
    config: dict[str, object], cls: type[StripsVae]
) -> None:
    """A config.json can name them. Strips would leave the attention out, or apply another activation."""
    assert not runs_in_strips(_vae(cls, **config), torch.device("cuda"))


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


SINGLE_PASS = pytest.mark.parametrize("tile_size", [None, 192, 1024], ids=["no-tile", "tile-of-the-image", "larger"])


@SINGLE_PASS
@torch.no_grad()
def test_a_single_decode_pass_runs_in_strips_where_they_run(vae, latents, tile_size) -> None:
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=True),
        patch(f"{MODULE}.decode_in_strips", wraps=decode_in_strips) as strips,
        patch.object(vae, "decode", wraps=vae.decode) as whole,
    ):
        decoded = decode_latents(vae, latents, tile_size)

    strips.assert_called_once()
    whole.assert_not_called()
    torch.testing.assert_close(decoded, vae.decode(latents, return_dict=False)[0], rtol=1e-4, atol=1e-4)


@SINGLE_PASS
@torch.no_grad()
def test_a_single_encode_pass_runs_in_strips_where_they_run(vae, image, tile_size) -> None:
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=True),
        patch(f"{MODULE}.encode_in_strips", wraps=encode_in_strips) as strips,
        patch.object(vae, "encode", wraps=vae.encode) as whole,
    ):
        distribution = encode_image(vae, image, tile_size)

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
def test_with_the_setting_off_both_passes_are_diffusers_whole_pass_on_a_cuda_device(monkeypatch) -> None:
    """The real `runs_in_strips`, told of a CUDA device by the tensors' `device` alone: they stay on the CPU."""

    class OnCuda(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda")

    vae = MagicMock(spec=AutoencoderKLFlux2)
    vae.config = FrozenDict({})
    vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size = False, 1024, 128
    latents, image = torch.zeros(1, 32, 8, 8).as_subclass(OnCuda), torch.zeros(1, 3, 64, 64).as_subclass(OnCuda)
    monkeypatch.setattr(get_config(), "vae_strips", False)

    with patch(f"{MODULE}.decode_in_strips") as decode_strips, patch(f"{MODULE}.encode_in_strips") as encode_strips:
        decode_latents(vae, latents)
        encode_image(vae, image)

    decode_strips.assert_not_called()
    encode_strips.assert_not_called()
    vae.decode.assert_called_once()
    vae.encode.assert_called_once()


@pytest.mark.parametrize(("height", "width", "tile_size"), [(192, 192, 128), (192, 256, 192), (256, 192, 192)])
@torch.no_grad()
def test_a_pass_with_a_side_larger_than_its_tile_is_diffusers_tiled_pass_even_where_strips_run(
    vae, height, width, tile_size
) -> None:
    """Strips only replace the single pass: a tile size asks for tiles, and the strips' result is not a tiled one."""
    latents, image = torch.zeros(1, 32, height // 8, width // 8), torch.zeros(1, 3, height, width)
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=True),
        patch(f"{MODULE}.decode_in_strips") as decode_strips,
        patch(f"{MODULE}.encode_in_strips") as encode_strips,
        patch.object(vae, "tiled_decode", wraps=vae.tiled_decode) as tiled_decode,
        patch.object(vae, "_tiled_encode", wraps=vae._tiled_encode) as tiled_encode,
    ):
        decode_latents(vae, latents, tile_size)
        encode_image(vae, image, tile_size)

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


@pytest.mark.parametrize(
    ("tiling", "tile", "tiles"),
    [(False, 128, False), (True, 128, True), (True, 192, False), (True, 256, False)],
    ids=["off", "smaller-tile", "tile-of-the-image", "larger-tile"],
)
@torch.no_grad()
def test_the_drop_ins_run_under_the_tiling_state_the_caller_set(
    vae, latents, image, tiling: bool, tile: int, tiles: bool
) -> None:
    """The SD1/SDXL nodes set it themselves. Where diffusers would tile, it does; every other pass runs in strips."""
    vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size = tiling, tile, tile // 8
    before, expected = _tiling_state(vae), (_whole_decode(vae, latents), _whole_encode(vae, image))
    with (
        patch(f"{MODULE}.runs_in_strips", return_value=True),
        patch(f"{MODULE}.decode_in_strips", wraps=decode_in_strips) as decode_strips,
        patch(f"{MODULE}.encode_in_strips", wraps=encode_in_strips) as encode_strips,
    ):
        decoded, encoded = decode(vae, latents), encode(vae, image).parameters

    assert decode_strips.call_count == encode_strips.call_count == (0 if tiles else 1)
    torch.testing.assert_close(decoded, expected[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(encoded, expected[1], rtol=1e-4, atol=1e-4)
    assert _tiling_state(vae) == before


@torch.no_grad()
def test_the_tiny_autoencoder_runs_its_own_pass() -> None:
    """The SD1/SDXL decode node takes one too."""
    tiny, latents = AutoencoderTiny().eval(), _latents(channels=4)

    assert torch.equal(decode(tiny, latents), tiny.decode(latents, return_dict=False)[0])


KL, FLUX2 = AutoencoderKL, AutoencoderKLFlux2
_STOCK = {"block_out_channels": [128, 256, 512, 512]}


@pytest.mark.parametrize(
    ("cls", "config", "runs"),
    [
        (FLUX2, {}, True),
        (KL, {}, False),  # `AutoencoderKL.__init__` defaults to one level of 64
        (FLUX2, {"act_fn": "swish"}, True),
        (KL, {**_STOCK, "act_fn": "swish"}, True),
        (KL, _STOCK, True),
        (FLUX2, {"act_fn": "gelu"}, False),
        (KL, {**_STOCK, "act_fn": "gelu"}, False),
        (FLUX2, {"up_block_types": ["UpDecoderBlock2D"] * 3 + ["AttnUpDecoderBlock2D"]}, False),
        (KL, {**_STOCK, "up_block_types": ["UpDecoderBlock2D"] * 3 + ["AttnUpDecoderBlock2D"]}, False),
        (FLUX2, {"down_block_types": ["DownEncoderBlock2D"] * 3 + ["AttnDownEncoderBlock2D"]}, False),
        (KL, {**_STOCK, "down_block_types": ["DownEncoderBlock2D"] * 3 + ["AttnDownEncoderBlock2D"]}, False),
        (FLUX2, _STOCK, True),
        (FLUX2, {"decoder_block_out_channels": [96, 192, 384, 384]}, True),
        (FLUX2, {"block_out_channels": [96, 192, 384, 384], "decoder_block_out_channels": None}, True),
        (FLUX2, {"decoder_block_out_channels": []}, True),
        (FLUX2, {"decoder_block_out_channels": [192, 384, 512, 512]}, False),
        (FLUX2, {"block_out_channels": [192, 384, 512, 512]}, False),
        (
            FLUX2,
            {"block_out_channels": [192, 384, 512, 512], "decoder_block_out_channels": [128, 256, 512, 512]},
            False,
        ),
        (FLUX2, {"block_out_channels": [128, 256, 768, 512]}, False),
        (FLUX2, {"decoder_block_out_channels": [128, 256, 512, 768]}, False),
        (FLUX2, {"decoder_block_out_channels": [128, 256, 128, 512]}, False),
        (KL, {"block_out_channels": [96, 192, 384, 384]}, True),
        (KL, {"block_out_channels": [192, 384, 512, 512]}, False),
        (KL, {"block_out_channels": [128, 256, 768, 512]}, False),
        (KL, {"block_out_channels": [128, 256, 128, 512]}, False),
        (KL, {"block_out_channels": [64]}, False),
        # An `AutoencoderKL` has no `decoder_block_out_channels`: `from_config` drops the key, and the decoder takes the
        # encoder's widths.
        (KL, {**_STOCK, "decoder_block_out_channels": [192, 384, 512, 512]}, True),
        (KL, {"block_out_channels": [192, 384, 512, 512], "decoder_block_out_channels": [128, 256, 512, 512]}, False),
    ],
    ids=[
        "flux2-defaults",
        "kl-defaults-one-level",
        "flux2-swish",
        "kl-swish",
        "kl-stock-widths",
        "flux2-gelu",
        "kl-gelu",
        "flux2-attention-up",
        "kl-attention-up",
        "flux2-attention-down",
        "kl-attention-down",
        "flux2-stock-widths",
        "flux2-small-decoder",
        "flux2-decoder-falls-back-to-the-encoder",
        "flux2-empty-decoder-falls-back",
        "flux2-wider-decoder",
        "flux2-wider-encoder",
        "flux2-wider-encoder-stock-decoder",
        "flux2-wider-deeper-encoder-level",
        "flux2-wider-deeper-decoder-level",
        "flux2-decoder-widening-toward-the-image",
        "kl-narrow",
        "kl-wider",
        "kl-wider-deeper-level",
        "kl-widening",
        "kl-one-level",
        "kl-ignores-the-decoder-key",
        "kl-wider-encoder-ignoring-the-decoder-key",
    ],
)
def test_the_layers_a_config_json_names_decide_whether_strips_run(
    cls: type[StripsVae], config: dict[str, object], runs: bool
) -> None:
    """A key the file omits takes the default of the class the loader builds, and the class built from the file
    (`from_config`) records the same config."""
    assert layers_run_in_strips(config, cls) is runs
    with torch.device("meta"):
        assert layers_run_in_strips(cls.from_config(config).config, cls) is runs


@pytest.mark.parametrize(
    "widths",
    [
        [128, 256, 512],
        [128, 256, 512, 512, 512],
        "128",
        128,
        [128, 256, 512, "512"],
        [128, 256, 512, 512.0],
        [128, 256, 512, True],
        [128, 256, 512, 0],
        [128, 256, -512, 512],
        [128, 256, 512, None],
    ],
    ids=lambda widths: repr(widths),
)
@pytest.mark.parametrize(
    ("cls", "key"),
    [(FLUX2, "block_out_channels"), (FLUX2, "decoder_block_out_channels"), (KL, "block_out_channels")],
)
def test_a_config_json_whose_widths_are_not_four_integers_runs_diffusers_pass(
    cls: type[StripsVae], key: str, widths: object
) -> None:
    """Three or five levels, or an entry that is no positive integer: the loader fails or builds another VAE, and a
    config.json read by the calibration plan must not raise."""
    assert layers_run_in_strips({**_STOCK, key: widths}, cls) is False
