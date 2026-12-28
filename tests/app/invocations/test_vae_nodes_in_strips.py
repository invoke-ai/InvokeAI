"""The SD1/SDXL, SD3, FLUX.1 and Z-Image VAE nodes run a single pass in strips on a GPU and reserve what that pass needs.
A tiled pass, a decode with seamless axes, and every pass with the `vae_strips` setting off stays diffusers' own on the
lines of its family.

A CPU stands in for the GPU, with the same arithmetic: `runs_in_strips` answers as for a `cuda` device. The VAE is a
real, tiny `AutoencoderKL`. The FLUX.2 nodes are covered in `test_flux2_vae_tiling.py`.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL

from invokeai.app.invocations.vae.flux_vae_decode import FluxVaeDecodeInvocation
from invokeai.app.invocations.vae.flux_vae_encode import FluxVaeEncodeInvocation
from invokeai.app.invocations.vae.image_to_latents import ImageToLatentsInvocation
from invokeai.app.invocations.vae.latents_to_image import LatentsToImageInvocation
from invokeai.app.invocations.vae.sd3_image_to_latents import SD3ImageToLatentsInvocation
from invokeai.app.invocations.vae.sd3_latents_to_image import SD3LatentsToImageInvocation
from invokeai.app.invocations.vae.z_image_image_to_latents import ZImageImageToLatentsInvocation
from invokeai.app.invocations.vae.z_image_latents_to_image import ZImageLatentsToImageInvocation
from invokeai.app.services.config.config_default import get_config
from invokeai.backend.util import vae_strips

CPU = torch.device("cpu")
DECODE_NODES = {
    "sd": (LatentsToImageInvocation, "vae.sd"),
    "sd3": (SD3LatentsToImageInvocation, "vae.sd3"),
    "flux": (FluxVaeDecodeInvocation, "vae.flux"),
    "z-image": (ZImageLatentsToImageInvocation, "vae.flux"),
}
ENCODES: dict[str, tuple[Callable[..., torch.Tensor], str]] = {
    # Upcast, so the CPU runs no half-precision kernels.
    "sd": (
        lambda vae_info, image, tiled, tile_size: ImageToLatentsInvocation.vae_encode(
            vae_info, True, tiled, image, tile_size
        ),
        "vae.sd",
    ),
    "sd3": (
        lambda vae_info, image, tiled, tile_size: SD3ImageToLatentsInvocation.vae_encode(vae_info, image),
        "vae.sd3",
    ),
    "flux": (
        lambda vae_info, image, tiled, tile_size: FluxVaeEncodeInvocation.vae_encode(
            vae_info, image, tiled=tiled, tile_size=tile_size
        ),
        "vae.flux",
    ),
    "z-image": (
        lambda vae_info, image, tiled, tile_size: ZImageImageToLatentsInvocation.vae_encode(
            vae_info, image, tiled=tiled, tile_size=tile_size
        ),
        "vae.flux",
    ),
}


@pytest.fixture(autouse=True)
def _pin_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("invokeai.backend.util.devices.TorchDevice.choose_torch_device", staticmethod(lambda: CPU))


@pytest.fixture
def vae(request: pytest.FixtureRequest, flux_shaped_vae: Callable[[], AutoencoderKL]) -> AutoencoderKL:
    """The VAE of the test's `node`: SD1/SDXL's has quant convolutions, which its encode node casts."""
    quant = request.node.callspec.params["node"] == "sd"
    with torch.random.fork_rng():
        torch.manual_seed(0)
        config = flux_shaped_vae().config
        return AutoencoderKL.from_config(config, use_quant_conv=quant, use_post_quant_conv=quant).eval()


@contextmanager
def _on_a_gpu() -> Iterator[SimpleNamespace]:
    """The nodes as on a `cuda` device: the dispatch and the estimates both read `runs_in_strips`. Yields the two strip
    passes, recorded."""
    real = vae_strips.runs_in_strips

    def on_cuda(vae: torch.nn.Module, device: torch.device, *, seamless: bool = False) -> bool:
        return real(vae, torch.device("cuda"), seamless=seamless)

    with (
        patch("invokeai.backend.util.vae_strips.runs_in_strips", on_cuda),
        patch("invokeai.backend.util.vae_working_memory.runs_in_strips", on_cuda),
        patch("invokeai.backend.util.vae_strips.decode_in_strips", wraps=vae_strips.decode_in_strips) as decode,
        patch("invokeai.backend.util.vae_strips.encode_in_strips", wraps=vae_strips.encode_in_strips) as encode,
    ):
        yield SimpleNamespace(decode=decode, encode=encode)


def _loaded(vae: AutoencoderKL) -> SimpleNamespace:
    """The VAE as the model cache hands it to a node; `model_on_device` records the reservations."""
    return SimpleNamespace(
        model=vae,
        compute_device=CPU,
        model_on_device=Mock(side_effect=lambda working_memory: nullcontext((None, vae))),
    )


def _estimators(vae_info: SimpleNamespace) -> list[str]:
    return [call.kwargs["working_memory"].estimator for call in vae_info.model_on_device.call_args_list]


def _decode(
    node: str, vae_info: SimpleNamespace, latents: torch.Tensor, tiled=False, tile_size=0, seamless_axes=()
) -> np.ndarray:
    context = MagicMock()
    context.tensors.load.return_value = latents
    context.models.load.return_value = vae_info
    context.config.get.return_value = SimpleNamespace(force_tiled_decode=False, auto_tiled_decode=True)
    context.images.save.side_effect = lambda image: SimpleNamespace(
        image_name="x.png", width=image.width, height=image.height
    )
    cls, _ = DECODE_NODES[node]
    cls.model_construct(
        latents=SimpleNamespace(latents_name="latents"),
        vae=SimpleNamespace(vae=None, seamless_axes=list(seamless_axes)),
        tiled=tiled,
        tile_size=tile_size,
        fp32=True,
    ).invoke(context)
    return np.asarray(context.images.save.call_args.kwargs["image"]).astype(int)


def _latents(side: int = 256) -> torch.Tensor:
    return torch.randn(1, 16, side // 8, side // 8, generator=torch.Generator().manual_seed(1))


def _image(side: int = 256) -> torch.Tensor:
    return torch.rand(1, 3, side, side, generator=torch.Generator().manual_seed(2)) * 2 - 1


SETTING = pytest.mark.parametrize("setting", [True, False], ids=["vae_strips-on", "vae_strips-off"])


@SETTING
@pytest.mark.parametrize("node", DECODE_NODES)
def test_a_decode_runs_in_strips_to_the_whole_passes_image_unless_turned_off(
    node: str, setting: bool, vae: AutoencoderKL, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_config(), "vae_strips", setting)
    on_gpu, elsewhere = _loaded(vae), _loaded(vae)
    with _on_a_gpu() as strips:
        image = _decode(node, on_gpu, _latents())
    assert strips.decode.call_count == int(setting)
    whole = _decode(node, elsewhere, _latents())

    assert _estimators(on_gpu) == ["vae.strips" if setting else DECODE_NODES[node][1]]
    assert _estimators(elsewhere) == [DECODE_NODES[node][1]]
    assert image.std() > 1, "an image that is all one value compares equal to anything like it"
    assert np.abs(image - whole).max() <= 1


@SETTING
@pytest.mark.parametrize("node", ENCODES)
def test_an_encode_runs_in_strips_to_the_whole_passes_latents_unless_turned_off(
    node: str, setting: bool, vae: AutoencoderKL, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_config(), "vae_strips", setting)
    encode, family = ENCODES[node]
    on_gpu, elsewhere = _loaded(vae), _loaded(vae)
    with _on_a_gpu() as strips:
        latents = encode(on_gpu, _image(), False, 0)
    assert strips.encode.call_count == int(setting)
    whole = encode(elsewhere, _image(), False, 0)

    assert _estimators(on_gpu) == ["vae.strips" if setting else family]
    assert _estimators(elsewhere) == [family]
    torch.testing.assert_close(latents, whole, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("node", ["sd", "sd3", "z-image"])
def test_a_decode_with_seamless_axes_stays_one_whole_pass(node: str, vae: AutoencoderKL) -> None:
    """Its convolutions wrap around the image, which a strip cannot. The FLUX.1 node has no seamless axes."""
    on_gpu, elsewhere = _loaded(vae), _loaded(vae)
    with _on_a_gpu() as strips:
        image = _decode(node, on_gpu, _latents(), seamless_axes=["x"])
    strips.decode.assert_not_called()

    assert _estimators(on_gpu) == [DECODE_NODES[node][1]]
    assert np.array_equal(image, _decode(node, elsewhere, _latents(), seamless_axes=["x"]))
    assert not np.array_equal(image, _decode(node, elsewhere, _latents())), "the axes change nothing"


@pytest.mark.parametrize("node", ["z-image"])
def test_a_seamless_decode_in_one_tile_is_priced_as_a_whole_pass(node: str, vae: AutoencoderKL) -> None:
    """A decode too large for the card is priced again with its tile. One that covers the image runs the whole pass."""
    on_gpu = _loaded(vae)
    with (
        _on_a_gpu() as strips,
        patch("invokeai.app.invocations.vae.z_image_latents_to_image.should_pretile_vae_decode", return_value=True),
    ):
        _decode(node, on_gpu, _latents(), tile_size=512, seamless_axes=["x"])

    strips.decode.assert_not_called()
    assert _estimators(on_gpu) == ["vae.flux"]


@pytest.mark.parametrize("node", ["sd", "flux", "z-image"])
def test_a_tiled_decode_and_encode_stay_diffusers_tiles(node: str, vae: AutoencoderKL) -> None:
    decoded, encoded = _loaded(vae), _loaded(vae)
    encode, family = ENCODES[node]
    with (
        _on_a_gpu() as strips,
        patch.object(vae, "tiled_decode", wraps=vae.tiled_decode) as tiled_decode,
        patch.object(vae, "_tiled_encode", wraps=vae._tiled_encode) as tiled_encode,
    ):
        _decode(node, decoded, _latents(), tiled=True, tile_size=128)
        encode(encoded, _image(), True, 128)

    strips.decode.assert_not_called()
    strips.encode.assert_not_called()
    tiled_decode.assert_called_once()
    tiled_encode.assert_called_once()
    assert _estimators(decoded) == _estimators(encoded) == [family]


@pytest.mark.parametrize("tile_size", [256, 512])
@pytest.mark.parametrize("node", ["sd", "flux", "z-image"])
def test_a_tile_that_covers_the_image_is_one_pass_in_strips(node: str, tile_size: int, vae: AutoencoderKL) -> None:
    """Diffusers runs one pass over such an image, so the strips do. The SD nodes patch the tile themselves."""
    decoded, encoded = _loaded(vae), _loaded(vae)
    with _on_a_gpu() as strips:
        _decode(node, decoded, _latents(), tiled=True, tile_size=tile_size)
        ENCODES[node][0](encoded, _image(), True, tile_size)

    strips.decode.assert_called_once()
    strips.encode.assert_called_once()
    assert _estimators(decoded) == _estimators(encoded) == ["vae.strips"]


@pytest.mark.parametrize("node", ["sd"])
def test_a_pass_is_not_tiled_because_the_one_before_it_was(node: str, vae: AutoencoderKL) -> None:
    """The SD nodes leave tiling switched on, on a VAE that the cache hands to the next node."""
    encode, _ = ENCODES[node]
    with _on_a_gpu() as strips:
        _decode(node, _loaded(vae), _latents(), tiled=True, tile_size=128)
        assert vae.use_tiling
        _decode(node, _loaded(vae), _latents(), tile_size=128)
        encode(_loaded(vae), _image(), True, 128)
        assert vae.use_tiling
        encode(_loaded(vae), _image(), False, 128)

    strips.decode.assert_called_once()
    strips.encode.assert_called_once()


@pytest.mark.parametrize("node", ["flux", "z-image"])
def test_the_oom_retry_of_a_decode_in_strips_is_a_tiled_decode(node: str, vae: AutoencoderKL) -> None:
    """At the default tile, not at the node's field, which is ignored while tiling is off and covers the image here."""
    vae_info = _loaded(vae)
    with (
        _on_a_gpu() as strips,
        patch.object(vae, "tiled_decode", wraps=vae.tiled_decode) as tiled_decode,
    ):
        strips.decode.side_effect = torch.cuda.OutOfMemoryError("out of memory")
        image = _decode(node, vae_info, _latents(side=576), tile_size=1024)

    strips.decode.assert_called_once()
    tiled_decode.assert_called_once()
    assert image.shape == (576, 576, 3)


@pytest.mark.parametrize("node", ["z-image"])
def test_the_oom_retry_of_a_seamless_decode_keeps_its_axes(node: str, vae: AutoencoderKL) -> None:
    """The default tile covers this image, so the retry is one pass too: whole again, not in strips."""
    whole, real, calls = _decode(node, _loaded(vae), _latents(), seamless_axes=["x"]), vae.decode, []

    def fail_once(latents: torch.Tensor, return_dict: bool = True):
        calls.append(latents)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("out of memory")
        return real(latents, return_dict=return_dict)

    with _on_a_gpu() as strips, patch.object(vae, "decode", fail_once):
        image = _decode(node, _loaded(vae), _latents(), seamless_axes=["x"])

    strips.decode.assert_not_called()
    assert len(calls) == 2 and np.array_equal(image, whole)
