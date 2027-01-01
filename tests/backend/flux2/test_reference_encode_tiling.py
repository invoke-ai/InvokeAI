"""Which reference encode `encode_reference_image` runs: tiled always (FLUX.2), or untiled where it can (FLUX.3).

A tiled encode is a different encode, not a cheaper copy of the untiled one: each tile's mid-block attention
sees only that tile. These tests pin which one each mode produces, on a tiny real FLUX.2 VAE, and that the
shared VAE's tiling settings survive the call.
"""

from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import torch
import torchvision.transforms as T
from diffusers import AutoencoderKLFlux2
from PIL import Image

import invokeai.backend.flux2.ref_image_extension as ref_image_extension
from invokeai.backend.flux2.ref_image_extension import REF_ENCODE_TILE_SIZE, encode_reference_image
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.vae_strips import encode_in_strips
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate, WorkingMemoryTerm

# Larger than one 512 px tile, so the tiled and untiled encodes differ.
SIZE = 768


class _LoadedVae:
    """The part of `LoadedModel` the encode uses."""

    def __init__(self, vae: AutoencoderKLFlux2):
        self.model = vae
        self.compute_device = torch.device("cpu")

    @contextmanager
    def model_on_device(self, *, working_memory: WorkingMemoryEstimate):
        yield None, self.model


@pytest.fixture(scope="module")
def vae() -> AutoencoderKLFlux2:
    torch.manual_seed(0)
    return AutoencoderKLFlux2(
        block_out_channels=(32, 64, 64, 64), latent_channels=32, layers_per_block=1, norm_num_groups=32
    ).eval()


@pytest.fixture(scope="module")
def image() -> Image.Image:
    pixels = torch.rand(3, SIZE, SIZE, generator=torch.Generator().manual_seed(1))
    return T.ToPILImage()(pixels)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))


def _direct_encode(vae: AutoencoderKLFlux2, image: Image.Image, tiled: bool) -> torch.Tensor:
    pixels = (T.ToTensor()(image) * 2.0 - 1.0).unsqueeze(0)
    saved = (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size)
    vae.use_tiling = tiled
    vae.tile_sample_min_size, vae.tile_latent_min_size = REF_ENCODE_TILE_SIZE, REF_ENCODE_TILE_SIZE // 8
    try:
        with torch.no_grad():
            return vae.encode(pixels, return_dict=False)[0].mode()
    finally:
        vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size = saved


@pytest.fixture(scope="module")
def expected(vae: AutoencoderKLFlux2, image: Image.Image) -> dict[str, torch.Tensor]:
    encodes = {"tiled": _direct_encode(vae, image, tiled=True), "untiled": _direct_encode(vae, image, tiled=False)}
    assert not torch.allclose(encodes["tiled"], encodes["untiled"], atol=1e-4), "precondition: tiling matters here"
    return encodes


def _encode(vae: AutoencoderKLFlux2, image: Image.Image, **kwargs) -> torch.Tensor:
    with torch.no_grad():
        return encode_reference_image(_LoadedVae(vae), image, **kwargs)


def test_flux2_keeps_its_tiled_encode(vae, image, expected) -> None:
    assert torch.allclose(_encode(vae, image), expected["tiled"], atol=1e-5)


@pytest.mark.parametrize(("materializes", "kind"), [(False, "untiled"), (True, "tiled")])
def test_the_conditional_mode_tiles_only_where_attention_would_materialize(
    vae, image, expected, monkeypatch: pytest.MonkeyPatch, materializes: bool, kind: str
) -> None:
    monkeypatch.setattr(ref_image_extension, "flux2_vae_attention_materializes", lambda *_: materializes)

    latents = _encode(vae, image, tiling="if_attention_materializes")

    assert torch.allclose(latents, expected[kind], atol=1e-5)


def test_an_untiled_reference_encode_runs_in_strips_where_they_run_and_is_priced_on_their_lines(
    vae, image, expected, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The untiled encode of a GPU is the strips', and gives the whole pass's latent; the reservation follows it."""
    monkeypatch.setattr(ref_image_extension, "flux2_vae_attention_materializes", lambda *_: False)
    monkeypatch.setattr("invokeai.backend.util.vae_strips.runs_in_strips", lambda *_: True)
    monkeypatch.setattr("invokeai.backend.util.vae_working_memory.runs_in_strips", lambda *_: True)
    strips = Mock(wraps=encode_in_strips)
    monkeypatch.setattr("invokeai.backend.util.vae_strips.encode_in_strips", strips)
    priced: list[str] = []
    loaded = _LoadedVae(vae)
    window = loaded.model_on_device

    @contextmanager
    def record(*, working_memory: WorkingMemoryEstimate):
        priced.append(working_memory.estimator)
        with window(working_memory=working_memory) as entered:
            yield entered

    loaded.model_on_device = record

    with torch.no_grad():
        latents = encode_reference_image(loaded, image, tiling="if_attention_materializes")

    strips.assert_called_once()
    assert priced == ["vae.strips"]
    assert torch.allclose(latents, expected["untiled"], atol=1e-4)


def test_a_tiled_reference_encode_does_not_run_in_strips(vae, image, expected, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("invokeai.backend.util.vae_strips.runs_in_strips", lambda *_: True)
    strips = Mock(wraps=encode_in_strips)
    monkeypatch.setattr("invokeai.backend.util.vae_strips.encode_in_strips", strips)

    latents = _encode(vae, image, tiling="always")

    strips.assert_not_called()
    assert torch.allclose(latents, expected["tiled"], atol=1e-5)


def test_the_shared_vae_keeps_its_own_tiling_settings(vae, image, monkeypatch: pytest.MonkeyPatch) -> None:
    """The VAE is a cached instance; the final decode must not inherit the reference encode's settings."""
    before = (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size)
    monkeypatch.setattr(ref_image_extension, "flux2_vae_attention_materializes", lambda *_: False)

    _encode(vae, image, tiling="if_attention_materializes")
    _encode(vae, image)

    assert (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size) == before


def test_conditional_reference_encode_uses_the_cpu_vae_in_an_accelerator_session(vae, monkeypatch):
    real_encode = vae.encode

    def encode(pixels, **kwargs):
        assert pixels.device == torch.device("cpu")
        assert pixels.dtype == vae.dtype
        return real_encode(pixels, **kwargs)

    attention_probe = Mock(wraps=ref_image_extension.flux2_vae_attention_materializes)
    monkeypatch.setattr(ref_image_extension, "flux2_vae_attention_materializes", attention_probe)
    monkeypatch.setattr(vae, "encode", encode)
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("meta"))

    latents = _encode(vae, Image.new("RGB", (32, 32)), tiling="if_attention_materializes")

    assert attention_probe.call_args.args[2] == torch.device("cpu")
    assert latents.device == torch.device("cpu")
    assert latents.shape == (1, 32, 4, 4)


def test_tiled_reference_encode_prices_working_memory_on_the_cpu_vae(vae, monkeypatch):
    real_estimate = ref_image_extension.estimate_vae_working_memory_flux2

    def estimate(**kwargs):
        assert kwargs["device"] == torch.device("cpu")
        assert kwargs["tile_size"] == REF_ENCODE_TILE_SIZE
        return real_estimate(**kwargs)

    monkeypatch.setattr(ref_image_extension, "estimate_vae_working_memory_flux2", estimate)
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("meta"))

    _encode(vae, Image.new("RGB", (32, 32)))


@pytest.mark.parametrize(
    ("backend", "total_gb", "estimate_gb", "expected"),
    [
        ("cuda", 24, 9.2, None),
        ("cuda", 8, 9.2, REF_ENCODE_TILE_SIZE),
        ("cuda", 8, 2.3, None),
        ("xpu", 8, 4.0, None),
        ("xpu", 8, 4.1, REF_ENCODE_TILE_SIZE),
    ],
    ids=["4mp-on-24gb", "4mp-on-8gb", "1mp-on-8gb", "shared-xpu-at-half", "shared-xpu-over-half"],
)
def test_an_untiled_encode_is_taken_only_where_it_fits_the_card(
    vae, monkeypatch: pytest.MonkeyPatch, backend: str, total_gb: int, estimate_gb: float, expected: int | None
) -> None:
    """Fused attention keeps an untiled encode linear in area, but a 4 MP one still outgrows an 8 GB card."""
    monkeypatch.setattr(ref_image_extension, "flux2_vae_attention_materializes", lambda *_: False)
    estimate = WorkingMemoryEstimate(
        estimator="vae.flux2",
        version=1,
        features={},
        terms=(WorkingMemoryTerm("untiled encode", estimate_gb * 2**30, True),),
        source="test",
    )
    monkeypatch.setattr(ref_image_extension, "estimate_vae_working_memory_flux2", lambda **_: estimate)
    monkeypatch.setattr("invokeai.backend.util.devices.xpu_device_is_integrated", lambda _: True)
    monkeypatch.setattr(
        getattr(torch, backend),
        "get_device_properties",
        lambda device: type("Props", (), {"total_memory": total_gb * 2**30, "is_integrated": False})(),
    )
    pixels = torch.zeros(1, 3, 64, 64)

    assert (
        ref_image_extension.reference_encode_tile_size(
            pixels, vae, torch.device(backend, 1), tiling="if_attention_materializes"
        )
        == expected
    )
    assert (
        ref_image_extension.reference_encode_tile_size(pixels, vae, torch.device(backend, 1), tiling="always")
        == REF_ENCODE_TILE_SIZE
    )


def test_an_integrated_cuda_encode_uses_current_host_headroom(vae, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(ref_image_extension, "flux2_vae_attention_materializes", lambda *_: False)
    monkeypatch.setattr(MemoryManager, "integrated_cuda_free", lambda _: 8 * 2**30)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: type("Props", (), {"total_memory": 24 * 2**30, "is_integrated": True})(),
    )
    estimate = WorkingMemoryEstimate(
        estimator="vae.flux2",
        version=1,
        features={},
        terms=(WorkingMemoryTerm("untiled encode", 4.1 * 2**30, True),),
        source="test",
    )
    monkeypatch.setattr(ref_image_extension, "estimate_vae_working_memory_flux2", lambda **_: estimate)

    # Host headroom is 8 GiB, so the 4.1 GiB estimate exceeds half; the 24 GiB card total would not.
    pixels = torch.zeros(1, 3, 64, 64)
    assert (
        ref_image_extension.reference_encode_tile_size(
            pixels, vae, torch.device("cuda:1"), tiling="if_attention_materializes"
        )
        == REF_ENCODE_TILE_SIZE
    )
