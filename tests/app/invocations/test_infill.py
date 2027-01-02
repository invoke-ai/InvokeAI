"""Infill node behavior: PatchMatch with the native library replaced by a recording stand-in, and LaMa's device
placement with a tiny module in a real model cache."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageChops

from invokeai.app.invocations import infill as infill_module
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.infill import InfillPatchMatchInvocation, LaMaInfillInvocation
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.backend.image_util.infill_methods.patchmatch import PatchMatch
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.util.devices import TorchDevice

FILL_COLOR = (200, 10, 10)
OPAQUE_COLOR = (10, 200, 10, 255)


@pytest.fixture
def patchmatch_inputs(monkeypatch: pytest.MonkeyPatch) -> list[Image.Image]:
    """Replaces PatchMatch with a solid fill and records the images it is asked to infill."""
    inputs: list[Image.Image] = []

    def fake_infill_patchmatch(image: Image.Image) -> Image.Image:
        inputs.append(image)
        return Image.new("RGB", image.size, FILL_COLOR)

    monkeypatch.setattr(PatchMatch, "patchmatch_available", lambda: True)
    monkeypatch.setattr(infill_module, "infill_patchmatch", fake_infill_patchmatch)
    return inputs


def _left_opaque_image(width: int, height: int) -> Image.Image:
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    image.paste(OPAQUE_COLOR, (0, 0, width // 2, height))
    return image


@pytest.mark.parametrize(("downscale", "expected_size"), [(2.0, (40, 24)), (4.0, (20, 12)), (1.0, (80, 48))])
def test_patchmatch_runs_on_the_downscaled_image(
    patchmatch_inputs: list[Image.Image], downscale: float, expected_size: tuple[int, int]
) -> None:
    node = InfillPatchMatchInvocation(image=ImageField(image_name="unused"), downscale=downscale)

    node.infill(_left_opaque_image(80, 48))

    assert [image.size for image in patchmatch_inputs] == [expected_size]


def test_patchmatch_result_is_restored_to_full_size_under_the_original_pixels(
    patchmatch_inputs: list[Image.Image],
) -> None:
    node = InfillPatchMatchInvocation(image=ImageField(image_name="unused"), downscale=2.0)

    result = node.infill(_left_opaque_image(80, 48))

    assert result.size == (80, 48)
    assert result.convert("RGB").getpixel((10, 20)) == OPAQUE_COLOR[:3]
    assert result.convert("RGB").getpixel((70, 20)) == FILL_COLOR


def test_patchmatch_returns_the_original_image_when_patchmatch_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real infill_patchmatch returns its input unchanged when the library is missing.
    monkeypatch.setattr(PatchMatch, "patchmatch_available", lambda: False)
    image = _left_opaque_image(80, 48)
    node = InfillPatchMatchInvocation(image=ImageField(image_name="unused"), downscale=2.0)

    result = node.infill(image)

    assert result.size == image.size
    assert ImageChops.difference(result, image).getbbox() is None


@pytest.mark.parametrize(("miopen_broken", "device"), [(True, "cpu"), (False, "meta")])
def test_lama_runs_on_the_cpu_only_where_miopen_cannot_run_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, miopen_broken: bool, device: str
) -> None:
    ran_on: list[str] = []

    class SolidFill(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            ran_on.append(self.weight.device.type)
            return torch.ones(image.shape)

    monkeypatch.setattr(infill_module, "miopen_batch_norm_is_broken", lambda: miopen_broken)
    # The cache can't size the memory of a meta device.
    monkeypatch.setattr(TorchDevice, "memory_available_to_process", lambda _: 2**30)
    path = tmp_path / "big-lama.pt"
    path.write_bytes(b"weights")
    # A meta execution device stands in for a GPU: the cache moves weights there without accelerator hardware.
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="meta",
        shared_cpu_weights=None,
    )
    monkeypatch.setattr(cache.memory_manager, "_get_vram_in_use", lambda: 0)
    service = ModelLoadService(InvokeAIAppConfig(), cache)
    models = SimpleNamespace(
        load_remote_model=lambda source, loader: service.load_model_from_path(path, lambda _: SolidFill())
    )
    node = LaMaInfillInvocation(image=ImageField(image_name="unused"))
    node._context = SimpleNamespace(models=models)
    try:
        result = node.infill(_left_opaque_image(16, 8))

        assert ran_on == [device]
        assert result.getpixel((0, 0)) == (255, 255, 255)
        assert cache.locks_held() == 0
    finally:
        cache.shutdown()
