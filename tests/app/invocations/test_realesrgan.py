from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

from invokeai.app.invocations import upscale
from invokeai.app.invocations.fields import ImageField
from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.model_load import ModelLoadService, checkpoint
from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend.image_util.basicsr.rrdbnet_arch import RRDBNet
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.util.devices import TorchDevice


@pytest.fixture
def upscaling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=False,
        execution_device="cpu",
        shared_cpu_weights=None,
    )
    config = InvokeAIAppConfig(unsafe_disable_picklescan=False)
    path = tmp_path / "upscale.pth"
    services = MagicMock()
    services.model_manager.install.download_and_cache_model.return_value = path
    services.model_manager.load = ModelLoadService(app_config=config, ram_cache=cache)
    context = MagicMock()
    context.models = ModelsInterface(services, MagicMock(), MagicMock())
    context.config.get.return_value = config
    context.images.precise_storage_enabled = False
    context.images.has_precise_asset.return_value = False
    context.images.get_pil.return_value = Image.new("RGB", (13, 11), (252, 128, 7))
    context.images.save.side_effect = lambda image: SimpleNamespace(
        image_name="result", width=image.width, height=image.height
    )
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    try:
        with torch.random.fork_rng(devices=[]):
            yield context, path, cache
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("name", "scale", "blocks"),
    [
        ("RealESRGAN_x4plus.pth", 4, 23),
        ("ESRGAN_SRx4_DF2KOST_official-ff704c30.pth", 4, 23),
        ("RealESRGAN_x4plus_anime_6B.pth", 4, 6),
        ("RealESRGAN_x2plus.pth", 2, 23),
    ],
)
def test_upscale_reuses_the_managed_network_separately_from_raw_weights(
    upscaling, monkeypatch: pytest.MonkeyPatch, name: str, scale: int, blocks: int
) -> None:
    context, path, cache = upscaling

    # Keep the real architecture and tile math, shrinking only the hidden channels.
    class NarrowRRDBNet(RRDBNet):
        def __init__(self, num_in_ch, num_out_ch, scale, num_block, **kwargs):
            super().__init__(num_in_ch, num_out_ch, scale, num_feat=4, num_block=num_block, num_grow_ch=2)

        def forward(self, x):
            assert cache.locks_held() == 1 and not self.training
            assert x.device.type == "cpu" and x.dtype == torch.float32
            return super().forward(x)

    monkeypatch.setattr(upscale, "RRDBNet", NarrowRRDBNet)
    weights = NarrowRRDBNet(3, 3, scale, blocks).state_dict()
    # Copy RGB through the center taps, compensating for the 2x model's pixel unshuffle.
    for tensor in weights.values():
        tensor.zero_()
    for channel in range(3):
        weights["conv_first.weight"][channel, channel * (4 if scale == 2 else 1), 1, 1] = 1
        for layer in ("conv_up1", "conv_up2", "conv_hr", "conv_last"):
            weights[f"{layer}.weight"][channel, channel, 1, 1] = 1
    torch.save({"params": weights} if scale == 2 else {"params_ema": weights, "params": {}}, path)
    with context.models.load_local_model(path).model_in_ram() as raw:
        assert isinstance(raw, dict)

    node = upscale.ESRGANInvocation(image=ImageField(image_name="input"), model_name=name, tile_size=0)
    result = node.invoke(context)
    assert (result.width, result.height) == (13 * scale, 11 * scale)
    saved = context.images.save.call_args.kwargs["image"]
    assert saved.tobytes() == Image.new("RGBA", saved.size, (252, 128, 7, 255)).tobytes()

    # The service falls back to its CPU cache. Activations must use the handle's device.
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("meta"))
    path.unlink()
    node.tile_size = 16
    node.invoke(context)
    assert context.images.save.call_args.kwargs["image"].tobytes() == saved.tobytes()
    assert cache.locks_held() == 0
    assert cache.get(str(path)).cached_model.model is raw
    (network,) = (
        record.cached_model
        for record in cache._cached_models.values()
        if isinstance(record.cached_model.model, RRDBNet)
    )
    assert network.total_bytes() == sum(tensor.nbytes for tensor in weights.values())


def test_upscale_refuses_before_network_construction_when_only_the_checkpoint_fits(
    upscaling, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, path, cache = upscaling
    path.write_bytes(b"checkpoint")
    monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: True)
    monkeypatch.setattr(cache.memory_manager, "host_memory_available", lambda: path.stat().st_size)
    monkeypatch.setattr(upscale, "RRDBNet", lambda **kwargs: pytest.fail("constructed before admission"))
    node = upscale.ESRGANInvocation(image=ImageField(image_name="input"))
    with pytest.raises(torch.OutOfMemoryError, match="upscale.pth.*Insufficient host memory"):
        node.invoke(context)
    assert not cache._cached_models


def test_upscale_rejects_an_infected_checkpoint_before_deserialization(
    upscaling, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, path, cache = upscaling
    path.write_bytes(b"not a checkpoint")
    monkeypatch.setattr(checkpoint, "scan_file_path", lambda _: SimpleNamespace(infected_files=1, scan_err=False))
    node = upscale.ESRGANInvocation(image=ImageField(image_name="input"))
    with pytest.raises(Exception, match="potentially infected by malware. Aborting load"):
        node.invoke(context)
    assert not cache._cached_models
