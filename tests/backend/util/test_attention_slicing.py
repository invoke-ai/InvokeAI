"""Automatic slicing uses raw free bytes, before any cache reserve or Windows residency cap."""

from types import SimpleNamespace

import psutil
import pytest
import torch

from invokeai.backend.stable_diffusion import diffusers_pipeline
from invokeai.backend.util.attention import auto_detect_slice_size
from invokeai.backend.util.devices import TorchDevice


@pytest.mark.parametrize("device_name", ["cpu", "cuda:1", "xpu:2", "mps"])
@pytest.mark.parametrize(("free", "expected"), [(4607, "max"), (4608, "balanced")])
def test_auto_slicing_uses_the_latent_devices_raw_free_memory(monkeypatch, device_name, free, expected):
    # Six positions, 16 heads, two bytes plus a four-byte temporary: 3456 bytes, exactly 75% of 4608.
    latents = torch.empty((1, 4, 2, 3), dtype=torch.float16)
    device = torch.device(device_name)
    metadata = SimpleNamespace(device=device, size=latents.size, element_size=latents.element_size)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    def memory(selected):
        assert selected == device
        return free, 65536

    if device.type in ("cpu", "mps"):
        monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(free=free, available=65536))
    elif device.type == "cuda":
        monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
        monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", lambda _: (0, 65536))
    else:
        monkeypatch.setattr(TorchDevice, "xpu_mem_get_info", memory)

    assert auto_detect_slice_size(metadata) == expected


@pytest.mark.parametrize(
    ("mode", "device_name", "free", "expected"),
    [
        ("auto", "cpu", 4607, ["max"]),
        ("auto", "cpu", 4608, ["disabled"]),
        ("auto", "mps", 4607, []),
        ("auto", "cuda", 0, []),
        ("auto", "xpu", 0, []),
        ("sliced", "mps", 4608, ["max"]),
        ("sliced", "cpu", 4608, ["balanced"]),
    ],
)
def test_pipeline_preserves_automatic_and_explicit_slicing_rules(monkeypatch, mode, device_name, free, expected):
    settings = SimpleNamespace(attention_type=mode, attention_slice_size="auto")
    monkeypatch.setattr(diffusers_pipeline, "get_config", lambda: settings)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: device_name == "mps")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(free=free, available=65536))
    changes = []
    pipeline = SimpleNamespace(
        # The device of a UNet whose first layer the model cache left in RAM: it must not count.
        unet=SimpleNamespace(device=torch.device("cpu")),
        enable_attention_slicing=lambda slice_size: changes.append(slice_size),
        disable_attention_slicing=lambda: changes.append("disabled"),
    )
    tensor = torch.empty((1, 4, 2, 3), dtype=torch.float16)
    latents = SimpleNamespace(device=torch.device(device_name), size=tensor.size, element_size=tensor.element_size)
    diffusers_pipeline.StableDiffusionGeneratorPipeline._adjust_memory_efficient_attention(pipeline, latents)
    assert changes == expected
