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
    ("mode", "mps", "free", "expected"),
    [
        ("auto", False, 4607, ["max"]),
        ("auto", False, 4608, ["disabled"]),
        ("auto", True, 4607, []),
        ("sliced", True, 4608, ["max"]),
        ("sliced", False, 4608, ["balanced"]),
    ],
)
def test_pipeline_preserves_automatic_and_explicit_slicing_rules(monkeypatch, mode, mps, free, expected):
    settings = SimpleNamespace(attention_type=mode, attention_slice_size="auto")
    monkeypatch.setattr(diffusers_pipeline, "get_config", lambda: settings)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(free=free, available=65536))
    changes = []
    pipeline = SimpleNamespace(
        unet=SimpleNamespace(device=torch.device("mps" if mps else "cpu")),
        enable_attention_slicing=lambda slice_size: changes.append(slice_size),
        disable_attention_slicing=lambda: changes.append("disabled"),
    )
    # In auto mode the UNet supplies the device, even if the latent tensor is stored elsewhere.
    latents = torch.empty((1, 4, 2, 3), dtype=torch.float16, device="meta" if mode == "auto" else "cpu")
    diffusers_pipeline.StableDiffusionGeneratorPipeline._adjust_memory_efficient_attention(pipeline, latents)
    assert changes == expected
