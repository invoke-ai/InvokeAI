"""Automatic slicing uses raw free bytes, before any cache reserve or Windows residency cap."""

from types import SimpleNamespace

import psutil
import pytest
import torch
from diffusers import UNet2DConditionModel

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
    ("mode", "device_name", "free", "xformers", "expected"),
    [
        ("auto", "cpu", 4607, False, ["max"]),
        ("auto", "cpu", 4608, False, ["disabled"]),
        ("auto", "mps", 4607, False, []),
        ("auto", "cuda", 0, False, []),
        ("auto", "xpu", 0, False, []),
        # `xformers` falls back to the auto rule when xformers is missing or torch-sdp is faster on the card.
        ("xformers", "cuda", 0, False, []),
        ("xformers", "cuda", 0, True, []),
        ("sliced", "mps", 4608, False, ["max"]),
        ("sliced", "cpu", 4608, False, ["auto"]),
    ],
)
def test_pipeline_preserves_automatic_and_explicit_slicing_rules(
    monkeypatch, mode, device_name, free, xformers, expected
):
    settings = SimpleNamespace(attention_type=mode, attention_slice_size="auto")
    monkeypatch.setattr(diffusers_pipeline, "get_config", lambda: settings)
    monkeypatch.setattr(diffusers_pipeline, "is_xformers_available", lambda: xformers)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: device_name == "mps")
    # Compute capability 8: torch-sdp is preferred over xformers.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(major=8))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(free=free, available=65536))
    changes = []
    pipeline = SimpleNamespace(
        # The device of a UNet whose first layer the model cache left in RAM: it must not count.
        unet=SimpleNamespace(device=torch.device("cpu")),
        enable_attention_slicing=lambda slice_size: changes.append(slice_size),
        disable_attention_slicing=lambda: changes.append("disabled"),
        enable_xformers_memory_efficient_attention=lambda: changes.append("xformers"),
    )
    tensor = torch.empty((1, 4, 2, 3), dtype=torch.float16)
    latents = SimpleNamespace(device=torch.device(device_name), size=tensor.size, element_size=tensor.element_size)
    diffusers_pipeline.StableDiffusionGeneratorPipeline._adjust_memory_efficient_attention(pipeline, latents)
    assert changes == expected


@pytest.mark.parametrize(
    ("setting", "free", "slice_size"),
    [
        # Detected sizes: "max" below the threshold, "balanced" at it.
        ("auto", 4607, 1),
        ("auto", 4608, 4),
        # Explicit sizes do not depend on free memory.
        ("balanced", 0, 4),
        ("max", 65536, 1),
        (2, 0, 2),
    ],
)
def test_slice_sizes_are_accepted_by_diffusers(monkeypatch, setting, free, slice_size):
    settings = SimpleNamespace(attention_type="sliced", attention_slice_size=setting)
    monkeypatch.setattr(diffusers_pipeline, "get_config", lambda: settings)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(free=free, available=65536))
    unet = UNet2DConditionModel(
        sample_size=8,
        layers_per_block=1,
        block_out_channels=(32, 64),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32,
        attention_head_dim=8,
    )
    pipeline = SimpleNamespace(enable_attention_slicing=unet.set_attention_slice)
    latents = torch.empty((1, 4, 2, 3), dtype=torch.float16)
    diffusers_pipeline.StableDiffusionGeneratorPipeline._adjust_memory_efficient_attention(pipeline, latents)
    # "max" slices one head dimension at a time, "balanced" half of the eight.
    assert {processor.slice_size for processor in unet.attn_processors.values()} == {slice_size}
