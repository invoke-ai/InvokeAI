import sys
from types import SimpleNamespace
from typing import Callable

import pytest
import torch


def patch_integrated_cuda(
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str = "linux",
    cache=None,
    host_available: int | Callable[[], int] | None = None,
    cuda_free_bytes: int = 7 * 1024**3,
    cuda_total_bytes: int = 8 * 1024**3,
    device_total_bytes: int = 8 * 1024**3,
) -> None:
    """Apply the same driver-less integrated-CUDA environment to model-manager tests."""
    from invokeai.backend.model_manager.load.model_cache import memory_manager
    from invokeai.backend.util import devices as devices_module
    from invokeai.backend.util.devices import TorchDevice

    simulated_sys = SimpleNamespace(platform=platform, maxsize=sys.maxsize)
    monkeypatch.setattr(devices_module, "sys", simulated_sys)
    monkeypatch.setattr(memory_manager, "sys", simulated_sys)
    monkeypatch.setattr(devices_module, "_host_memory_available", lambda: memory_manager._host_memory_available())
    monkeypatch.setattr(devices_module, "device_is_integrated", lambda _device: True)
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
    monkeypatch.setattr(torch.version, "hip", None)
    # Integrated CUDA parts (Jetson Orin, GB10) are Ampere or newer, which Krea-2's dtype policy asks about.
    # A name too: on a machine with a CUDA device, a loader built after this patch asks for it to pick its dtype.
    properties = SimpleNamespace(name="Simulated integrated CUDA", total_memory=device_total_bytes, major=8, minor=7)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: properties)
    monkeypatch.setattr(
        TorchDevice,
        "cuda_mem_get_info",
        classmethod(lambda cls, device: (cuda_free_bytes, cuda_total_bytes)),
    )
    if host_available is not None:
        sampler = host_available if callable(host_available) else lambda: host_available
        monkeypatch.setattr(memory_manager, "_host_memory_available", sampler)
    if cache is not None:
        monkeypatch.setattr(cache, "_execution_device", torch.device("cuda:0"))


@pytest.fixture
def stable_host_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the host-RAM sampler the integrated-CUDA admission reads to a healthy figure.

    Files that drive the real model cache opt in (module-level
    `pytestmark = pytest.mark.usefixtures("stable_host_headroom")`): on an integrated-CUDA
    machine every lock admission reads live host RAM - right in production, ambient in a test -
    so a box that happens to be out of RAM refuses a 10KB test model there while the same
    tests pass everywhere else. The budget arithmetic has its own unit tests; pinning the
    sampler keeps the guard reachable but deterministic, and the pinned figure is the test's
    device selection, like every other headroom fixture.
    """
    from invokeai.backend.model_manager.load.model_cache import memory_manager
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import (
        weight_streaming as weight_streaming_module,
    )

    healthy = 64 * 1024**3
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: healthy)
    monkeypatch.setattr(weight_streaming_module, "_host_memory_available", lambda: healthy)

    def memory_limits(device, *, after_pending_pins=None):
        return (healthy if after_pending_pins is None else after_pending_pins(lambda: healthy)), healthy

    monkeypatch.setattr(memory_manager.TorchDevice, "integrated_cuda_memory_limits", staticmethod(memory_limits))
