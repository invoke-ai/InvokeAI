"""Device headroom the weight converters read, answered for integrated, discrete, CPU and HIP devices."""

from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.model_manager import memory_capacity


def _cuda_device(monkeypatch: pytest.MonkeyPatch, *, integrated: bool, free_bytes: int = 5 * 2**30) -> list[object]:
    """Install a CUDA build whose device 0 reports `integrated`; return every device asked for its free memory."""
    asked: list[object] = []
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(major=12, minor=1, is_integrated=integrated),
    )

    def mem_get_info(device):
        asked.append(device)
        return free_bytes, 8 * 2**30

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    return asked


@pytest.mark.parametrize("integrated", [True, False])
def test_conversion_driver_free_reports_raw_driver_room_and_whether_host_temporaries_share_it(
    monkeypatch: pytest.MonkeyPatch, integrated: bool
) -> None:
    asked = _cuda_device(monkeypatch, integrated=integrated, free_bytes=3 * 2**30)
    device = torch.device("cuda", 0)

    assert memory_capacity.conversion_driver_free(device) == (3 * 2**30, integrated)
    assert asked == [device]


def test_conversion_driver_free_has_no_room_to_report_off_nvidia_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _cuda_device(monkeypatch, integrated=True)

    assert memory_capacity.conversion_driver_free(torch.device("cpu")) == (None, False)

    monkeypatch.setattr(torch.version, "hip", "6.4")
    assert memory_capacity.conversion_driver_free(torch.device("cuda", 0)) == (None, False)

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert memory_capacity.conversion_driver_free(torch.device("cuda", 0)) == (None, False)
    assert asked == []


def test_qualified_cuda_conversion_free_samples_the_live_pool_on_integrated_nvidia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cuda_device(monkeypatch, integrated=True)
    sampled: list[torch.device] = []
    monkeypatch.setattr(
        memory_capacity.TorchDevice,
        "integrated_cuda_memory_free",
        classmethod(lambda _cls, device: sampled.append(device) or 7 * 2**30),
    )
    device = torch.device("cuda", 0)

    assert memory_capacity.qualified_cuda_conversion_free(device, capability=(12, 1), name=None) == 7 * 2**30
    assert sampled == [device]


def test_qualified_integrated_conversion_has_no_headroom_off_integrated_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    _cuda_device(monkeypatch, integrated=False)
    monkeypatch.setattr(
        memory_capacity.TorchDevice,
        "integrated_cuda_memory_free",
        classmethod(lambda *_: pytest.fail("a discrete, CPU or HIP device must not sample the shared pool")),
    )

    device = torch.device("cuda", 0)
    assert memory_capacity.qualified_cuda_conversion_free(device, capability=(12, 1), name=None) is None
    assert memory_capacity.qualified_cuda_conversion_free(torch.device("cpu"), capability=(12, 1), name=None) is None

    _cuda_device(monkeypatch, integrated=True)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    assert memory_capacity.qualified_cuda_conversion_free(device, capability=(12, 1), name=None) is None
