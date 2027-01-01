"""Device headroom the weight converters read, answered for integrated, discrete, CPU and HIP devices."""

from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.model_manager import memory_capacity
from invokeai.backend.util import devices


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


@pytest.fixture
def discrete_cuda(monkeypatch: pytest.MonkeyPatch):
    selected = torch.device("cuda:1")
    properties = SimpleNamespace(name="NVIDIA Test GPU", is_integrated=0, total_memory=10 * 2**30, major=8, minor=9)
    memory = [4 * 2**30, properties.total_memory]
    samples = []

    def get_device_properties(device):
        assert device == selected
        return properties

    def mem_get_info(device):
        assert device == selected
        samples.append(device)
        return tuple(memory)

    monkeypatch.setattr(devices, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(devices.nvml, "free_memory", lambda _device: pytest.fail("unexpected NVML lookup on Linux"))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_device_properties)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_90", "sm_120"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("initialized CUDA in a CPU test"))
    return selected, properties, memory, samples


def test_discrete_conversion_samples_live_memory_on_the_qualified_device(monkeypatch, discrete_cuda) -> None:
    selected, _, memory, samples = discrete_cuda

    assert memory_capacity.discrete_cuda_conversion_free(selected) == 4 * 2**30
    memory[0] = 0
    monkeypatch.setattr(torch.cuda, "current_device", lambda: selected.index)
    assert memory_capacity.discrete_cuda_conversion_free(torch.device("cuda")) == 0
    memory[0] = 6 * 2**30
    assert memory_capacity.discrete_cuda_conversion_free(selected) == 6 * 2**30
    assert samples == [selected, selected, selected]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "Unknown"),
        ("is_integrated", None),
        ("is_integrated", 1),
        ("is_integrated", 0.0),
        ("total_memory", 0),
        ("total_memory", "10 GiB"),
        ("major", 7),
        ("minor", -1),
        ("minor", 9.0),
    ],
    ids=[
        "unknown-name",
        "unknown-topology",
        "integrated",
        "float-topology",
        "zero-vram",
        "string-vram",
        "sm7",
        "negative-minor",
        "float-minor",
    ],
)
def test_discrete_conversion_declines_ineligible_properties_and_can_recover(discrete_cuda, field, value) -> None:
    selected, properties, memory, samples = discrete_cuda
    original = getattr(properties, field)
    delattr(properties, field)
    assert memory_capacity.discrete_cuda_conversion_free(selected) is None
    setattr(properties, field, value)
    assert memory_capacity.discrete_cuda_conversion_free(selected) is None
    assert samples == []

    setattr(properties, field, original)
    assert memory_capacity.discrete_cuda_conversion_free(selected) == memory[0]
    assert samples == [selected]


def test_discrete_conversion_requires_compatible_compiled_kernels(monkeypatch, discrete_cuda) -> None:
    selected, _, memory, samples = discrete_cuda
    with monkeypatch.context() as incompatible:
        incompatible.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "compute_89", "sm_89a", "sm_90"])
        assert memory_capacity.discrete_cuda_conversion_free(selected) is None
        assert samples == []

    assert memory_capacity.discrete_cuda_conversion_free(selected) == memory[0]


def test_discrete_conversion_requires_an_available_nvidia_device(monkeypatch, discrete_cuda) -> None:
    selected, _, memory, samples = discrete_cuda
    assert memory_capacity.discrete_cuda_conversion_free(torch.device("cpu")) is None
    assert memory_capacity.discrete_cuda_conversion_free(torch.device("cuda:2")) is None
    with monkeypatch.context() as unavailable:
        unavailable.setattr(torch.cuda, "is_available", lambda: False)
        assert memory_capacity.discrete_cuda_conversion_free(selected) is None
    with monkeypatch.context() as rocm:
        rocm.setattr(torch.version, "hip", "6.4")
        assert memory_capacity.discrete_cuda_conversion_free(selected) is None
    assert samples == []

    assert memory_capacity.discrete_cuda_conversion_free(selected) == memory[0]


def test_discrete_conversion_declines_invalid_live_memory_and_can_recover(discrete_cuda) -> None:
    selected, _, memory, _ = discrete_cuda
    memory[0] = memory[1] + 1
    assert memory_capacity.discrete_cuda_conversion_free(selected) is None
    memory[0] = 3 * 2**30
    assert memory_capacity.discrete_cuda_conversion_free(selected) == 3 * 2**30
