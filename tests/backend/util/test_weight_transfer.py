"""Synchronous transfers from Linux private mappings on integrated CUDA."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.overrides import TorchFunctionMode

from invokeai.backend.model_manager.load.model_cache.tensor_aliases import move_shared
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.util import weight_transfer
from invokeai.backend.util.cast_to_device import cast_to_device

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux file mapping policy")
_DEVICE = torch.device("cuda:1")


class _CudaCopies(TorchFunctionMode):
    """Back the CUDA destination with CPU memory and observe which host storages the driver would read."""

    def __init__(self) -> None:
        super().__init__()
        self.sources: list[torch.UntypedStorage] = []
        self.host_storages: set[torch.UntypedStorage] = set()
        self._destinations: set[torch.UntypedStorage] = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.to and len(args) > 1 and args[1] == _DEVICE:
            self.sources.append(args[0].untyped_storage())
            return args[0].clone()
        if func is torch.empty_like and kwargs.get("device") == _DEVICE:
            dst = torch.empty_like(*args, **{**kwargs, "device": "cpu"})
            self._destinations.add(dst.untyped_storage())
            return dst
        if func is torch.Tensor.copy_ and args[0].untyped_storage() in self._destinations:
            self.sources.append(args[1].untyped_storage())
        result = func(*args, **kwargs)
        if isinstance(result, torch.Tensor) and result.untyped_storage() not in self._destinations:
            self.host_storages.add(result.untyped_storage())
        return result


@pytest.fixture(autouse=True)
def integrated_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(is_integrated=index == 1))
    monkeypatch.setattr(weight_streaming, "_override", False)


@pytest.mark.parametrize("lock", [True, False], ids=["lock", "forward"])
def test_a_private_mapping_never_reaches_the_driver(tmp_path: Path, lock: bool) -> None:
    path = tmp_path / "weights.safetensors"
    values = torch.arange(1025 * 1024, dtype=torch.float32).reshape(1025, 1024)
    save_file({"weight": values}, path)
    weight = torch.nn.Parameter(load_file(path)["weight"], requires_grad=False)
    assert weight_transfer.synchronous_transfer_reserve_bytes([weight], _DEVICE) == 4 * 2**20
    moved = {}
    with _CudaCopies() as copies:
        if lock:
            result = move_shared(weight.detach(), _DEVICE, moved)
            assert move_shared(weight, _DEVICE, moved) is result
        else:
            result = cast_to_device(weight, _DEVICE)

    assert torch.equal(result, values)
    assert copies.sources
    assert all(s.data_ptr() != weight.data_ptr() for s in copies.sources)
    assert sum(s.nbytes() for s in set(copies.sources)) <= 4 * 2**20


def test_owned_and_mapped_views_keep_distinct_transfer_costs(tmp_path: Path) -> None:
    path = tmp_path / "weights.safetensors"
    values = torch.arange(32, dtype=torch.uint8)
    save_file({"weight": values}, path)
    with safe_open(path, framework="pt", backend="pread") as reader:
        owned = reader.get_tensor("weight")
    mapped = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)[-32:]
    alias = torch.nn.Parameter(owned, requires_grad=False)

    reserve = weight_transfer.synchronous_transfer_reserve_bytes
    assert reserve([values, owned], _DEVICE) == 0
    assert reserve([values, mapped[:6], mapped[5:13], owned], _DEVICE) == 8
    with _CudaCopies() as direct:
        assert torch.equal(cast_to_device(alias, _DEVICE), values)
        assert torch.equal(cast_to_device(values, _DEVICE), values)
    assert {s.data_ptr() for s in direct.sources} == {owned.data_ptr(), values.data_ptr()}
    with _CudaCopies() as copies:
        assert torch.equal(cast_to_device(mapped[5:13], _DEVICE), values[5:13])
    assert [s.nbytes() for s in copies.sources] == [8]


@pytest.mark.parametrize("view", ["transpose", "slice", "expand"])
def test_blocking_copies_preserve_views_and_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, view: str
) -> None:
    # Every row outgrows the buffer. Splitting the source must not flatten it into another full-size host tensor.
    monkeypatch.setattr(weight_transfer, "_SYNC_STAGE_BYTES", 16)
    path = tmp_path / "weights.safetensors"
    values = torch.arange(120, dtype=torch.float32).reshape(10, 12)
    save_file({"weight": values}, path)
    source = load_file(path)["weight"].requires_grad_()
    weight = {"transpose": source.T, "slice": source[1:, 1::2], "expand": source[0].expand(7, -1)}[view]

    with _CudaCopies() as copies:
        result = cast_to_device(weight, _DEVICE)
    torch.testing.assert_close(result, weight, rtol=0, atol=0)
    assert result.stride() == weight.clone().stride()
    scratch = copies.host_storages - {source.untyped_storage()}
    assert sum(s.nbytes() for s in scratch) == 16
    result.square().sum().backward()
    expected = torch.zeros_like(values)
    if view == "transpose":
        expected = 2 * values
    elif view == "slice":
        expected[1:, 1::2] = 2 * values[1:, 1::2]
    else:
        expected[0] = 14 * values[0]
    assert torch.equal(source.grad, expected)


def test_unknown_backing_is_staged_only_on_integrated_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.arange(7, dtype=torch.int32)}, path)
    weight = load_file(path)["weight"]

    def unavailable(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr(weight_transfer, "open", unavailable, raising=False)
    reserve = weight_transfer.synchronous_transfer_reserve_bytes
    assert reserve([weight], _DEVICE) == 28
    with _CudaCopies() as copies:
        assert torch.equal(cast_to_device(weight, _DEVICE), weight)
    assert all(s.data_ptr() != weight.data_ptr() for s in copies.sources)

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(is_integrated=False))
    assert reserve([weight], _DEVICE) == 0
    with _CudaCopies() as copies:
        assert torch.equal(cast_to_device(weight, _DEVICE), weight)
    assert [s.data_ptr() for s in copies.sources] == [weight.data_ptr()]


def test_a_parameter_subclass_owns_its_device_conversion(tmp_path: Path) -> None:
    class PackedParameter(torch.nn.Parameter):
        def to(self, device: torch.device) -> torch.Tensor:
            # A real wrapper may have additional quantization state to move with the payload.
            return self.detach() + 1

    path = tmp_path / "weights.safetensors"
    values = torch.arange(16, dtype=torch.uint8)
    save_file({"weight": values}, path)
    packed = PackedParameter(load_file(path)["weight"], requires_grad=False)
    assert weight_transfer.synchronous_transfer_reserve_bytes([packed], _DEVICE) == 0
    assert torch.equal(cast_to_device(packed, _DEVICE), values + 1)
