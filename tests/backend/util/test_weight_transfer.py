"""Synchronous transfers from private mappings on integrated CUDA."""

import ctypes
import mmap
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.overrides import TorchFunctionMode

from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.counted_dtypes import cast_back_to_counted_dtype
from invokeai.backend.model_manager.load.model_cache.tensor_aliases import move_shared
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.util import _windows_weight_transfer as win
from invokeai.backend.util import weight_transfer
from invokeai.backend.util.cast_to_device import cast_to_device

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux file mapping policy")
_DEVICE = torch.device("cuda:1")


class _CudaCopies(TorchFunctionMode):
    """Back the CUDA destination with CPU memory and observe which host storages the driver would read."""

    def __init__(self) -> None:
        super().__init__()
        self.sources: list[torch.UntypedStorage] = []
        self.blocks: list[tuple[int, int]] = []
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
            self.blocks.append((args[1].data_ptr(), args[1].nbytes))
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
@linux_only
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


@linux_only
def test_casting_a_weight_back_from_a_mapped_ram_copy_is_staged_in_bounded_chunks(tmp_path: Path) -> None:
    """A holder ran an fp16-cached weight in bf16; `return_to_counted_dtypes`, at the last unlock, restores it through
    `cast_back_to_counted_dtype` from the RAM copy, which is a private mapping of the weight file here. A direct copy
    would turn its pages into private memory on integrated CUDA, so it is staged: 6 MiB goes through the 4 MiB buffer
    in two blocks. The weight is a stand-in that reports the integrated device, which a CPU tensor cannot, so this
    drives that function directly."""
    path = tmp_path / "weights.safetensors"
    values = torch.randn(3 * 1024, 1024).to(torch.float16)
    save_file({"weight": values}, path)
    ram_copy = load_file(path)["weight"]
    cast_weight = SimpleNamespace(dtype=torch.bfloat16, device=_DEVICE)

    with _CudaCopies() as copies:
        restored = cast_back_to_counted_dtype(cast_weight, torch.float16, ram_copy)  # type: ignore[arg-type]

    assert torch.equal(restored, values)
    assert sorted(size for _, size in copies.blocks) == [2 * 2**20, 4 * 2**20]
    assert all(source.data_ptr() != ram_copy.data_ptr() for source in copies.sources)


@linux_only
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
@linux_only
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


@linux_only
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


def test_forward_cast_moves_between_explicit_device_indices() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        weight = torch.empty(8, device="cuda:0")
        assert cast_to_device(weight, torch.device("cuda")) is weight
        assert cast_to_device(weight, _DEVICE).device == _DEVICE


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


class _MappedPages:
    """Win32 memory calls for a mapped region, with page states supplied by the test."""

    def __init__(self, start: int, flags: list[int]):
        self.start = start
        self.kind = 2  # MappedDataFile, even across a private edit.
        self.flags = flags
        self.queries: list[list[int]] = []
        self.trims: list[tuple[int, int]] = []

    def QueryVirtualMemoryInformation(self, process, address, kind, info, size, returned):
        region = info._obj
        region.AllocationBase = self.start
        region.RegionSize = len(self.flags) * mmap.PAGESIZE
        region.Flags = self.kind
        return True

    def K32QueryWorkingSetEx(self, process, address, size):
        words = (ctypes.c_size_t * (size // ctypes.sizeof(ctypes.c_size_t))).from_address(address)
        self.queries.append(words[::2])
        for i, ptr in enumerate(words[::2]):
            words[2 * i + 1] = self.flags[(ptr - self.start) // mmap.PAGESIZE]
        return True

    def VirtualUnlock(self, address, size):
        self.trims.append((address, size))
        return False  # ERROR_NOT_LOCKED


def test_windows_mapping_requires_one_known_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    page = mmap.PAGESIZE
    monkeypatch.setattr(win, "_memory_api", lambda: None)
    assert win.is_mapped(page, page) is None
    mapped = _MappedPages(page, [0x8001, 1, 0x8001])
    monkeypatch.setattr(win, "_memory_api", lambda: (mapped, mapped))
    assert win.is_mapped(page + 1, 3 * page - 1) is True
    assert win.is_mapped(page + 1, 3 * page) is None
    mapped.kind = 1  # Private
    assert win.is_mapped(page, page) is False
    mapped.kind = 4  # MappedImage
    assert win.is_mapped(page, page) is None
    monkeypatch.setattr(mapped, "QueryVirtualMemoryInformation", lambda *_: False)
    assert win.is_mapped(page, page) is None


def test_windows_copies_live_dense_views_in_bounded_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = mmap.PAGESIZE
    monkeypatch.setattr(weight_transfer, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(win, "_BLOCK_BYTES", 4 * page)
    path = tmp_path / "weights"
    path.write_bytes(bytes(10 * page))
    weight = torch.from_file(str(path), size=10 * page // 4)
    start = weight.data_ptr()
    # Whole shared pages only. Exclude partial boundaries, private, locked and nonresident pages.
    mapped = _MappedPages(start, [0x8001] * 10)
    mapped.flags[3:6] = [1, 0x408001, 0x8000]
    monkeypatch.setattr(win, "_memory_api", lambda: (mapped, mapped))
    weight[3 * page // 4] = 5
    weight.requires_grad_()
    view = weight[1:-1].view(2, -1).T
    moved = {}
    with _CudaCopies() as copies:
        result = move_shared(view, _DEVICE, moved)
        assert move_shared(view, _DEVICE, moved) is result
    assert copies.blocks == [
        (view.data_ptr() + i, min(4 * page, view.nbytes - i)) for i in range(0, view.nbytes, 4 * page)
    ]
    assert mapped.queries == [[start + i * page for i in indices] for indices in (range(1, 4), range(4, 8), [8])]
    assert mapped.trims == [(start + page, 2 * page), (start + 6 * page, 2 * page), (start + 8 * page, page)]
    assert result.stride() == view.stride()
    assert torch.equal(result, view)
    result.square().sum().backward()
    assert torch.equal(weight.grad, 2 * weight)
    assert path.read_bytes() == bytes(10 * page)


def test_windows_unproven_ranges_are_never_trimmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weight_transfer, "sys", SimpleNamespace(platform="win32"))
    path = tmp_path / "weights"
    page_elements = mmap.PAGESIZE // 4
    path.write_bytes(bytes(4 * mmap.PAGESIZE))
    weight = torch.from_file(str(path), size=mmap.PAGESIZE)
    mapped = _MappedPages(weight.data_ptr(), [0x8001] * 3)
    monkeypatch.setattr(win, "_memory_api", lambda: (mapped, mapped))
    with _CudaCopies() as copies:
        for view in (weight, weight[: 2 * page_elements : 2], weight[0].expand(page_elements)):
            assert torch.equal(weight_transfer.copy_weight_to_device(view, _DEVICE, placement=True), view)
    assert not copies.blocks and not mapped.queries

    monkeypatch.setattr(mapped, "K32QueryWorkingSetEx", lambda *_: False)
    with _CudaCopies():
        assert torch.equal(
            weight_transfer.copy_weight_to_device(weight[:page_elements], _DEVICE, placement=True),
            weight[:page_elements],
        )
    assert not mapped.trims


def test_windows_forward_skips_trim_but_placement_keeps_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weight_transfer, "sys", SimpleNamespace(platform="win32"))
    path = tmp_path / "weights"
    path.write_bytes(bytes(4 * mmap.PAGESIZE))
    weight = torch.from_file(str(path), size=mmap.PAGESIZE, dtype=torch.uint8)
    mapped = _MappedPages(weight.data_ptr(), [0x8001] * 4)
    monkeypatch.setattr(win, "_memory_api", lambda: (mapped, mapped))

    with _CudaCopies():
        assert torch.equal(cast_to_device(weight, _DEVICE), weight)
    assert not mapped.queries and not mapped.trims

    moved = {}
    with _CudaCopies():
        assert torch.equal(move_shared(weight, _DEVICE, moved), weight)
    assert mapped.queries and mapped.trims


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["keep-ram-copy", "no-ram-copy"])
def test_windows_full_load_trims_mapped_weights_and_preserves_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_ram_copy: bool
) -> None:
    page = mmap.PAGESIZE
    monkeypatch.setattr(weight_transfer, "sys", SimpleNamespace(platform="win32"))
    path = tmp_path / "weights"
    values = torch.arange(2 * page, dtype=torch.uint8)
    path.write_bytes(values.numpy().tobytes())
    weight = torch.from_file(str(path), size=2 * page, dtype=torch.uint8)
    mapped = _MappedPages(weight.data_ptr(), [0x8001, 0x8001])
    monkeypatch.setattr(win, "_memory_api", lambda: (mapped, mapped))
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(weight, requires_grad=False)
    cached = CachedModelOnlyFullLoad(model, _DEVICE, values.nbytes, keep_ram_copy=keep_ram_copy)

    with _CudaCopies():
        cached.full_load_to_vram()

    assert mapped.trims == [(weight.data_ptr(), 2 * page)]
    assert torch.equal(model.weight, values)


def test_dedicated_cuda_skips_storage_inspection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weight_transfer, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(weight_transfer, "device_is_integrated_cuda", lambda _: False)

    def unexpected_storage_check(_):
        raise AssertionError("dedicated CUDA must not inspect CPU storage")

    monkeypatch.setattr(weight_transfer, "_external_storage", unexpected_storage_check)
    assert not weight_transfer.needs_bounded_transfer(torch.empty(1), _DEVICE)


def test_shadow_copy_remains_independent_on_the_same_device() -> None:
    source = torch.ones(4)
    result = weight_transfer.copy_weight_to_device(source, source.device, copy=True)
    result.zero_()
    assert torch.equal(source, torch.ones(4))


@pytest.mark.skipif(sys.platform != "win32", reason="Requires a real Windows working set")
def test_windows_trim_leaves_a_private_edit_and_a_locked_page_intact(tmp_path: Path) -> None:
    page = mmap.PAGESIZE
    path = tmp_path / "weights"
    path.write_bytes(bytes(8 * page))
    weight = torch.from_file(str(path), size=8 * page, dtype=torch.uint8)
    weight[page] = 42
    start = weight.data_ptr()
    locked = start + 3 * page
    api = win._memory_api()
    assert api is not None
    lib, _ = api
    lib.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not lib.VirtualLock(locked, page):
        pytest.skip("Windows denied the one-page working-set lock")
    try:
        with _CudaCopies():
            result = weight_transfer.copy_weight_to_device(weight, _DEVICE, placement=True)
        # Inspect before reading the source again, which would bring the pages back.
        pages = (ctypes.c_size_t * 16)()
        pages[::2] = range(start, start + weight.nbytes, page)
        assert lib.K32QueryWorkingSetEx(-1, pages, ctypes.sizeof(pages))
        flags = pages[1::2]
        assert flags[1] & 0x8001 == 1
        assert flags[3] & 0x400001 == 0x400001
        assert any(flag & 1 == 0 for flag in flags)
        assert result[page] == 42
        assert torch.equal(result, weight)
    finally:
        assert lib.VirtualUnlock(locked, page)
