"""Tests for make_room()'s eviction guards."""

import logging
import sys
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import gguf
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.gemma4_encoder import Gemma4Encoder_Gemma4Encoder_LTX2_Config
from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.model_cache import GB, MB, ModelCache
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.load.model_loaders.ltx2 import LTX2Gemma4EncoderModel
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.quantization.sdnq.utils import SDNQQuantizationType
from invokeai.backend.util import _windows_weight_transfer, devices
from invokeai.backend.util.devices import EmptyCacheOutcome, TorchDevice
from tests.backend.model_manager.conftest import patch_integrated_cuda
from tests.backend.model_manager.load.model_cache.cached_model.utils import DummyModule

CUDA0 = torch.device("cuda", 0)


def _make_cache(
    budget: RamBudget | None = None, *, keep_ram_copy: bool = True, enable_partial_loading: bool = False
) -> ModelCache:
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=enable_partial_loading,
        keep_ram_copy_of_weights=keep_ram_copy,
        execution_device="cpu",
        storage_device="cpu",
        logger=logger,
        shared_cpu_weights=None if budget else model_cache_module.SHARED_CPU_WEIGHTS,
        ram_budget=budget,
    )


def _assume_integrated_cuda(cache: ModelCache, monkeypatch: pytest.MonkeyPatch) -> None:
    # These host-admission tests run on CPU CI, including Windows where reserve trims query the CUDA pool.
    patch_integrated_cuda(
        monkeypatch,
        cache=cache,
        cuda_free_bytes=8 * GB,
        cuda_total_bytes=16 * GB,
    )


@pytest.fixture
def mapped_load(monkeypatch, tmp_path):
    loader = object.__new__(LTX2Gemma4EncoderModel)
    config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(path=str(tmp_path), weight_file="te.safetensors")
    monkeypatch.setattr(loader, "get_size_fs", lambda *_: 12 * GB)
    monkeypatch.setattr(loader, "_decision", lambda *_: SimpleNamespace(layerwise_storage=False))

    def estimate(include_host):
        return loader._get_load_size_estimates(config, tmp_path, SubModelType.TextEncoder, include_host=include_host)

    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 12 * GB
        cache.put("idle", DummyModule())
        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32")
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
        yield cache, estimate
    finally:
        cache.shutdown()


def test_mapped_load_fits_low_physical_ram_but_still_charges_the_whole_cache(monkeypatch, mapped_load):
    cache, estimate = mapped_load
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * GB))
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 87 * GB)
    cache.memory_manager.admit_load(estimate)
    assert "idle" not in cache._cached_models
    # Each later conversion must still fund its entire allocation.
    with pytest.raises(MemoryError):
        cache.memory_manager.admit_construction(0, host_bytes_needed=5 * GB)


@pytest.mark.parametrize(
    ("physical", "commit"),
    [(32 * GB, 24 * GB), (512 * MB, 87 * GB), (4 * GB, None)],
    ids=["transient-double-map-without-overhead", "construction", "unreported-commit"],
)
def test_impossible_mapped_load_preserves_idle_cache(monkeypatch, tmp_path, mapped_load, physical, commit):
    cache, estimate = mapped_load
    # A private pread allocation is fixed-size too. It must not cost the rest of the cache.
    path = tmp_path / "idle.safetensors"
    save_file({"weight": torch.zeros(6, 256)}, path)
    model = torch.nn.Linear(256, 6, bias=False)
    with safe_open(path, framework="pt", backend="pread") as reader:
        model.weight = torch.nn.Parameter(reader.get_tensor("weight"))
    cache.put("pread", model)
    if sys.platform != "win32":
        monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", lambda start, nbytes: False)
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=physical))
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: commit)
    with pytest.raises(MemoryError):
        cache.memory_manager.admit_load(estimate)
    assert set(cache._cached_models) == {"idle", "pread"}


@pytest.mark.parametrize("limit", ["physical", "commit"])
def test_mapped_load_accounts_for_pending_pins_once_and_rechecks_on_retry(monkeypatch, mapped_load, limit):
    cache, estimate = mapped_load
    registry = weight_streaming.PinnedStorageRegistry()
    monkeypatch.setattr(weight_streaming, "PINNED_STORAGES", registry)
    physical = 2 * GB if limit == "physical" else 32 * GB
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=physical))
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 26 * GB if limit == "commit" else 87 * GB)
    registry._host_reserved_bytes = GB
    cache.memory_manager.admit_load(estimate)
    registry._host_reserved_bytes += 1
    with pytest.raises(MemoryError):
        cache.memory_manager.admit_load(estimate)


def test_mapped_load_resamples_commit_after_cache_eviction(monkeypatch, mapped_load):
    cache, estimate = mapped_load
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=32 * GB))
    monkeypatch.setattr(
        devices, "_windows_commit_available", lambda: (87 if "idle" in cache._cached_models else 20) * GB
    )
    with pytest.raises(MemoryError):
        cache.memory_manager.admit_load(estimate)
    assert "idle" not in cache._cached_models


@pytest.mark.parametrize("owner", ["live", "cpu-shadow", "opaque", "unknown"])
def test_evicting_a_tensor_can_release_an_entire_windows_mapping(monkeypatch, tmp_path, owner):
    class OpaqueParameter(torch.nn.Parameter):
        def untyped_storage(self):
            raise AssertionError("Eviction must not unwrap opaque tensors")

    # A 6 KiB view can hold the commit charge for a whole 14 KiB checkpoint.
    kib = 1024
    path = tmp_path / "bundle.safetensors"
    save_file({"weight": torch.zeros(6, 256), "unused": torch.zeros(8, 256)}, path)
    model = torch.nn.Linear(256, 6, bias=False)
    with safe_open(path, framework="pt") as reader:
        model.weight = torch.nn.Parameter(reader.get_tensor("weight"))
    cache = _make_cache(keep_ram_copy=owner == "cpu-shadow")
    try:
        cache.put("bundle", model)
        if owner == "cpu-shadow":
            model.weight = torch.nn.Parameter(model.weight.detach().clone())
        elif owner == "opaque":
            model.weight = OpaqueParameter(model.weight)
        del model
        if owner == "unknown":
            monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", lambda start, nbytes: None)
        elif sys.platform != "win32":
            monkeypatch.setattr(
                _windows_weight_transfer, "mapped_allocation", lambda start, nbytes: (start, path.stat().st_size)
            )
        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32")
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
        monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=32 * kib))
        monkeypatch.setattr(
            devices, "_windows_commit_available", lambda: (17 if "bundle" in cache._cached_models else 31) * kib
        )
        demand = memory_manager.MappedSafetensors(12 * kib, kib)
        result = cache.make_room(12 * kib, host_bytes_needed=demand)
        assert result.ram_headroom_satisfied
        assert result.models_cleared == 1
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("sibling", "host_mib", "evicted"),
    [
        ("absent", 4, set()),
        ("idle", 4, set()),
        ("opaque", 3, set()),
        ("unknown", 3, set()),
        ("detached", 3, set()),
        ("held", 2, {"private"}),
        ("cache-cap", 2, {"mapped", "private"}),
        ("released", 3, {"mapped", "sibling", "private"}),
        ("released", 2, {"mapped", "sibling", "private"}),
        ("released-after-private", 2, {"mapped", "sibling", "private"}),
        ("released-after-skip", 2, {"mapped", "sibling", "private"}),
    ],
)
def test_make_room_counts_only_releasable_windows_mappings(monkeypatch, tmp_path, sibling, host_mib, evicted):
    class OpaqueParameter(torch.nn.Parameter):
        pass

    cache = _make_cache(keep_ram_copy=False, enable_partial_loading=True)
    try:
        path = tmp_path / "shared.bin"
        path.write_bytes(bytes(MB))
        weights = torch.from_file(str(path), shared=False, size=MB // 4)
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(weights[: MB // 8])
        cache.put("mapped", model, execution_device=CUDA0)
        if sibling != "absent":
            model = torch.nn.Module()
            # An uninspectable first parameter must not hide the retained file view.
            if sibling == "opaque":
                model.first = OpaqueParameter(torch.zeros(1))
            elif sibling == "unknown":
                model.first = torch.nn.Parameter(torch.frombuffer(bytearray(4), dtype=torch.float32))
            model.weight = torch.nn.Parameter(weights[MB // 8 :])
            cache.put("sibling", model, execution_device=CUDA0)
        del weights, model
        cache.put("private", torch.nn.Linear(512, 512, bias=False), execution_device=CUDA0)
        handle = None

        def host_available():
            nonlocal handle
            if sibling.startswith("released-after") and "private" not in cache._cached_models:
                handle = None
            # An external owner can keep the private model alive even after its eviction.
            ineffective = sibling.startswith("released") and host_mib == 2
            available = MB if ineffective or "private" in cache._cached_models else 2 * MB
            if handle is None and not {"mapped", "sibling"}.intersection(cache._cached_models):
                available += MB
            return available

        def allocation(start, nbytes):
            nonlocal handle
            if sibling == "released":
                handle = None
            return None if nbytes == 4 else (start, MB)

        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32", host_available=host_available)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
        if sibling in ("unknown", "released") or sys.platform != "win32":
            monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", allocation)
        if sibling not in ("absent", "idle"):
            handle = LoadedModelWithoutConfig(cache.get("sibling"), cache)
            handle._end_first_use_window()
        if sibling in ("released", "released-after-private"):
            cache.get("mapped")  # Visit the held sibling before probing the eligible mapping.
        elif sibling == "detached":
            assert cache.drop_model("sibling") == 1
        elif sibling == "cache-cap":
            cache.memory_manager.local_ram_cache_size_bytes = 2 * MB

        before = set(cache._cached_models)
        result = cache.make_room(
            3 * MB // 2 if sibling == "cache-cap" else host_mib * MB, host_bytes_needed=host_mib * MB
        )
        assert result.ram_headroom_satisfied is bool(evicted)
        assert result.models_cleared == len(evicted)
        assert set(cache._cached_models) == before - evicted
    finally:
        cache.shutdown()


def _put_mapped_siblings(cache, monkeypatch):
    weights = torch.frombuffer(bytearray(MB), dtype=torch.float32)
    for key, view in zip(("idle", "active"), weights.chunk(2), strict=True):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(view)
        cache.put(key, model)
    monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", lambda start, nbytes: (start, MB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)


@pytest.mark.parametrize("allocator", ["empty", "native", "already-trimmed"])
def test_make_room_rechecks_possible_release_after_an_ineffective_drop(monkeypatch, allocator):
    cache = _make_cache(keep_ram_copy=False)
    try:
        # This external owner prevents eviction from returning the expected 2 MiB.
        private = torch.nn.Linear(512, 1024, bias=False)
        cache.put("private", private)
        _put_mapped_siblings(cache, monkeypatch)
        expandable = allocator == "already-trimmed"
        available = 0 if expandable else MB

        def host_available():
            nonlocal handle
            if "private" not in cache._cached_models:
                handle = None
            return available + (0 if cache._cached_models else MB)

        def trim():
            nonlocal available
            if allocator != "empty":
                available += MB
            return EmptyCacheOutcome.RAN

        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32", host_available=host_available)
        monkeypatch.setattr(memory_manager, "expandable_segments_enabled", lambda: expandable)
        monkeypatch.setattr(cache.memory_manager, "_uses_cuda_async_pool", lambda: False)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0 if allocator == "empty" else MB)
        monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {})
        monkeypatch.setattr(TorchDevice, "empty_cache", trim)
        handle = LoadedModelWithoutConfig(cache.get("active"), cache)
        handle._end_first_use_window()
        result = cache.make_room(3 * MB)
        assert handle is None
        assert result.ram_headroom_satisfied is (allocator != "empty")
        assert result.models_cleared == (1 if allocator == "empty" else 3)
        assert set(cache._cached_models) == ({"idle", "active"} if allocator == "empty" else set())
        assert available <= 2 * MB  # At most one probe before the normal post-eviction trim.
    finally:
        cache.shutdown()


def test_make_room_checks_only_the_cpu_copy_of_a_locked_mapping_owner(monkeypatch):
    cache = _make_cache()
    try:
        _put_mapped_siblings(cache, monkeypatch)
        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32", host_available=MB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        handle = LoadedModelWithoutConfig(cache.get("active"), cache)
        with handle.model_in_ram() as active, monkeypatch.context() as guard:
            # A concurrent patch can change the live module while its CPU copy still pins the file.
            guard.setattr(active, "parameters", lambda: pytest.fail("scanned locked parameters"))
            guard.setattr(active, "buffers", lambda: pytest.fail("scanned locked buffers"))
            result = cache.make_room(2 * MB)
        assert not result.ram_headroom_satisfied
        assert result.models_cleared == 0
    finally:
        cache.shutdown()


@pytest.mark.parametrize("registered", [True, False], ids=["parameter", "zero-accounted-module"])
def test_make_room_can_release_private_storage_larger_than_the_weight_view(monkeypatch, registered):
    cache = _make_cache(keep_ram_copy=False, enable_partial_loading=True)
    try:
        model = torch.nn.Module()
        view = torch.empty(MB, dtype=torch.float32)[: MB // 4]
        # An unregistered tensor keeps its storage alive even though the module is counted as zero bytes.
        model.weight = torch.nn.Parameter(view) if registered else view
        del view
        cache.put("view", model, execution_device=CUDA0)
        alive = weakref.ref(model)
        del model
        patch_integrated_cuda(
            monkeypatch, cache=cache, platform="win32", host_available=lambda: MB if alive() else 5 * MB
        )
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
        result = cache.make_room(5 * MB, host_bytes_needed=5 * MB)
        assert result.ram_headroom_satisfied
        assert result.models_cleared == 1
    finally:
        cache.shutdown()


def test_linux_still_requires_the_whole_mapped_file_in_host_headroom(monkeypatch, mapped_load):
    cache, estimate = mapped_load
    size, demand = estimate(True)
    patch_integrated_cuda(monkeypatch, cache=cache, host_available=4 * GB)
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=32 * GB))
    with pytest.raises(MemoryError):
        cache.memory_manager.admit_load(estimate)
    assert not cache.make_room(size, host_bytes_needed=demand).ram_headroom_satisfied


@pytest.mark.parametrize("integrated", [False, True])
def test_load_estimates_once_outside_cache_lock_then_admits_the_cache_size(
    monkeypatch: pytest.MonkeyPatch, integrated: bool
):
    cache = _make_cache()
    try:
        manager = cache.memory_manager
        manager.local_ram_cache_size_bytes = 2 * MB
        cache.put("idle", DummyModule())
        estimates = []

        def estimate(include_host: bool) -> tuple[int, int | None]:
            # Sizing can read checkpoint headers. Only admission should block other cache users.
            assert not cache._lock._is_owned()
            estimates.append(include_host)
            return 2 * MB, MB if include_host else None

        def available() -> int:
            assert cache._lock._is_owned()
            return MB

        if integrated:
            patch_integrated_cuda(monkeypatch, cache=cache, host_available=available)
        manager.admit_load(estimate)

        assert estimates == [integrated]
        # The peak fits exactly, but the retained size still requires the whole cache.
        assert "idle" not in cache._cached_models
    finally:
        cache.shutdown()


def test_host_only_load_skips_both_file_scan_and_eviction_without_host_admission():
    cache = _make_cache()
    try:
        cache.put("idle", DummyModule())
        # Even a zero-byte cache request would evict this entry.
        cache.memory_manager.local_ram_cache_size_bytes = 0
        cache.memory_manager.admit_load(lambda _: pytest.fail("unexpected file scan"), host_only=True)
        assert "idle" in cache._cached_models
    finally:
        cache.shutdown()


@pytest.mark.parametrize(("cache_bytes", "host_peak"), [(0, 3 * MB), (3 * MB, None)])
def test_host_only_load_refuses_the_effective_peak_before_a_read(
    monkeypatch: pytest.MonkeyPatch, cache_bytes: int, host_peak: int | None
):
    cache = _make_cache()
    try:
        cache.put("idle", DummyModule())
        patch_integrated_cuda(monkeypatch, cache=cache, host_available=MB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        with pytest.raises(MemoryError, match=r"3\.00 MiB model-load allocation"):
            cache.memory_manager.admit_load(lambda _: (cache_bytes, host_peak), host_only=True)
        assert "idle" in cache._cached_models
    finally:
        cache.shutdown()


def test_conversion_accepts_zero_host_growth_but_rechecks_the_next_allocation(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        headroom = 0
        patch_integrated_cuda(monkeypatch, cache=cache, host_available=lambda: headroom)
        cache.memory_manager.admit_construction(MB, host_bytes_needed=0)
        headroom = MB
        cache.memory_manager.admit_construction(0, host_bytes_needed=MB)
        headroom -= 1
        with pytest.raises(MemoryError, match=r"1\.00 MiB model-load allocation"):
            cache.memory_manager.admit_construction(0, host_bytes_needed=MB)
    finally:
        cache.shutdown()


def test_held_record_survives_sibling_admissions_until_it_locks():
    """Multi-model invocations load their whole set before locking any of it: an earlier
    sibling's wrapper must survive later puts (whose sweep clears the unowned admission grace)
    and the make_rooms they trigger, for as long as the wrapper is alive and un-entered."""
    cache = _make_cache()
    cache.put("first", DummyModule())
    record, claim = cache.get_with_first_use_claim("first")
    handle = LoadedModelWithoutConfig(cache_record=record, cache=cache, first_use_claim=claim)

    # Two more siblings admitted — each put() runs the stale-grace sweep and a make_room.
    cache.put("second", DummyModule())
    cache.put("third", DummyModule())
    assert record.first_use_holds > 0, "a sibling's put() stripped a live wrapper's first-use hold"

    cache.make_room(10**15)
    assert "first" in cache._cached_models

    # The handle finally locks: hold released, ordinary cache content again.
    with handle:
        pass
    assert record.first_use_holds == 0
    cache.make_room(10**15)
    assert "first" not in cache._cached_models


def test_make_room_reports_what_it_cleared():
    """Report the entries dropped for a new admission and the bytes they held."""
    cache = _make_cache()
    cache.put("fresh", DummyModule())
    record = cache.get("fresh")
    size = record.cached_model.total_bytes()

    result = cache.make_room(10**15)
    assert "fresh" not in cache._cached_models
    assert result.models_cleared == 1
    assert result.bytes_freed == size


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "mps"])
def test_make_room_does_not_use_live_host_headroom_on_non_integrated_devices(
    device: str, monkeypatch: pytest.MonkeyPatch
):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        cache.put("idle", DummyModule())
        cache._execution_device = torch.device(device)
        host_available = MagicMock(return_value=0)
        monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: False)
        monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)

        result = cache.make_room(1, host_bytes_needed=2 * GB)

        assert result.ram_headroom_satisfied
        assert result.models_cleared == 0
        assert "idle" in cache._cached_models
        host_available.assert_not_called()
    finally:
        cache.shutdown()


def test_make_room_does_not_infer_host_headroom_from_idle_eviction(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        cache.put("idle", DummyModule())
        _assume_integrated_cuda(cache, monkeypatch)
        entry = cache._cached_models["idle"]
        entry.cached_model.total_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 12 * GB)

        result = cache.make_room(25 * GB)

        assert not result.ram_headroom_satisfied
        assert result.models_cleared == 1
        assert "idle" not in cache._cached_models
    finally:
        cache.shutdown()


@pytest.mark.parametrize("attach_single_cache_budget", [False, True])
@pytest.mark.parametrize(
    "allocator_setup",
    ["native", "native_split", "native_split_cpu_only", "keep_ram_copy", "expandable_segments", "cuda_malloc_async"],
)
def test_make_room_refuses_an_impossible_host_request_without_emptying_the_idle_cache(
    monkeypatch: pytest.MonkeyPatch,
    attach_single_cache_budget: bool,
    allocator_setup: str,
):
    """Integrated CUDA admission must not destroy the idle cache on the way to a refusal it
    could never avoid: when host headroom plus every evictable entry still falls short of the
    request, the only possible outcome is MemoryError — so return it with the cache intact.
    A refusal that evicted first would force every later load to reload all these models
    (the retry pattern the Ideogram 4 loader's comments call out to avoid). A budget holding
    only this cache (production's shape on a single-device box) must refuse the same way;
    only actual peer caches can still supply host RAM.
    The estimate must reflect what eviction actually frees in each allocator setup. A
    device-resident entry that also holds a cache-owned CPU copy (`keep_ram_copy_of_weights`)
    frees both copies, so eviction alone covers the request and the sweep runs. Expandable
    segments and cudaMallocAsync require a real trim and a new host sample. Here the trim
    alone returns enough to admit the request without dropping either model."""
    cache = _make_cache(RamBudget(max_bytes=64 * GB, shared_store=None) if attach_single_cache_budget else None)
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        cache.put("idle1", DummyModule())
        cache.put("idle2", DummyModule())
        for key in ("idle1", "idle2"):
            cache._cached_models[key].cached_model.total_bytes = lambda: 5 * GB  # type: ignore[method-assign]
        _assume_integrated_cuda(cache, monkeypatch)
        # 12GB headroom + 10GB evictable < a 25GB host request: eviction cannot satisfy admission.
        host_available = [12 * GB]
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: host_available[0])
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
        monkeypatch.setattr(
            memory_manager, "expandable_segments_enabled", lambda: allocator_setup == "expandable_segments"
        )
        monkeypatch.setattr(
            cache.memory_manager, "_uses_cuda_async_pool", lambda: allocator_setup == "cuda_malloc_async"
        )
        if allocator_setup == "keep_ram_copy":
            # Device-resident with a cache-owned CPU shadow: eviction frees 5GB of shadow plus
            # 5GB of device pages per entry, so 12+20GB covers the request. The sample rises by
            # both once each drop's device pages are released, so this case ends admitted.
            for key in ("idle1", "idle2"):
                cache._cached_models[key].cached_model.get_cpu_state_dict = lambda: {}  # type: ignore[method-assign]
                cache._cached_models[key].cached_model.cpu_state_dict_bytes = lambda: 5 * GB  # type: ignore[method-assign]
                cache._cached_models[key].cached_model.cur_vram_bytes = lambda: 5 * GB  # type: ignore[method-assign]

            def empty_keep_cache() -> EmptyCacheOutcome:
                host_available[0] += 10 * GB
                return EmptyCacheOutcome.RAN

            monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda _cls, **_kwargs: empty_keep_cache()))
        if allocator_setup in ("native_split", "native_split_cpu_only", "expandable_segments", "cuda_malloc_async"):
            # A native segment with inactive splits can be returned once its last live block goes.
            # Expandable segments and cudaMallocAsync may likewise return unused allocator pages.
            monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 18 * GB)
            monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 5 * GB)
            monkeypatch.setattr(torch.cuda, "memory_stats", lambda *_: {"inactive_split_bytes.all.current": 13 * GB})
            if allocator_setup != "native_split_cpu_only":
                cache._cached_models["idle2"].cached_model.cur_vram_bytes = lambda: 5 * GB

            def empty_cache() -> EmptyCacheOutcome:
                host_available[0] = 25 * GB
                return EmptyCacheOutcome.RAN

            trim = MagicMock(side_effect=empty_cache)
            monkeypatch.setattr(TorchDevice, "empty_cache", trim)

        result = cache.make_room(25 * GB)

        if allocator_setup in ("native", "native_split_cpu_only", "expandable_segments", "cuda_malloc_async"):
            recovered = allocator_setup in ("expandable_segments", "cuda_malloc_async")
            assert result.ram_headroom_satisfied is recovered
            if recovered:
                trim.assert_called_once()
            assert result.models_cleared == 0
            assert result.bytes_freed == 0
            assert "idle1" in cache._cached_models
            assert "idle2" in cache._cached_models
        else:
            # native_split: the ceiling credits the native segment's reclaimable memory (its inactive
            # splits return once the device-resident entry's blocks go), so eviction plus that covers
            # the request. keep_ram_copy: a device-resident entry gives up both host copies, so
            # eviction alone covers it. The ceiling admits and the sweep runs in both.
            assert result.models_cleared == 2
            assert "idle1" not in cache._cached_models
            assert "idle2" not in cache._cached_models
            assert result.ram_headroom_satisfied
    finally:
        cache.shutdown()


@pytest.mark.parametrize("kind", ["ggml-device", "sdnq-device", "ggml-private-cpu"])
def test_impossible_host_request_preserves_quantized_cache_entry(monkeypatch: pytest.MonkeyPatch, kind: str):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        module = torch.nn.Linear(32, 1, bias=False, device="meta")
        if kind.startswith("ggml"):
            device = torch.device("cpu") if kind == "ggml-private-cpu" else torch.device("meta")
            data = torch.empty(34, dtype=torch.uint8, device=device)
            quantized = GGMLTensor(data, gguf.GGMLQuantizationType.Q8_0, torch.Size((1, 32)), torch.float32)
        else:
            quantized = SDNQTensor(
                data=torch.empty((1, 32), dtype=torch.int8, device="meta"),
                quantization_type=SDNQQuantizationType.INT8_SYM,
                tensor_shape=torch.Size((1, 32)),
                compute_dtype=torch.float32,
                scale=torch.tensor(1.0, device="meta"),
            )
        module.weight = torch.nn.Parameter(quantized, requires_grad=False)
        cache.put("quantized", module)
        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32")
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: MB)
        monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", lambda start, nbytes: False)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)

        result = cache.make_room(0, host_bytes_needed=GB)

        assert not result.ram_headroom_satisfied
        assert result.models_cleared == 0
        assert "quantized" in cache._cached_models
    finally:
        cache.shutdown()


def test_quantized_device_wrapper_still_checks_its_cpu_side_payload_for_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        scale_path = tmp_path / "scale.bin"
        scale_path.write_bytes(b"\0\0\0\0")
        module = torch.nn.Module()
        quantized = SDNQTensor(
            data=torch.empty((1, 32), dtype=torch.int8, device="meta"),
            quantization_type=SDNQQuantizationType.INT8_SYM,
            tensor_shape=torch.Size((1, 32)),
            compute_dtype=torch.float32,
            scale=torch.from_file(str(scale_path), shared=False, size=1),
        )
        module.register_buffer("quantized", quantized)
        cache.put("quantized", module)
        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32")
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: MB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
        monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", lambda start, nbytes: (start, GB))

        result = cache.make_room(0, host_bytes_needed=GB)

        assert not result.ram_headroom_satisfied
        assert result.models_cleared == 1
        assert "quantized" not in cache._cached_models
    finally:
        cache.shutdown()


@pytest.mark.parametrize("sidecar", ["CB", "SCB", "none"])
def test_int8_cpu_sidecars_control_mapped_file_eviction(monkeypatch: pytest.MonkeyPatch, tmp_path, sidecar: str):
    pytest.importorskip("bitsandbytes")
    from invokeai.backend.quantization.bnb_llm_int8 import InvokeLinear8bitLt

    cache = _make_cache(keep_ram_copy=False, enable_partial_loading=True)
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        layer = InvokeLinear8bitLt(8, 4, bias=False, has_fp16_weights=False)
        state_dict = {"weight": torch.ones((4, 8), dtype=torch.int8, device="meta")}
        if sidecar == "SCB":
            sidecar_path = tmp_path / f"{sidecar.lower()}.bin"
            sidecar_path.write_bytes(b"\0" * 16)
            state_dict["SCB"] = torch.from_file(str(sidecar_path), shared=False, size=4)
        layer.load_state_dict(state_dict)
        if sidecar == "CB":
            sidecar_path = tmp_path / "cb.bin"
            sidecar_path.write_bytes(b"\0" * 32)
            layer.weight.CB = torch.from_file(str(sidecar_path), shared=False, size=32, dtype=torch.int8).view(4, 8)
        elif sidecar == "none":
            layer.weight.CB = None
            layer.weight.SCB = None
        module = torch.nn.Sequential(layer)
        patch_integrated_cuda(monkeypatch, cache=cache, platform="win32")
        cache.put("quantized", module, execution_device=CUDA0)
        assert cache._cached_models["quantized"].cached_model.get_cpu_state_dict() is None

        monkeypatch.setattr(
            memory_manager,
            "_host_memory_available",
            lambda: GB if "quantized" not in cache._cached_models else MB,
        )
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
        monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", lambda start, nbytes: (start, GB))

        result = cache.make_room(0, host_bytes_needed=GB)

        assert result.ram_headroom_satisfied is (sidecar != "none")
        assert result.models_cleared == (1 if sidecar != "none" else 0)
        assert ("quantized" not in cache._cached_models) is (sidecar != "none")
    finally:
        cache.shutdown()


def test_make_room_cannot_rule_out_cpu_eviction_when_native_allocator_stats_are_missing(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = _make_cache()
    try:
        cache.put("idle", DummyModule())
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(memory_manager, "expandable_segments_enabled", lambda: False)
        monkeypatch.setattr(TorchDevice, "empty_cache", lambda: EmptyCacheOutcome.RAN)
        monkeypatch.setattr(torch.cuda, "memory_reserved", MagicMock(side_effect=RuntimeError("stats unavailable")))
        monkeypatch.setattr(torch.cuda, "memory_stats", lambda *_: {"inactive_split_bytes.all.current": GB})
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 0 if cache._cached_models else GB)

        result = cache.make_room(GB)

        assert result.models_cleared == 1
        assert result.ram_headroom_satisfied
    finally:
        cache.shutdown()


def test_make_room_sweep_stops_after_one_drop_when_an_empty_cache_shows_it_covered_the_shortfall(
    monkeypatch: pytest.MonkeyPatch,
):
    """A dropped device-resident entry's pages sit in torch's caching allocator (host pages still
    mapped) until an `empty_cache()`, so without one inside the sweep the host sample never rises
    and the loop drops every idle model for a shortfall one drop could cover: four idle 64MB
    device-resident models and a cold load 32MB short of the free figure cleared all four."""
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        for key in ("idle1", "idle2", "idle3", "idle4"):
            cache.put(key, DummyModule())
            cache._cached_models[key].cached_model.total_bytes = lambda: 64 * MB  # type: ignore[method-assign]
            cache._cached_models[key].cached_model.cur_vram_bytes = lambda: 64 * MB  # type: ignore[method-assign]
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)
        host_available = [32 * MB]
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: host_available[0])

        def empty_cache() -> EmptyCacheOutcome:
            # The allocator hands back one dropped entry's pages; before it runs, the host sample
            # cannot see the drop.
            host_available[0] += 64 * MB
            return EmptyCacheOutcome.RAN

        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda _cls, **_kwargs: empty_cache()))

        # 64MB of host admission with 32MB free: one 64MB drop suffices.
        result = cache.make_room(64 * MB, host_bytes_needed=64 * MB)

        assert result.models_cleared == 1
        assert result.ram_headroom_satisfied
        assert {"idle2", "idle3", "idle4"} <= set(cache._cached_models)
    finally:
        cache.shutdown()


def test_make_room_reaches_cpu_weights_when_a_deferred_release_is_too_small(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = _make_cache()
    try:
        for key in ("device", "cpu", "spare"):
            cache.put(key, DummyModule())
        size = cache._cached_models["cpu"].cached_model.total_bytes()
        cache._cached_models["device"].cached_model.cur_vram_bytes = lambda: size // 2  # type: ignore[method-assign]
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(TorchDevice, "empty_cache", lambda: EmptyCacheOutcome.DEFERRED)
        monkeypatch.setattr(
            memory_manager, "_host_memory_available", lambda: 0 if "cpu" in cache._cached_models else size
        )

        result = cache.make_room(0, host_bytes_needed=size)

        assert result.ram_headroom_satisfied
        assert result.models_cleared == 2
        assert set(cache._cached_models) == {"spare"}
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("cache_mb", "host_mb", "release_after_first", "survivors"),
    [
        (64, 64, False, {"idle2", "idle3"}),
        (128, 64, False, {"idle3"}),
        (64, 160, False, {"idle3"}),
        (64, 160, True, set()),
    ],
)
def test_make_room_sweep_stops_when_pending_releases_cover_the_remaining_shortfall(
    monkeypatch: pytest.MonkeyPatch, cache_mb: int, host_mb: int, release_after_first: bool, survivors: set[str]
):
    """Only device pages still pending in the same release epoch can spare further idle models."""
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 3 * 64 * MB
        for key in ("idle1", "idle2", "idle3"):
            cache.put(key, DummyModule())
            cache._cached_models[key].cached_model.total_bytes = lambda: 64 * MB  # type: ignore[method-assign]
            cache._cached_models[key].cached_model.cur_vram_bytes = lambda: 64 * MB  # type: ignore[method-assign]
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)
        # The sample never rises: a deferred release returns nothing to the driver yet.
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 32 * MB)
        # A concurrent flush can settle the first drop before this thread requests its own release.
        monkeypatch.setattr(
            TorchDevice, "release_epoch", lambda: int(release_after_first and "idle1" not in cache._cached_models)
        )
        monkeypatch.setattr(TorchDevice, "empty_cache", lambda: EmptyCacheOutcome.DEFERRED)

        result = cache.make_room(cache_mb * MB, host_bytes_needed=host_mb * MB)

        assert result.models_cleared == 3 - len(survivors)
        assert not result.ram_headroom_satisfied
        assert set(cache._cached_models) == survivors
    finally:
        cache.shutdown()


@pytest.mark.parametrize("async_pool", [False, True], ids=["expandable", "async"])
@pytest.mark.parametrize("outcome", [EmptyCacheOutcome.RAN, EmptyCacheOutcome.DEFERRED])
def test_make_room_ceiling_preserves_idle_models_when_a_trim_returns_no_host_memory(
    monkeypatch: pytest.MonkeyPatch, async_pool: bool, outcome: EmptyCacheOutcome
):
    """Fragmented or deferred blocks cannot fund admission. Try one release before refusing."""
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        for key in ("idle1", "idle2"):
            cache.put(key, DummyModule())
            cache._cached_models[key].cached_model.total_bytes = lambda: 5 * GB  # type: ignore[method-assign]
            cache._cached_models[key].cached_model.cur_vram_bytes = lambda: 5 * GB  # type: ignore[method-assign]
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(memory_manager, "expandable_segments_enabled", lambda: not async_pool)
        monkeypatch.setattr(cache.memory_manager, "_uses_cuda_async_pool", lambda: async_pool)
        # The host is below the working reserve too. A cold-load probe must not offload weights for it.
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 512 * MB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 18 * GB)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 5 * GB)
        trim = MagicMock(return_value=outcome)
        monkeypatch.setattr(TorchDevice, "empty_cache", trim)

        result = cache.make_room(13 * GB)

        assert not result.ram_headroom_satisfied
        trim.assert_called_once()
        assert result.models_cleared == 0
        assert result.bytes_freed == 0
        assert {"idle1", "idle2"} <= set(cache._cached_models)
    finally:
        cache.shutdown()


def test_make_room_host_sample_rises_when_the_evicted_model_actually_dies(monkeypatch: pytest.MonkeyPatch):
    """The sweep must actually free what it dropped: anything that keeps the last-scanned entry's
    wrapper alive in the making-room frame (a loop local outliving its loop) keeps the model's pages
    mapped, so a sample that tracks the model's real lifetime — as a live host sample does — never
    rises and the request is refused after evicting. One idle model and a request its eviction
    covers: cleared 1 must imply satisfied."""
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        model = DummyModule()
        model_ref = weakref.ref(model)
        cache.put("idle", model)
        del model
        model_bytes = cache._cached_models["idle"].cached_model.total_bytes()
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)

        base = 10 * model_bytes
        request = base + model_bytes // 2

        def host_available() -> int:
            # The dropped model's pages return to the pool only once it is actually destroyed.
            return base if model_ref() is not None else base + model_bytes

        monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)

        result = cache.make_room(1, host_bytes_needed=request)

        assert result.models_cleared == 1
        assert result.ram_headroom_satisfied, "the host sample never saw the evicted model's bytes freed"
        assert "idle" not in cache._cached_models
    finally:
        cache.shutdown()


def test_make_room_force_bypasses_the_host_admission_ceiling(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        cache.put("idle1", DummyModule())
        cache.put("idle2", DummyModule())
        for key in ("idle1", "idle2"):
            cache._cached_models[key].cached_model.total_bytes = lambda: 5 * GB  # type: ignore[method-assign]
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 12 * GB)
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)

        result = cache.make_room(64 * GB, force=True)

        assert result.models_cleared == 2
        assert "idle1" not in cache._cached_models
        assert "idle2" not in cache._cached_models
    finally:
        cache.shutdown()


def test_make_room_allows_target_larger_than_cache_cap_when_host_fits(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        _assume_integrated_cuda(cache, monkeypatch)
        cache.memory_manager.local_ram_cache_size_bytes = 4 * GB
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 32 * GB)

        result = cache.make_room(6 * GB)

        assert result.ram_headroom_satisfied
    finally:
        cache.shutdown()


def test_make_room_separates_cache_capacity_from_additional_host_bytes(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        _assume_integrated_cuda(cache, monkeypatch)
        monkeypatch.setattr(
            cache.memory_manager, "_release_allocator_blocks_for_reserve", lambda *_args, **_kwargs: False
        )
        cache.memory_manager.local_ram_cache_size_bytes = 4 * GB
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 2 * GB)

        result = cache.make_room(6 * GB, host_bytes_needed=1 * GB)

        assert result.ram_headroom_satisfied

        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 512 * 1024**2)
        result = cache.make_room(6 * GB, host_bytes_needed=1 * GB)

        assert not result.ram_headroom_satisfied
    finally:
        cache.shutdown()


def test_make_room_accounts_for_pending_weight_pin_reservation(fake_streaming, monkeypatch: pytest.MonkeyPatch):
    registry, _ = fake_streaming
    cache = _make_cache()
    _assume_integrated_cuda(cache, monkeypatch)
    monkeypatch.setattr(cache.memory_manager, "_release_allocator_blocks_for_reserve", lambda *_args, **_kwargs: None)
    storage = torch.empty(1 * 2**20, dtype=torch.uint8).untyped_storage()
    entered, proceed = threading.Event(), threading.Event()
    monkeypatch.setattr(weight_streaming, "device_is_integrated_cuda", lambda _device: True)
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 2 * GB)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 2 * GB)

    def fault_in(_storage: torch.UntypedStorage) -> None:
        entered.set()
        assert proceed.wait(timeout=30)

    monkeypatch.setattr(weight_streaming, "_fault_in", fault_in)
    holder = weight_streaming.PinHolder(CUDA0)
    thread = threading.Thread(target=registry.update, args=(holder, [storage]))
    thread.start()
    assert entered.wait(timeout=30)

    try:
        result = cache.make_room(1, host_bytes_needed=2 * GB)
        assert not result.ram_headroom_satisfied
    finally:
        proceed.set()
        thread.join(timeout=30)
        registry.release(holder)
        cache.shutdown()


def test_make_room_samples_host_headroom_atomically_with_pin_reservation(
    fake_streaming, monkeypatch: pytest.MonkeyPatch
):
    registry, _ = fake_streaming
    cache = _make_cache()
    _assume_integrated_cuda(cache, monkeypatch)
    monkeypatch.setattr(cache.memory_manager, "_release_allocator_blocks_for_reserve", lambda *_args, **_kwargs: None)
    storage = torch.empty(1 * 2**20, dtype=torch.uint8).untyped_storage()
    fault_entered, fault_proceed, update_done = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(weight_streaming, "device_is_integrated_cuda", lambda _device: True)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 2 * GB)

    def fault_in(_storage: torch.UntypedStorage) -> None:
        fault_entered.set()
        assert fault_proceed.wait(timeout=30)

    monkeypatch.setattr(weight_streaming, "_fault_in", fault_in)
    holder = weight_streaming.PinHolder(CUDA0)

    def update() -> None:
        try:
            registry.update(holder, [storage])
        finally:
            update_done.set()

    thread = threading.Thread(target=update)
    thread.start()
    assert fault_entered.wait(timeout=30)

    def host_available() -> int:
        acquired = registry._registration_lock.acquire(blocking=False)
        if acquired:
            registry._registration_lock.release()
            fault_proceed.set()
            assert update_done.wait(timeout=30)
        return 2 * GB

    monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)
    try:
        result = cache.make_room(1, host_bytes_needed=2 * GB)
        assert not result.ram_headroom_satisfied
    finally:
        fault_proceed.set()
        thread.join(timeout=30)
        assert not thread.is_alive()
        registry.release(holder)
        cache.shutdown()


def test_make_room_retries_host_admission_after_releasing_allocator_blocks(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        cache._execution_device = torch.device("cuda")
        monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
        host_available = [0]
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: host_available[0])
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 2 * GB)
        monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda _cls, _device: (8 * GB, 16 * GB)))

        def empty_cache() -> EmptyCacheOutcome:
            host_available[0] = 2 * GB
            return EmptyCacheOutcome.RAN

        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda _cls, **_kwargs: empty_cache()))

        result = cache.make_room(1, host_bytes_needed=1 * GB)

        assert result.ram_headroom_satisfied
    finally:
        cache.shutdown()


def test_make_room_still_refuses_when_releasing_allocator_blocks_is_insufficient(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = _make_cache()
    try:
        cache._execution_device = torch.device("cuda")
        monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 0)
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 2 * GB)
        monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda _cls, _device: (8 * GB, 16 * GB)))
        empty_cache = MagicMock(return_value=EmptyCacheOutcome.RAN)
        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda _cls, **_kwargs: empty_cache()))

        result = cache.make_room(1, host_bytes_needed=1 * GB)

        assert not result.ram_headroom_satisfied
        empty_cache.assert_called_once()
    finally:
        cache.shutdown()


def test_make_room_does_not_flush_allocator_for_cache_only_shortage(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        cache._execution_device = torch.device("cuda")
        monkeypatch.setattr(cache.memory_manager, "_get_ram_available", lambda: 0)
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 2 * GB)
        monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 2 * GB)
        monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda _cls, _device: (8 * GB, 16 * GB)))
        empty_cache = MagicMock(return_value=EmptyCacheOutcome.RAN)
        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda _cls, **_kwargs: empty_cache()))

        result = cache.make_room(2 * GB, host_bytes_needed=1 * GB)

        assert result.ram_headroom_satisfied
        empty_cache.assert_not_called()
    finally:
        cache.shutdown()


def test_make_room_refuses_when_locked_models_leave_host_headroom_short(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = _make_cache()
    try:
        _assume_integrated_cuda(cache, monkeypatch)
        cache.put("live", DummyModule())
        record = cache.get("live")
        record.lock()
        monkeypatch.setattr(
            cache.memory_manager, "_release_allocator_blocks_for_reserve", lambda *_args, **_kwargs: False
        )
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 12 * GB)

        result = cache.make_room(25 * GB)

        assert not result.ram_headroom_satisfied
        assert "live" in cache._cached_models
    finally:
        record.unlock()
        cache.shutdown()


def test_make_room_reports_host_headroom_when_locked_cache_capacity_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = _make_cache()
    record = None
    try:
        _assume_integrated_cuda(cache, monkeypatch)
        cache.memory_manager.local_ram_cache_size_bytes = 1 * GB
        cache.put("live", DummyModule())
        record = cache.get("live")
        record.lock()
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 32 * GB)

        result = cache.make_room(25 * GB)

        assert result.ram_headroom_satisfied
        assert "live" in cache._cached_models
    finally:
        if record is not None:
            cache.unlock(record)
        cache.shutdown()


def test_dedicated_cuda_make_room_does_not_evict_for_host_headroom(monkeypatch: pytest.MonkeyPatch):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        cache.put("gpu", DummyModule())
        cache._execution_device = CUDA0
        entry = cache._cached_models["gpu"]
        entry.cached_model.total_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        entry.cached_model.cur_vram_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        entry.cached_model.get_cpu_state_dict = lambda: None  # type: ignore[method-assign]
        entry.cached_model._compute_device = torch.device("cuda")
        monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: False)
        host_available = MagicMock(return_value=12 * GB)
        monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)

        result = cache.make_room(25 * GB)

        assert result.ram_headroom_satisfied
        assert result.models_cleared == 0
        assert "gpu" in cache._cached_models
        host_available.assert_not_called()
    finally:
        cache.shutdown()


def test_windows_integrated_cuda_eviction_does_not_credit_gpu_only_bytes_as_host_ram(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        cache.put("gpu", DummyModule())
        _assume_integrated_cuda(cache, monkeypatch)
        entry = cache._cached_models["gpu"]
        entry.cached_model.total_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        entry.cached_model.cur_vram_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        entry.cached_model.get_cpu_state_dict = lambda: None  # type: ignore[method-assign]
        entry.cached_model._compute_device = torch.device("cuda")
        monkeypatch.setattr(memory_manager.sys, "platform", "win32")
        monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda _device: False)
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 12 * GB)

        result = cache.make_room(25 * GB)

        assert not result.ram_headroom_satisfied
        assert "gpu" not in cache._cached_models
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("extra_shortage", "survivors", "admitted"),
    [
        ("none", {"first", "second"}, False),
        ("cache", {"second"}, True),
        ("host", {"second"}, False),
    ],
)
def test_make_room_evicts_peers_only_for_shortages_beyond_a_deferred_release(
    monkeypatch: pytest.MonkeyPatch, extra_shortage: str, survivors: set[str], admitted: bool
):
    budget = RamBudget(max_bytes=GB, shared_store=None)
    owner, peer = _make_cache(budget), _make_cache(budget)
    try:
        owner.put("local", DummyModule())
        size = owner._cached_models["local"].cached_model.total_bytes()
        owner._cached_models["local"].cached_model.cur_vram_bytes = lambda: size  # type: ignore[method-assign]
        for key in ("first", "second"):
            peer.put(key, DummyModule(), prefetch=True)

        # Only CPU peer drops increase measured host memory while the local device release is pending.
        _assume_integrated_cuda(owner, monkeypatch)
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: (2 - len(peer._cached_models)) * size)
        monkeypatch.setattr(TorchDevice, "empty_cache", lambda: EmptyCacheOutcome.DEFERRED)
        cache_request = budget.max_bytes - size if extra_shortage == "cache" else size
        host_request = 2 * size if extra_shortage == "host" else size

        result = owner.make_room(cache_request, host_bytes_needed=host_request)

        assert "local" not in owner._cached_models
        assert set(peer._cached_models) == survivors
        assert result.models_cleared == 3 - len(survivors)
        assert result.ram_headroom_satisfied is admitted
    finally:
        owner.shutdown()
        peer.shutdown()


def test_make_room_asks_idle_peer_cache_to_release_host_ram(monkeypatch: pytest.MonkeyPatch):
    budget = RamBudget(max_bytes=100 * GB, shared_store=None)
    owner, peer = _make_cache(budget), _make_cache(budget)
    try:
        peer.put("idle", DummyModule())
        record = peer.get("idle")
        peer.lock(record, None)
        peer.unlock(record)
        entry = peer._cached_models["idle"]
        entry.cached_model.total_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        ref = budget._find_cache_ref(peer)
        assert ref is not None
        budget._non_shared_bytes = 20 * GB
        budget._non_shared_bytes_by_cache[ref] = 20 * GB
        _assume_integrated_cuda(owner, monkeypatch)
        monkeypatch.setattr(
            memory_manager,
            "_host_memory_available",
            lambda: 12 * GB if budget.total_in_use() else 32 * GB,
        )

        result = owner.make_room(25 * GB)

        assert result.ram_headroom_satisfied
        assert (result.models_cleared, result.bytes_freed) == (1, 20 * GB)
        assert "idle" not in peer._cached_models
    finally:
        owner.shutdown()
        peer.shutdown()


def test_make_room_does_not_credit_integrated_cuda_eviction_when_host_sample_stays_low(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = _make_cache()
    try:
        cache.memory_manager.local_ram_cache_size_bytes = 64 * GB
        cache.put("gpu", DummyModule())
        entry = cache._cached_models["gpu"]
        entry.cached_model.total_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        entry.cached_model.cur_vram_bytes = lambda: 20 * GB  # type: ignore[method-assign]
        entry.cached_model.get_cpu_state_dict = lambda: None  # type: ignore[method-assign]
        entry.cached_model._compute_device = torch.device("cuda")
        monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda _device: False)
        monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 12 * GB)
        monkeypatch.setattr(
            memory_manager.TorchDevice,
            "empty_cache",
            lambda: memory_manager.EmptyCacheOutcome.DEFERRED,
        )

        result = cache.make_room(25 * GB)

        assert not result.ram_headroom_satisfied
        assert "gpu" not in cache._cached_models
    finally:
        cache.shutdown()
