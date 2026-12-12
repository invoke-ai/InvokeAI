"""The cache's VRAM bookkeeping for `async_weight_streaming`, on the CPU.

A streaming lock keeps `weight_streaming_reserve_bytes()` free for the copies in flight. The reserve arithmetic lives in
`ModelCache._load_locked_model` and `hold_model_residency`, so these tests give the cache a fake GPU's free memory and a
runtime that registers nothing for real. The registry itself is tested in `test_pinned_storage_registry.py`, the
streaming on a GPU in `cached_model/test_async_weight_streaming.py`.
"""

import logging
import threading
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache.cached_model import cached_model_with_partial_load
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.util import devices
from tests.backend.model_manager.conftest import patch_integrated_cuda

MB = 2**20
RESERVE = 5 * MB
WEIGHT_MB = 8  # Per layer, in fp32.
LAYERS = 4


class _Layers(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(WEIGHT_MB * MB // 4, 1, bias=False) for _ in range(LAYERS))


def _model() -> _Layers:
    model = _Layers()
    apply_custom_layers_to_model(model)
    return model


class _FakeVram:
    """The device's free memory as the cache sees it. Moving weights to RAM grows it by what was asked."""

    def __init__(self, available: int) -> None:
        self.available = available
        self.loads: list[int] = []  # The budget of every move to VRAM.
        self.unloads: list[int] = []  # The bytes every move to RAM was asked for.

    def attach(self, cache: ModelCache) -> None:
        cache.memory_manager._get_vram_available = lambda working_mem_bytes=None, honor_cap=True: self.available  # type: ignore
        cache.memory_manager._offload_unlocked_models = lambda *args, **kwargs: 0  # type: ignore
        cache._move_model_to_vram = self._move_to_vram  # type: ignore
        cache.memory_manager._move_model_to_ram = self._move_to_ram  # type: ignore
        cache.memory_manager._release_allocator_blocks_for_reserve = lambda working_mem_bytes, ledger=None: None  # type: ignore

    def _move_to_vram(self, cache_entry, vram_available, max_move_bytes=None, working_mem_bytes=None):
        self.loads.append(vram_available)
        return 0, False

    def _move_to_ram(self, cache_entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        self.unloads.append(vram_bytes_to_free)
        self.available += vram_bytes_to_free
        return vram_bytes_to_free


@pytest.fixture
def cache(monkeypatch: pytest.MonkeyPatch):
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    # The reserve arithmetic below is device-mocked, but put()'s wrapper choice and the integrated
    # minimum-residency / move-budget branches in _load_locked_model read the machine's real device
    # class: on an integrated CUDA box the model wraps differently and the 1MB move slack disappears,
    # so these pinned budgets only hold on non-integrated hosts. Pin the class to dedicated (the
    # integrated raise path is its own test in test_model_cache_integrated_gpu.py).
    from invokeai.backend.model_manager.load.model_cache import memory_manager

    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: False)
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda _device: True)
    cache = ModelCache(
        execution_device_working_mem_gb=0.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=logger,
    )
    cache._execution_device = torch.device("cuda")  # Policy only: every device touch is replaced below.
    yield cache
    cache._execution_device = torch.device("cpu")
    cache.shutdown()


@pytest.fixture
def reserve(monkeypatch: pytest.MonkeyPatch) -> int:
    """Streaming is possible and wants `RESERVE` for a model that streams."""
    monkeypatch.setattr(CachedModelWithPartialLoad, "weight_streaming_reserve_bytes", lambda self: RESERVE)
    return RESERVE


def _record(cache: ModelCache):
    cache.put("m", _model())
    record = cache.get("m")
    assert isinstance(record.cached_model, CachedModelWithPartialLoad)
    # On the CPU nothing is on the "cuda" compute device: the model needs all of its bytes.
    assert record.cached_model.cur_vram_bytes() == 0
    return record


@pytest.fixture
def integrated_lock(cache, fake_streaming, monkeypatch):
    """Four 8 MiB CPU layers. The cache cap leaves no room for resident weights but permits streaming."""
    cache._execution_device = torch.device("cuda:0")
    monkeypatch.setattr(cache.memory_manager, "_get_vram_in_use", lambda: 0)
    monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)
    record = _record(cache)
    cache.memory_manager._execution_device_working_mem_gb = 9 / 1024
    cache.memory_manager._reserve_vram_gb = 2 / 1024
    cache.memory_manager._max_vram_cache_size_gb = 19 / 1024
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    loaded = LoadedModelWithoutConfig(record, cache)
    yield loaded
    record.cached_model.release_pinned_weights()


@pytest.mark.parametrize("limit", ["linux", "windows-device", "windows-commit", "windows-cpu"])
@pytest.mark.parametrize("shortfall,expected", [(0, 2), (1, 1)])
def test_integrated_pins_use_only_physical_room_above_both_reserves(
    integrated_lock, fake_streaming, monkeypatch, limit, shortfall, expected
):
    registry, runtime = fake_streaming
    # Working 12 + configured 2 + flight 5 + 2 pending + 16 for two new registrations.
    room = 37 * MB - shortfall
    windows = limit.startswith("windows")
    host = 18 * MB - shortfall if limit == "windows-cpu" else 128 * MB if windows else room
    patch_integrated_cuda(
        monkeypatch,
        platform="win32" if windows else "linux",
        host_available=host,
        cuda_free_bytes=room if limit == "windows-device" else 128 * MB,
    )
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: room if limit == "windows-commit" else 128 * MB)
    monkeypatch.setattr(weight_streaming, "sys", devices.sys)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: host)
    registry._host_reserved_bytes = 2 * MB
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert len(runtime.registered) == expected
        assert registry.wants_anything_on(torch.device("cuda:0"))
        assert registry._host_reserved_bytes == 2 * MB


def test_an_unfunded_streaming_lock_cannot_reactivate_retained_pins(integrated_lock, fake_streaming, monkeypatch):
    registry, runtime = fake_streaming
    room = 128 * MB
    patch_integrated_cuda(monkeypatch, host_available=lambda: room)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: room)
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert registry.wants_anything_on(integrated_lock.compute_device)
    # Nothing is required on device. The working and configured reserves fit, but the flight reserve is a byte short.
    room = 19 * MB - 1
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert not registry.wants_anything_on(integrated_lock.compute_device)
        assert integrated_lock.hold_resident_bytes(12 * MB) == 0
        assert not registry.wants_anything_on(integrated_lock.compute_device)
    room += 1
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert registry.wants_anything_on(integrated_lock.compute_device)
        assert len(runtime.registered) == LAYERS


def test_a_tighter_hold_with_no_resident_weights_stops_active_streaming(integrated_lock, fake_streaming, monkeypatch):
    registry, runtime = fake_streaming
    patch_integrated_cuda(monkeypatch, host_available=128 * MB)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 128 * MB)
    device = integrated_lock.compute_device
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert integrated_lock.resident_weight_bytes == 0
        assert registry.wants_anything_on(device)
        assert integrated_lock.hold_resident_bytes(MB) == 0
        assert not registry.wants_anything_on(device)
        # A no-op hold is not an invitation to register or reactivate weights.
        assert integrated_lock.hold_resident_bytes(8 * MB) == 0
        assert not registry.wants_anything_on(device)
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert registry.wants_anything_on(device)
        assert len(runtime.registered) == LAYERS


@pytest.mark.parametrize("shortfall", [0, 1])
def test_a_hold_must_fit_streaming_alongside_unmovable_required_weights(cache, fake_streaming, monkeypatch, shortfall):
    registry, _ = fake_streaming
    patch_integrated_cuda(monkeypatch, host_available=128 * MB)
    monkeypatch.setattr(cached_model_with_partial_load, "device_is_integrated_cuda", lambda device: True)
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 128 * MB)
    # The 15 MiB cap fits a 2 MiB mandatory weight, one 8 MiB optional layer, and 5 MiB of copies.
    model = _model()
    model.register_parameter("required", torch.nn.Parameter(torch.ones(2 * MB // 4)))
    cache.put("m", model, execution_device=torch.device("meta"))
    loaded = LoadedModelWithoutConfig(cache.get("m"), cache)
    cache.memory_manager._max_vram_cache_size_gb = 15 / 1024
    monkeypatch.setattr(cache.memory_manager, "_get_vram_in_use", lambda: loaded.resident_weight_bytes)
    monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)
    with loaded.model_on_device():
        assert loaded.resident_weight_bytes == 10 * MB
        assert registry.wants_anything_on(loaded.compute_device)
        assert loaded.hold_resident_bytes(7 * MB - shortfall) == 8 * MB
        assert loaded.resident_weight_bytes == 2 * MB and model.required.is_meta
        assert registry.wants_anything_on(loaded.compute_device) == (shortfall == 0)


def test_integrated_pin_rechecks_device_room_after_fault_in(integrated_lock, fake_streaming, monkeypatch):
    registry, runtime = fake_streaming
    patch_integrated_cuda(monkeypatch, platform="win32", host_available=128 * MB)
    monkeypatch.setattr(weight_streaming, "sys", devices.sys)
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 128 * MB)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 128 * MB)
    faults = []
    monkeypatch.setattr(weight_streaming, "_fault_in", lambda storage: faults.append(storage.nbytes()))
    monkeypatch.setattr(devices.TorchDevice, "cuda_mem_get_info", lambda device: (27 * MB - bool(faults), 128 * MB))
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert len(faults) == 1
        assert not runtime.registered
        assert registry._host_reserved_bytes == 0


def test_overlapping_locks_keep_the_larger_reserve_until_last_unlock(integrated_lock, fake_streaming, monkeypatch):
    _, runtime = fake_streaming
    room = 27 * MB - 1
    patch_integrated_cuda(monkeypatch, host_available=room)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: room)
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        with integrated_lock.model_on_device(working_mem_bytes=1):
            assert not runtime.registered
    # A fresh lock keeps the configured 9 MiB floor. One layer now fits but two do not.
    with integrated_lock.model_on_device(working_mem_bytes=1):
        assert len(runtime.registered) == 1


@pytest.mark.parametrize("room_mb,trim_mb", [(27, 24), (19, 16)])
def test_trim_of_a_fully_resident_lock_keeps_its_working_reserve(
    cache, integrated_lock, fake_streaming, monkeypatch, room_mb, trim_mb
):
    _, runtime = fake_streaming
    patch_integrated_cuda(monkeypatch, host_available=128 * MB)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 128 * MB)
    cache.memory_manager._max_vram_cache_size_gb = None

    def load_all(record, budget, max_bytes, *, working_mem_bytes):
        # Stand in for the CUDA destination only. The trim restores the real CPU shadow.
        cached = record.cached_model
        assert budget >= cached.total_bytes()
        cached.model.to("meta")
        cached._cur_vram_bytes = cached.total_bytes()
        return cached.total_bytes(), False

    monkeypatch.setattr(cache, "_move_model_to_vram", load_all)
    with integrated_lock.model_on_device(working_mem_bytes=12 * MB):
        assert not runtime.registered
        # At 27 MiB the plan fits but a pin does not. At 19 MiB even the plan is one byte short.
        room = room_mb * MB - 1
        patch_integrated_cuda(monkeypatch, host_available=room)
        monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: room)
        assert integrated_lock.hold_resident_bytes(20 * MB) == trim_mb * MB
        assert not runtime.registered


def test_a_lock_without_a_streaming_plan_does_not_reactivate_previous_pins(fake_streaming, monkeypatch):
    registry, runtime = fake_streaming
    patch_integrated_cuda(monkeypatch, host_available=128 * MB)
    monkeypatch.setattr(weight_streaming, "_host_memory_available", lambda: 128 * MB)
    cached = CachedModelWithPartialLoad(_model(), compute_device=torch.device("cuda:0"), keep_ram_copy=True)
    try:
        cached.begin_streaming_lock()
        cached.weight_streaming_reserve_bytes()
        cached.pin_streamed_weights()
        cached.end_streaming_lock()
        cached.mark_streamed_weights_idle()
        registry.drain_deferred()
        cached.begin_streaming_lock()
        cached.pin_streamed_weights()
        cached.end_streaming_lock()
        assert len(runtime.registered) == LAYERS
        assert not registry.wants_anything_on(torch.device("cuda:0"))
    finally:
        cached.release_pinned_weights()


def test_a_model_that_does_not_fit_loads_the_reserve_less(cache: ModelCache, reserve: int):
    record = _record(cache)
    total = record.cached_model.total_bytes()
    vram = _FakeVram(total // 2)
    vram.attach(cache)

    cache._load_locked_model(record)

    assert vram.loads == [total // 2 - reserve + MB]
    assert vram.unloads == []


def test_a_model_that_fits_fully_loads_without_the_reserve(cache: ModelCache, reserve: int):
    record = _record(cache)
    total = record.cached_model.total_bytes()
    vram = _FakeVram(total + 2 * MB)
    vram.attach(cache)

    cache._load_locked_model(record)

    # It streams nothing, so nothing is kept free for copies: a fully loaded model is much faster.
    assert vram.loads == [total + 2 * MB + MB]


def test_the_reserve_stays_out_of_the_budget_after_the_own_model_is_unloaded(cache: ModelCache, reserve: int):
    record = _record(cache)
    short = 3 * MB
    vram = _FakeVram(reserve - short)  # The reserve alone leaves the budget `short` below zero.
    vram.attach(cache)

    cache._load_locked_model(record)

    # The model's own weights are trimmed by what is missing. Of the memory that frees, the reserve stays free, so the
    # budget that follows is empty; without the reserve in it, the model would load `reserve` more.
    assert vram.unloads == [short]
    assert vram.loads == [MB]


def _held(cache: ModelCache, monkeypatch: pytest.MonkeyPatch, resident: int):
    record = _record(cache)
    monkeypatch.setattr(record.cached_model, "cur_vram_bytes", lambda: resident)
    vram = _FakeVram(0)
    vram.attach(cache)
    record.lock()
    return record, vram


@pytest.mark.parametrize(
    ("resident_after_lock", "moved"),
    [
        # Fully resident: the copies' reserve comes on top of what is above the limit.
        (32 * MB, 32 * MB + RESERVE - 20 * MB),
        # The lock settled above the limit, but under it by less than the reserve it kept free: the trim is the rest.
        (20 * MB, RESERVE),
        (20 * MB - RESERVE // 2, RESERVE // 2),
    ],
    ids=["fully-resident", "at-the-limit", "just-under-the-limit"],
)
def test_holding_residency_leaves_room_for_the_copies_within_the_limit(
    cache: ModelCache, reserve: int, monkeypatch: pytest.MonkeyPatch, resident_after_lock: int, moved: int
):
    record, vram = _held(cache, monkeypatch, resident_after_lock)

    assert cache.hold_model_residency(record, 20 * MB) == moved
    assert vram.unloads == [moved]


def test_holding_residency_leaves_a_model_alone_that_is_under_the_limit_by_its_reserve(
    cache: ModelCache, reserve: int, monkeypatch: pytest.MonkeyPatch
):
    record, vram = _held(cache, monkeypatch, 20 * MB - RESERVE)

    assert cache.hold_model_residency(record, 20 * MB) == 0
    assert vram.unloads == []


def test_holding_residency_without_streaming_counts_resident_bytes_only(
    cache: ModelCache, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(CachedModelWithPartialLoad, "weight_streaming_reserve_bytes", lambda self: 0)
    record, vram = _held(cache, monkeypatch, 32 * MB)

    assert cache.hold_model_residency(record, 20 * MB) == 12 * MB
    assert vram.unloads == [12 * MB]


def test_holding_a_limit_above_the_model_asks_for_no_reserve(cache: ModelCache, monkeypatch: pytest.MonkeyPatch):
    asked: list[bool] = []
    monkeypatch.setattr(
        CachedModelWithPartialLoad, "weight_streaming_reserve_bytes", lambda self: asked.append(True) or RESERVE
    )
    record, vram = _held(cache, monkeypatch, 32 * MB)

    assert cache.hold_model_residency(record, record.cached_model.total_bytes()) == 0
    assert not asked and vram.unloads == []


def test_a_plain_trim_frees_exactly_what_was_asked(cache: ModelCache, reserve: int, monkeypatch: pytest.MonkeyPatch):
    record, vram = _held(cache, monkeypatch, 32 * MB)

    cache.unload_model_from_vram(record, 10 * MB, keep_required_weights_in_vram=True)

    assert vram.unloads == [10 * MB]


def _cached(model: torch.nn.Module) -> CachedModelWithPartialLoad:
    return CachedModelWithPartialLoad(model=model, compute_device=torch.device("cuda"), keep_ram_copy=True)


def test_the_reserve_is_planned_while_something_can_stream(fake_streaming, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    cached = _cached(_model())
    try:
        assert cached.weight_streaming_reserve_bytes() == RESERVE
    finally:
        cached.release_pinned_weights()


def test_no_reserve_is_planned_while_the_pinned_ram_cap_is_held_by_a_running_model(
    fake_streaming, monkeypatch: pytest.MonkeyPatch
):
    registry, _ = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    monkeypatch.setattr(weight_streaming, "PINNED_RAM_CAP_BYTES", 2 * WEIGHT_MB * MB)
    running, waiting = _cached(_model()), _cached(_model())
    try:
        running.pin_streamed_weights()  # Takes the cap: two of its four weights fit.
        assert registry._pinned_bytes == 2 * WEIGHT_MB * MB
        assert waiting.weight_streaming_reserve_bytes() == 0

        # Once the running model's lock ends, its pins are reclaimable and the waiting model may stream again.
        running.mark_streamed_weights_idle()
        registry.drain_deferred()
        assert waiting.weight_streaming_reserve_bytes() == RESERVE
    finally:
        running.release_pinned_weights()
        waiting.release_pinned_weights()


def test_a_model_whose_weights_are_registered_keeps_its_reserve_at_a_full_cap(
    fake_streaming, monkeypatch: pytest.MonkeyPatch
):
    registry, _ = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    monkeypatch.setattr(weight_streaming, "PINNED_RAM_CAP_BYTES", 2 * WEIGHT_MB * MB)
    cached = _cached(_model())
    try:
        cached.pin_streamed_weights()
        assert registry._pinned_bytes == 2 * WEIGHT_MB * MB
        assert cached.weight_streaming_reserve_bytes() == RESERVE
    finally:
        cached.release_pinned_weights()


def test_a_lock_that_planned_no_reserve_registers_nothing_new_even_if_room_appears(
    fake_streaming, monkeypatch: pytest.MonkeyPatch
):
    """The VRAM was not kept free for copies in flight, so streaming must not start in this lock."""
    registry, runtime = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    monkeypatch.setattr(weight_streaming, "PINNED_RAM_CAP_BYTES", 2 * WEIGHT_MB * MB)
    running, waiting = _cached(_model()), _cached(_model())
    try:
        running.pin_streamed_weights()
        waiting.begin_streaming_lock()
        assert waiting.weight_streaming_reserve_bytes() == 0  # Planned while the cap was full ...
        running.mark_streamed_weights_idle()  # ... and room appears during the move that follows.

        waiting.pin_streamed_weights()

        assert not any(registry.is_registered(s) for s in waiting._streamable_ram_storages())
        waiting.end_streaming_lock()
        # The next lock plans again, and streams.
        waiting.begin_streaming_lock()
        assert waiting.weight_streaming_reserve_bytes() == RESERVE
        waiting.pin_streamed_weights()
        assert any(registry.is_registered(s) for s in waiting._streamable_ram_storages())
        waiting.end_streaming_lock()
    finally:
        running.release_pinned_weights()
        waiting.release_pinned_weights()


def test_a_cache_lock_keeps_the_ram_copy_registered_through_an_eviction(
    fake_streaming, monkeypatch: pytest.MonkeyPatch
):
    """The partial load, the repair, the fallback copies and the LoRA unpatch of a lock copy from the RAM copy on
    their own streams. Another device's eviction of the shared weights must not unpin them meanwhile."""
    registry, runtime = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    cached = _cached(_model())
    cached.begin_streaming_lock()
    cached.weight_streaming_reserve_bytes()
    cached.pin_streamed_weights()
    registered = set(runtime.registered)
    assert len(registered) == LAYERS

    cached.release_pinned_weights()  # What eviction does.

    assert runtime.registered == registered, "still locked: unregistering would race the copies of the lock"
    cached.end_streaming_lock()

    assert runtime.registered == set() and registry._pinned_bytes == 0, "the last unlock unpins what was left pending"


def test_a_lock_plans_streaming_afresh_and_does_not_inherit_the_last_ones_plan(
    fake_streaming, monkeypatch: pytest.MonkeyPatch
):
    """The second lock finds the model fitting, so it asks for no reserve, and an in-lock trim then must not stream."""
    registry, runtime = fake_streaming
    monkeypatch.setattr(weight_streaming, "STREAM_BUDGET_BYTES", RESERVE)
    cached = _cached(_model())
    try:
        cached.begin_streaming_lock()
        assert cached.weight_streaming_reserve_bytes() == RESERVE
        cached.end_streaming_lock()
        cached.release_pinned_weights()
        cached._pinning_retired = False

        cached.begin_streaming_lock()  # Nothing asks for a reserve this time.
        cached.pin_streamed_weights()

        assert runtime.registered == set()
        cached.end_streaming_lock()
    finally:
        cached.release_pinned_weights()


def test_a_wrapper_that_never_streamed_locks_the_storages_another_wrapper_registered(fake_streaming):
    """Shared weights: the second device has no holder yet, but it copies from what the first registered."""
    registry, runtime = fake_streaming
    cached = _cached(_model())
    holder = weight_streaming.PinHolder(torch.device("cuda", 0))
    registry.update(holder, cached._streamable_ram_storages())
    cached.begin_streaming_lock()

    registry.release(holder)

    assert len(runtime.registered) == LAYERS
    cached.end_streaming_lock()
    registry.drain_deferred()
    assert runtime.registered == set()


def test_nothing_is_locked_while_streaming_is_off(fake_streaming, monkeypatch: pytest.MonkeyPatch):
    registry, _ = fake_streaming
    monkeypatch.setattr(weight_streaming, "can_stream_weights_to", lambda device, has_ram_copy: False)
    cached = _cached(_model())

    cached.begin_streaming_lock()

    assert not registry._locked
    cached.end_streaming_lock()


def test_a_cache_pin_locks_the_model_for_as_long_as_any_lock_lasts(cache: ModelCache, fake_streaming):
    registry, _ = fake_streaming
    record = _record(cache)

    cache._pin(record)
    cache._pin(record)
    assert registry._locked
    cache._unpin(record)
    assert registry._locked, "one lock is still held"
    cache._unpin(record)

    assert not registry._locked


class _WatchedLock:
    """A lock that says when a thread had to wait for it."""

    def __init__(self, contended: threading.Event) -> None:
        self._lock = threading.Lock()
        self._contended = contended

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self._contended.set()
            self._lock.acquire()

    def __exit__(self, *exc) -> None:
        self._lock.release()


def test_two_threads_pinning_a_model_for_the_first_time_create_one_holder(
    fake_streaming, monkeypatch: pytest.MonkeyPatch
):
    registry, runtime = fake_streaming
    cached = _cached(_model())
    decided, first_in_factory, proceed = threading.Event(), threading.Event(), threading.Event()
    created: list[weight_streaming.PinHolder] = []

    class _Holder(weight_streaming.PinHolder):
        __slots__ = ()

        def __init__(self, device: torch.device) -> None:
            super().__init__(device)
            created.append(self)
            if len(created) == 1:
                first_in_factory.set()
                assert proceed.wait(timeout=30)
            else:
                decided.set()  # A second holder: nothing kept the threads apart.

    monkeypatch.setattr(weight_streaming, "PinHolder", _Holder)
    monkeypatch.setattr(cached, "_pin_lock", _WatchedLock(decided))
    threads = [threading.Thread(target=cached.pin_streamed_weights) for _ in range(2)]
    threads[0].start()
    assert first_in_factory.wait(timeout=30)
    threads[1].start()
    assert decided.wait(timeout=30), "the second thread neither waited for the pin lock nor made a holder"
    proceed.set()
    for thread in threads:
        thread.join(timeout=60)

    try:
        assert not any(thread.is_alive() for thread in threads)
        assert len(created) == 1
        assert len(runtime.registered) == LAYERS
    finally:
        cached.release_pinned_weights()
    assert runtime.registered == set() and registry._pinned_bytes == 0
