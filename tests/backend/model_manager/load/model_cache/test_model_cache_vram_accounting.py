"""Tests for the VRAM budget arithmetic behind lock()/partial loads.

`_get_vram_available` must count every byte this process can actually obtain: driver-free memory
PLUS the torch caching allocator's reserved-but-unused blocks (the allocator reuses those
directly, and `empty_cache()` returns whole unoccupied segments to the driver). Budgeting on
driver-free alone under-reported by whatever earlier stages freed without an `empty_cache()`
— observed in the wild as a fully-evictable multi-GB reserve pushing a 20 GB transformer down
to 0% VRAM residency while the allocator happily reused the "missing" memory for activations.
"""

import logging
import sys
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.util.devices import EmptyCacheOutcome, TorchDevice

GB = 1024**3
MB = 1024**2

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")


@pytest.fixture(autouse=True)
def _default_to_discrete_cuda(monkeypatch: pytest.MonkeyPatch):
    """Keep generic allocator tests on discrete semantics; integrated cases opt in explicitly."""
    original_memory_available = TorchDevice.memory_available_to_process
    original_has_dedicated_vram = model_cache_module.device_has_dedicated_vram

    monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: False)

    def has_dedicated_vram(device: torch.device) -> bool:
        return True if torch.device(device).type == "cuda" else original_has_dedicated_vram(device)

    def memory_available_to_process(cls, device: torch.device) -> int:
        if torch.device(device).type == "cuda":
            free, _ = TorchDevice.cuda_mem_get_info(device)
            return free + torch.cuda.memory_allocated(device)
        return original_memory_available(device)

    monkeypatch.setattr(model_cache_module, "device_has_dedicated_vram", has_dedicated_vram)
    monkeypatch.setattr(TorchDevice, "memory_available_to_process", classmethod(memory_available_to_process))


class BigModule(torch.nn.Module):
    """A module whose single parameter is `mb` MiB of fp32."""

    def __init__(self, mb: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(mb * MB // 4, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _make_cache(logger: logging.Logger | MagicMock | None = None) -> ModelCache:
    if logger is None:
        logger = MagicMock()
        logger.getEffectiveLevel.return_value = logging.INFO
    return ModelCache(
        execution_device_working_mem_gb=0.1,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cuda:0",
        storage_device="cpu",
        logger=logger,
        shared_cpu_weights=None,
    )


def test_integrated_cuda_cache_cap_is_clamped_by_host_headroom(monkeypatch: pytest.MonkeyPatch):
    cache = ModelCache(
        execution_device_working_mem_gb=0.1,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    try:
        cache._execution_device = torch.device("cuda")
        cache._max_vram_cache_size_gb = 100.0
        monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: 80 * GB)
        monkeypatch.setattr(TorchDevice, "memory_available_to_process", classmethod(lambda _cls, _device: 90 * GB))
        monkeypatch.setattr(cache, "_get_vram_in_use", lambda: 10 * GB)
        monkeypatch.setattr(cache, "_get_reclaimable_allocator_bytes", lambda: 0)

        # The host figure already excludes the 10 GB of resident device weights, so physical headroom is
        # 80 GB - 0.1 GB working, not that minus 10 GB again; it still clamps the cap's 89.9 GB of room.
        assert cache._get_vram_available(0) == pytest.approx(79.9 * GB)
    finally:
        cache._execution_device = torch.device("cpu")
        cache.shutdown()


def test_integrated_cuda_vram_admission_credits_reusable_allocator_blocks(monkeypatch: pytest.MonkeyPatch):
    """Integrated CUDA budgets host headroom without subtracting resident device weights twice.

    Device allocations ARE host RAM on an integrated GPU, so the OS-free figure already excludes the
    cache's 10 GiB of resident weights; subtracting `_get_vram_in_use()` from that figure on top (the
    dedicated-device pattern, where `memory_available_to_process` adds the held bytes back first) would
    report the room as short by everything already loaded and evict/stream/refuse models long before
    memory fills. The fixture models a 25 GiB pool with 10 GiB resident: OS-free 15 GiB, process
    ceiling (OS-free + allocated) 25 GiB — the two figures differ by exactly the allocated bytes.
    """
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    try:
        cache._execution_device = torch.device("cuda")
        monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: 15 * GB)
        monkeypatch.setattr(TorchDevice, "memory_available_to_process", classmethod(lambda _cls, _device: 25 * GB))
        monkeypatch.setattr(cache, "_get_vram_in_use", lambda: 10 * GB)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 14 * GB)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 10 * GB)
        monkeypatch.setattr(torch.cuda, "memory_stats", lambda _device: {"inactive_split_bytes.all.current": 0})
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
        monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)

        # 15 GiB of OS-free room, already net of the 10 GiB resident weights, plus the 4 GiB of
        # allocator blocks reusable without another commit, less the 1 GiB working-memory floor.
        # The double-subtracting code reports 8 GiB instead.
        assert cache._get_vram_available(0) == 18 * GB
    finally:
        cache._execution_device = torch.device("cpu")
        cache.shutdown()


@pytest.mark.parametrize("cap_gb", [None, 8.0], ids=["uncapped", "capped"])
def test_integrated_cuda_physical_and_cache_availability_share_host_headroom(
    monkeypatch: pytest.MonkeyPatch, cap_gb: float | None
):
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        max_vram_cache_size_gb=cap_gb,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    try:
        cache._execution_device = torch.device("cuda")
        monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(model_cache_module, "device_has_dedicated_vram", lambda _device: False)
        monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: 13 * GB)
        # An integrated device's allocations come out of host RAM, so the OS figure is already net of the
        # 3 GB resident; the process ceiling (`memory_available_to_process`) is that figure plus those bytes.
        monkeypatch.setattr(TorchDevice, "memory_available_to_process", classmethod(lambda _cls, _device: 16 * GB))
        monkeypatch.setattr(cache, "_get_vram_in_use", lambda: 3 * GB)
        monkeypatch.setattr(cache, "_get_reclaimable_allocator_bytes", lambda: 0)
        working = 2 * GB

        # Physical headroom is 13 - 2 = 11 GB (the resident 3 GB is already excluded from the host figure,
        # never subtracted again); an 8 GB cap, 2 GB working and 3 GB resident leave 3 GB under the cap.
        expected_cache = (11.0 if cap_gb is None else 3.0) * GB
        assert cache._get_vram_available(working) == expected_cache
        assert cache._get_physical_vram_available(working) == 11 * GB
    finally:
        cache._execution_device = torch.device("cpu")
        cache.shutdown()


def test_integrated_cuda_reserve_decision_uses_host_headroom(monkeypatch: pytest.MonkeyPatch):
    cache = _calibrating_cache("cuda", None)
    calls: list[bool] = []
    try:
        monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(model_cache_module, "device_has_dedicated_vram", lambda _device: False)
        monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: 13 * GB)
        monkeypatch.setattr(TorchDevice, "memory_available_to_process", classmethod(lambda _cls, _device: 13 * GB))
        monkeypatch.setattr(cache, "_get_vram_in_use", lambda: 3 * GB)
        monkeypatch.setattr(cache, "_get_reclaimable_allocator_bytes", lambda: 0)
        monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda *_: pytest.fail("CUDA free used")))
        monkeypatch.setattr(cache, "_get_reclaimable_allocator_bytes", lambda: 0)
        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda _cls, force=False: calls.append(force)))

        cache._release_allocator_blocks_for_reserve(9 * GB)
        assert calls == []
    finally:
        cache._execution_device = torch.device("cpu")
        cache.shutdown()


def test_integrated_cuda_calibration_matches_cache_identity(monkeypatch: pytest.MonkeyPatch):
    cache = _calibrating_cache("cuda", 8.0)
    try:
        monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: True)
        monkeypatch.setattr(model_cache_module, "device_has_dedicated_vram", lambda _device: False)
        monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: 13 * GB)
        monkeypatch.setattr(TorchDevice, "memory_available_to_process", classmethod(lambda _cls, _device: 13 * GB))
        monkeypatch.setattr(cache, "_get_vram_in_use", lambda: 3 * GB)
        working = 4 * GB

        assert cache.calibration_capacity() == 4.5 * GB
        assert cache.calibration_capacity() == cache._get_vram_available(working) + working
    finally:
        cache._execution_device = torch.device("cpu")
        cache.shutdown()


@requires_cuda
def test_lock_offloads_unlocked_models_under_working_memory_pressure():
    """A big working-memory reservation must evict resident-but-unlocked models so the locked
    model still loads fully (the freed bytes become budget via the allocator-reserve credit and
    the post-offload empty_cache)."""
    torch.cuda.empty_cache()
    cache = _make_cache()
    cache.put("A", BigModule(512))
    rec_a = cache.get("A")
    cache.lock(rec_a, None)
    cache.unlock(rec_a)
    assert rec_a.cached_model.cur_vram_bytes() >= 512 * MB

    free, _total = torch.cuda.mem_get_info(torch.device("cuda:0"))
    # Without offloading A there is only 128 MB of budget — far less than B needs.
    working = free - 128 * MB

    cache.put("B", BigModule(256))
    rec_b = cache.get("B")
    cache.lock(rec_b, working)
    try:
        assert rec_a.cached_model.cur_vram_bytes() == 0, "unlocked resident model was not offloaded"
        assert rec_b.cached_model.cur_vram_bytes() == rec_b.cached_model.total_bytes()
    finally:
        cache.unlock(rec_b)


@requires_cuda
def test_get_vram_available_credits_reserved_but_free_allocator_blocks():
    """Freed-but-not-empty_cache'd allocator blocks are reclaimable and must count as available."""
    torch.cuda.empty_cache()
    cache = _make_cache()

    # Simulate a previous pipeline stage's freed activations: 1 GiB allocated then dropped, with
    # no empty_cache — the bytes stay in the allocator's reserve, invisible to mem_get_info.
    junk = torch.empty(1 * GB, dtype=torch.uint8, device="cuda:0")
    del junk

    free, _total = torch.cuda.mem_get_info(torch.device("cuda:0"))
    working = free - 128 * MB
    available = cache._get_vram_available(working)

    # Driver-free alone would report ~128 MB; the credited reserve must dominate. The margin
    # tolerates concurrent allocations by other processes on a shared dev GPU.
    assert available >= 900 * MB, f"reserved-but-free blocks not credited (available={available / MB:.0f}MB)"

    torch.cuda.empty_cache()


@requires_cuda
def test_negative_budget_warns_and_names_locked_residents():
    """When the budget stays short after offloading, the first-pass warning must name what is
    still occupying the device — locked entries especially, since the offload cannot touch them."""
    torch.cuda.empty_cache()
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    cache = _make_cache(logger)

    cache.put("stuck", BigModule(256))
    rec_stuck = cache.get("stuck")
    cache.lock(rec_stuck, None)  # deliberately left locked

    free, _total = torch.cuda.mem_get_info(torch.device("cuda:0"))
    impossible_working = free + 10 * GB

    cache.put("victim", BigModule(64))
    rec_victim = cache.get("victim")
    cache.lock(rec_victim, impossible_working)
    try:
        # ModelCache wraps its logger in a PrefixedLoggerAdapter, so adapter.warning() reaches
        # the underlying (mock) logger as .log(WARNING, msg).
        warnings = [str(call.args[0]) for call in logger.warning.call_args_list]
        warnings += [
            str(call.args[1])
            for call in logger.log.call_args_list
            if call.args and call.args[0] == logging.WARNING and len(call.args) > 1
        ]
        budget_warnings = [message for message in warnings if "VRAM budget for 'victim' is short by" in message]

        assert budget_warnings, f"no budget-short warning emitted; warnings: {warnings}"
        assert "stuck=" in budget_warnings[0]
        assert "[locked]" in budget_warnings[0]
    finally:
        cache.unlock(rec_victim)
        cache.unlock(rec_stuck)
        torch.cuda.empty_cache()


@requires_cuda
def test_reclaimable_credit_withheld_under_expandable_segments(monkeypatch: pytest.MonkeyPatch):
    """Under expandable-segments mode the (reserved - allocated) figure counts intra-segment
    holes that empty_cache cannot reclaim and a large allocation cannot use — the credit must be
    withheld entirely (the env parse is authoritative: the mode is fixed before torch import)."""
    cache = _make_cache()

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert cache._get_reclaimable_allocator_bytes() == 0

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments: true")
    assert cache._get_reclaimable_allocator_bytes() == 0

    monkeypatch.delenv("PYTORCH_HIP_ALLOC_CONF")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    # With no allocator config the credit path is active again (>= 0 by construction).
    assert cache._get_reclaimable_allocator_bytes() >= 0


def test_physical_availability_shares_the_reclaimable_credit_policy(monkeypatch: pytest.MonkeyPatch):
    """`_get_physical_vram_available` (out-of-cache loads, `make_room_in_vram`) must budget from the
    same device measurement as `lock()`: ignoring the cache cap, but still crediting the allocator
    reserve only through `_get_reclaimable_allocator_bytes` — never the raw reserved-minus-allocated
    figure, which over-reports under expandable segments."""
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
        max_vram_cache_size_gb=1.0,
    )
    cache._execution_device = torch.device("cuda")  # policy only; every VRAM query below is patched out
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 * GB, 24 * GB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 * GB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 5 * GB)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {"inactive_split_bytes.all.current": GB})
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_HIP_ALLOC_CONF", raising=False)

    # The cap governs the cache's own budget (1 GB cap - 1 GB working - 2 GB in use)...
    assert cache._get_vram_available(None) == -2 * GB
    # ...but not an out-of-cache load: 4 GB free + (5 - 2 - 1 inactive-split) GB reclaimable - 1 GB working.
    assert cache._get_physical_vram_available() == 5 * GB

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert cache._get_physical_vram_available() == 3 * GB


def test_making_room_keeps_free_the_reserve_a_lock_with_that_working_memory_keeps(monkeypatch: pytest.MonkeyPatch):
    """A caller about to lock a model with `working_mem_bytes` asks `make_room_in_vram` with the same figure: the
    reserve is that request, but never less than `device_working_mem_gb`, exactly as the lock's."""
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    cache._execution_device = torch.device("cuda")  # policy only; every VRAM query below is patched out
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 * GB, 24 * GB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 * GB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 5 * GB)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {"inactive_split_bytes.all.current": GB})
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_HIP_ALLOC_CONF", raising=False)

    # 4 GB free + 2 GB reclaimable, less the reserve.
    assert cache.make_room_in_vram(GB) == 5 * GB
    assert cache.make_room_in_vram(GB, working_mem_bytes=GB // 2) == 5 * GB
    assert cache.make_room_in_vram(GB, working_mem_bytes=5 * GB // 2) == 7 * GB // 2


def test_the_windows_video_memory_budget_caps_the_measured_free_vram(monkeypatch: pytest.MonkeyPatch):
    """On Windows ROCm, torch reports the device total minus this process's usage. Windows pages allocations into
    shared system memory once the process passes its video-memory budget, so the budget's headroom is what the cache
    may plan with -- not the larger figure torch reports."""
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    cache._execution_device = torch.device("cuda")  # policy only; every VRAM query below is patched out
    monkeypatch.setattr(torch.version, "hip", "7.14.0")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (12 * GB, 16 * GB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 * GB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 2 * GB)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {"inactive_split_bytes.all.current": 0})
    monkeypatch.setattr("invokeai.backend.util.devices.video_memory_budget", lambda device: 11 * GB)

    # 11 GB budget - 4 GB live = 7 GB headroom, + 2 GB allocated - 1 GB working - 2 GB in use; not torch's 12 GB.
    assert cache._get_vram_available(None) == 6 * GB


@pytest.mark.parametrize("cache_cap_gb", [None, 12.0])
@pytest.mark.parametrize("reserve_vram_gb", [0.0, 1.5])
def test_reserve_vram_reduces_available_memory(
    monkeypatch: pytest.MonkeyPatch, cache_cap_gb: float | None, reserve_vram_gb: float
):
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        max_vram_cache_size_gb=cache_cap_gb,
        reserve_vram_gb=reserve_vram_gb,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    cache._execution_device = torch.device("cuda")  # Avoid requiring a physical GPU.
    monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, device: (8 * GB, 16 * GB)))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 * GB)
    monkeypatch.setattr(cache, "_get_reclaimable_allocator_bytes", lambda: 0)

    reserved_bytes = int(reserve_vram_gb * GB)
    expected_cache = (9 if cache_cap_gb is not None else 7) * GB - reserved_bytes
    assert cache._get_vram_available(None) == expected_cache
    assert cache._get_physical_vram_available() == 7 * GB - reserved_bytes


@pytest.mark.parametrize("peer_busy", [False, True], ids=["alone", "peer-device-busy"])
def test_offloading_under_expandable_segments_stops_once_enough_is_free(monkeypatch: pytest.MonkeyPatch, peer_busy):
    """Under expandable segments the driver sees an offloaded model's pages only after empty_cache(), and no
    allocator credit stands in for them. Re-measuring without it saw no progress and unloaded every unlocked model.

    `empty_cache` is peer-aware: while another generation device is mid-session it defers instead of releasing, so
    the measurement cannot see the offload at all and the freed bytes are credited to it directly."""
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    cache._execution_device = torch.device("cuda")  # policy only; every VRAM query below is patched out
    device = {"free": 0, "allocated": 12 * GB, "unmappable": 0}

    def move_to_ram(entry, bytes_to_free):
        device["allocated"] -= 4 * GB
        device["unmappable"] += 4 * GB
        return 4 * GB

    def empty_cache() -> EmptyCacheOutcome:
        if peer_busy:  # deferred: nothing is released, and the driver keeps reporting the old figure
            return EmptyCacheOutcome.DEFERRED
        device["free"] += device["unmappable"]
        device["unmappable"] = 0
        return EmptyCacheOutcome.RAN

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (device["free"], 16 * GB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: device["allocated"])
    monkeypatch.setattr(TorchDevice, "empty_cache", empty_cache)
    monkeypatch.setattr(cache, "_move_model_to_ram", MagicMock(side_effect=move_to_ram))
    for key in "ABC":
        entry = MagicMock(key=key, is_locked=False)
        entry.cached_model.total_bytes.return_value = 4 * GB
        cache._cached_models[key] = entry

    # 2 GB needed + 1 GB working memory: one 4 GB model is enough.
    assert cache._offload_unlocked_models(2 * GB) == 4 * GB
    assert cache._move_model_to_ram.call_count == 1


class TestReserveRelease:
    """When a lock hands torch's cached blocks back to the driver (`_release_allocator_blocks_for_reserve`).

    The reserve a lock budgets must be free for the driver too: cuDNN loads a convolution engine's kernel module into
    driver memory on first use, and on Windows a driver allocation that does not fit is retried indefinitely instead of
    failing. The driver's and torch's figures are faked, so this runs without a GPU.
    """

    @pytest.fixture(autouse=True)
    def _windows(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")

    @staticmethod
    def _cache(device: str) -> ModelCache:
        """A cache with the 0.1 GB default reserve, built for the CPU: a CUDA cache reads the card's properties."""
        cache = ModelCache(
            execution_device_working_mem_gb=0.1,
            enable_partial_loading=True,
            keep_ram_copy_of_weights=True,
            execution_device="cpu",
            storage_device="cpu",
            logger=MagicMock(),
            shared_cpu_weights=None,
        )
        cache._execution_device = torch.device(device)
        return cache

    def _release(self, monkeypatch, *, driver_free_mb: int, releasable_mb: int, working_mb, device="cuda") -> list:
        cache = self._cache(device)
        calls: list = []
        monkeypatch.setattr(
            TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, d: (driver_free_mb * MB, 24 * GB))
        )
        monkeypatch.setattr(cache, "_get_reclaimable_allocator_bytes", lambda: releasable_mb * MB)
        monkeypatch.setattr(model_cache_module, "expandable_segments_enabled", lambda: False)
        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda cls, force=False: calls.append(force)))
        cache._release_allocator_blocks_for_reserve(None if working_mb is None else working_mb * MB)
        return calls

    def test_a_short_reserve_with_releasable_blocks_is_released_past_a_busy_peer(self, monkeypatch):
        assert self._release(monkeypatch, driver_free_mb=2048, releasable_mb=3072, working_mb=4096) == [True]

    def test_a_reserve_that_is_driver_free_costs_nothing(self, monkeypatch):
        assert self._release(monkeypatch, driver_free_mb=4096, releasable_mb=3072, working_mb=4096) == []

    def test_slivers_left_by_a_partial_load_are_not_worth_a_sync(self, monkeypatch):
        assert self._release(monkeypatch, driver_free_mb=2048, releasable_mb=64, working_mb=4096) == []

    @pytest.mark.parametrize(("driver_free_mb", "expected"), [(80, [True]), (120, [])])
    def test_no_request_means_the_default_reserve(self, monkeypatch, driver_free_mb, expected):
        assert (
            self._release(monkeypatch, driver_free_mb=driver_free_mb, releasable_mb=1024, working_mb=None) == expected
        )

    @pytest.mark.parametrize("device", ["xpu", "mps"])
    def test_other_devices_are_left_alone(self, monkeypatch, device):
        assert self._release(monkeypatch, driver_free_mb=0, releasable_mb=4096, working_mb=4096, device=device) == []

    def test_off_windows_the_release_waits_for_a_busy_peer(self, monkeypatch):
        """Where a driver allocation that does not fit fails instead of hanging, a forced release would only bring
        back the cross-GPU empty_cache convoy."""
        monkeypatch.setattr(sys, "platform", "linux")
        assert self._release(monkeypatch, driver_free_mb=2048, releasable_mb=3072, working_mb=4096) == [False]

    def test_under_expandable_segments_the_unused_reserved_pages_count(self, monkeypatch):
        """The allocator's reclaimable figure is 0 there, but empty_cache() unmaps freed pages inside segments
        (the default on ROCm under Windows)."""
        cache = self._cache("cuda")
        calls: list = []
        monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, d: (2 * GB, 24 * GB)))
        monkeypatch.setattr(model_cache_module, "expandable_segments_enabled", lambda: True)
        monkeypatch.setattr(cache, "_get_reclaimable_allocator_bytes", lambda: 0)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 9 * GB)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 6 * GB)
        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda cls, force=False: calls.append(force)))

        cache._release_allocator_blocks_for_reserve(4 * GB)

        assert calls == [True]


@pytest.mark.slow
@requires_cuda
def test_lock_hands_cached_blocks_back_when_the_reserve_is_not_driver_free():
    """On a real card: torch holds most of the free memory in cached blocks, then a lock asks for a reserve that only
    those blocks can cover; afterwards torch holds nothing worth releasing. Needs a quiet GPU (it fills the card to
    within 1 GiB), hence `slow`.
    """
    torch.cuda.empty_cache()
    device = torch.device("cuda:0")
    # Slack in segments that other live tensors keep, which no release can return.
    baseline_unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    free, _total = torch.cuda.mem_get_info(device)
    if free < 4 * GB:
        pytest.skip("needs at least 4 GiB of free VRAM")
    cache = _make_cache()
    cache.put("A", BigModule(64))
    record = cache.get("A")
    chunk = 256 * MB
    blocks = [torch.empty(chunk, dtype=torch.uint8, device=device) for _ in range(int((free - GB) // chunk))]
    del blocks
    driver_free = torch.cuda.mem_get_info(device)[0]
    held_unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)

    cache.lock(record, driver_free + held_unused // 2)
    try:
        # Process-local, so another program on the card cannot decide the outcome. Read from the allocator itself: the
        # cache's reclaimable figure is 0 under expandable segments whether or not anything was released.
        unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        assert unused - baseline_unused < 256 * MB
    finally:
        cache.unlock(record)
        torch.cuda.empty_cache()


def _calibrating_cache(device: str, cap_gb: float | None) -> ModelCache:
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        max_vram_cache_size_gb=cap_gb,
        reserve_vram_gb=0.5,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
        shared_cpu_weights=None,
    )
    cache._execution_device = torch.device(device)  # policy only; every memory query below is patched out
    return cache


@pytest.mark.parametrize("cap_gb", [None, 8.0], ids=["uncapped", "capped"])
def test_a_calibration_on_a_shared_memory_device_plans_with_what_its_lock_budgets(
    monkeypatch: pytest.MonkeyPatch, cap_gb: float | None
):
    """On MPS the calibration's pre-lock offload moves nothing, so what is live stays live: the capacity it plans with
    is the lock's budget with the working memory given back. 10 GB available and 2 GB the driver holds, 3 GB live:
    9 GB, or 5 GB under an 8 GB cap; less the 0.5 GB reserve."""
    monkeypatch.setattr(model_cache_module.psutil, "virtual_memory", lambda: MagicMock(available=10 * GB))
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 2 * GB)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 3 * GB)
    cache = _calibrating_cache("mps", cap_gb)
    working = 4 * GB

    assert cache.calibration_capacity() == (8.5 if cap_gb is None else 4.5) * GB
    assert cache.calibration_capacity() == cache._get_vram_available(working) + working


def test_a_calibration_on_a_dedicated_card_counts_the_models_its_offload_moves_out(monkeypatch: pytest.MonkeyPatch):
    """6 GB free and 2 GB the resident models hold: the offload moves them out before the lock, so 8 GB, less the
    reserve."""
    monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, device: (6 * GB, 24 * GB)))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 2 * GB)

    assert _calibrating_cache("cuda", None).calibration_capacity() == 7.5 * GB
