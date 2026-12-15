"""Integrated-CUDA lock admission charges an entry's full bytes-left-to-move, even without a RAM copy.

CPU weights may own their storage or view a file mapping. Neither guarantees that dropping a
tensor will return bytes to the shared pool. Admission charges the full destination up front.
Later passes can use whatever headroom the pool reports after the preceding move.
"""

import logging
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MB, ModelCache
from invokeai.backend.util import devices
from tests.backend.model_manager.conftest import patch_integrated_cuda


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return logger


@contextmanager
def _integrated_cuda(platform: str = "linux"):
    """Scope the shared integrated-CUDA patches to the test body."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        patch_integrated_cuda(monkeypatch, platform=platform)
        yield


def _make_cache(logger: MagicMock, *, keep_ram_copy: bool = False) -> ModelCache:
    return ModelCache(
        execution_device_working_mem_gb=0.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=keep_ram_copy,
        execution_device="cuda:0",
        storage_device="cpu",
        logger=logger,
        shared_cpu_weights=None,
        ram_budget=None,
    )


def _linear(n: int) -> torch.nn.Linear:
    """A float32 Linear with ~n*n*4 bytes of weights."""
    return torch.nn.Linear(n, n)


class _HeavyLeaf(torch.nn.Module):
    """A module `apply_custom_layers_to_model` does not patch: its raw parameter is a required
    (never-streamed) weight the cache must move onto the compute device."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n, n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.weight


def test_integrated_cuda_lock_of_a_no_ram_copy_entry_never_oversells_the_shared_pool(mock_logger: MagicMock):
    """The move budget stays within what the host sample currently reports, so the bytes the move
    lands can never exceed what the shared pool can cover.

    The move spy models a file mapping with no CPU release and no private-page growth.
    Each destination allocation reduces the shared pool by its size.
    """
    with _integrated_cuda():
        model = torch.nn.Sequential(
            _linear(1024),  # ~4.2MB of float32 weights
            _linear(512),  # ~1.0MB
        )
        cache = _make_cache(mock_logger)
        try:
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            assert isinstance(cached, CachedModelWithPartialLoad)
            assert cached.get_cpu_state_dict() is None
            total = cached.total_bytes()
            largest = 1024 * 1024 * 4 + 1024 * 4  # the ~4.2MB first module's weights + bias

            # Free above one in-flight module but below the whole move: a mapped move repays nothing
            # behind itself, so any budget above what the sample reports can land more than the pool
            # can cover.
            state = {"free": int(4.5 * MB)}
            assert largest <= state["free"] < total
            # Every sample reads the live figure the move-spy writes down to, so a decision made on a
            # stale (pre-fall) sample cannot quietly pass.
            cache.memory_manager._get_vram_available = MagicMock(side_effect=lambda *_args, **_kwargs: state["free"])  # type: ignore[method-assign]

            def mapped_move(_entry, budget, _max_bytes=None, working_mem_bytes=None):
                landed = min(budget, total - cached.cur_vram_bytes())
                state["free"] -= landed
                cached._cur_vram_bytes = (cached._cur_vram_bytes or 0) + landed
                return landed, False

            cache.memory_manager._move_model_to_vram = MagicMock(side_effect=mapped_move)  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)

            assert state["free"] >= 0, f"the move oversold the shared pool by {-state['free']} bytes"
            cache.unlock(entry)
        finally:
            cache.shutdown()


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_integrated_cuda_lock_asks_for_the_full_move_and_evicts_an_idle_neighbour(
    mock_logger: MagicMock, monkeypatch: pytest.MonkeyPatch, platform: str
):
    """The eviction ask is the full bytes-left-to-move, so a model that does not fit in the free
    pool takes an idle neighbour's room: a charge reduced by any self-funding credit would have
    left that neighbour alone.

    The neighbour is an ordinary unowned, unlocked admission (its first-use grace retired) with its
    weights resident; the move itself stands in for the driver-less device.
    """
    with _integrated_cuda(platform):
        neighbour = _linear(1024)  # ~4.2MB resident in the pool already
        model = torch.nn.Sequential(
            _linear(1024),  # ~4.2MB, the largest single module
            _linear(512),  # ~1.0MB
        )  # ~5.3MB to move in total
        cache = _make_cache(mock_logger)
        try:
            cache.put("n", neighbour)
            neighbour_entry = cache._cached_models["n"]
            neighbour_entry.awaiting_first_use = False
            neighbour_total = neighbour_entry.cached_model.total_bytes()
            assert neighbour_total < int(4.5 * MB) < 5.3 * MB
            neighbour_entry.cached_model._cur_vram_bytes = neighbour_total  # type: ignore[attr-defined]

            cache.put("m", model)

            # Only the Linux host or the Windows CUDA pool is tight. Sampling the other
            # platform's limit would leave the neighbour resident.
            tight = int(4.5 * MB)
            host, cuda = (tight, 8 * MB) if platform == "linux" else (8 * MB, tight)
            monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: host)
            monkeypatch.setattr(devices, "_windows_commit_available", lambda: 8 * MB)
            monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)
            cache.memory_manager._move_model_to_vram = MagicMock(return_value=(0, False))  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            entry = cache._cached_models["m"]
            with patch.object(devices.TorchDevice, "cuda_mem_get_info", return_value=(cuda, 8 * MB)):
                assert cache.lock(entry, None)

            assert "n" not in cache._cached_models, "the full-size eviction ask left the idle neighbour resident"
            assert "m" in cache._cached_models
            cache.unlock(entry)
        finally:
            cache.shutdown()


def test_integrated_cuda_lock_refuses_when_required_weights_exceed_the_free_pool(mock_logger: MagicMock):
    """Weights that must be on the compute device and do not fit in what the pool has free are
    refused before anything moves, whatever the entry's storage class could fund."""
    with _integrated_cuda():
        model = torch.nn.Sequential(
            _HeavyLeaf(1024),  # ~4.2MB required weight
            _HeavyLeaf(512),  # ~1.0MB required weight
            _linear(512),  # ~1.0MB, streamable
        )
        cache = _make_cache(mock_logger)
        try:
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            total = cached.total_bytes()

            free = int(4.5 * MB)
            assert free < total
            cache.memory_manager._get_vram_available = MagicMock(return_value=free)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache.memory_manager._move_model_to_vram = move  # type: ignore[method-assign]

            with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                cache.lock(entry, None)
            move.assert_not_called()
            assert "m" in cache._cached_models
        finally:
            cache.shutdown()


def _put_streamable_layers(cache: ModelCache) -> tuple[torch.nn.Sequential, CacheRecord]:
    """Meta exercises the real partial-load selection and assignment without a CUDA driver."""
    model = torch.nn.Sequential(*(torch.nn.Linear(512, 512, bias=False, dtype=torch.float32) for _ in range(4)))
    cache.put("m", model, execution_device=torch.device("meta"))
    return model, cache.get("m")


@pytest.mark.parametrize(
    ("release", "resident_layers"),
    [("immediate", (4,)), ("delayed", (1, 2)), ("retained", (1, 1))],
)
def test_integrated_cuda_funds_only_visible_source_releases(
    mock_logger: MagicMock, monkeypatch: pytest.MonkeyPatch, release: str, resident_layers: tuple[int, ...]
):
    """One layer fits after reserves. Immediate CPU release offsets its destination exactly.
    A delayed release can fund the next lock, while a retained CPU shadow never returns those bytes.
    """
    with _integrated_cuda():
        cache = _make_cache(mock_logger, keep_ram_copy=release == "retained")
        try:
            model, entry = _put_streamable_layers(cache)
            layer_bytes = model[0].weight.nbytes
            working = 2 * layer_bytes
            streaming = layer_bytes if release == "retained" else 0
            if streaming:
                assert entry.cached_model.get_cpu_state_dict() is not None
                monkeypatch.setattr(entry.cached_model, "weight_streaming_reserve_bytes", lambda available: streaming)
            released = 0

            def resident_bytes() -> int:
                return sum(p.nbytes for p in model.parameters() if p.is_meta)

            def host_available() -> int:
                destination = resident_bytes()
                returned = destination if release == "immediate" else released
                return working + streaming + layer_bytes - destination + returned

            monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)
            monkeypatch.setattr(cache.memory_manager, "_get_reclaimable_allocator_bytes", lambda: 0)
            for expected in resident_layers:
                settled = cache.lock(entry, working_mem_bytes=working)
                try:
                    assert settled
                    assert entry.cached_model.cur_vram_bytes() == resident_bytes() == expected * layer_bytes
                    assert host_available() >= working + streaming
                finally:
                    cache.unlock(entry)
                if release == "delayed":
                    released = resident_bytes()
        finally:
            cache.shutdown()


def test_integrated_cuda_funded_passes_share_the_callers_pacing_cap(mock_logger: MagicMock):
    """With two layers available per pass, a three-layer pacing cap leaves one for continuation."""
    with _integrated_cuda():
        cache = _make_cache(mock_logger)
        try:
            model, entry = _put_streamable_layers(cache)
            layer_bytes = model[0].weight.nbytes
            cap = 3 * layer_bytes
            with patch.object(cache.memory_manager, "_get_vram_available", return_value=2 * layer_bytes):
                settled = cache.lock(entry, None, max_move_bytes=cap)
                try:
                    assert sum(p.nbytes for p in model.parameters() if p.is_meta) == cap
                    assert not settled
                    assert cache.continue_lock(entry, None, max_move_bytes=cap)
                    assert all(p.is_meta for p in model.parameters())
                finally:
                    if entry.is_locked:
                        cache.unlock(entry)
        finally:
            cache.shutdown()


@pytest.mark.parametrize(
    ("available_layers", "pace_layers", "moved_layers"),
    [(1, 1, 0), (1, None, 4), (2, 3, 2)],
    ids=["buffer-at-cap", "buffer-funds-next-pass", "mixed-pass"],
)
def test_integrated_cuda_paces_buffers_with_weights_but_counts_only_resident_weights(
    mock_logger: MagicMock, available_layers: int, pace_layers: int | None, moved_layers: int
):
    """Immediate CPU release replenishes each pass. A buffer costs a layer of the first pass's pace."""
    with _integrated_cuda():
        cache = _make_cache(mock_logger)
        try:
            model = torch.nn.Sequential(*(torch.nn.Linear(512, 512, bias=False) for _ in range(4)))
            model.register_buffer("scale", torch.ones_like(model[0].weight), persistent=False)
            cache.put("m", model, execution_device=torch.device("meta"))
            entry = cache.get("m")
            layer_bytes = model.scale.nbytes
            pace = pace_layers * layer_bytes if pace_layers else None
            with patch.object(cache.memory_manager, "_get_vram_available", return_value=available_layers * layer_bytes):
                settled = cache.lock(entry, None, max_move_bytes=pace)
                try:
                    assert model.scale.is_meta
                    assert entry.cached_model.cur_vram_bytes() == moved_layers * layer_bytes
                    assert settled == (moved_layers == len(model))
                    if not settled:
                        assert cache.continue_lock(entry, None)
                    assert all(p.is_meta for p in model.parameters())
                    assert entry.cached_model.cur_vram_bytes() == len(model) * layer_bytes
                finally:
                    if entry.is_locked:
                        cache.unlock(entry)
        finally:
            cache.shutdown()


@pytest.mark.parametrize("pace", [0, -1])
def test_integrated_cuda_rejects_nonpositive_pacing_instead_of_requesting_continuation(mock_logger, pace):
    with _integrated_cuda():
        cache = _make_cache(mock_logger)
        try:
            _, entry = _put_streamable_layers(cache)
            with pytest.raises(ValueError, match="max_bytes must be positive"):
                cache.lock(entry, None, max_move_bytes=pace)
            assert not entry.is_locked
        finally:
            cache.shutdown()


def test_integrated_cuda_refuses_before_copying_non_persistent_buffers(mock_logger: MagicMock):
    with _integrated_cuda():
        model = torch.nn.Sequential(_linear(4))
        model.register_buffer("scale", torch.ones(16), persistent=False)
        cache = _make_cache(mock_logger)
        try:
            cache.put("m", model)
            entry = cache._cached_models["m"]
            with patch.object(cache.memory_manager, "_get_vram_available", return_value=model.scale.nbytes - 1):
                with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                    cache.lock(entry, None)
            assert model.scale.device.type == "cpu"
            assert cache.get("m") is entry
        finally:
            cache.shutdown()
