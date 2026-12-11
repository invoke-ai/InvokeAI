"""Integrated-CUDA lock admission charges an entry's full bytes-left-to-move, even without a RAM copy.

A no-RAM-copy entry may own its CPU tensors or merely view them: many loads leave parameters as
views of the safetensors file mapping (single-file loads with `assign=True`, `from_pretrained` at
the stored dtype). Dropping a mapped view returns nothing to the pool - untouched pages were never
resident and touched ones are clean page cache the host sample already counts as available - so
the host figure falls by the device bytes as they land, and the demand is the whole move. Torch
cannot tell a mapped storage from an owned one, so the cache charges every no-RAM-copy entry the
full amount: the eviction ask, the minimum-weight admission and the move budget all see the whole
move, with no credit for what the entry's storage class might fund.
"""

import logging
import sys
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MB, ModelCache
from tests.backend.model_manager.conftest import patch_integrated_cuda


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return logger


@contextmanager
def _integrated_cuda():
    """Scope the shared integrated-CUDA patches to the test body."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        patch_integrated_cuda(monkeypatch)
        yield


def _make_cache(logger: MagicMock) -> ModelCache:
    return ModelCache(
        execution_device_working_mem_gb=0.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=False,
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

    The weights here are freshly allocated - an owned entry that would self-fund its move if torch
    could tell it apart from a file-mapped one - and the move spy models the other half of the
    ambiguity: a mapped move repays nothing behind itself, so the sample keeps falling as device
    bytes land. Reducing the charge for either storage class hands the move a budget above the
    live sample; the guard holds because the cache charges every no-RAM-copy entry the full move.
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
            cache._get_vram_available = MagicMock(side_effect=lambda *_args, **_kwargs: state["free"])  # type: ignore[method-assign]

            def mapped_move(_entry, budget, _max_bytes=None, working_mem_bytes=None):
                landed = min(budget, total - cached.cur_vram_bytes())
                state["free"] -= landed
                cached._cur_vram_bytes = (cached._cur_vram_bytes or 0) + landed
                return landed, False

            cache._move_model_to_vram = MagicMock(side_effect=mapped_move)  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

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
    monkeypatch.setattr(model_cache_module.sys, "platform", platform)
    with _integrated_cuda():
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

            # Free covers the largest in-flight module but not the whole move: only the uncredited,
            # full-size ask finds a shortfall here and reaches the eviction. Both platforms' offload
            # measurements read this host/device pair.
            cache._integrated_cuda_budget_limits = MagicMock(return_value=(int(4.5 * MB), sys.maxsize))  # type: ignore[method-assign]
            cache._move_model_to_vram = MagicMock(return_value=(0, False))  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            entry = cache._cached_models["m"]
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
            cache._get_vram_available = MagicMock(return_value=free)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache._move_model_to_vram = move  # type: ignore[method-assign]

            with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                cache.lock(entry, None)
            move.assert_not_called()
            assert "m" in cache._cached_models
        finally:
            cache.shutdown()


def _drive_integrated_lock_residency(mock_logger: MagicMock, *, repay: bool) -> tuple[bool, int, int]:
    """Lock one no-RAM-copy partial-load entry from 4.5 MB of free pool and report (settled,
    resident bytes, total bytes).

    The move spy stands in for the driver-less device and models the storage class the funding must
    tell apart without torch being able to: `repay=True` is an owned entry, whose CPU tensors are
    freed as they land so the pool gives the bytes back (the sample does not fall); `repay=False` is
    a file-mapped entry, whose move repays nothing, so the sample falls by exactly the landed bytes.
    """
    with _integrated_cuda():
        model = torch.nn.Sequential(_linear(1024), _linear(512))  # ~5.25 MB, all streamable
        cache = _make_cache(mock_logger)
        try:
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            assert isinstance(cached, CachedModelWithPartialLoad)
            total = cached.total_bytes()
            state = {"free": int(4.5 * MB)}
            assert state["free"] < total
            cache._get_vram_available = MagicMock(side_effect=lambda *_a, **_k: state["free"])  # type: ignore[method-assign]

            def move(_entry, budget, _max_bytes=None, working_mem_bytes=None):
                landed = min(budget, total - cached.cur_vram_bytes())
                state["free"] += landed if repay else -landed
                cached._cur_vram_bytes = (cached._cur_vram_bytes or 0) + landed
                return landed, False

            cache._move_model_to_vram = MagicMock(side_effect=move)  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]
            settled = cache.lock(entry, None)
            residency = cached.cur_vram_bytes()
            cache.unlock(entry)
            return settled, residency, total
        finally:
            cache.shutdown()


def test_integrated_cuda_owned_move_is_funded_to_full_residency_while_mapped_stops_partial(
    mock_logger: MagicMock,
):
    """Two locks from identical headroom: an owned-weights entry's move repays the pool behind it, so
    the funded re-sampling keeps admitting the next move and it converges to full residency; a
    file-mapped entry's move repays nothing, the sample drains, and it stops at a partial load rather
    than overselling the pool. The funding re-samples the pool as bytes land, so the owned repayment
    is captured and the mapped drain is never handed a budget above the live sample."""
    owned_settled, owned_resident, owned_total = _drive_integrated_lock_residency(mock_logger, repay=True)
    mapped_settled, mapped_resident, mapped_total = _drive_integrated_lock_residency(mock_logger, repay=False)

    assert owned_settled
    assert owned_resident == owned_total, (
        f"owned weights settled at {owned_resident / MB:.2f}MB of {owned_total / MB:.2f}MB: "
        "the move repays the pool but the budget was not re-sampled, so it stopped at the first sample"
    )
    assert mapped_settled
    assert 0 < mapped_resident < mapped_total, (
        f"mapped weights settled at {mapped_resident / MB:.2f}MB of {mapped_total / MB:.2f}MB: "
        "expected a partial load (the rest streams), not full or empty residency"
    )


def test_integrated_cuda_funded_move_never_overshoots_the_callers_pacing_cap(mock_logger: MagicMock):
    """One lock() call moves at most the caller's `max_move_bytes`, however many funded passes it runs.

    The funding loop re-samples between passes, and a budget below the pacing cap makes each pass
    budget-limited. If every pass is handed the full cap rather than what is left of the caller's
    budget, a later pass pushes the total past the cap and the caller's per-call bound is loosened by
    up to a whole pass. The owned (repaying) move keeps the pool sample high, so the loop would
    otherwise keep funding passes past the cap.
    """
    with _integrated_cuda():
        model = torch.nn.Sequential(_linear(1024), _linear(512), _linear(1024), _linear(256))
        cache = _make_cache(mock_logger)
        try:
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            assert isinstance(cached, CachedModelWithPartialLoad)
            total = cached.total_bytes()

            cap = 4 * MB
            budget = 3 * MB  # below the cap: every pass is budget-limited, not cap-limited
            assert budget < total
            cache._get_vram_available = MagicMock(side_effect=lambda *_a, **_k: budget)  # type: ignore[method-assign]

            def move(_entry, _budget, _max_bytes=None, working_mem_bytes=None):
                landed = min(_budget, total - cached.cur_vram_bytes(), _max_bytes or total)
                cached._cur_vram_bytes = (cached._cur_vram_bytes or 0) + landed
                return landed, False

            cache._move_model_to_vram = MagicMock(side_effect=move)  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            settled = cache.lock(entry, None, max_move_bytes=cap)

            assert settled is False, "a model larger than the pacing cap must report truncated"
            residency = cached.cur_vram_bytes()
            assert residency <= cap, (
                f"the funded move overshot the caller's {cap / MB:.2f}MB pacing cap: "
                f"{residency / MB:.2f}MB landed inside one lock() call"
            )
            cache.unlock(entry)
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
            with patch.object(cache, "_get_vram_available", return_value=model.scale.nbytes - 1):
                with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                    cache.lock(entry, None)
            assert model.scale.device.type == "cpu"
            assert cache.get("m") is entry
        finally:
            cache.shutdown()
