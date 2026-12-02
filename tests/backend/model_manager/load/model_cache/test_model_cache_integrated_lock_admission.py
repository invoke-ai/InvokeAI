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
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MB, ModelCache
from invokeai.backend.util.devices import TorchDevice


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return logger


@contextmanager
def _integrated_cuda():
    """The integrated-CUDA classification and device-property stubs, so a driver-less lane runs."""
    patches = (
        patch("invokeai.backend.util.devices.device_is_integrated", return_value=True),
        patch(
            "invokeai.backend.model_manager.load.model_cache.model_cache.device_is_integrated_cuda",
            return_value=True,
        ),
        patch("torch.version.hip", None),
        patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=8 * 2**30)),
        patch.object(TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, device: (7 * 2**30, 8 * 2**30))),
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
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
