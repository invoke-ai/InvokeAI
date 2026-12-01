"""Integrated-CUDA lock admission charges an entry's full bytes-left-to-move, even without a RAM copy.

A no-RAM-copy entry may own its CPU tensors or merely view them: many loads leave parameters as
views of the safetensors file mapping (single-file loads with `assign=True`, `from_pretrained` at
the stored dtype). Dropping a mapped view returns nothing to the pool - untouched pages were never
resident and touched ones are clean page cache the host sample already counts as available - so
the host figure falls by the device bytes as they land, and the demand is the whole move. Torch
cannot tell a mapped storage from an owned one, so the cache charges every no-RAM-copy entry the
full amount rather than crediting a class it cannot identify.
"""

import logging
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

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


def test_integrated_cuda_lock_of_mapped_weights_never_oversells_the_shared_pool(mock_logger: MagicMock):
    """File-mapped weights free nothing when they move, so the lock must charge the full move.

    The host sample falls by the device bytes as they land (mapped pages are not owned RAM), so
    the budget handed to the move must stay within what the sample reported: an inflated budget
    lands more device bytes than the pool can cover and turns the move into a device OOM.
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

            def mapped_move(_entry, budget, _max_bytes=None):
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


def test_integrated_cuda_lock_of_owned_weights_is_charged_the_full_size_too(mock_logger: MagicMock):
    """Owned (RAM-allocated, not mapped) weights would self-fund the move, but torch exposes no way
    to tell a mapped storage from an owned one, so crediting them would silently misprice every
    mapped load. The conservative contract charges every no-RAM-copy entry alike: the eviction ask
    is the full bytes-left-to-move and the move budget never exceeds the sampled availability."""
    with _integrated_cuda():
        model = torch.nn.Sequential(
            _linear(1024),  # ~4.2MB, freshly allocated (owned) float32 weights
            _linear(512),
        )
        cache = _make_cache(mock_logger)
        try:
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            total = cached.total_bytes()

            free = 1 * MB
            cache._get_vram_available = MagicMock(return_value=free)  # type: ignore[method-assign]
            offload = MagicMock(return_value=0)
            cache._offload_unlocked_models = offload  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache._move_model_to_vram = move  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)

            assert offload.call_args.args[0] == total, "the eviction ask was reduced below the model's full size"
            # The integrated move budget carries no +MB tracking slack (unlike the dedicated-device
            # branch), so the conservative budget is exactly the sampled availability.
            assert move.call_args.args[1] == free, "the move budget is not the sampled availability exactly"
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
