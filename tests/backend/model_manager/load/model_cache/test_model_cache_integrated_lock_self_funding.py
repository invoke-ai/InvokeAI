"""Locking an integrated-CUDA model whose weights already own bytes in the shared pool.

With no RAM copy, moving the model's weights onto the device frees the CPU copies behind the
move (see `_load_state_dict_with_jit_device_conversion`): the pool's net demand for the whole
move is the single largest module in flight, not the model's whole byte count. Asking the full
figure evicts idle neighbours the move never needed, partial-loads a model that fits, and the
minimum-weight admission can refuse one that fits.
"""

import logging
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MB, ModelCache
from invokeai.backend.util.devices import TorchDevice
from tests.backend.model_manager.load.model_cache.cached_model.utils import DummyModule

# The tests drive real device tensors through the real move code, so they need a CUDA device; on
# driver-less boxes the cache itself cannot be constructed.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return logger


def _patch_integrated_cuda():
    return (
        patch("invokeai.backend.util.devices.device_is_integrated", return_value=True),
        patch(
            "invokeai.backend.model_manager.load.model_cache.model_cache.device_is_integrated_cuda", return_value=True
        ),
        patch("torch.version.hip", None),
        patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=8 * 2**30)),
        patch.object(TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, device: (7 * 2**30, 8 * 2**30))),
    )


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
    (never-streamed) weight the cache must move onto the device. Each leaf is one module, so the
    required weights are not a single in-flight module by themselves."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n, n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.weight


def _largest_module_bytes(cached: CachedModelWithPartialLoad) -> int:
    state_dict = cached.model.state_dict()
    return max(
        sum(
            cached._state_dict_bytes[key]
            for key in module_keys
            if state_dict[key].device.type != cached.compute_device.type
        )
        for module_keys in cached._state_dict_keys_by_module_prefix.values()
    )


def test_integrated_cuda_lock_of_self_funding_model_does_not_evict_idle_neighbour_or_partial_loads(
    mock_logger: MagicMock,
):
    """205MB room, a 256MB model built on the CPU (no RAM copy): the move self-funds, so a smaller
    idle entry must stay and the model must lock fully (the reviewer's first simulation)."""
    cache = _make_cache(mock_logger)
    try:
        with _entered(_patch_integrated_cuda()):
            model = torch.nn.Sequential(
                _linear(5792),  # ~134MB of float32 weights
                _linear(8192),  # ~268MB: the largest single module
                _linear(4096),  # ~67MB
                _linear(64),  # negligible
            )
            cache.put("m", model)
            cache.put("idle", DummyModule())
            entry = cache._cached_models["m"]
            idle = cache._cached_models["idle"]
            idle.awaiting_first_use = False
            cached = entry.cached_model
            assert isinstance(cached, CachedModelWithPartialLoad)
            assert cached.get_cpu_state_dict() is None
            total = cached.total_bytes()
            largest = _largest_module_bytes(cached)
            assert largest < total

            # Shared-pool free, above one module in flight but below the model's full byte count.
            vram_available = largest + 2 * MB
            assert vram_available < total
            cache._get_vram_available = MagicMock(return_value=vram_available)  # type: ignore[method-assign]
            move = MagicMock(return_value=(total, False))
            cache._move_model_to_vram = move  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)

            assert "idle" in cache._cached_models, "a self-funding lock evicted an idle neighbour it did not need"
            move.assert_called_once()
            budget = move.call_args.args[1]
            assert budget >= total, f"move budget {budget} partial-loads a model the shared pool can hold"
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_lock_does_not_refuse_a_fitting_model_via_minimum_required_weights(
    mock_logger: MagicMock,
):
    """The minimum-weight admission must count the CPU bytes the move frees behind it: a model
    whose weights all must run, larger than free memory but self-funding, still locks (the
    reviewer's second simulation, the `_minimum_required_vram_bytes` variant)."""
    cache = _make_cache(mock_logger)
    try:
        with _entered(_patch_integrated_cuda()):
            model = torch.nn.Sequential(
                _HeavyLeaf(8192),  # ~268MB required weight: the largest single module
                _HeavyLeaf(5792),  # ~134MB required weight
                _HeavyLeaf(4096),  # ~67MB required weight
            )
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            assert isinstance(cached, CachedModelWithPartialLoad)
            total = cached.total_bytes()
            largest = _largest_module_bytes(cached)

            vram_available = largest + 2 * MB
            assert vram_available < total
            cache._get_vram_available = MagicMock(return_value=vram_available)  # type: ignore[method-assign]
            move = MagicMock(return_value=(total, False))
            cache._move_model_to_vram = move  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)
            move.assert_called_once()
            budget = move.call_args.args[1]
            assert budget >= total
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_lock_does_not_inflate_the_move_budget_when_one_module_does_not_fit(
    mock_logger: MagicMock,
):
    """The credit buys a move only if the pool can hold its single in-flight module outright: with no
    evictable neighbour and free memory below the largest module, the budget must stay at the
    measured availability (pre-fix) so the move selects nothing and degrades gracefully instead of
    OOMing (or hanging on WDDM) mid-transfer."""
    cache = _make_cache(mock_logger)
    try:
        with _entered(_patch_integrated_cuda()):
            model = torch.nn.Sequential(
                _linear(5792),  # ~134MB of float32 weights
                _linear(8192),  # ~268MB: the largest single module
                _linear(4096),  # ~67MB
            )
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            assert isinstance(cached, CachedModelWithPartialLoad)
            largest = _largest_module_bytes(cached)

            # Nothing else in the cache to evict: the sweep cannot meet even the in-flight-peak ask.
            vram_available = 0
            cache._get_vram_available = MagicMock(return_value=vram_available)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache._move_model_to_vram = move  # type: ignore[method-assign]
            cache._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)

            move.assert_called_once()
            budget = move.call_args.args[1]
            assert budget <= vram_available + MB, (
                f"move budget {budget / MB:.0f}MB inflates a pool with {vram_available / MB:.0f}MB free "
                f"below its largest module ({largest / MB:.0f}MB)"
            )
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_lock_still_refuses_when_the_required_module_itself_does_not_fit(
    mock_logger: MagicMock,
):
    """The minimum-weight admission must not credit when free memory is below the largest module:
    a required module bigger than the free pool OOMs the move regardless of what the rest of the
    model self-funds, so the uncapped figure must refuse."""
    cache = _make_cache(mock_logger)
    try:
        with _entered(_patch_integrated_cuda()):
            model = torch.nn.Sequential(
                _HeavyLeaf(5792),  # ~134MB required weight: the largest single module
                _linear(4096),  # ~67MB, streamable
                _linear(4096),  # ~67MB, streamable
                _linear(4096),  # ~67MB, streamable
            )
            cache.put("m", model)
            entry = cache._cached_models["m"]
            cached = entry.cached_model
            total = cached.total_bytes()
            largest = _largest_module_bytes(cached)
            # Free memory: below the largest module, above the required one's share alone minus
            # what the buggy credit adds; the model as a whole would otherwise fit the credit.
            vram_available = 100 * MB
            assert largest > vram_available
            assert largest < total
            cache._get_vram_available = MagicMock(return_value=vram_available)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache._move_model_to_vram = move  # type: ignore[method-assign]

            with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                cache.lock(entry, None)
            move.assert_not_called()
            assert "m" in cache._cached_models
    finally:
        cache.shutdown()


def _entered(patches):
    """Enter every patch of the `_patch_integrated_cuda` tuple as one context."""
    stack = ExitStack()
    for p in patches:
        stack.enter_context(p)
    return stack
