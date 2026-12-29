"""ModelCache behavior on integrated GPUs, where device and host memory share system RAM.

The automatic no-shadow policy and bounded device residency are covered for Intel Level Zero and
integrated CUDA devices. Both hardware classifiers are stubbed, so no integrated GPU is required.
"""

import gc
import itertools
import logging
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.cache_stats import CacheStats
from invokeai.backend.model_manager.load.model_cache.cached_model.bnb_state_dict import NF4_SERIALIZER_SCRATCH_BYTES
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
    HostMemoryAdmissionError,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import (
    GB,
    MB,
    MODEL_LOAD_LOCK,
    ModelCache,
    cuda_device_allocation_lock,
)
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.util import devices as devices_module
from invokeai.backend.util.devices import EmptyCacheOutcome, TorchDevice
from tests.backend.model_manager.conftest import patch_integrated_cuda
from tests.backend.model_manager.load.model_cache.cached_model.utils import DummyModule, real_nf4_layer


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return logger


def _make_cache(
    device: str,
    logger: MagicMock,
    enable_partial_loading: bool = False,
    keep_ram_copy_of_weights: bool = True,
) -> ModelCache:
    # ModelCache.__init__ sizes the RAM cache from the device's total VRAM (heuristic 2), which on
    # an xpu execution device reads torch.xpu.get_device_properties() -- an AssertionError on the
    # CPU-only torch builds CI runs. Stub a fixed total so construction works everywhere; the
    # tests patch the integrated-GPU probe around put() themselves.
    with patch.object(
        torch.xpu,
        "get_device_properties",
        create=True,
        return_value=SimpleNamespace(total_memory=8 * 2**30),
    ):
        return ModelCache(
            execution_device_working_mem_gb=1.0,
            enable_partial_loading=enable_partial_loading,
            keep_ram_copy_of_weights=keep_ram_copy_of_weights,
            execution_device=device,
            storage_device="cpu",
            logger=logger,
        )


@contextmanager
def _patch_integrated(is_integrated: bool | None):
    """Stub the Level Zero probe. None models a device whose type cannot be determined."""
    with patch("invokeai.backend.util.devices.xpu_device_is_integrated", return_value=is_integrated):
        yield


@contextmanager
def _patch_integrated_cuda(platform: str = "linux"):
    with pytest.MonkeyPatch.context() as monkeypatch:
        patch_integrated_cuda(monkeypatch, platform=platform)
        yield


def _make_cuda_cache(
    logger: MagicMock,
    enable_partial_loading: bool = False,
    keep_ram_copy: bool = True,
    max_vram_cache_size_gb: float | None = None,
    ram_budget: RamBudget | None = None,
    shared_cpu_weights: SharedCpuWeightsStore | None = None,
    working_mem_gb: float = 1.0,
) -> ModelCache:
    with _patch_integrated_cuda():
        return ModelCache(
            execution_device_working_mem_gb=working_mem_gb,
            enable_partial_loading=enable_partial_loading,
            keep_ram_copy_of_weights=keep_ram_copy,
            max_vram_cache_size_gb=max_vram_cache_size_gb,
            execution_device="cuda:0",
            storage_device="cpu",
            logger=logger,
            shared_cpu_weights=shared_cpu_weights,
            ram_budget=ram_budget,
        )


def _ignore_device_counters(cache: ModelCache) -> None:
    """Answer the CUDA allocator counters with zero, as a CPU-only build does. A test that sits on an
    exact budget boundary would otherwise depend on what earlier tests left in a real GPU's allocator."""
    cache.memory_manager._get_vram_in_use = lambda: 0  # type: ignore[method-assign]
    cache.memory_manager._get_reclaimable_allocator_bytes = lambda: 0  # type: ignore[method-assign]


def _logged_messages(logger: MagicMock) -> list[str]:
    """Every string the cache logged.

    ModelCache wraps the logger in a PrefixedLoggerAdapter, and LoggerAdapter funnels .warning()
    through the underlying logger's .log(level, msg), so asserting on .warning() alone silently
    matches nothing.
    """
    messages: list[str] = []
    for method in (logger.log, logger.warning, logger.info, logger.debug):
        for call in method.call_args_list:
            messages.extend(arg for arg in call.args if isinstance(arg, str))
    return messages


def test_integrated_gpu_drops_the_ram_copy(mock_logger: MagicMock):
    """The RAM copy is what makes full loading cost 2x on unified memory."""
    cache = _make_cache("xpu:0", mock_logger)
    try:
        with _patch_integrated(True):
            cache.put("m", DummyModule())
        assert cache._cached_models["m"].cached_model.get_cpu_state_dict() is None
    finally:
        cache.shutdown()


@pytest.mark.parametrize("is_integrated", [False, None], ids=["discrete", "type-unknown"])
def test_non_integrated_xpu_keeps_the_ram_copy(is_integrated: bool | None, mock_logger: MagicMock):
    """A discrete card has its own VRAM, and an undeterminable one keeps the existing behaviour."""
    cache = _make_cache("xpu:0", mock_logger)
    try:
        with _patch_integrated(is_integrated):
            cache.put("m", DummyModule())
        assert cache._cached_models["m"].cached_model.get_cpu_state_dict() is not None
    finally:
        cache.shutdown()


def test_cpu_execution_device_is_untouched(mock_logger: MagicMock):
    """CPU and MPS share memory too, but their behaviour here is deliberately out of scope."""
    cache = _make_cache("cpu", mock_logger)
    try:
        with patch.object(
            cache.memory_manager, "_get_physical_vram_available", side_effect=AssertionError("CPU capacity check")
        ):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            assert entry.cached_model.get_cpu_state_dict() is not None
            assert cache.lock(entry, None)
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_partial_loading_is_honoured_on_an_integrated_gpu():
    """Streaming is the only bounded loading path there: it respects vram_available, whereas the
    full-load path ignores it and overshooting is an uncatchable OOM-kill on Linux."""
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    cache = _make_cache("xpu:0", logger, enable_partial_loading=True)
    try:
        with _patch_integrated(True):
            cache.put("m", DummyModule())
        assert isinstance(cache._cached_models["m"].cached_model, CachedModelWithPartialLoad)
        # and it still streams without a RAM copy
        assert cache._cached_models["m"].cached_model.get_cpu_state_dict() is None
    finally:
        cache.shutdown()


@pytest.mark.parametrize("keep_ram_copy", [True, False])
def test_integrated_cuda_preserves_explicit_ram_copy_setting(keep_ram_copy: bool, mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=keep_ram_copy)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
        assert (cache._cached_models["m"].cached_model.get_cpu_state_dict() is not None) is keep_ram_copy
    finally:
        cache.shutdown()


def test_partial_loading_is_honoured_on_integrated_cuda(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
        assert isinstance(cache._cached_models["m"].cached_model, CachedModelWithPartialLoad)
    finally:
        cache.shutdown()


def test_integrated_cuda_partial_load_refuses_when_required_weights_do_not_fit_and_can_retry(
    mock_logger: MagicMock,
):
    """A minimum-weight shortfall raises before transfer and leaves the cache entry reusable."""
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True)
    _ignore_device_counters(cache)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=GB) as room,
        ):
            model = DummyModule()
            cache.put("m", model, execution_device=torch.device("meta"))
            entry = _entry(cache, "m")

            with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                cache.lock(entry, None)

            assert all(t.device.type == "cpu" for t in itertools.chain(model.parameters(), model.buffers()))
            assert cache._cached_models["m"] is entry
            assert not entry.is_locked

            room.return_value = GB + sum(t.nbytes for t in itertools.chain(model.parameters(), model.buffers()))
            assert cache.lock(entry, None)
            try:
                assert all(t.is_meta for t in itertools.chain(model.parameters(), model.buffers()))
            finally:
                cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_refused_minimum_weight_lock_does_not_serialize_bnb_state_dict(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            cached_model._bnb_parameter_keys.add("linear1.weight")
            cached_model._keys_in_modules_that_do_not_support_autocast = {"linear1.weight"}
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_ram = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_vram = MagicMock()  # type: ignore[method-assign]

            with patch.object(
                cached_model.model, "state_dict", side_effect=AssertionError("serialized BnB state")
            ) as serialize:
                with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                    cache.lock(entry, None)

            serialize.assert_not_called()
            cache.memory_manager._move_model_to_vram.assert_not_called()
            assert cache._cached_models["m"] is entry
            assert not entry.is_locked
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("requested_working_mem", "held_back_mb"),
    [(None, "3072"), (4 * GB, "4096")],
    ids=["configured-default", "lock-request"],
)
def test_integrated_cuda_min_weights_refusal_names_the_working_memory_holdback(
    mock_logger: MagicMock, requested_working_mem: int | None, held_back_mb: str
):
    """A min-weights shortfall that comes from the working-memory reserve must not read as "only
    0.00MB is available": the host RAM is free, the working-memory reservation is holding it back,
    and the refusal has to name both figures or the user hunts for memory they still have. The
    holdback is the one this lock applied: a request above `device_working_mem_gb` is priced as asked."""
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, working_mem_gb=3.0)
    _ignore_device_counters(cache)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=int(held_back_mb) * 2**20),
        ):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")

            with pytest.raises(
                torch.OutOfMemoryError,
                match=(
                    rf"only 0\.00MB is usable: {held_back_mb}\.00MB of host memory is free, with "
                    rf"{held_back_mb}\.00MB held back for working memory \(`device_working_mem_gb`\)\. .*Free up RAM"
                ),
            ):
                cache.lock(entry, requested_working_mem)

            assert cache._cached_models["m"] is entry
    finally:
        cache.shutdown()


def test_integrated_cuda_partial_relock_with_no_required_weights_tolerates_negative_availability(
    mock_logger: MagicMock,
):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            model = torch.nn.Sequential(torch.nn.Linear(2, 2))
            apply_custom_layers_to_model(model)
            cache.put("m", model)
            entry = _entry(cache, "m")
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_ram = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_vram = MagicMock(return_value=(0, False))  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)
            cache.memory_manager._move_model_to_ram.assert_not_called()
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_relock_does_not_unload_cached_full_model_without_shadow(mock_logger: MagicMock):
    """CPU fixture marks wrapper residency; it does not claim the tensors are on a GPU."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.cached_model._is_in_vram = True
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]
            cache.memory_manager._get_physical_vram_available = MagicMock(return_value=2**30)  # type: ignore[method-assign]
            full_unload = MagicMock(side_effect=AssertionError("copied a no-shadow model"))
            with (
                patch.object(entry.cached_model, "full_unload_from_vram", full_unload),
                patch.object(memory_manager, "_host_memory_available", return_value=0),
            ):
                assert cache.lock(entry, None)

            assert cache._cached_models["m"] is entry
            cache.unlock(entry)
            assert entry.is_locked is False
            full_unload.assert_not_called()
    finally:
        cache.shutdown()


def test_integrated_cuda_relock_keeps_resident_full_load_with_ram_shadow(mock_logger: MagicMock):
    """A full-load wrapper marked resident must not unload, then fail admission when loaded back."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            cache.put("m", torch.nn.Linear(4096, 4096, bias=False))
            entry = _entry(cache, "m")
            assert isinstance(entry.cached_model, CachedModelOnlyFullLoad)
            assert entry.cached_model.total_bytes() == 64 * 2**20
            assert entry.cached_model.get_cpu_state_dict() is not None

            # CPU-only fixture models the wrapper's resident state; no CUDA tensor transfer occurs.
            entry.cached_model._is_in_vram = True
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            available_samples = iter((-1, -1, 60 * 2**20))
            cache.memory_manager._get_vram_available = MagicMock(side_effect=lambda *_args: next(available_samples))  # type: ignore[method-assign]
            cache.memory_manager._get_physical_vram_available = MagicMock(
                return_value=1 - cache.memory_manager._working_mem_reserve(None)
            )  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            # Record the budget while still running the real move and refusal guard.
            move_budgets: list[int] = []
            move_model_to_vram = cache.memory_manager._move_model_to_vram

            def move_and_record(entry, budget, *args, **kwargs):
                move_budgets.append(budget)
                return move_model_to_vram(entry, budget, *args, **kwargs)

            cache.memory_manager._move_model_to_vram = move_and_record  # type: ignore[method-assign]
            assert cache.lock(entry, None)

            assert cache._cached_models["m"] is entry
            assert entry.cached_model.is_in_vram()
            assert entry.is_locked
            assert move_budgets == [0]
            assert not [
                message for message in _logged_messages(mock_logger) if "VRAM budget for 'm' is short" in message
            ]
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_partial_no_shadow_load_refuses_before_transfer(mock_logger: MagicMock):
    """CPU state-dict weights do not fit the shared pool; this tests admission, not GPU residency."""
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_ram = MagicMock(return_value=1)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache.memory_manager._move_model_to_vram = move  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            with pytest.raises(torch.OutOfMemoryError, match="minimum required weights"):
                cache.lock(entry, None)
            cache.memory_manager._move_model_to_ram.assert_not_called()
            move.assert_not_called()
            assert entry.cached_model.cur_vram_bytes() == 0
            assert cache._cached_models["m"] is entry
            assert not entry.is_locked
    finally:
        cache.shutdown()


def test_integrated_cuda_public_partial_unload_refuses_before_cpu_transfer(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            model = entry.cached_model.model
            cpu_state_dict = model.state_dict()
            model.state_dict = lambda: {key: SimpleNamespace(device=cache.execution_device) for key in cpu_state_dict}  # type: ignore[method-assign]
            entry.cached_model._cur_vram_bytes = entry.cached_model.total_bytes()
            cache.memory_manager._get_physical_vram_available = MagicMock(return_value=2**30)  # type: ignore[method-assign]
            with patch.object(memory_manager, "_host_memory_available", return_value=0):
                with pytest.raises(torch.OutOfMemoryError, match="host memory") as refusal:
                    cache.unload_model_from_vram(entry, entry.cached_model.total_bytes())
            assert type(refusal.value) is torch.OutOfMemoryError
            message = str(refusal.value)
            assert message.count("model 'm'") == 1
            assert f"Unloading {entry.cached_model.total_bytes() / (2**20):.2f}MB" in message
            assert "needs more than the 0.00MB available" in message
            assert "bytes" not in message

            assert "m" in cache._cached_models
            assert not entry.detached
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("integrated", "case", "warn"),
    [
        (False, "resident", False),
        (True, "resident", False),
        (False, "shed", True),
        (True, "shed", True),
        (False, "pending_buffer", True),
        (False, "continuation", False),
    ],
)
def test_partial_lock_budget_warning(integrated: bool, case: str, warn: bool, mock_logger: MagicMock):
    """Only the first pass warns when the reserve is short and weights or buffers still need moving."""
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, max_vram_cache_size_gb=2)
    _ignore_device_counters(cache)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "device_is_integrated_cuda", return_value=integrated),
            patch.object(memory_manager, "device_has_dedicated_vram", return_value=not integrated),
            patch.object(memory_manager, "_host_memory_available", return_value=8 * GB),
        ):
            model = torch.nn.Module()
            model.required = torch.nn.Parameter(torch.ones(1))
            if case in ("shed", "continuation"):
                model.optional = torch.nn.Linear(1, 1, bias=False)
            cache.put("m", model, execution_device=torch.device("meta"))
            entry = _entry(cache, "m")
            assert entry.cached_model.get_cpu_state_dict() is not None
            paced = case == "continuation"
            cap = model.required.nbytes if paced else None
            if paced:
                assert not cache.lock(entry, None, max_move_bytes=cap)
                assert model.optional.weight.device.type == "cpu"
            else:
                assert cache.lock(entry, None)
                cache.unlock(entry)
                assert entry.cached_model.cur_vram_bytes() == entry.cached_model.total_bytes()
                if case == "pending_buffer":
                    model.register_buffer("scratch", torch.ones(1), persistent=False)

            # The 2 GiB cap is 4 MiB short of the 1 GiB reserve even after shedding optional weights.
            def in_use() -> int:
                return GB + 4 * MB + entry.cached_model.cur_vram_bytes() - model.required.nbytes

            with (
                patch.object(cache.memory_manager, "_get_vram_in_use", in_use),
                patch.object(
                    cache.memory_manager, "_move_model_to_vram", wraps=cache.memory_manager._move_model_to_vram
                ) as move,
            ):
                if paced:
                    assert cache.continue_lock(entry, None, max_move_bytes=cap, stream_started_at=0.0)
                else:
                    assert cache.lock(entry, None)
            cache.unlock(entry)
            move.assert_called_once_with(entry, 0 if integrated else -3 * MB, cap, working_mem_bytes=None)
            assert model.required.is_meta
            assert entry.cached_model.cur_vram_bytes() == model.required.nbytes
            if case in ("shed", "continuation"):
                assert model.optional.weight.device.type == "cpu"
            if case == "pending_buffer":
                assert model.scratch.is_meta
            budget_warnings = [
                call.args[1]
                for call in mock_logger.log.call_args_list
                if call.args[0] == logging.WARNING and "VRAM budget" in call.args[1]
            ]
            assert len(budget_warnings) == int(warn)
            if warn:
                assert "VRAM budget for 'm' is short by 4MB" in budget_warnings[0]
    finally:
        cache.shutdown()


def _unload_to_shadow(cache_entry, _bytes_to_free):
    cache_entry.cached_model._cur_vram_bytes = 0
    return cache_entry.cached_model.total_bytes()


def test_integrated_cuda_partial_lock_refuses_zero_physical_room_and_can_retry(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelWithPartialLoad)
            cached_model._cur_vram_bytes = cached_model.total_bytes()
            cached_model.required_weight_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            cached_model.non_persistent_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]

            unload = MagicMock(side_effect=_unload_to_shadow)
            move = MagicMock(return_value=(0, False))
            cache.memory_manager._move_model_to_ram = unload  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_vram = move  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]
            physical_room = -cache.memory_manager._working_mem_reserve(None)
            cache.memory_manager._get_physical_vram_available = MagicMock(return_value=physical_room)  # type: ignore[method-assign]

            with pytest.raises(torch.OutOfMemoryError, match="physical shared memory"):
                cache.lock(entry, None)

            unload.assert_called_once()
            move.assert_not_called()
            assert entry.cached_model.cur_vram_bytes() == 0
            assert entry.cached_model.get_cpu_state_dict() is not None
            assert cache._cached_models["m"] is entry
            assert not entry.is_locked

            # The failed lock released its pin; increased physical room makes the same cached entry retryable.
            cache.memory_manager._get_physical_vram_available.return_value = physical_room + 1  # type: ignore[attr-defined]
            assert cache.lock(entry, None)
            move.assert_called_once()
            assert cache._cached_models["m"] is entry
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_partial_lock_allows_positive_physical_room_below_cache_budget(
    mock_logger: MagicMock,
):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, max_vram_cache_size_gb=0.5)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelWithPartialLoad)
            cached_model._cur_vram_bytes = cached_model.total_bytes()
            cached_model.required_weight_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            cached_model.non_persistent_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            # The cache budget is short, but one byte of physical room remains after the working reserve.
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]
            cache.memory_manager._integrated_cuda_budget_limits = MagicMock(return_value=(0, -1))  # type: ignore[method-assign]
            cache.memory_manager._get_physical_vram_available = MagicMock(  # type: ignore[method-assign]
                return_value=1 - cache.memory_manager._working_mem_reserve(None)
            )

            cache.memory_manager._move_model_to_ram = MagicMock(side_effect=_unload_to_shadow)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache.memory_manager._move_model_to_vram = move  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)
            move.assert_called_once()
            cache.memory_manager._integrated_cuda_budget_limits.assert_not_called()
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_partial_lock_counts_safe_allocator_credit_as_physical_room(
    mock_logger: MagicMock,
):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelWithPartialLoad)
            cached_model._cur_vram_bytes = cached_model.total_bytes()
            cached_model.required_weight_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            cached_model.non_persistent_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]

            cache.memory_manager._move_model_to_ram = MagicMock(side_effect=_unload_to_shadow)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache.memory_manager._move_model_to_vram = move  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            credit = cache.memory_manager._working_mem_reserve(None) - 1
            with (
                patch.object(TorchDevice, "integrated_cuda_memory_limits", return_value=(0, 0)),
                patch.object(cache.memory_manager, "_get_reclaimable_allocator_bytes", return_value=credit),
            ):
                # Raw pool room is zero; safe reclaimable credit leaves one physical byte less than the reserve.
                assert cache.memory_manager._get_physical_vram_available(None) == -1
                assert cache.lock(entry, None)

            move.assert_called_once()
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_partial_lock_skips_zero_working_reserve_guard(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.cached_model.required_weight_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            entry.cached_model.non_persistent_bytes_to_load = lambda: 0  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_ram = MagicMock(return_value=0)  # type: ignore[method-assign]
            move = MagicMock(return_value=(0, False))
            cache.memory_manager._move_model_to_vram = move  # type: ignore[method-assign]
            cache.memory_manager._get_physical_vram_available = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)
            cache.memory_manager._get_physical_vram_available.assert_not_called()
            move.assert_called_once()
            cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_healthy_full_load_lock_skips_physical_capacity_sample(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger)
    try:
        with _patch_integrated_cuda():
            cache.put("m", torch.nn.Linear(4, 4, bias=False))
            entry = _entry(cache, "m")
            entry.cached_model._is_in_vram = True
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=GB)  # type: ignore[method-assign]
            cache.memory_manager._get_physical_vram_available = MagicMock(
                side_effect=AssertionError("healthy lock sampled pool")
            )  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]

            assert cache.lock(entry, None)
            cache.memory_manager._get_physical_vram_available.assert_not_called()
            cache.unlock(entry)
    finally:
        cache.shutdown()


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["shadow", "no-shadow"])
def test_integrated_cuda_resident_full_load_refuses_zero_physical_room_and_can_retry(
    mock_logger: MagicMock, keep_ram_copy: bool
):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=keep_ram_copy)
    try:
        with _patch_integrated_cuda():
            cache.put("m", torch.nn.Linear(4, 4, bias=False))
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelOnlyFullLoad)
            cached_model._is_in_vram = True
            model = cached_model.model
            total_bytes = cached_model.total_bytes()
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]
            unload = MagicMock(side_effect=AssertionError("must preserve the resident full-load model"))
            cache.memory_manager._move_model_to_ram = unload  # type: ignore[method-assign]
            cache.memory_manager._release_allocator_blocks_for_reserve = MagicMock()  # type: ignore[method-assign]
            physical_room = -cache.memory_manager._working_mem_reserve(None)
            cache.memory_manager._get_physical_vram_available = MagicMock(return_value=physical_room)  # type: ignore[method-assign]

            with patch.object(cached_model, "full_load_to_vram", wraps=cached_model.full_load_to_vram) as full_load:
                with pytest.raises(torch.OutOfMemoryError, match="model 'm'.*physical shared memory"):
                    cache.lock(entry, None)

                full_load.assert_not_called()
                unload.assert_not_called()
                assert cached_model.cur_vram_bytes() == total_bytes
                assert cached_model.is_in_vram()
                assert cached_model.model is model
                assert cache._cached_models["m"] is entry
                assert not entry.is_locked

                # One byte of physical room is sufficient to retry the already-resident no-op lock.
                cache.memory_manager._get_physical_vram_available.return_value = physical_room + 1  # type: ignore[attr-defined]
                assert cache.lock(entry, None)
                full_load.assert_called_once_with()
                assert cached_model.cur_vram_bytes() == total_bytes
                assert cache._cached_models["m"] is entry
                cache.unlock(entry)
    finally:
        cache.shutdown()


def test_integrated_cuda_full_unload_refusal_names_model_once(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", torch.nn.Linear(1024, 1024, bias=False))
            entry = _entry(cache, "m")
            entry.cached_model._is_in_vram = True
            with patch.object(memory_manager, "_host_memory_available", return_value=0):
                with pytest.raises(torch.OutOfMemoryError) as refusal:
                    cache.unload_model_from_vram(entry, entry.cached_model.total_bytes())

            expected = entry.cached_model.total_bytes() / (2**20)
            assert str(refusal.value) == (
                f"Cannot unload model 'm' to host memory: Its {expected:.2f}MB resident tensors/state need more than "
                "the 0.00MB available."
            )
            assert str(refusal.value).count("model 'm'") == 1
            assert cache._cached_models["m"] is entry
            assert not entry.detached
    finally:
        cache.shutdown()


def test_integrated_cuda_full_unload_admits_shadow_missing_buffers(mock_logger: MagicMock):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            model = torch.nn.Linear(2, 2, bias=False)
            model.register_buffer("persistent", torch.ones(3), persistent=True)
            with FakeTensorMode():
                model.register_buffer(
                    "runtime_scale", torch.empty(7, dtype=torch.float32, device="cuda"), persistent=False
                )
            cache.put("m", model)
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelOnlyFullLoad)
            assert not cached_model.is_in_vram()
            assert cached_model.host_bytes_needed_for_full_unload() == 0
            cached_model._is_in_vram = True
            assert cached_model.host_bytes_needed_for_full_unload() == 7 * 4
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=7 * 4 - 1),
                patch.object(cached_model, "full_unload_from_vram") as unload,
            ):
                with pytest.raises(torch.OutOfMemoryError, match="resident tensors/state"):
                    cache.unload_model_from_vram(entry, cached_model.total_bytes())
            unload.assert_not_called()
            assert cache._cached_models["m"] is entry
            assert cached_model.is_in_vram()
    finally:
        cache.shutdown()


def test_integrated_cuda_full_unload_no_shadow_does_not_double_count_state_buffers(mock_logger: MagicMock):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            model = torch.nn.Linear(2, 2, bias=False)
            model.register_buffer("persistent", torch.ones(3), persistent=True)
            with FakeTensorMode():
                model.register_buffer(
                    "runtime_scale", torch.empty(7, dtype=torch.float32, device="cuda"), persistent=False
                )
            cache.put("m", model)
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelOnlyFullLoad)
            assert cached_model.get_cpu_state_dict() is None
            assert cached_model.total_bytes() == 16 + 12 + 28
            cached_model._is_in_vram = True
            assert cached_model.host_bytes_needed_for_full_unload() == 0
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=cached_model.total_bytes()),
                patch.object(cached_model, "full_unload_from_vram", return_value=cached_model.total_bytes()) as unload,
            ):
                assert cache.unload_model_from_vram(entry, cached_model.total_bytes()) == cached_model.total_bytes()
            unload.assert_called_once_with()
            assert cache._cached_models["m"] is entry
            assert cached_model.is_in_vram()
    finally:
        cache.shutdown()


@pytest.mark.parametrize("host_bytes", [28, 27], ids=["exact-fit", "one-byte-short"])
def test_integrated_cuda_full_unload_counts_shared_child_once_and_preserves_refusal(
    mock_logger: MagicMock, host_bytes: int
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            model = torch.nn.Module()
            child = torch.nn.Module()
            with FakeTensorMode():
                child.register_buffer(
                    "runtime_scale", torch.empty(7, dtype=torch.float32, device="cuda"), persistent=False
                )
            model.first = child
            model.second = child
            cache.put("m", model)
            entry = _entry(cache, "m")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelOnlyFullLoad)
            cached_model._is_in_vram = True
            assert cached_model.host_bytes_needed_for_full_unload() == 28
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=host_bytes),
                patch.object(cached_model, "full_unload_from_vram", return_value=28) as unload,
            ):
                if host_bytes == 28:
                    assert cache.unload_model_from_vram(entry, cached_model.total_bytes()) == 28
                    unload.assert_called_once_with()
                else:
                    with pytest.raises(torch.OutOfMemoryError, match="resident tensors/state"):
                        cache.unload_model_from_vram(entry, cached_model.total_bytes())
                    unload.assert_not_called()
            assert cache._cached_models["m"] is entry
            assert cached_model.is_in_vram()
    finally:
        cache.shutdown()


def test_integrated_cuda_make_room_prices_full_shadow_without_nonpersistent_buffers(
    mock_logger: MagicMock,
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            model = torch.nn.Linear(2, 2, bias=False)
            model.register_parameter("tied_weight", model.weight)
            with FakeTensorMode():
                model.register_buffer(
                    "runtime_scale", torch.empty(7, dtype=torch.float32, device="cuda"), persistent=False
                )
            with patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(1 << 20, 1 << 20)):
                cache.put("resident", model)
            entry = _entry(cache, "resident")
            entry.awaiting_first_use = False
            cached_model = entry.cached_model
            cached_model._is_in_vram = True
            assert cached_model.total_bytes() == 16 + 28
            assert cached_model.cpu_state_dict_bytes() == 16

            with (
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(0, 61)),
                patch.object(cache.memory_manager, "_get_physical_vram_available", return_value=61),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
                patch.object(memory_manager, "_host_memory_available", return_value=0),
                patch.object(cache, "_delete_cache_entry", wraps=cache._delete_cache_entry) as drop,
                MODEL_LOAD_LOCK.read_lock(),
            ):
                cache.make_room_in_vram(61)

            drop.assert_not_called()
            assert cache._cached_models["resident"] is entry
            assert cached_model.is_in_vram()
    finally:
        cache.shutdown()


@pytest.mark.parametrize("offload", ["except", "unlocked"])
def test_integrated_cuda_bulk_offload_skips_host_refused_entry_and_moves_later_entry(
    offload: str, mock_logger: MagicMock
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            refused_model = torch.nn.Linear(2, 2, bias=False)
            with FakeTensorMode():
                refused_model.register_buffer(
                    "runtime_scale", torch.empty(7, dtype=torch.float32, device="cuda"), persistent=False
                )
            with patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(1 << 20, 1 << 20)):
                cache.put("refused", refused_model)
                cache.put("movable", torch.nn.Linear(2, 2, bias=False))
            refused = _entry(cache, "refused")
            movable = _entry(cache, "movable")
            for entry in (refused, movable):
                entry.awaiting_first_use = False
                entry.cached_model._is_in_vram = True
            movable_bytes = movable.cached_model.total_bytes()

            with (
                patch.object(memory_manager, "_host_memory_available", return_value=0),
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN) as empty_cache,
            ):
                freed = (
                    cache.offload_models_from_vram_except(set())
                    if offload == "except"
                    else cache.offload_unlocked_models_from_vram()
                )

            assert freed == movable_bytes
            assert refused.cached_model.is_in_vram()
            assert not movable.cached_model.is_in_vram()
            empty_cache.assert_called_once()
    finally:
        cache.shutdown()


def test_integrated_cuda_explicit_offload_preserves_host_refused_entry(mock_logger: MagicMock):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            model = torch.nn.Linear(2, 2, bias=False)
            with FakeTensorMode():
                model.register_buffer(
                    "runtime_scale", torch.empty(7, dtype=torch.float32, device="cuda"), persistent=False
                )
            with patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(1 << 20, 1 << 20)):
                cache.put("refused", model)
            entry = _entry(cache, "refused")
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True

            with patch.object(memory_manager, "_host_memory_available", return_value=0):
                with pytest.raises(torch.OutOfMemoryError, match="host memory"):
                    cache.offload_model_from_vram("refused")

            assert cache._cached_models["refused"] is entry
            assert entry.cached_model.is_in_vram()
    finally:
        cache.shutdown()


@pytest.mark.parametrize("offload", ["explicit", "except", "unlocked"])
def test_integrated_cuda_offload_propagates_plain_transfer_oom(offload: str, mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            with patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(1 << 20, 1 << 20)):
                cache.put("failed", torch.nn.Linear(2, 2, bias=False))
            entry = _entry(cache, "failed")
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True

            with patch.object(
                entry.cached_model, "full_unload_from_vram", side_effect=torch.OutOfMemoryError("transfer")
            ):
                with pytest.raises(torch.OutOfMemoryError, match="transfer"):
                    if offload == "explicit":
                        cache.offload_model_from_vram("failed")
                    elif offload == "except":
                        cache.offload_models_from_vram_except(set())
                    else:
                        cache.offload_unlocked_models_from_vram()

            assert "failed" not in cache._cached_models
    finally:
        cache.shutdown()


def test_integrated_cuda_make_room_skips_shadow_host_refusal_and_tries_next_entry(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            cache.put("first", torch.nn.Linear(2, 2, bias=False))
            cache.put("second", torch.nn.Linear(4, 4, bias=False))
            first = _entry(cache, "first")
            second = _entry(cache, "second")
            first.awaiting_first_use = False
            second.awaiting_first_use = False
            first.cached_model._is_in_vram = True
            second.cached_model._is_in_vram = True

            second_unloaded = False

            def unload(entry, _bytes):
                nonlocal second_unloaded
                if entry is first:
                    try:
                        raise HostMemoryAdmissionError("host shortfall")
                    except HostMemoryAdmissionError as cause:
                        raise torch.OutOfMemoryError("wrapped host refusal") from cause
                entry.cached_model.full_unload_from_vram()
                second_unloaded = True
                return entry.cached_model.total_bytes()

            with (
                patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=unload) as move,
                patch.object(
                    cache.memory_manager,
                    "_integrated_cuda_budget_limits",
                    side_effect=lambda *_args, host_scratch=0: (48, 48) if second_unloaded else (0, 0),
                ),
                MODEL_LOAD_LOCK.read_lock(),
            ):
                assert cache.make_room_in_vram(48) > 0

            assert first.cached_model.is_in_vram()
            assert second.cached_model.is_in_vram() is False
            assert move.call_count == 2
    finally:
        cache.shutdown()


def test_integrated_cuda_make_room_propagates_plain_unload_oom_and_deletes_cache_entry(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            cache.put("m", torch.nn.Linear(2, 2, bias=False))
            entry = _entry(cache, "m")
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True
            with (
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(0, 0)),
                patch.object(
                    entry.cached_model, "full_unload_from_vram", side_effect=torch.OutOfMemoryError("transfer")
                ),
                MODEL_LOAD_LOCK.read_lock(),
            ):
                with pytest.raises(torch.OutOfMemoryError, match="transfer"):
                    cache.make_room_in_vram(48)
            assert "m" not in cache._cached_models
    finally:
        cache.shutdown()


def test_partial_loading_still_off_on_shared_memory_devices_we_do_not_own(mock_logger: MagicMock):
    """CPU and MPS keep their existing behaviour; this PR does not change other platforms."""
    cache = _make_cache("cpu", mock_logger, enable_partial_loading=True)
    try:
        cache.put("m", DummyModule())
        assert isinstance(cache._cached_models["m"].cached_model, CachedModelOnlyFullLoad)
    finally:
        cache.shutdown()


def test_full_load_without_a_ram_copy_moves_weights_instead_of_copying():
    """The point of dropping the RAM copy: the load must not materialise a second set of tensors.

    Asserted at the wrapper level, on CPU, since it is a property of CachedModelOnlyFullLoad
    rather than of device selection.
    """
    device = torch.device("cpu")
    kept = CachedModelOnlyFullLoad(DummyModule(), device, total_bytes=1, keep_ram_copy=True)
    dropped = CachedModelOnlyFullLoad(DummyModule(), device, total_bytes=1, keep_ram_copy=False)

    assert kept.get_cpu_state_dict() is not None
    assert dropped.get_cpu_state_dict() is None

    before = {id(p) for p in dropped.model.parameters()}
    dropped.full_load_to_vram()
    assert {id(p) for p in dropped.model.parameters()} == before


def test_native_integrated_cuda_ram_capacity_uses_shared_pool(mock_logger: MagicMock):
    with patch(
        "invokeai.backend.model_manager.load.model_cache.memory_manager.psutil.virtual_memory"
    ) as virtual_memory:
        virtual_memory.return_value.total = 128 * 2**30
        cache = _make_cuda_cache(mock_logger)
    try:
        assert cache.local_ram_cache_size_bytes == 7 * 2**30
    finally:
        cache.shutdown()


def test_native_integrated_cuda_ram_capacity_uses_cuda_allocation_total(mock_logger: MagicMock):
    """Spark's CUDA total includes the shared allocation pool; the device property can expose only the carveout."""
    with (
        patch("invokeai.backend.util.devices.device_is_integrated", return_value=True),
        patch(
            "invokeai.backend.model_manager.load.model_cache.memory_manager.device_is_integrated_cuda",
            return_value=True,
        ),
        patch("torch.version.hip", None),
        patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=8 * GB)),
        patch.object(TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, device: (20 * GB, 24 * GB))),
    ):
        cache = ModelCache(
            execution_device_working_mem_gb=1.0,
            enable_partial_loading=False,
            keep_ram_copy_of_weights=True,
            execution_device="cuda:0",
            storage_device="cpu",
            logger=mock_logger,
        )
    try:
        assert cache.local_ram_cache_size_bytes == 23 * GB
    finally:
        cache.shutdown()


@pytest.mark.parametrize(("cap", "expected"), [(4.0, 3), (0.0, 0)])
def test_native_integrated_cuda_ram_capacity_honors_vram_cap(mock_logger: MagicMock, cap, expected):
    with patch(
        "invokeai.backend.model_manager.load.model_cache.memory_manager.psutil.virtual_memory"
    ) as virtual_memory:
        virtual_memory.return_value.total = 128 * 2**30
        cache = _make_cuda_cache(mock_logger, max_vram_cache_size_gb=cap)
    try:
        assert cache.local_ram_cache_size_bytes == expected * GB
    finally:
        cache.shutdown()


def _offload_with_headroom(cache: ModelCache, request: int, headroom) -> int:
    def budget_limits(
        _working_mem_bytes: int | None, _capped: bool, trim_credit: int = 0, *, host_scratch: int = 0
    ) -> tuple[int, int]:
        assert host_scratch == 0
        return headroom() + trim_credit, sys.maxsize

    with (
        patch.object(cache.memory_manager, "_get_physical_vram_available", side_effect=lambda _working: headroom()),
        patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=budget_limits),
    ):
        return cache.memory_manager._offload_unlocked_models(request, honor_cap=False)


def _entry(cache: ModelCache, key: str):
    return cache._cached_models[key]


def test_oversized_model_on_an_integrated_gpu_raises_instead_of_being_oom_killed(mock_logger: MagicMock):
    """A shared-memory device cannot survive overshooting: the kernel SIGKILLs the process, so
    there is no exception to catch and nothing actionable in the log. Refuse up front instead, as
    exactly `torch.OutOfMemoryError` (the queue reports the class name as the item's error type),
    and keep the entry: nothing was moved."""
    cache = _make_cache("xpu:0", mock_logger)
    try:
        with _patch_integrated(True):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            with pytest.raises(torch.OutOfMemoryError, match="shares memory with the CPU") as refusal:
                cache.memory_manager._move_model_to_vram(entry, vram_available=0)
            assert type(refusal.value) is torch.OutOfMemoryError
            assert cache._cached_models.get("m") is entry
    finally:
        cache.shutdown()


def test_relocking_a_resident_model_on_an_integrated_gpu_is_not_refused(mock_logger: MagicMock):
    """The guard must compare the bytes still to be moved, not the model's total.

    A resident model's weights occupy the same DRAM that vram_available is read from, so once
    loaded, any model bigger than what is left will always have total > available. lock() runs
    on every use, and full_load_to_vram() is a no-op for a resident model -- comparing the total
    would refuse the re-lock of a healthy model on every other generation.
    """
    cache = _make_cache("xpu:0", mock_logger)
    try:
        with _patch_integrated(True):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            # Present the model as already resident without needing Intel hardware.
            entry.cached_model._is_in_vram = True
            assert entry.cached_model.cur_vram_bytes() == entry.cached_model.total_bytes()
            # Free memory is now smaller than the model (it is the model); the re-lock must pass.
            assert cache.memory_manager._move_model_to_vram(entry, vram_available=0) == (0, False)
            assert "m" in cache._cached_models
    finally:
        cache.shutdown()


def test_oversized_model_on_integrated_cuda_raises_before_full_load(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            with pytest.raises(torch.OutOfMemoryError, match="shares memory with the CPU"):
                cache.memory_manager._move_model_to_vram(_entry(cache, "m"), vram_available=0)
    finally:
        cache.shutdown()


def test_integrated_cuda_full_load_refusal_keeps_the_cache_entry(mock_logger: MagicMock):
    """The shared-memory guard refuses before moving anything, so the model is not in a bad state:
    unlike a failed mid-move load, the entry must stay cached (as the partial-load min-weights
    refusal already keeps its entry) for a later retry once RAM frees up.

    The refusal is exactly `torch.OutOfMemoryError`: the queue reports the exception's class name
    as the item's error type, and the UI shows its out-of-memory help for that name only."""
    cache = _make_cuda_cache(mock_logger)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]

            with pytest.raises(torch.OutOfMemoryError, match="shares memory with the CPU") as refusal:
                cache.lock(entry, None)

            assert type(refusal.value) is torch.OutOfMemoryError
            assert cache._cached_models.get("m") is entry
            assert not entry.detached
            assert not entry.is_locked
            assert any("VRAM budget for 'm' is short by" in message for message in _logged_messages(mock_logger))
    finally:
        cache.shutdown()


@pytest.mark.parametrize("distinct_cb", [False, True], ids=["aliased-CB", "separate-CB"])
def test_integrated_cuda_no_shadow_int8_full_unload_admits_row_scales(mock_logger: MagicMock, distinct_cb: bool):
    pytest.importorskip("bitsandbytes")

    from invokeai.backend.quantization.bnb_llm_int8 import InvokeLinear8bitLt

    layer = InvokeLinear8bitLt(64, 256, bias=False, has_fp16_weights=False)
    weight = torch.zeros(256, 64, dtype=torch.int8)
    layer.load_state_dict({"weight": weight, "SCB": torch.ones(256, dtype=torch.float32)})
    layer.weight.CB = weight.clone() if distinct_cb else weight.view_as(weight)
    expected = (2 if distinct_cb else 1) * 64 * 256 + 256 * 4
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            cache.put("int8", torch.nn.Sequential(layer))
            entry = _entry(cache, "int8")
            cached = entry.cached_model
            cached._is_in_vram = True
            with patch.object(cached, "full_unload_from_vram", wraps=cached.full_unload_from_vram) as unload:
                with patch.object(memory_manager, "_host_memory_available", return_value=expected - 1):
                    with pytest.raises(torch.OutOfMemoryError, match="resident tensors/state"):
                        cache.unload_model_from_vram(entry, expected)
                unload.assert_not_called()
                assert cached.is_in_vram()
                assert cache._cached_models["int8"] is entry
                with patch.object(memory_manager, "_host_memory_available", return_value=expected):
                    assert cache.unload_model_from_vram(entry, expected) == expected
                unload.assert_called_once_with()
                assert not cached.is_in_vram()
    finally:
        cache.shutdown()


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["shadow", "no-shadow"])
def test_integrated_cuda_nf4_full_load_and_unload_admit_quant_state(mock_logger: MagicMock, keep_ram_copy: bool):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=keep_ram_copy, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            layer = real_nf4_layer(compress_statistics=False)
            packed_weight, quant_state = layer.weight, layer.weight.quant_state
            model = torch.nn.Sequential(layer)
            expected_bytes = packed_weight.nbytes + quant_state.absmax.nbytes + quant_state.code.nbytes
            cache.put("nf4", model)
            entry = _entry(cache, "nf4")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelOnlyFullLoad)
            if keep_ram_copy:
                assert cached_model.get_cpu_state_dict() is not None
            else:
                assert cached_model.get_cpu_state_dict() is None

            load_calls = 0

            def simulate_load() -> int:
                nonlocal load_calls
                load_calls += 1
                cached_model._is_in_vram = True
                return expected_bytes

            with patch.object(cached_model, "full_load_to_vram", side_effect=simulate_load) as load:
                with pytest.raises(torch.OutOfMemoryError, match="shares memory with the CPU"):
                    cache.memory_manager._move_model_to_vram(entry, expected_bytes - 1)
                assert load_calls == 0
                assert cached_model.total_bytes() == expected_bytes
                assert cache._cached_models.get("nf4") is entry
                assert not entry.detached
                assert not cached_model.is_in_vram()

                assert cache.memory_manager._move_model_to_vram(entry, expected_bytes) == (expected_bytes, False)
                load.assert_called_once_with()
                assert cached_model.cur_vram_bytes() == expected_bytes
                assert cached_model.is_in_vram()

            unload_calls = 0

            def simulate_unload() -> int:
                nonlocal unload_calls
                unload_calls += 1
                cached_model._is_in_vram = False
                return expected_bytes

            cached_model._is_in_vram = True
            host_bytes_needed = 0 if keep_ram_copy else expected_bytes
            host_bytes_short = max(host_bytes_needed - 1, 0)
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=host_bytes_short),
                patch.object(cached_model, "full_unload_from_vram", side_effect=simulate_unload) as unload,
            ):
                if keep_ram_copy:
                    assert cached_model.host_bytes_needed_for_full_unload() == 0
                    assert cache.unload_model_from_vram(entry, expected_bytes) == expected_bytes
                    unload.assert_called_once_with()
                    assert unload_calls == 1
                    assert not cached_model.is_in_vram()
                else:
                    with pytest.raises(torch.OutOfMemoryError, match="resident tensors/state"):
                        cache.unload_model_from_vram(entry, expected_bytes)
                    unload.assert_not_called()
                    assert unload_calls == 0
                    assert cached_model.is_in_vram()
                    assert cache._cached_models.get("nf4") is entry
                    assert not entry.detached

            if not keep_ram_copy:
                with (
                    patch.object(memory_manager, "_host_memory_available", return_value=expected_bytes),
                    patch.object(cached_model, "full_unload_from_vram", side_effect=simulate_unload) as unload,
                ):
                    assert cache.unload_model_from_vram(entry, expected_bytes) == expected_bytes
                    unload.assert_called_once_with()
                    assert unload_calls == 1
                    assert not cached_model.is_in_vram()
    finally:
        cache.shutdown()


def test_integrated_cuda_nf4_shadow_unload_admits_nested_quant_offset(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            layer = real_nf4_layer(compress_statistics=True)
            quant_state = layer.weight.quant_state
            model = torch.nn.Sequential(layer)
            assert quant_state.offset is not None and quant_state.offset.nbytes == 4
            cache.put("nf4-nested", model)
            entry = _entry(cache, "nf4-nested")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelOnlyFullLoad)
            cpu_shadow = cached_model.get_cpu_state_dict()
            assert cpu_shadow is not None
            assert "0.weight.quant_state.bitsandbytes__nf4" in cpu_shadow

            unload_calls = 0

            def simulate_unload() -> int:
                nonlocal unload_calls
                unload_calls += 1
                cached_model._is_in_vram = False
                return cached_model.total_bytes()

            cached_model._is_in_vram = True
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=3),
                patch.object(cached_model, "full_unload_from_vram", side_effect=simulate_unload) as unload,
            ):
                with pytest.raises(torch.OutOfMemoryError, match="resident tensors/state"):
                    cache.unload_model_from_vram(entry, cached_model.total_bytes())
            unload.assert_not_called()
            assert unload_calls == 0
            assert cache._cached_models.get("nf4-nested") is entry
            assert not entry.detached
            assert cached_model.is_in_vram()

            assert cached_model.host_bytes_needed_for_full_unload() == 4
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=4),
                patch.object(cached_model, "full_unload_from_vram", side_effect=simulate_unload) as unload,
            ):
                assert cache.unload_model_from_vram(entry, cached_model.total_bytes()) == cached_model.total_bytes()
            unload.assert_called_once_with()
            assert unload_calls == 1
            assert not cached_model.is_in_vram()
    finally:
        cache.shutdown()


@pytest.mark.parametrize("host_bytes_delta", [0, -1], ids=["exact-fit", "one-byte-short"])
def test_integrated_cuda_partial_nf4_shadow_unload_admits_nested_quant_offset(
    mock_logger: MagicMock, host_bytes_delta: int, monkeypatch: pytest.MonkeyPatch
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=True, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            layer = real_nf4_layer(compress_statistics=True)
            model = torch.nn.Sequential(layer)
            offset = layer.weight.quant_state.offset
            assert offset is not None and offset.device.type == "cpu" and offset.nbytes == 4
            cache.put("partial-nf4-nested", model)
            entry = _entry(cache, "partial-nf4-nested")
            cached_model = entry.cached_model
            assert isinstance(cached_model, CachedModelWithPartialLoad)
            cpu_shadow = cached_model.get_cpu_state_dict()
            assert cpu_shadow is not None
            cpu_shadow_snapshot = dict(cpu_shadow)
            marker_key = "0.weight.quant_state.bitsandbytes__nf4"
            assert marker_key in cpu_shadow

            expected_bytes = cached_model.total_bytes()
            expected_host_bytes = NF4_SERIALIZER_SCRATCH_BYTES
            host_bytes = expected_host_bytes + host_bytes_delta
            cpu_state_dict = model.state_dict()
            with FakeTensorMode():
                offload_state_dict = {
                    key: tensor
                    if key == marker_key
                    else torch.empty(tensor.shape, dtype=tensor.dtype, device=cached_model.compute_device)
                    for key, tensor in cpu_state_dict.items()
                }
            cached_model._cur_vram_bytes = expected_bytes
            transfer = MagicMock()
            state_dict_calls = 0

            def tracked_state_dict(*_args, **_kwargs):
                nonlocal state_dict_calls
                state_dict_calls += 1
                return offload_state_dict

            with monkeypatch.context() as scoped_patch:
                # Fake device residency on CPU CI while leaving the retained real BnB shadow intact.
                scoped_patch.setattr(model, "state_dict", tracked_state_dict)
                scoped_patch.setattr(cached_model, "_state_dict_for_residency", lambda: offload_state_dict)
                scoped_patch.setattr(cached_model, "_load_state_dict_with_device_conversion", transfer)
                with patch.object(memory_manager, "_host_memory_available", return_value=host_bytes):
                    if host_bytes == expected_host_bytes:
                        assert cache.unload_model_from_vram(entry, expected_bytes) == expected_bytes
                    else:
                        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
                            cache.unload_model_from_vram(entry, expected_bytes)

            if host_bytes == expected_host_bytes:
                transfer.assert_called_once()
                assert state_dict_calls == 1
                assert cached_model.cur_vram_bytes() == 0
            else:
                transfer.assert_not_called()
                assert state_dict_calls == 0
                assert cached_model.cur_vram_bytes() == expected_bytes
                assert cache._cached_models.get("partial-nf4-nested") is entry
                assert not entry.detached
                assert cached_model.get_cpu_state_dict() is cpu_shadow
                assert all(cpu_shadow[key] is value for key, value in cpu_shadow_snapshot.items())
    finally:
        cache.shutdown()


def test_integrated_cuda_full_load_refusal_survives_a_failing_host_sampler(mock_logger: MagicMock):
    """The host-memory diagnostic runs while the guard is raising. A sampler that fails at that
    instant must not replace the actionable refusal with the sampler's own error, and the entry
    nothing touched stays cached."""
    cache = _make_cuda_cache(mock_logger)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            with patch.object(memory_manager, "_host_memory_available", side_effect=OSError("sample failed")):
                with pytest.raises(
                    torch.OutOfMemoryError,
                    match=r"host memory could not be sampled.*shares memory with the CPU",
                ):
                    cache.memory_manager._move_model_to_vram(entry, vram_available=0)

            assert cache._cached_models.get("m") is entry
            assert not entry.detached
    finally:
        cache.shutdown()


def test_integrated_cuda_refusal_names_the_vram_cache_cap_when_it_binds(mock_logger: MagicMock):
    """With 30GB free and a 2GB `max_cache_vram_gb`, the cap -- not free RAM -- is what binds the
    budget. The refusal names the cap by the key the user sets, and its advice is to raise the cap:
    "free up RAM" would send the user after memory they already have free."""
    cache = _make_cuda_cache(mock_logger, max_vram_cache_size_gb=2.0)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=30 * GB),
        ):
            cache.put("m", DummyModule())
            with pytest.raises(torch.OutOfMemoryError) as refusal:
                cache.memory_manager._move_model_to_vram(_entry(cache, "m"), vram_available=0)

        message = str(refusal.value)
        assert "30720.00MB of host memory is free" in message
        assert "`max_cache_vram_gb` limits the cache, working memory included, to 2048.00MB" in message
        assert "Raise or unset `max_cache_vram_gb`" in message
        assert "Free up RAM" not in message
    finally:
        cache.shutdown()


@pytest.mark.parametrize("drift", [4096, -4096], ids=["rising", "falling"])
def test_integrated_cuda_refusal_leaves_out_a_vram_cache_cap_that_does_not_bind(mock_logger: MagicMock, drift: int):
    """A 64GB cap on a host with 2GB free limits nothing: free RAM is what is short, so the refusal
    says to free RAM and does not point the user at a setting that would change nothing. Free RAM
    moves between reads (here by a page each time, either way), and that must not make the cap look
    binding."""
    cache = _make_cuda_cache(mock_logger, max_vram_cache_size_gb=64.0)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", side_effect=itertools.count(2 * GB, drift)),
        ):
            cache.put("m", DummyModule())
            with pytest.raises(torch.OutOfMemoryError) as refusal:
                cache.memory_manager._move_model_to_vram(_entry(cache, "m"), vram_available=0)

        message = str(refusal.value)
        assert "max_cache_vram_gb" not in message
        assert "Free up RAM" in message
    finally:
        cache.shutdown()


def test_integrated_cuda_refusal_names_the_bytes_already_on_the_device_under_a_binding_cap(mock_logger: MagicMock):
    """What the cache already holds on the device counts against `max_cache_vram_gb`. Without that
    figure the sentence does not add up: a 4GB cap less 1GB of working memory reads as 3GB of room
    when 1GB of locked models leaves 2GB."""
    cache = _make_cuda_cache(mock_logger, max_vram_cache_size_gb=4.0)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=30 * GB),
            patch.object(cache.memory_manager, "_get_vram_in_use", return_value=1 * GB),
        ):
            cache.put("m", DummyModule())
            with pytest.raises(
                torch.OutOfMemoryError,
                match=r"to 4096\.00MB, of which 1024\.00MB is already in use on the device\. ",
            ):
                cache.memory_manager._move_model_to_vram(_entry(cache, "m"), vram_available=0)
    finally:
        cache.shutdown()


@pytest.mark.parametrize("sampler_fails", [False, True])
def test_integrated_xpu_refusal_names_a_set_vram_cache_cap(mock_logger: MagicMock, sampler_fails: bool):
    """Off integrated CUDA a set `max_cache_vram_gb` is the whole budget, whatever RAM is free, so
    a refusal there always names it: freeing RAM cannot change the outcome. That holds when the
    host figure cannot be sampled for the message, since the budget never read it."""
    cache = _make_cache("xpu:0", mock_logger)
    cache.memory_manager._max_vram_cache_size_gb = 1.0
    sampler = {"side_effect": OSError("sample failed")} if sampler_fails else {"return_value": 30 * GB}
    try:
        with (
            _patch_integrated(True),
            patch.object(memory_manager, "_host_memory_available", **sampler),
        ):
            cache.put("m", DummyModule())
            with pytest.raises(torch.OutOfMemoryError) as refusal:
                cache.memory_manager._move_model_to_vram(_entry(cache, "m"), vram_available=0)

        message = str(refusal.value)
        assert "`max_cache_vram_gb` limits the cache, working memory included, to 1024.00MB" in message
        assert "Raise or unset `max_cache_vram_gb`" in message
    finally:
        cache.shutdown()


class _ModuleWithRequiredBuffer(torch.nn.Module):
    """About 4MB of weights, with a root buffer that has to be on the device before the model can run."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1024, 1024)
        self.register_buffer("scale", torch.ones(64))


def test_integrated_cuda_min_weights_refusal_excludes_unfunded_streaming_copies(mock_logger: MagicMock, fake_streaming):
    """Even without asynchronous copies the mandatory buffer cannot fit. Name the actual working reserve."""
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, working_mem_gb=3.0)
    _ignore_device_counters(cache)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=3 * GB),
            patch.object(weight_streaming, "STREAM_BUDGET_BYTES", 2 * MB),
        ):
            cache.put("m", _ModuleWithRequiredBuffer())
            entry = _entry(cache, "m")

            with pytest.raises(
                torch.OutOfMemoryError,
                match=r"only 0\.00MB is usable: 3072\.00MB of host memory is free, with 3072\.00MB held back "
                r"for working memory \(`device_working_mem_gb`\)",
            ):
                cache.lock(entry, None)
    finally:
        cache.shutdown()


def test_integrated_cuda_refusal_names_reserve_vram_gb_apart_from_working_memory(mock_logger: MagicMock):
    """`reserve_vram_gb` is held back on top of the working memory and is a setting of its own: the
    refusal prices each under its own name, so lowering either is an informed choice."""
    cache = _make_cuda_cache(mock_logger, working_mem_gb=3.0)
    cache.memory_manager._reserve_vram_gb = 2.0
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=5 * GB),
        ):
            cache.put("m", DummyModule())
            with pytest.raises(
                torch.OutOfMemoryError,
                match=(
                    r"5120\.00MB of host memory is free, with 3072\.00MB held back for working memory "
                    r"\(`device_working_mem_gb`\) and 2048\.00MB for `reserve_vram_gb`\."
                ),
            ):
                cache.memory_manager._move_model_to_vram(_entry(cache, "m"), vram_available=0)
    finally:
        cache.shutdown()


def test_integrated_cuda_full_load_refusal_names_the_requested_working_memory(mock_logger: MagicMock):
    """The holdback figure must be the working memory this lock asked for, not the configured
    default: a caller that requested more than `device_working_mem_gb` sees a refusal priced from
    the number that actually bound its budget."""
    cache = _make_cuda_cache(mock_logger, working_mem_gb=1.0)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=6 * GB),
        ):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cache.memory_manager._get_vram_available = MagicMock(return_value=0)  # type: ignore[method-assign]

            with pytest.raises(
                torch.OutOfMemoryError,
                match=r"6144\.00MB of host memory is free, with 4096\.00MB held back for working memory",
            ):
                cache.lock(entry, 4 * GB)
    finally:
        cache.shutdown()


def test_integrated_cuda_lock_skips_admission_for_cpu_only_tokenizer(mock_logger: MagicMock):
    """A tokenizer without device transfer must survive shared-memory pressure unchanged."""

    class TokenizerLike:
        pass

    cache = _make_cuda_cache(mock_logger)
    try:
        with _patch_integrated_cuda(), patch.object(model_cache_module, "calc_model_size_by_data", return_value=1):
            cache.put("tokenizer", TokenizerLike())
            entry = _entry(cache, "tokenizer")
            cache.memory_manager._offload_unlocked_models = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._move_model_to_ram = MagicMock(return_value=0)  # type: ignore[method-assign]
            cache.memory_manager._get_vram_available = MagicMock(return_value=-1)  # type: ignore[method-assign]
            cache.memory_manager._get_physical_vram_available = MagicMock(
                return_value=-cache.memory_manager._working_mem_reserve(None)
            )  # type: ignore[method-assign]

            assert cache.lock(entry, None)
            assert cache._cached_models["tokenizer"] is entry
            assert entry.cached_model.cur_vram_bytes() == 0
            cache.memory_manager._get_physical_vram_available.assert_not_called()
            cache.unlock(entry)
    finally:
        cache.shutdown()


@pytest.mark.parametrize("offload", ["except", "unlocked"])
@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["retained-copy", "no-copy"])
def test_integrated_cuda_offload_only_releases_a_retained_device_copy(
    offload: str, keep_ram_copy: bool, mock_logger: MagicMock
):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=keep_ram_copy)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            size = entry.cached_model.total_bytes()
            entry.cached_model.cur_vram_bytes = lambda: size  # type: ignore[method-assign]
            with (
                patch.object(cache.memory_manager, "_move_model_to_ram", return_value=size),
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            ):
                freed = (
                    cache.offload_models_from_vram_except(set())
                    if offload == "except"
                    else cache.offload_unlocked_models_from_vram()
                )
                # Every move returns `size`, so the total pins the setting: with a retained copy the
                # device copy is released exactly once; without one, nothing is released at all.
                assert freed == (size if keep_ram_copy else 0)
    finally:
        cache.shutdown()


def test_integrated_cuda_keeps_idle_resident_model_without_pressure(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True
            with patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN):
                _offload_with_headroom(cache, 0, lambda: 0)
        assert "m" in cache._cached_models
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_drops_idle_model(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True
            total_bytes = entry.cached_model.total_bytes()
            with patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN):
                _offload_with_headroom(cache, total_bytes, lambda: 0)
        assert "m" not in cache._cached_models
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_drops_idle_model_without_copying_to_cpu(mock_logger: MagicMock):
    """An unowned UMA entry must be dropped directly, without materialising a CPU copy first."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True
            total_bytes = entry.cached_model.total_bytes()
            with (
                patch.object(
                    cache.memory_manager,
                    "_move_model_to_ram",
                    side_effect=AssertionError("unexpected CPU materialization"),
                ),
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            ):
                assert _offload_with_headroom(cache, total_bytes, lambda: 0) == total_bytes
        assert "m" not in cache._cached_models
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_keeps_a_no_shadow_model_reusable_while_its_handle_lives(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = cache.get("m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True
            size = entry.cached_model.total_bytes()
            assert _offload_with_headroom(cache, size, lambda: 0) == 0
            assert cache.get("m") is entry
            assert loaded.resident_weight_bytes == size
            del loaded
            assert _offload_with_headroom(cache, size, lambda: 0) == size
            with pytest.raises(IndexError):
                cache.get("m")
    finally:
        cache.shutdown()


def test_cpu_handle_arms_first_use_before_pending_budget_reconcile(mock_logger: MagicMock):
    budget = RamBudget(max_bytes=GB, shared_store=None)
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        execution_device="cpu",
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        storage_device="cpu",
        logger=mock_logger,
        ram_budget=budget,
    )
    try:
        cache.put("model", DummyModule(), prefetch=True)
        entry = cache.get("model")
        budget.add_non_shared(GB)
        cache._budget_reconcile_pending.set()
        loaded = LoadedModelWithoutConfig(entry, cache)
        assert cache.get("model") is entry
        loaded._end_first_use_window()
    finally:
        cache.shutdown()


def test_handle_registration_finishes_pending_budget_reconcile(mock_logger: MagicMock):
    budget = RamBudget(max_bytes=GB, shared_store=None)
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, ram_budget=budget)
    try:
        with _patch_integrated_cuda():
            cache.put("idle", DummyModule())
            cache.put("claimed", DummyModule())
            entry, claim = cache.get_with_first_use_claim("claimed")
            # A peer found the cache busy while registering the claimed handle.
            budget.add_non_shared(GB - entry.cached_model.total_bytes())
            cache._budget_reconcile_pending.set()
            loaded = LoadedModelWithoutConfig(entry, cache, first_use_claim=claim)
            assert budget.available() == 0
            assert set(cache._cached_models) == {"claimed"}
            loaded._end_first_use_window()
    finally:
        cache.shutdown()


@pytest.mark.parametrize("stop_normal_worker", [False, True])
def test_last_handle_release_finishes_pending_budget_reconcile(mock_logger: MagicMock, stop_normal_worker: bool):
    budget = RamBudget(max_bytes=GB, shared_store=None)
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, ram_budget=budget)
    cleared = threading.Event()
    cache.on_cache_models_cleared(lambda **kwargs: cleared.set())
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = cache.get("m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            with loaded.model_in_ram():
                pass
            budget.add_non_shared(GB)  # A peer has consumed the rest of the process-wide budget.
            cache.request_budget_reconcile()
            assert not cleared.is_set()
            assert cache.get("m") is entry
            if stop_normal_worker:
                cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
                cache._deferred_work_thread.join(timeout=10)
                assert not cache._deferred_work_thread.is_alive()
            del loaded
            assert cleared.wait(timeout=10)
            assert budget.available() == 0
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_offloads_live_handle_with_cpu_shadow(mock_logger: MagicMock):
    """A live handle may remain usable while its retained CPU shadow makes GPU eviction safe."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            cache.put("m1", DummyModule())
            cache.put("m2", DummyModule())
            entry = _entry(cache, "m1")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            size = entry.cached_model.total_bytes()
            entry.cached_model.cur_vram_bytes = lambda: size  # type: ignore[method-assign]
            second = _entry(cache, "m2")
            second.awaiting_first_use = False
            second.cached_model._is_in_vram = True
            second.cached_model.cur_vram_bytes = lambda: size  # type: ignore[method-assign]
            available = 0

            def move_to_ram(_entry: object, _bytes: int) -> int:
                nonlocal available
                available += size
                return size

            with (
                patch.object(cache.memory_manager, "_move_model_to_ram", side_effect=move_to_ram) as move,
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            ):
                assert _offload_with_headroom(cache, size, lambda: available) == size
        assert "m1" in cache._cached_models
        assert "m2" in cache._cached_models
        assert not entry.detached
        move.assert_called_once_with(entry, size)
        assert loaded.resident_weight_bytes == size
    finally:
        cache.shutdown()


def _idle_entry_with_ram_copy(cache: ModelCache, key: str, *, on_device: bool, model: torch.nn.Module | None = None):
    cache.put(key, model if model is not None else DummyModule())
    entry = _entry(cache, key)
    entry.awaiting_first_use = False
    assert not entry.live_handles
    assert entry.cached_model.get_cpu_state_dict() is not None
    entry.cached_model._is_in_vram = on_device
    return entry


def test_integrated_cuda_pressure_offloads_idle_entry_with_cpu_shadow(mock_logger: MagicMock):
    """An idle entry whose cache already owns a complete CPU shadow is fully redundant on the
    device: when unloading its device weights covers the request, the entry stays cached. Dropping
    it would force a rebuild from disk even though the cache still holds every weight."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            entry = _idle_entry_with_ram_copy(cache, "idle", on_device=True)
            size = entry.cached_model.total_bytes()

            with patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN):
                freed = _offload_with_headroom(cache, size, lambda: size - entry.cached_model.cur_vram_bytes())

        assert "idle" in cache._cached_models
        assert not entry.detached
        assert entry.cached_model.cur_vram_bytes() == 0
        assert entry.cached_model.get_cpu_state_dict() is not None
        assert freed == size
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_drops_idle_ram_copies_when_unloading_them_is_not_enough(mock_logger: MagicMock):
    """A RAM copy occupies the pool the device allocates from. When unloading every idle entry's
    device weights still leaves the request short, idle entries are dropped, smallest first and
    only as many as the request needs: keeping their copies would refuse a load the pool can serve."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            large = _idle_entry_with_ram_copy(cache, "large", on_device=True, model=torch.nn.Linear(256, 256))
            small = _idle_entry_with_ram_copy(cache, "small", on_device=False)
            large_size, small_size = large.cached_model.total_bytes(), small.cached_model.total_bytes()
            assert small_size < large_size
            del large, small

            # One pool: every cached model's RAM copy and every device byte comes out of it.
            def available() -> int:
                entries = cache._cached_models.values()
                held = sum(e.cached_model.total_bytes() + e.cached_model.cur_vram_bytes() for e in entries)
                return 2 * large_size + small_size - held

            with patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN):
                assert available() == 0
                # Unloading the large model's device copy returns `large_size`; dropping either entry covers the rest.
                _offload_with_headroom(cache, large_size + small_size, available)

        assert set(cache._cached_models) == {"large"}
        assert _entry(cache, "large").cached_model.cur_vram_bytes() == 0
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_unloads_what_is_left_on_the_device_before_dropping(mock_logger: MagicMock):
    """An unload can show up as less free memory than the bytes it moved, leaving the request short
    with part of the entry still on the device. Those bytes go before anything is dropped: when
    unloading them covers the request, every entry stays cached, a smaller idle one included."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            entry = _idle_entry_with_ram_copy(cache, "idle", on_device=True)
            smaller = _idle_entry_with_ram_copy(cache, "smaller", on_device=False, model=torch.nn.Linear(2, 2))
            size = entry.cached_model.total_bytes()
            assert smaller.cached_model.total_bytes() < size
            on_device = {"bytes": size}
            entry.cached_model.cur_vram_bytes = lambda: on_device["bytes"]  # type: ignore[method-assign]

            def unload(unloaded: object, bytes_to_free: int, **_kwargs: object) -> int:
                if unloaded is not entry:
                    return 0
                freed = min(bytes_to_free, on_device["bytes"])
                on_device["bytes"] -= freed
                return freed

            cache.memory_manager._move_model_to_ram = MagicMock(side_effect=unload)  # type: ignore[method-assign]
            request = size // 2

            # Half of what an unload moved shows up as free: the first unload of `request` bytes leaves the
            # request short, and only the entry's whole device copy covers it.
            with patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN):
                _offload_with_headroom(cache, request, lambda: (size - on_device["bytes"]) // 2)

        assert set(cache._cached_models) == {"idle", "smaller"}
        assert on_device["bytes"] == 0
        # The first stage asks for the shortfall and no more; the rest goes only once that proved too little.
        asked_of_idle = [
            call.args[1] for call in cache.memory_manager._move_model_to_ram.call_args_list if call.args[0] is entry
        ]
        assert asked_of_idle == [request, size - request]
    finally:
        cache.shutdown()


def headroom(cache: ModelCache, pool_bytes: int) -> int:
    held = sum(e.cached_model.total_bytes() + e.cached_model.cur_vram_bytes() for e in cache._cached_models.values())
    return pool_bytes - held


def _scripted_integrated_pressure_cache(
    mock_logger: MagicMock,
) -> tuple[ModelCache, dict[str, int], list[tuple[str, int]]]:
    """An integrated cache holding one large and one small idle shadowed entry, inserted largest
    first (insertion order is the opposite of size order), with scripted byte counts and moves.

    Returns `(cache, device_bytes, asked)`: `device_bytes` tracks each entry's resident bytes and
    `asked` records every unload the walk performs, as `(key, bytes_asked)` in order.
    """
    big_bytes, small_bytes = 8 * MB, 2 * MB
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    with _patch_integrated_cuda():
        cache.put("big", DummyModule())
        cache.put("small", DummyModule())
    device_bytes = {"big": big_bytes, "small": small_bytes}
    for key, total in (("big", big_bytes), ("small", small_bytes)):
        entry = _entry(cache, key)
        entry.awaiting_first_use = False
        entry.cached_model._is_in_vram = True
        entry.cached_model.total_bytes = lambda t=total: t  # type: ignore[method-assign]
        entry.cached_model.cur_vram_bytes = lambda k=key: device_bytes[k]  # type: ignore[method-assign]
        entry.cached_model.cpu_state_dict_bytes = lambda t=total // 2: t  # type: ignore[method-assign]

    asked: list[tuple[str, int]] = []

    def unload(cache_entry, vram_bytes_to_free, keep_required_weights_in_vram=None):
        asked.append((cache_entry.key, vram_bytes_to_free))
        freed = min(vram_bytes_to_free, device_bytes[cache_entry.key])
        device_bytes[cache_entry.key] -= freed
        return freed

    cache.memory_manager._move_model_to_ram = MagicMock(side_effect=unload)  # type: ignore[method-assign]
    return cache, device_bytes, asked


def test_integrated_cuda_offload_walks_smallest_entry_first_regardless_of_insertion_order(mock_logger: MagicMock):
    """Between two recently used models, neither a text encoder, every stage takes the smaller first, whatever order
    they were put in: the largest entry put first is the last dropped, and the first stage asks the smallest
    shadowed entry the whole shortfall, then the next entry the remainder the first one left."""
    pool_bytes = 20 * MB
    cache, _device_bytes, asked = _scripted_integrated_pressure_cache(mock_logger)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "expandable_segments_enabled", return_value=False),
            patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            patch.object(
                cache.memory_manager,
                "_integrated_cuda_budget_limits",
                side_effect=lambda _wm, _capped, trim_credit=0, *, host_scratch=0: (
                    headroom(cache, pool_bytes) + trim_credit - host_scratch,
                    sys.maxsize,
                ),
            ),
        ):
            assert headroom(cache, pool_bytes) == 0
            freed = cache.memory_manager._offload_unlocked_models(12 * MB, honor_cap=False)

        assert asked == [("small", 12 * MB), ("big", 10 * MB)]
        assert freed == 10 * MB
        # The smaller entry went first; the larger survives with its shadow and no device weights.
        assert set(cache._cached_models) == {"big"}
        survivor = _entry(cache, "big")
        assert not survivor.detached
        assert survivor.cached_model.cur_vram_bytes() == 0
        assert survivor.cached_model.get_cpu_state_dict() is not None
    finally:
        cache.shutdown()


def test_integrated_cuda_offload_takes_an_unused_entry_before_a_smaller_recent_one(mock_logger: MagicMock):
    """The integrated walk follows the same order as the discrete one: what no recent session used goes first."""
    pool_bytes = 20 * MB
    cache, _device_bytes, asked = _scripted_integrated_pressure_cache(mock_logger)
    try:
        for session in range(4):
            cache.begin_session(f"session-{session}")
        record = _entry(cache, "small")
        with _patch_integrated_cuda():
            cache.lock_in_ram(record)
            cache.unlock(record, ram_only=True)
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "expandable_segments_enabled", return_value=False),
            patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            patch.object(
                cache.memory_manager,
                "_integrated_cuda_budget_limits",
                side_effect=lambda _wm, _capped, trim_credit=0, *, host_scratch=0: (
                    headroom(cache, pool_bytes) + trim_credit - host_scratch,
                    sys.maxsize,
                ),
            ),
        ):
            cache.memory_manager._offload_unlocked_models(4 * MB, honor_cap=False)

        assert asked == [("big", 4 * MB)]
    finally:
        cache.shutdown()


def test_integrated_cuda_dropped_model_kept_across_samples_does_not_shield_the_next_request(mock_logger: MagicMock):
    """A dropped entry leaves the cache's books even while its model object is still alive: the
    retained model is never sampled or asked about again, and a later request beyond what the
    survivor can return fails on the measured headroom and leaves the survivor cached."""
    pool_bytes = 20 * MB
    small_bytes = 2 * MB
    cache, _device_bytes, asked = _scripted_integrated_pressure_cache(mock_logger)
    try:
        retained_model = _entry(cache, "small").cached_model
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "expandable_segments_enabled", return_value=False),
            patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            patch.object(
                cache.memory_manager,
                "_integrated_cuda_budget_limits",
                side_effect=lambda _wm, _capped, trim_credit=0, *, host_scratch=0: (
                    headroom(cache, pool_bytes) + trim_credit - host_scratch,
                    sys.maxsize,
                ),
            ),
        ):
            assert headroom(cache, pool_bytes) == 0
            # Drops "small" and unloads both device copies: 8 + 2MB of device bytes come back.
            cache.memory_manager._offload_unlocked_models(12 * MB, honor_cap=False)
            assert asked == [("small", 12 * MB), ("big", 10 * MB)]
            assert set(cache._cached_models) == {"big"}
            # The retained model is not sampled again: the pool now holds only the survivor.
            assert headroom(cache, pool_bytes) == pool_bytes - 8 * MB
            # A request beyond everything the survivor can return fails on the measured headroom:
            # the walk asks the survivor's device bytes once, then the whole-entry ceiling says
            # dropping everything still cannot cover it, and nothing is dropped.
            cache.memory_manager._offload_unlocked_models(30 * MB, honor_cap=False, all_or_nothing=True)

        assert retained_model.total_bytes() == small_bytes
        assert set(cache._cached_models) == {"big"}
        assert asked == [("small", 12 * MB), ("big", 10 * MB), ("big", 18 * MB)]
        assert headroom(cache, pool_bytes) < 30 * MB
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_keeps_an_idle_ram_copy_a_live_handle_would_keep_alive(mock_logger: MagicMock):
    """Dropping an entry whose handle is still alive frees nothing: the handle keeps the weights.
    Such an entry is unloaded from the device and stays cached however short the request remains."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    try:
        with _patch_integrated_cuda():
            entry = _idle_entry_with_ram_copy(cache, "held", on_device=True)
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            assert entry.live_handles

            with patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN):
                _offload_with_headroom(cache, 10 * entry.cached_model.total_bytes(), lambda: 0)

        assert cache._cached_models.get("held") is entry
        assert not entry.detached
        assert entry.cached_model.cur_vram_bytes() == 0
        del loaded
    finally:
        cache.shutdown()


@pytest.mark.parametrize("outcome", [EmptyCacheOutcome.DEFERRED, EmptyCacheOutcome.REFUSED])
def test_integrated_cuda_trim_credit_cannot_spend_the_same_cap_room_twice(mock_logger, outcome):
    cache = _make_cuda_cache(mock_logger, max_vram_cache_size_gb=12.0, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            entries = [_idle_entry_with_ram_copy(cache, key, on_device=True) for key in ("first", "second")]
            for entry in entries:
                entry.cached_model._total_bytes = 6 * GB
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=30 * GB),
                patch.object(memory_manager, "expandable_segments_enabled", return_value=True),
                patch.object(
                    cache.memory_manager,
                    "_get_vram_in_use",
                    side_effect=lambda: sum(e.cached_model.cur_vram_bytes() for e in entries),
                ),
                patch.object(torch.cuda, "memory_reserved", return_value=12 * GB),
                patch.object(TorchDevice, "empty_cache", return_value=outcome),
            ):
                assert cache.memory_manager._get_vram_available(None) == 0
                cache.memory_manager._offload_unlocked_models(10 * GB, all_or_nothing=True)
                assert cache.memory_manager._get_vram_available(None) >= 10 * GB
                assert set(cache._cached_models) == {"first", "second"}
    finally:
        cache.shutdown()


@pytest.mark.parametrize("keep_ram_copy", [False, True])
def test_integrated_cuda_pressure_keeps_cpu_resident_entries_when_only_the_vram_cap_is_short(
    mock_logger: MagicMock, keep_ram_copy: bool
):
    """`max_cache_vram_gb` counts device bytes, which a RAM copy does not hold. With the pool roomy
    and the cap the only thing short, dropping idle RAM copies would empty the cache for nothing."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=keep_ram_copy, max_vram_cache_size_gb=2.0)
    _ignore_device_counters(cache)
    try:
        with (
            _patch_integrated_cuda(),
            patch.object(memory_manager, "_host_memory_available", return_value=30 * GB),
            patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
        ):
            cache.put("idle", DummyModule())
            entry = cache.get("idle")
            entry.awaiting_first_use = False
            # 1GB of the 2GB cap is working memory: a 4GB request is short of the cap, not of the 29GB pool.
            assert (
                cache.memory_manager._get_vram_available(None)
                < 4 * GB
                < cache.memory_manager._get_vram_available(None, honor_cap=False)
            )

            cache.memory_manager._offload_unlocked_models(4 * GB)

        assert cache._cached_models.get("idle") is entry
        assert not entry.detached
    finally:
        cache.shutdown()


@pytest.mark.parametrize(("all_or_nothing", "survivors"), [(False, 1), (True, 2)])
def test_integrated_cuda_pressure_under_a_vram_cap_drops_ram_copies_only_while_the_pool_is_short(
    mock_logger: MagicMock, all_or_nothing: bool, survivors: int
):
    """Under `max_cache_vram_gb` the budget is the smaller of the cap's room and the pool's. A request
    beyond the cap can never be met, but while the pool is the smaller of the two a dropped RAM copy
    still raises the budget; once the pool has caught up with the cap, the rest stay cached. A
    caller that needs the whole request gains nothing from a larger budget it still cannot use, so
    for it nothing is dropped."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True, max_vram_cache_size_gb=2.0)
    _ignore_device_counters(cache)
    working_mem = 3 * GB // 2
    try:
        with _patch_integrated_cuda():
            first = _idle_entry_with_ram_copy(cache, "first", on_device=False)
            _idle_entry_with_ram_copy(cache, "second", on_device=False)
            size = first.cached_model.total_bytes()
            del first

            # This request's working memory (above the 1GB default) takes 1.5GB of the 2GB cap, so the cap leaves
            # 0.5GB. The pool is one RAM copy short of that.
            def host_free() -> int:
                return 2 * GB - size * (len(cache._cached_models) - 1)

            with (
                patch.object(memory_manager, "_host_memory_available", side_effect=host_free),
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            ):
                # Just beyond the cap's room, and within what the pool would hold with both copies dropped.
                cache.memory_manager._offload_unlocked_models(
                    GB // 2 + size // 2, working_mem, all_or_nothing=all_or_nothing
                )

        assert len(cache._cached_models) == survivors
    finally:
        cache.shutdown()


def test_integrated_cuda_external_load_keeps_remaining_weights_after_an_ineffective_drop(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            for key, size in [("mapped", GB), ("owned", 2 * GB)]:
                entry = _idle_entry_with_ram_copy(cache, key, on_device=False)
                entry.cached_model.total_bytes = MagicMock(return_value=size)
            del entry

            def host_free():
                # The mapped file is already reclaimable. Dropping it does not raise available memory.
                return GB if "owned" in cache._cached_models else 3 * GB

            with patch.object(memory_manager, "_host_memory_available", side_effect=host_free):
                assert cache.make_room_in_vram(5 * GB // 2) == 0
                assert set(cache._cached_models) == {"owned"}
    finally:
        cache.shutdown()


def test_integrated_cuda_attached_handle_work_does_not_pin_evicted_model(mock_logger: MagicMock):
    """Dropping a handle on an attached record needs no deferred release work."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    queued: list[object] = []
    try:
        with _patch_integrated_cuda(), patch.object(cache, "_dispatch_deferred", side_effect=queued.append):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            model_ref = weakref.ref(entry.cached_model)
            cache._release_loaded_model_handle(entry)
            assert not queued
            entry.live_handles.clear()
            cache._delete_cache_entry(entry)
            del loaded, entry
            gc.collect()
        assert not queued
        assert model_ref() is None
    finally:
        cache.shutdown()


def test_integrated_cuda_attached_handle_finalizers_do_not_grow_failed_cleanup_queue(
    mock_logger: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    """Repeated warm handle drops must not enqueue detached cleanup for an attached entry."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.awaiting_first_use = False
            real_start = threading.Thread.start

            def fail_shutdown_worker(thread: threading.Thread) -> None:
                if thread.name == "model-cache-shutdown-deferred-work":
                    raise RuntimeError("forced cleanup worker start failure")
                real_start(thread)

            monkeypatch.setattr(threading.Thread, "start", fail_shutdown_worker)
            handles = [LoadedModelWithoutConfig(entry, cache) for _ in range(25)]
            for loaded in handles:
                loaded._end_first_use_window()
            del handles, loaded
            gc.collect()

            assert not entry.live_handles
            assert not entry.detached
            assert cache._shutdown_deferred_work_thread is None
            assert cache._shutdown_deferred_work_queue.qsize() == 0
            assert cache._cached_models["m"] is entry
    finally:
        cache.shutdown()


def test_integrated_cuda_eviction_rechecks_handles_after_publishing_detached_record(mock_logger: MagicMock):
    """A last handle disappearing during detachment must take the ordinary release path."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)

    class LastHandleRace:
        def __init__(self) -> None:
            self.calls = 0

        def __bool__(self) -> bool:
            self.calls += 1
            return self.calls == 1

    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.live_handles = LastHandleRace()  # type: ignore[assignment]
            cache._delete_cache_entry(entry)
        assert "m" not in cache._cached_models
        assert not entry.detached
        assert cache._detached_handle_records == []
    finally:
        cache.shutdown()


def test_integrated_cuda_detached_handle_release_recovers_after_worker_death(mock_logger: MagicMock):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=2**30, shared_store=store)
    cache = _make_cuda_cache(mock_logger, ram_budget=budget, shared_cpu_weights=store)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            shared_bytes = store.total_bytes_in_use()
            assert shared_bytes > 0
            assert cache.drop_model("m") == 1
        assert entry.detached
        assert store.total_bytes_in_use() == shared_bytes
        worker = cache._deferred_work_thread
        assert worker is not None
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        worker.join(timeout=10)
        assert not worker.is_alive()

        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            del loaded, entry
            gc.collect()
            assert released.wait(timeout=10)
        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_integrated_cuda_detached_release_retries_after_shutdown_worker_start_failure(
    mock_logger: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    """A failed cleanup-thread start must not strand detached accounting permanently."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            assert cache.drop_model("m") == 1
        assert entry.detached

        real_start = threading.Thread.start

        worker = cache._deferred_work_thread
        assert worker is not None
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        worker.join(timeout=10)
        assert not worker.is_alive()

        def fail_shutdown_worker(thread: threading.Thread) -> None:
            if thread.name == "model-cache-shutdown-deferred-work":
                raise RuntimeError("forced cleanup worker start failure")
            real_start(thread)

        monkeypatch.setattr(threading.Thread, "start", fail_shutdown_worker)
        del loaded
        gc.collect()
        assert cache._shutdown_deferred_work_thread is None
        assert cache._detached_handle_records == [entry]
        assert not cache._shutdown_event.is_set()

        monkeypatch.undo()
        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            # Timeout activity is a normal cache activity and must retry startup while live.
            cache._on_timeout()
            assert released.wait(timeout=10)
        assert cache._detached_handle_records == []
        assert entry.cached_model.uses_shared_weights is False
    finally:
        cache.shutdown()


def test_integrated_cuda_detached_release_survives_start_lock_contention_and_worker_death(
    mock_logger: MagicMock,
):
    """Startup contention must not route detached work to a worker that can die before enqueue."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            assert cache.drop_model("m") == 1
        assert entry.detached
        entry.live_handles.clear()

        worker = cache._deferred_work_thread
        assert worker is not None
        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            # Nonblocking startup reports contention while the normal worker is still alive. The
            # normal worker then dies before any activity can retry the dedicated worker.
            with cache._shutdown_deferred_worker_start_lock:
                cache._dispatch_deferred(model_cache_module._DetachedHandleRelease(cache, weakref.ref(entry)))
                cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
                worker.join(timeout=10)
                assert not worker.is_alive()
            assert cache._shutdown_deferred_work_thread is None

            cache._record_activity()
            assert released.wait(timeout=10)
        assert cache._detached_handle_records == []
    finally:
        cache.shutdown()


def test_integrated_cuda_detached_release_uses_dedicated_worker(mock_logger: MagicMock):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=2**30, shared_store=store)
    cache = _make_cuda_cache(mock_logger, ram_budget=budget, shared_cpu_weights=store)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            shared_bytes = store.total_bytes_in_use()
            assert shared_bytes > 0
            assert cache.drop_model("m") == 1
        entry.live_handles.clear()
        assert entry.detached
        assert store.total_bytes_in_use() == shared_bytes

        handler_entered = threading.Event()
        allow_release = threading.Event()
        released = threading.Event()
        handler_thread_name: list[str] = []
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            handler_thread_name.append(threading.current_thread().name)
            handler_entered.set()
            assert allow_release.wait(timeout=10)
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            cache._dispatch_deferred(model_cache_module._DetachedHandleRelease(cache, weakref.ref(entry)))
            worker = cache._deferred_work_thread
            assert worker is not None
            assert handler_entered.wait(timeout=10)
            cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
            worker.join(timeout=10)
            assert not worker.is_alive()
            assert not released.is_set()
            assert handler_thread_name == ["model-cache-shutdown-deferred-work"]
            allow_release.set()
            assert released.wait(timeout=10)
        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_integrated_cuda_detached_release_keeps_cache_alive_until_accounting_cleanup(mock_logger: MagicMock):
    """A queued detached release must retain its cache until budget accounting is released."""
    budget = RamBudget(max_bytes=2**30, shared_store=None)
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, ram_budget=budget)
    queue = model_cache_module.queue.SimpleQueue()
    item_ready = threading.Event()
    allow_get = threading.Event()

    class BlockingQueue:
        def put(self, item):
            queue.put(item)

        def get(self):
            item_ready.set()
            assert allow_get.wait(timeout=10)
            return queue.get()

    worker = threading.Thread(
        target=model_cache_module._run_shutdown_deferred_work,
        args=(weakref.ref(cache), BlockingQueue()),
        daemon=True,
    )
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            assert cache.drop_model("m") == 1
        assert budget.total_in_use() == entry.cached_model.total_bytes()
        queue.put(model_cache_module._DetachedHandleRelease(cache, weakref.ref(entry)))
        worker.start()
        assert item_ready.wait(timeout=10)
        cache_ref = weakref.ref(cache)
        del loaded, entry, cache
        gc.collect()
        assert cache_ref() is not None
        allow_get.set()
        queue.put(model_cache_module._SHUTDOWN_DEFERRED_STOP)
        worker.join(timeout=10)
        assert not worker.is_alive()
        gc.collect()
        assert budget.total_in_use() == 0
    finally:
        allow_get.set()
        worker.join(timeout=10)


def test_shutdown_deferred_worker_start_is_serialized(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger)
    barrier = threading.Barrier(3)
    starters: list[threading.Thread] = []
    real_start = threading.Thread.start
    shutdown_starts: list[threading.Thread] = []

    def record_start(thread: threading.Thread) -> None:
        if thread.name == "model-cache-shutdown-deferred-work":
            shutdown_starts.append(thread)
        real_start(thread)

    def start_worker() -> None:
        barrier.wait()
        cache._ensure_shutdown_deferred_worker(blocking=False)

    try:
        with patch.object(threading.Thread, "start", new=record_start):
            starters = [threading.Thread(target=start_worker) for _ in range(2)]
            for starter in starters:
                starter.start()
            barrier.wait()
            for starter in starters:
                starter.join(timeout=10)
        assert all(not starter.is_alive() for starter in starters)
        assert len(shutdown_starts) == 1
    finally:
        cache.shutdown()


def test_integrated_cuda_handle_finalizer_does_not_reenter_shared_store_lock(mock_logger: MagicMock):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=2**30, shared_store=store)
    cache = _make_cuda_cache(mock_logger, ram_budget=budget, shared_cpu_weights=store)
    gc.freeze()
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            assert cache.drop_model("m") == 1
            assert entry.detached

        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        holder = [loaded]
        del loaded
        lock_held = threading.Event()
        finished = threading.Event()

        def collect_inside_store_lock():
            with store._lock:
                lock_held.set()
                holder.clear()
                gc.collect()
                finished.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            collector = threading.Thread(target=collect_inside_store_lock)
            collector.start()
            assert lock_held.wait(timeout=2)
            if not finished.wait(timeout=2):
                # Handle release that re-acquires the store lock on the finalizer thread
                # deadlocks the collector while it owns store._lock. Release it from this
                # test thread so a red run unwinds instead of hanging pytest.
                store._lock.release()
                collector.join(timeout=2)
                pytest.fail("handle finalizer tried to reacquire the store lock")
            collector.join(timeout=2)
            assert released.wait(timeout=10)
        assert store.total_bytes_in_use() == 0
        assert budget.total_in_use() == 0
    finally:
        try:
            cache.shutdown()
        finally:
            gc.unfreeze()


def test_integrated_cuda_handle_finalizer_runs_after_weakset_removal(mock_logger: MagicMock):
    """Inline deferred handling must see the dying handle already removed from the WeakSet."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=2**30, shared_store=store)
    cache = _make_cuda_cache(mock_logger, ram_budget=budget, shared_cpu_weights=store)
    try:
        cache.stats = CacheStats()
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            shared_bytes = store.total_bytes_in_use()
            assert shared_bytes > 0
            assert cache.drop_model("m") == 1
            assert entry.detached
            assert store.total_bytes_in_use() == shared_bytes
            assert budget.total_in_use() == store.total_bytes_in_use()

        def dispatch_inline(work):
            cache._release_detached_model_handle(work.cache_entry_ref())

        release = cache._release_detached_model_handle

        def release_after_weakset_removal(cache_entry):
            assert len(cache_entry.live_handles) == 0
            return release(cache_entry)

        with (
            patch.object(cache, "_dispatch_deferred", side_effect=dispatch_inline),
            patch.object(cache, "_release_detached_model_handle", side_effect=release_after_weakset_removal),
        ):
            del loaded
            gc.collect()

        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
        assert cache.stats.cache_used == 0
        assert cache.stats.in_cache == 0
        cache._release_detached_model_handle(entry)
        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_integrated_cuda_detached_handle_release_refreshes_stats(mock_logger: MagicMock):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=2**30, shared_store=store)
    cache = _make_cuda_cache(mock_logger, ram_budget=budget, shared_cpu_weights=store)
    try:
        cache.stats = CacheStats()
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            assert cache.drop_model("m") == 1

        assert cache.stats.cache_used > 0
        assert cache.stats.in_cache == 0
        cleared = cache.stats.cleared
        cache.shutdown()
        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            del loaded
            gc.collect()
            assert released.wait(timeout=10)
        assert store.total_bytes_in_use() == 0
        assert budget.total_in_use() == 0
        assert cache.stats.cache_used == 0
        assert cache.stats.in_cache == 0
        assert cache.stats.cleared == cleared
    finally:
        cache.shutdown()


def test_integrated_cuda_detached_handle_release_releases_streaming_pins_once(mock_logger: MagicMock, fake_streaming):
    """A detached live handle retains pinned weights until its finalizer releases the record."""
    registry, _ = fake_streaming
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=2**30, shared_store=store)
    cache = _make_cuda_cache(
        mock_logger,
        enable_partial_loading=True,
        keep_ram_copy=True,
        ram_budget=budget,
        shared_cpu_weights=store,
    )
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            cached = entry.cached_model
            assert isinstance(cached, CachedModelWithPartialLoad)
            assert cached.weight_streaming_reserve_bytes() > 0
            cached.pin_streamed_weights()
            assert registry.holds_registrations()

            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            assert cache._delete_cache_entry(entry) == 0
            assert entry.detached
            assert budget.total_in_use() == cached.total_bytes()
            assert registry.holds_registrations()

        released = threading.Event()
        release = cache._release_detached_model_handle
        release_observed: list[tuple[int, bool, bool]] = []
        original_release_pins = cached.release_pinned_weights

        def release_pins() -> bool:
            release_observed.append((budget.total_in_use(), registry.holds_registrations(), True))
            had_pins = original_release_pins()
            release_observed[-1] = (release_observed[-1][0], release_observed[-1][1], had_pins)
            return had_pins

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with (
            patch.object(cached, "release_pinned_weights", side_effect=release_pins),
            patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal),
        ):
            del loaded
            gc.collect()
            assert released.wait(timeout=10)

        assert not entry.detached
        assert release_observed == [(cached.total_bytes(), True, True)]
        assert budget.total_in_use() == 0
        registry.drain_deferred()
        assert not registry.holds_registrations()
        cache._release_detached_model_handle(entry)
        assert budget.total_in_use() == 0
        assert not registry.holds_registrations()
    finally:
        cache.shutdown()


def test_integrated_cuda_shutdown_does_not_report_detached_weights_as_freed(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    cleared: list[dict] = []
    cache.on_cache_models_cleared(lambda **kwargs: cleared.append(kwargs))
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            total_bytes = entry.cached_model.total_bytes()

        cache.shutdown()

        assert entry.detached
        assert cleared[-1]["bytes_freed"] == 0
        assert cleared[-1]["models_cleared"] == 1
        assert total_bytes > 0
        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            del loaded
            gc.collect()
            assert released.wait(timeout=10)
        assert not entry.detached
    finally:
        cache.shutdown()


def test_integrated_cuda_drop_model_does_not_report_detached_weights_as_freed(mock_logger: MagicMock):
    budget = RamBudget(max_bytes=2**30, shared_store=None)
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, ram_budget=budget)
    cleared: list[dict] = []
    cache.on_cache_models_cleared(lambda **kwargs: cleared.append(kwargs))
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            total_bytes = entry.cached_model.total_bytes()

        assert cache.drop_model("m") == 1
        assert entry.detached
        assert cleared[-1]["bytes_freed"] == 0
        assert budget.total_in_use() == total_bytes

        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            del loaded
            gc.collect()
            assert released.wait(timeout=10)
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_integrated_cuda_cpu_only_entry_keeps_budget_while_handle_lives(mock_logger: MagicMock):
    budget = RamBudget(max_bytes=2**30, shared_store=None)
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, ram_budget=budget)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.cached_model._compute_device = torch.device("cpu")
            loaded = LoadedModelWithoutConfig(entry, cache)
            loaded._end_first_use_window()
            entry.awaiting_first_use = False
            model_bytes = entry.cached_model.total_bytes()
            assert cache.drop_model("m") == 1
        assert "m" not in cache._cached_models
        assert budget.total_in_use() == model_bytes
        released = threading.Event()
        release = cache._release_detached_model_handle

        def release_and_signal(cache_entry):
            release(cache_entry)
            released.set()

        with patch.object(cache, "_release_detached_model_handle", side_effect=release_and_signal):
            del loaded, entry
            gc.collect()
            assert released.wait(timeout=10)
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_integrated_cuda_eviction_credits_actual_partial_residency(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.awaiting_first_use = False
            total_bytes = entry.cached_model.total_bytes()
            resident_bytes = total_bytes // 2
            entry.cached_model.cur_vram_bytes = lambda: resident_bytes  # type: ignore[method-assign]
            entry_pool_bytes = total_bytes + 64 * torch.empty((), dtype=torch.float32).element_size()
            with (
                patch.object(cache.memory_manager, "_move_model_to_ram", return_value=resident_bytes),
                patch.object(cache, "_notify_models_cleared") as notify,
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            ):
                assert _offload_with_headroom(cache, total_bytes, lambda: 0) == resident_bytes
        notify.assert_called_once_with(
            models_cleared=1,
            bytes_requested=total_bytes,
            bytes_freed=entry_pool_bytes,
            cumulative_stats=True,
        )
    finally:
        cache.shutdown()


def test_integrated_cuda_public_offload_waits_for_admission(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger)
    entered = threading.Event()
    finished = threading.Event()
    try:
        with _patch_integrated_cuda(), cuda_device_allocation_lock(torch.device("cuda:0")):
            cache.memory_manager._offload_entries_from_vram = MagicMock(  # type: ignore[method-assign]
                side_effect=lambda _select, **_kwargs: entered.set()
            )
            thread = threading.Thread(target=lambda: (cache.offload_models_from_vram_except(set()), finished.set()))
            thread.start()
            assert not entered.wait(timeout=0.1)
        assert entered.wait(timeout=2)
        assert finished.wait(timeout=2)
        thread.join(timeout=2)
    finally:
        cache.shutdown()


@pytest.mark.parametrize("integrated_cuda", [False, True], ids=["dedicated", "integrated"])
def test_cuda_device_allocation_lock_scope_matches_memory_topology(monkeypatch, integrated_cuda: bool):
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: integrated_cuda)
    acquired = threading.Event()
    release = threading.Event()

    def acquire_second_device() -> None:
        with cuda_device_allocation_lock(torch.device("cuda:1")):
            acquired.set()
            release.wait(timeout=5)

    second_device_thread = threading.Thread(target=acquire_second_device)
    try:
        with cuda_device_allocation_lock(torch.device("cuda:0")):
            second_device_thread.start()
            assert acquired.wait(timeout=0.5) is (not integrated_cuda)
        release.set()
        second_device_thread.join(timeout=5)
    finally:
        release.set()
        if second_device_thread.ident is not None:
            second_device_thread.join(timeout=5)
    assert not second_device_thread.is_alive()
    assert acquired.is_set()


@contextmanager
def _one_pool_with_an_idle_model(cache: ModelCache, idle_size: int):
    """Host memory as a lock sees it: the working-memory reserve and nothing more, until the idle
    model is dropped and its RAM copy comes back."""

    def host_free() -> int:
        return 1 * GB + (0 if "idle" in cache._cached_models else idle_size)

    with (
        patch.object(memory_manager, "_host_memory_available", side_effect=host_free),
        patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
    ):
        yield


def test_integrated_cuda_lock_drops_an_idle_ram_copy_to_fit_a_model_that_loads_in_full(mock_logger: MagicMock):
    """A model that loads in full is refused unless all of it fits. When the idle model's RAM copy
    is what stands in the way, the idle model is dropped and the lock goes ahead."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            idle = _idle_entry_with_ram_copy(cache, "idle", on_device=False, model=torch.nn.Linear(256, 256))
            cache.put("target", DummyModule())
            target = _entry(cache, "target")
            idle_size = idle.cached_model.total_bytes()
            assert target.cached_model.total_bytes() <= idle_size
            del idle

            with (
                _one_pool_with_an_idle_model(cache, idle_size),
                patch.object(cache.memory_manager, "_move_model_to_vram", return_value=(0, False)) as move,
                patch.object(cache.memory_manager, "_release_allocator_blocks_for_reserve"),
            ):
                assert cache.lock(target, None)
                cache.unlock(target)

        assert set(cache._cached_models) == {"target"}
        # The move was offered a budget the whole model fits in.
        assert move.call_args.args[1] >= target.cached_model.total_bytes()
    finally:
        cache.shutdown()


def test_integrated_cuda_lock_keeps_idle_ram_copies_when_dropping_them_cannot_fit_the_model(mock_logger: MagicMock):
    """Dropping every idle RAM copy would still leave a model that loads in full short, so the lock
    is refused either way. The idle models stay cached: emptying the cache first would cost every
    later load a read from disk and buy nothing."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=True)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            idle = _idle_entry_with_ram_copy(cache, "idle", on_device=False)
            cache.put("target", torch.nn.Linear(256, 256))
            target = _entry(cache, "target")
            idle_size = idle.cached_model.total_bytes()
            assert target.cached_model.total_bytes() > idle_size

            with _one_pool_with_an_idle_model(cache, idle_size):
                with pytest.raises(torch.OutOfMemoryError, match="shares memory with the CPU"):
                    cache.lock(target, None)

        assert cache._cached_models.get("idle") is idle
        assert cache._cached_models.get("target") is target
    finally:
        cache.shutdown()


def test_integrated_cuda_partial_load_lock_drops_idle_ram_copies_even_when_it_cannot_load_in_full(
    mock_logger: MagicMock,
):
    """A model that can run partially loaded uses whatever room there is, so its lock frees all it
    can, idle RAM copies included, when the whole model does not fit."""
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=True)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            idle = _idle_entry_with_ram_copy(cache, "idle", on_device=False)
            # A child layer can stay off the device while the model runs; a bare layer could not.
            cache.put("target", torch.nn.Sequential(torch.nn.Linear(256, 256)))
            target = _entry(cache, "target")
            assert isinstance(target.cached_model, CachedModelWithPartialLoad)
            idle_size = idle.cached_model.total_bytes()
            assert target.cached_model.total_bytes() > idle_size
            del idle

            with (
                _one_pool_with_an_idle_model(cache, idle_size),
                patch.object(cache.memory_manager, "_move_model_to_vram", return_value=(0, False)) as move,
                patch.object(cache.memory_manager, "_release_allocator_blocks_for_reserve"),
            ):
                cache.lock(target, None)
                cache.unlock(target)

        assert set(cache._cached_models) == {"target"}
        assert move.call_args.args[1] == idle_size
    finally:
        cache.shutdown()


@pytest.mark.parametrize("keep_ram_copy", [False, True])
def test_integrated_cuda_out_of_cache_room_keeps_idle_models_it_cannot_use(mock_logger: MagicMock, keep_ram_copy: bool):
    """`make_room_in_vram` serves a load the caller makes only if the whole request is met. A request
    beyond what the idle RAM copies hold leaves them cached and reports the room there is."""
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=keep_ram_copy)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            cache.put("idle", DummyModule())
            idle = cache.get("idle")
            idle.awaiting_first_use = False
            idle_size = idle.cached_model.total_bytes()

            with _one_pool_with_an_idle_model(cache, idle_size):
                assert cache.make_room_in_vram(2 * idle_size) == 0
                assert cache._cached_models.get("idle") is idle
                # A request the copy covers is served by dropping it.
                del idle
                assert cache.make_room_in_vram(idle_size) == idle_size

        assert "idle" not in cache._cached_models
    finally:
        cache.shutdown()


@pytest.mark.parametrize("keep_ram_copy", [False, True])
def test_integrated_cuda_pressure_preserves_locked_and_first_use_entries(mock_logger: MagicMock, keep_ram_copy: bool):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=keep_ram_copy)
    try:
        with _patch_integrated_cuda():
            cache.put("locked", DummyModule())
            cache.put("held", DummyModule())
            locked = _entry(cache, "locked")
            held = _entry(cache, "held")
            locked.cached_model._is_in_vram = True
            held.cached_model._is_in_vram = True
            cache.lock_in_ram(locked)
            held.awaiting_first_use = True
            with patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN):
                _offload_with_headroom(cache, 2**30, lambda: 0)
        assert set(cache._cached_models) == {"locked", "held"}
    finally:
        cache.shutdown()


def test_integrated_cuda_pressure_batches_cleanup_and_drops_cpu_resident_entries(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("cuda", DummyModule())
            cache.put("cpu", DummyModule())
            cuda_entry = _entry(cache, "cuda")
            cpu_entry = _entry(cache, "cpu")
            cuda_entry.awaiting_first_use = False
            cpu_entry.awaiting_first_use = False
            cuda_entry.cached_model._is_in_vram = True
            assert cpu_entry.cached_model.cur_vram_bytes() == 0
            bytes_requested = cuda_entry.cached_model.total_bytes() + cpu_entry.cached_model.total_bytes()
            with (
                patch(
                    "invokeai.backend.model_manager.load.model_cache.memory_manager.expandable_segments_enabled",
                    return_value=False,
                ),
                patch.object(cache, "_notify_models_cleared") as notify,
                patch("invokeai.backend.model_manager.load.model_cache.memory_manager.gc.collect") as collect,
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN) as empty_cache,
            ):
                _offload_with_headroom(cache, bytes_requested, lambda: 0)
        assert not cache._cached_models
        notify.assert_called_once_with(
            models_cleared=2,
            bytes_requested=bytes_requested,
            bytes_freed=cuda_entry.cached_model.total_bytes() + cpu_entry.cached_model.total_bytes(),
            cumulative_stats=True,
        )
        collect.assert_called_once()
        empty_cache.assert_called_once()
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("cuda_gb", "commit_gb", "host_gb", "cap_gb", "expected_gb"),
    [(24, 20, 2, None, 18), (8, 30, 32, None, 9), (24, 20, 2, 10, 6)],
    ids=["commit-and-pins", "cuda-pool", "explicit-cap"],
)
def test_windows_integrated_cuda_lock_and_external_allocations_use_cuda_and_commit(
    mock_logger: MagicMock, cuda_gb: int, commit_gb: int, host_gb: int, cap_gb: int | None, expected_gb: int
):
    cache = _make_cuda_cache(mock_logger, max_vram_cache_size_gb=cap_gb)
    registry = weight_streaming.PinnedStorageRegistry()
    registry._host_reserved_bytes = 3 * GB
    try:
        with (
            _patch_integrated_cuda(platform="win32"),
            patch.object(weight_streaming, "PINNED_STORAGES", registry),
            patch.object(TorchDevice, "cuda_mem_get_info", return_value=(cuda_gb * GB, 32 * GB)),
            patch.object(devices_module, "_windows_commit_available", return_value=commit_gb * GB),
            patch.object(memory_manager, "_host_memory_available", return_value=host_gb * GB),
            patch.object(cache.memory_manager, "_get_vram_in_use", return_value=3 * GB),
            patch.object(cache.memory_manager, "_get_reclaimable_allocator_bytes", return_value=2 * GB),
        ):
            # Only commit competes with pending CPU pins. Reusable device blocks cost no new commit.
            assert cache.memory_manager._get_vram_available(None) == expected_gb * GB
            physical_gb = min(cuda_gb, commit_gb - 3) + 2 - 1
            assert cache.make_room_in_vram(0) == physical_gb * GB
            assert cache.calibration_capacity() == (expected_gb + 1) * GB
            detail, _ = cache.memory_manager._shared_memory_diagnostic(None)
            assert f"{min(cuda_gb, commit_gb - 3) * 1024:.2f}MB of CUDA allocation headroom" in detail
    finally:
        cache.shutdown()


def test_windows_integrated_cuda_pressure_keeps_cpu_weights_when_only_cuda_is_short(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    _ignore_device_counters(cache)
    try:
        with (
            _patch_integrated_cuda(platform="win32"),
            patch.object(TorchDevice, "cuda_mem_get_info", return_value=(GB, 8 * GB)),
            patch.object(devices_module, "_windows_commit_available", return_value=20 * GB),
        ):
            cache.put("cpu", DummyModule())
            entry = cache.get("cpu")
            entry.awaiting_first_use = False
            # The working-memory reserve consumes the remaining CUDA pool. Commit is ample.
            assert cache.make_room_in_vram(entry.cached_model.total_bytes()) == 0
            assert cache.get("cpu") is entry
    finally:
        cache.shutdown()


@pytest.mark.parametrize("commit_from_device_drop", [0, 2 * GB])
def test_windows_integrated_external_load_drops_cpu_weights_only_for_remaining_commit(
    mock_logger: MagicMock, commit_from_device_drop: int
):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda(platform="win32"):
            for key in ("cpu", "gpu"):
                cache.put(key, DummyModule())
                cache.get(key).awaiting_first_use = False
            cache._cached_models["cpu"].cached_model.total_bytes = lambda: 2 * GB
            gpu = cache._cached_models["gpu"].cached_model
            gpu.total_bytes = lambda: 4 * GB
            gpu.cur_vram_bytes = lambda: 4 * GB
            del gpu

            def cuda_pool(_device):
                return (GB if "gpu" in cache._cached_models else 5 * GB), 8 * GB

            def system_commit():
                # Above the 1 GiB reserve, commit starts at 2 GiB and CUDA at zero.
                gpu_released = 0 if "gpu" in cache._cached_models else commit_from_device_drop
                cpu_released = 0 if "cpu" in cache._cached_models else 2 * GB
                return 3 * GB + gpu_released + cpu_released

            with (
                patch.object(TorchDevice, "cuda_mem_get_info", side_effect=cuda_pool),
                patch.object(devices_module, "_windows_commit_available", side_effect=system_commit),
            ):
                assert cache.make_room_in_vram(4 * GB) == 4 * GB
            assert set(cache._cached_models) == ({"cpu"} if commit_from_device_drop else set())
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("held", "with_middle", "requested", "available", "survivors"),
    [
        ("small", True, 6 * MB + 1, 0, {"small", "middle", "large"}),
        ("small", True, 6 * MB, MB, {"large"}),
        ("small", False, 4 * MB, 4 * MB, set()),
        ("middle", True, 4 * MB, 4 * MB, {"middle"}),
    ],
    ids=["impossible", "ineffective-middle", "newly-idle-needed", "newly-idle-spared"],
)
def test_integrated_cuda_external_load_revisits_newly_idle_entries_only_if_needed(
    mock_logger: MagicMock, held: str, with_middle: bool, requested: int, available: int, survivors: set[str]
):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            for size_mib, key in enumerate(("small", "middle", "large"), start=1):
                if key == "middle" and not with_middle:
                    continue
                cache.put(key, torch.nn.Linear(512, size_mib * 512, bias=False, dtype=torch.float32))
                _entry(cache, key).awaiting_first_use = False
            handle: LoadedModelWithoutConfig | None = LoadedModelWithoutConfig(_entry(cache, held), cache)
            handle._end_first_use_window()
            samples = 0

            def limits(*_args, **_kwargs):
                nonlocal handle, samples
                samples += 1
                # At the second entry, the walk has either passed the held small entry or dropped
                # it while the middle entry was held. Only the latter has taken a snapshot.
                if samples == 2:
                    handle = None
                # Dropping the middle entry would release no host memory.
                host_room = 0 if "small" in cache._cached_models else MB
                if "large" not in cache._cached_models:
                    host_room += 3 * MB
                return host_room, 8 * MB

            with (
                patch.object(cache.memory_manager, "_uses_cuda_async_pool", return_value=False),
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=limits),
            ):
                assert cache.make_room_in_vram(requested) == available
            assert set(cache._cached_models) == survivors
            assert handle is None
            if held in survivors:
                assert not _entry(cache, held).live_handles
    finally:
        cache.shutdown()


def test_integrated_cuda_external_load_revisits_cpu_after_a_newly_idle_device_drop(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda():
            for size_mib, key in enumerate(("cpu", "ineffective", "held"), start=1):
                cache.put(key, torch.nn.Linear(512, size_mib * 512, bias=False), prefetch=True)
                if key != "cpu":
                    _entry(cache, key).cached_model.cur_vram_bytes = lambda: 2 * MB
            handle = LoadedModelWithoutConfig(cache.get("held"), cache)
            handle._end_first_use_window()
            samples = 0

            def limits(*_args, **_kwargs):
                nonlocal handle, samples
                samples += 1
                # The CPU entry was deferred with only the ineffective device entry in the snapshot.
                if samples == 2:
                    handle = None
                if "held" in cache._cached_models:
                    return MB, 2 * MB
                return (3 * MB if "cpu" in cache._cached_models else 4 * MB), 4 * MB

            with (
                patch.object(cache.memory_manager, "_uses_cuda_async_pool", return_value=False),
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=limits),
            ):
                assert cache.make_room_in_vram(4 * MB) == 4 * MB
            assert not cache._cached_models
    finally:
        cache.shutdown()


def test_integrated_cuda_handle_registration_waits_for_eviction(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    _ignore_device_counters(cache)
    contended = threading.Event()

    class ObservedRLock(type(threading.RLock())):
        def __enter__(self):
            if self.acquire(blocking=False):
                return self
            contended.set()
            return super().__enter__()

    try:
        with _patch_integrated_cuda(), ThreadPoolExecutor(max_workers=1) as pool:
            cache.put("claimed", DummyModule())
            entry, claim = cache.get_with_first_use_claim("claimed")
            cache.put("idle", DummyModule(), prefetch=True)
            size = entry.cached_model.total_bytes()
            registration = None

            def limits(*_args, **_kwargs):
                nonlocal registration
                if registration is None:
                    registration = pool.submit(LoadedModelWithoutConfig, entry, cache, first_use_claim=claim)
                    assert contended.wait(timeout=5)
                    assert not entry.live_handles
                return (0 if "idle" in cache._cached_models else size), size

            with (
                patch.object(cache, "_lock", ObservedRLock()),
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=limits),
                MODEL_LOAD_LOCK.read_lock(),
            ):
                assert cache.make_room_in_vram(size) == size
                assert registration is not None
                loaded = registration.result(timeout=5)
            assert loaded in entry.live_handles
            loaded._end_first_use_window()
    finally:
        cache.shutdown()


def test_windows_integrated_eviction_counts_full_private_storage(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda(platform="win32"):
            model = torch.nn.Module()
            model.weight = torch.nn.Parameter(torch.empty(MB, dtype=torch.float32)[: MB // 4])
            cache.put("model", model, prefetch=True)
            del model

            def limits(*_args, **_kwargs):
                return (MB if "model" in cache._cached_models else 5 * MB), 8 * MB

            with patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=limits):
                assert cache.make_room_in_vram(5 * MB) == 5 * MB
    finally:
        cache.shutdown()


@pytest.mark.parametrize("partial", [False, True], ids=["aliased-parameters", "non-persistent-view"])
def test_windows_integrated_eviction_counts_a_mapped_allocation_once(mock_logger: MagicMock, tmp_path, partial: bool):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=partial, keep_ram_copy=False)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda(platform="win32"):
            path = tmp_path / "mapped.bin"
            path.write_bytes(bytes(MB))
            data = torch.from_file(str(path), shared=False, size=MB // 4)
            mapping = data.data_ptr(), MB
            model = torch.nn.Module()
            if partial:
                model.weight = torch.nn.Parameter(torch.empty(MB // 16))
                model.register_buffer("view", data[: MB // 8], persistent=False)
            else:
                model.weight = torch.nn.Parameter(data)
                model.alias = torch.nn.Parameter(data)
                # Separate storage wrappers can start at the same address with different lengths.
                array = torch.empty(MB // 4, dtype=torch.float32).numpy()
                model.private = torch.nn.Parameter(torch.from_numpy(array))
                model.prefix = torch.nn.Parameter(torch.from_numpy(array[: MB // 8]))
                del array
            cache.put("model", model)
            del model, data
            _entry(cache, "model").awaiting_first_use = False

            def allocation(start, _nbytes):
                return mapping if start == mapping[0] else False

            capacity = 2 * MB + (MB // 4 if partial else MB)

            def limits(*_args, **_kwargs):
                return (MB if "model" in cache._cached_models else capacity), 8 * MB

            with (
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=limits),
                patch("invokeai.backend.util._windows_weight_transfer.mapped_allocation", side_effect=allocation),
            ):
                assert cache.make_room_in_vram(capacity + 1) == MB
                assert "model" in cache._cached_models
                assert cache.make_room_in_vram(capacity) == capacity
            assert "model" not in cache._cached_models
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("scenario", "device_room", "requested", "survivors"),
    [
        ("deferred", 3 * MB, 4 * MB, {"mapped", "private"}),
        ("ordered", 8 * MB, 4 * MB, {"small", "mapped", "private"}),
        ("shared", 8 * MB, 3 * MB + 1, {"mapped", "other", "private"}),
        ("shared-fit", 8 * MB, 3 * MB, set()),
        ("held", 8 * MB, 2 * MB + 1, {"mapped", "other", "private"}),
        ("held-fit", 8 * MB, 2 * MB, {"mapped", "other"}),
        ("slices", 8 * MB, 3 * MB + 1, {"mapped", "private"}),
        ("fits", 8 * MB, 2 * MB, {"private"}),
        ("released", 8 * MB, 4 * MB, set()),
        ("passed", 8 * MB, 2 * MB + MB // 4, set()),
        ("unknown", 8 * MB, 4 * MB, {"private"}),
    ],
)
def test_windows_integrated_eviction_uses_only_reclaimable_allocations(
    mock_logger: MagicMock, tmp_path, scenario: str, device_room: int, requested: int, survivors: set[str]
):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    _ignore_device_counters(cache)
    try:
        with _patch_integrated_cuda(platform="win32"):
            path = tmp_path / "mapped.bin"
            path.write_bytes(bytes(MB))
            weights = torch.from_file(str(path), shared=False, size=MB // 4)
            base = weights.data_ptr()
            held = scenario in ("held", "held-fit")
            shared = held or scenario in ("shared", "shared-fit")
            for i, key in enumerate(("mapped", "other") if shared else ("mapped",)):
                model = torch.nn.Linear(512, 256, bias=False)
                # Two overlapping storages can keep one view committed.
                offset = i * MB // 16
                view = weights[offset : offset + (3 * MB // 16 if shared else MB // 8)]
                if scenario == "slices":
                    model.weight = torch.nn.Parameter(view)
                    model.bias = torch.nn.Parameter(weights[MB // 8 :])
                else:
                    model.weight = torch.nn.Parameter(torch.from_numpy(view.numpy()))
                cache.put(key, model)
            del model, weights, view
            if scenario == "ordered":
                cache.put("small", torch.nn.Linear(512, 128, bias=False))
            private_rows = {"released": 1536, "passed": 128}.get(scenario, 512)
            cache.put("private", torch.nn.Linear(512, private_rows, bias=False))
            for key in cache._cached_models:
                _entry(cache, key).awaiting_first_use = False
            if scenario == "deferred":
                # Device-resident weights no longer own their original CPU storage.
                _entry(cache, "private").cached_model.model.to("meta")
                _entry(cache, "private").cached_model.cur_vram_bytes = lambda: MB
            handle = None
            if held or scenario in ("released", "passed"):
                handle = LoadedModelWithoutConfig(cache.get("other" if held else "private"), cache)
                handle._end_first_use_window()

            def query(_process, address, _kind, info, _size, _returned):
                nonlocal handle
                assert base <= address < base + MB
                if scenario in ("released", "passed"):
                    handle = None
                info._obj.AllocationBase = base
                info._obj.RegionSize = 4 * MB if scenario == "released" else MB
                info._obj.Flags = 2  # MappedDataFile
                return scenario != "unknown"

            def limits(*_args, **_kwargs):
                if scenario in ("shared-fit", "held-fit"):
                    # Only the last owner gives the mapping back.
                    mapping_freed = {"mapped", "other"}.isdisjoint(cache._cached_models)
                    return MB * (1 + mapping_freed + ("private" not in cache._cached_models)), device_room
                if scenario == "released" and "private" not in cache._cached_models:
                    return 4 * MB, device_room
                if scenario in ("fits", "unknown") and "mapped" not in cache._cached_models:
                    return requested, device_room
                if scenario == "passed":
                    return MB + (0 if "mapped" in cache._cached_models else MB) + (
                        0 if "private" in cache._cached_models else MB // 4
                    ), device_room
                return MB, device_room

            with (
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=limits),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
                patch(
                    "invokeai.backend.util._windows_weight_transfer._memory_api",
                    return_value=(None, SimpleNamespace(QueryVirtualMemoryInformation=query)),
                ),
            ):
                fits = scenario in ("released", "passed", "fits", "shared-fit", "held-fit", "unknown")
                assert cache.make_room_in_vram(requested) == (requested if fits else MB)
            assert set(cache._cached_models) == survivors
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("scenario", "host_room", "device_room", "drop"),
    [
        ("mapped", MB, 8 * MB, True),
        ("private", MB, 8 * MB, False),
        ("device-short", MB, MB, False),
        ("ineffective", MB, 8 * MB, True),
        ("ineffective-unknown", MB, 8 * MB, True),
        # Both half-MiB device drops must help for the request to fit.
        ("ineffective-device", 4 * MB, 3 * MB, True),
        # Only device room starts short. Commit falls after the first device drop.
        ("late-scan", 4 * MB, 3 * MB, True),
        ("partly-resident", -MB // 2, 8 * MB, True),
        ("late-handle", MB, 8 * MB, True),
        ("linux", MB, 8 * MB, False),
        ("locked", MB, 8 * MB, False),
    ],
    ids=[
        "mapped",
        "private",
        "device-short",
        "ineffective",
        "ineffective-unknown",
        "ineffective-device",
        "late-scan",
        "partly-resident",
        "late-handle",
        "linux",
        "locked",
    ],
)
def test_windows_integrated_external_load_drops_mapped_partial_weights_for_commit(
    mock_logger: MagicMock, tmp_path, scenario: str, host_room: int, device_room: int, drop: bool
):
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False)
    _ignore_device_counters(cache)
    handle: LoadedModelWithoutConfig | None = None
    try:
        with _patch_integrated_cuda(platform="linux" if scenario == "linux" else "win32"):
            model = torch.nn.Linear(512, 512, bias=False)
            mapped_start = None
            if scenario != "private":
                path = tmp_path / "mapped.bin"
                path.write_bytes(b"\0" * (4 * MB))
                model.weight = torch.nn.Parameter(torch.from_file(str(path), shared=False, size=512 * 512))
                mapped_start = model.weight.untyped_storage().data_ptr()
            cache.put("mapped", model)
            entry = _entry(cache, "mapped")
            entry.awaiting_first_use = False
            assert entry.cached_model.get_cpu_state_dict() is None
            if scenario == "locked":
                entry.lock()
            del model, entry

            if scenario == "late-handle":
                cache.put("lora", ModelPatchRaw({}))
                entry = _entry(cache, "lora")
                entry.awaiting_first_use = False
                handle = LoadedModelWithoutConfig(entry, cache)
                handle._end_first_use_window()

            ineffective = scenario.startswith("ineffective")
            if ineffective or scenario in ("locked", "late-scan"):
                # A smaller entry makes the walk take its first snapshot before reaching the mapping.
                private = torch.nn.Linear(512, 768 if ineffective else 256, bias=False)
                cache.put("private", private)
                _entry(cache, "private").awaiting_first_use = False
                del private

            def mapped_allocation(start, _nbytes):
                nonlocal handle
                if scenario == "late-handle":
                    handle = None
                if scenario == "ineffective-unknown" and start == mapped_start:
                    return None
                return (start, 4 * MB) if start == mapped_start else False

            def limits(*_args, **_kwargs):
                if "mapped" not in cache._cached_models and not ineffective:
                    return 8 * MB, 8 * MB
                if scenario == "late-scan" and "private" not in cache._cached_models:
                    return MB, device_room + MB // 2
                return host_room, device_room

            with (
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", side_effect=limits),
                patch.object(CachedModelWithPartialLoad, "cur_vram_bytes", return_value=MB // 2),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
                patch(
                    "invokeai.backend.util._windows_weight_transfer.mapped_allocation", side_effect=mapped_allocation
                ),
            ):
                available = cache.make_room_in_vram(4 * MB)
            assert available == (8 * MB if drop and not ineffective else min(host_room, device_room))

            assert ("mapped" not in cache._cached_models) is drop
            if ineffective:
                assert set(cache._cached_models) == {"private"}
            if scenario == "late-scan":
                assert not cache._cached_models
            if scenario == "late-handle":
                assert set(cache._cached_models) == {"lora"}
                assert handle is None
                assert not _entry(cache, "lora").live_handles
            if scenario == "locked":
                assert set(cache._cached_models) == {"mapped", "private"}
                cache._cached_models["mapped"].unlock()
    finally:
        cache.shutdown()


def test_windows_integrated_partial_load_keeps_cpu_weights_while_the_cuda_pool_shrinks(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    _ignore_device_counters(cache)
    cuda_free = GB

    def cuda_mem_get_info(_device):
        nonlocal cuda_free
        cuda_free -= 4096
        return cuda_free, 8 * GB

    try:
        with (
            _patch_integrated_cuda(platform="win32"),
            patch.object(TorchDevice, "cuda_mem_get_info", side_effect=cuda_mem_get_info),
            patch.object(devices_module, "_windows_commit_available", return_value=8 * GB),
        ):
            cache.put("cpu", DummyModule())
            entry = cache.get("cpu")
            entry.awaiting_first_use = False
            cache.memory_manager._offload_unlocked_models(entry.cached_model.total_bytes())
            assert cache.get("cpu") is entry
    finally:
        cache.shutdown()


def test_integrated_cuda_reuses_non_expandable_allocator_credit_after_eviction(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with (
            _patch_integrated_cuda(),
            patch(
                "invokeai.backend.model_manager.load.model_cache.memory_manager.expandable_segments_enabled",
                return_value=False,
            ),
            patch.object(weight_streaming.PINNED_STORAGES, "host_memory_available", return_value=8 * 2**30),
            patch.object(TorchDevice, "memory_available_to_process", return_value=8 * 2**30),
            patch.object(cache.memory_manager, "_get_vram_in_use", return_value=0),
            patch.object(cache.memory_manager, "_get_reclaimable_allocator_bytes", return_value=2 * 2**30),
        ):
            assert cache.memory_manager._get_vram_available(None) == 9 * 2**30
    finally:
        cache.shutdown()


def test_integrated_cuda_calibration_capacity_matches_uncapped_availability(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with (
            _patch_integrated_cuda(),
            patch(
                "invokeai.backend.model_manager.load.model_cache.memory_manager.expandable_segments_enabled",
                return_value=False,
            ),
            patch.object(weight_streaming.PINNED_STORAGES, "host_memory_available", return_value=8 * 2**30),
            patch.object(TorchDevice, "memory_available_to_process", return_value=8 * 2**30),
            patch.object(cache.memory_manager, "_get_vram_in_use", return_value=0),
            patch.object(cache.memory_manager, "_get_reclaimable_allocator_bytes", return_value=2 * 2**30),
        ):
            assert cache.calibration_capacity() == cache.memory_manager._get_vram_available(None) + 1 * 2**30
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("cap_gb", "expected_available_gb"),
    [(12.0, 9.0), (6.0, 5.0)],
    ids=["high-cap-uses-credit", "low-cap-remains-hard-limit"],
)
def test_integrated_cuda_capped_availability_uses_credit_but_honors_cap(
    cap_gb: float, expected_available_gb: float, mock_logger: MagicMock
):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, max_vram_cache_size_gb=cap_gb)
    try:
        with (
            _patch_integrated_cuda(),
            patch(
                "invokeai.backend.model_manager.load.model_cache.memory_manager.expandable_segments_enabled",
                return_value=False,
            ),
            patch.object(weight_streaming.PINNED_STORAGES, "host_memory_available", return_value=8 * 2**30),
            patch.object(TorchDevice, "memory_available_to_process", return_value=8 * 2**30),
            patch.object(cache.memory_manager, "_get_vram_in_use", return_value=0),
            patch.object(cache.memory_manager, "_get_reclaimable_allocator_bytes", return_value=2 * 2**30),
        ):
            assert cache.memory_manager._get_vram_available(None) == int(expected_available_gb * 2**30)
            assert cache.calibration_capacity() == int(min(10.0, cap_gb) * 2**30)
    finally:
        cache.shutdown()


def test_integrated_cuda_stops_after_first_eviction_when_allocator_reuses_freed_capacity(
    mock_logger: MagicMock,
):
    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False)
    try:
        with _patch_integrated_cuda():
            cache.put("first", DummyModule())
            cache.put("second", DummyModule())
            first = _entry(cache, "first")
            second = _entry(cache, "second")
            first.awaiting_first_use = False
            second.awaiting_first_use = False
            first.cached_model._is_in_vram = True
            second.cached_model._is_in_vram = True
            model_bytes = first.cached_model.total_bytes()
            with (
                patch(
                    "invokeai.backend.model_manager.load.model_cache.memory_manager.expandable_segments_enabled",
                    return_value=False,
                ),
                patch.object(
                    cache.memory_manager,
                    "_integrated_cuda_budget_limits",
                    side_effect=[(0, sys.maxsize), (model_bytes, sys.maxsize)],
                ),
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
            ):
                cache.memory_manager._offload_unlocked_models(model_bytes)
        assert set(cache._cached_models) == {"second"}
    finally:
        cache.shutdown()


def test_discrete_cuda_pressure_moves_model_to_ram(mock_logger: MagicMock):
    cache = _make_cuda_cache(mock_logger)
    try:
        with (
            patch("invokeai.backend.util.devices.device_is_integrated", return_value=False),
            patch(
                "invokeai.backend.model_manager.load.model_cache.memory_manager.device_is_integrated_cuda",
                return_value=False,
            ),
            patch("torch.version.hip", None),
        ):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.awaiting_first_use = False
            entry.cached_model._is_in_vram = True

            def unload_to_ram() -> int:
                # A real unload clears the residency flag; `_offload_unlocked_models`' follow-up re-measure
                # guards on it, so the stub must keep it consistent with the move it reports.
                entry.cached_model._is_in_vram = False
                return 1

            entry.cached_model.full_unload_from_vram = MagicMock(side_effect=unload_to_ram)
            _offload_with_headroom(cache, 1, lambda: 0)
        assert "m" in cache._cached_models
        entry.cached_model.full_unload_from_vram.assert_called_once()
    finally:
        cache.shutdown()


def test_oversized_model_on_a_discrete_card_still_tries(mock_logger: MagicMock):
    """A device with its own VRAM fails with a catchable allocator error, so the try-anyway
    behaviour is left exactly as it was."""
    cache = _make_cache("xpu:0", mock_logger)
    try:
        with _patch_integrated(False):
            cache.put("m", DummyModule())
            entry = _entry(cache, "m")
            entry.cached_model.full_load_to_vram = MagicMock(return_value=123)
            assert cache.memory_manager._move_model_to_vram(entry, vram_available=0) == (123, False)
    finally:
        cache.shutdown()


def test_cpu_execution_device_is_not_guarded(mock_logger: MagicMock):
    """CPU has no device memory to exhaust separately from RAM; loading there is a no-op move."""
    cache = _make_cache("cpu", mock_logger)
    try:
        cache.put("m", DummyModule())
        entry = _entry(cache, "m")
        entry.cached_model.full_load_to_vram = MagicMock(return_value=7)
        assert cache.memory_manager._move_model_to_vram(entry, vram_available=0) == (7, False)
    finally:
        cache.shutdown()


def test_mps_is_left_alone(mock_logger: MagicMock):
    """MPS shares memory the same way, but changing Mac behaviour is out of scope for this work.

    Pinned as a test because the natural predicate to reach for -- "does this device have
    dedicated VRAM" -- is False for MPS too, so the guard silently covers Mac unless it is
    scoped deliberately.
    """
    cache = _make_cache("cpu", mock_logger)
    try:
        cache.put("m", DummyModule())
        entry = _entry(cache, "m")
        # Present the cached model as MPS-resident without needing a Mac.
        entry.cached_model._compute_device = torch.device("mps")
        entry.cached_model.full_load_to_vram = MagicMock(return_value=42)
        assert cache.memory_manager._move_model_to_vram(entry, vram_available=0) == (42, False)
    finally:
        cache.shutdown()


def test_overridden_keep_ram_copy_is_reported_once_per_device(mock_logger: MagicMock):
    """Overriding a setting the user turned on is exactly the silent behaviour worth avoiding."""
    cache = _make_cache("xpu:0", mock_logger)
    try:
        with _patch_integrated(True):
            cache.put("a", DummyModule())
            cache.put("b", DummyModule())
        notices = [m for m in _logged_messages(mock_logger) if "keep_ram_copy_of_weights" in m]
        assert len(notices) == 1
        assert "xpu:0" in notices[0]
    finally:
        cache.shutdown()


def test_no_keep_ram_copy_notice_when_the_user_already_disabled_it(mock_logger: MagicMock):
    """Nothing was overridden, so there is nothing to report."""
    cache = _make_cache("xpu:0", mock_logger, keep_ram_copy_of_weights=False)
    try:
        with _patch_integrated(True):
            cache.put("m", DummyModule())
        assert not [m for m in _logged_messages(mock_logger) if "keep_ram_copy_of_weights" in m]
    finally:
        cache.shutdown()


def test_no_keep_ram_copy_notice_on_a_discrete_card(mock_logger: MagicMock):
    cache = _make_cache("xpu:0", mock_logger)
    try:
        with _patch_integrated(False):
            cache.put("m", DummyModule())
        assert not [m for m in _logged_messages(mock_logger) if "keep_ram_copy_of_weights" in m]
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("admission", "buffer_device", "request_mib", "should_evict"),
    [
        ("host", "cuda:0", 3, True),
        ("host", "cpu", 3, True),
        ("host", "cuda:0", 6, False),
        ("device", "cuda:0", 3, True),
        ("device", "cpu", 3, False),
    ],
)
def test_integrated_cuda_admission_counts_unique_buffers_released_by_a_whole_record(
    mock_logger, admission, buffer_device, request_mib, should_evict
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    mib = 2**20
    cache = _make_cuda_cache(mock_logger, enable_partial_loading=True, keep_ram_copy=False, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            model = torch.nn.Linear(512, 512, bias=False)  # 1 MiB of CPU weights
            cache.put("m", model, prefetch=True)
            model = cache._cached_models["m"].cached_model.model
            with FakeTensorMode():
                scale = torch.empty(4 * mib, dtype=torch.uint8, device=buffer_device)
                model.register_buffer("scale", scale, persistent=False)
                model.register_buffer("scale_view", scale.view(-1, 2), persistent=False)
            del model, scale
            available = 0

            def release():
                nonlocal available
                if "m" not in cache._cached_models:
                    available = 4 * mib
                return EmptyCacheOutcome.RAN

            with (
                patch.object(memory_manager, "_host_memory_available", side_effect=lambda: available),
                patch.object(torch.cuda, "memory_reserved", return_value=0),
                patch.object(torch.cuda, "memory_allocated", return_value=0),
                patch.object(TorchDevice, "empty_cache", side_effect=release),
            ):
                if admission == "host":
                    result = cache.make_room(0, host_bytes_needed=request_mib * mib)
                    assert result.ram_headroom_satisfied == should_evict
                else:
                    assert cache.memory_manager._has_offloadable_vram() == (buffer_device == "cuda:0")
                    with patch.object(
                        cache.memory_manager,
                        "_integrated_cuda_budget_limits",
                        side_effect=lambda *_, host_scratch=0: (10 * mib, available),
                    ):
                        cache.memory_manager._max_vram_cache_size_gb = 1.0
                        freed = cache.memory_manager._offload_unlocked_models(request_mib * mib, all_or_nothing=True)
                    assert freed == (4 * mib if should_evict else 0)
            assert ("m" not in cache._cached_models) == should_evict
    finally:
        cache.shutdown()


def test_integrated_host_admission_resamples_after_zero_accounted_tokenizer_eviction(mock_logger: MagicMock):
    from transformers import Qwen2Tokenizer

    from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data

    cache = _make_cuda_cache(mock_logger, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            vocab = {"<|endoftext|>": 0, **{f"token_{i}": i + 1 for i in range(49_999)}}
            tokenizer = Qwen2Tokenizer(vocab=vocab)
            tokenizer_ref = weakref.ref(tokenizer)
            assert len(tokenizer) == 50_000
            assert calc_model_size_by_data(mock_logger, tokenizer) == 0
            cache.put("tokenizer", tokenizer, prefetch=True)
            del tokenizer

            tiny_model = torch.nn.Linear(1, 1, bias=False)
            cache.put("tiny", tiny_model, prefetch=True)
            del tiny_model
            assert cache._cached_models["tokenizer"].cached_model.total_bytes() == 0
            assert cache._cached_models["tiny"].cached_model.total_bytes() == 4
            assert tokenizer_ref() is not None

            host_bytes_needed = 128
            with (
                patch.object(memory_manager, "_host_memory_available", return_value=host_bytes_needed),
                patch.object(torch.cuda, "memory_reserved", return_value=0),
                patch.object(torch.cuda, "memory_allocated", return_value=0),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
            ):
                no_eviction = cache.make_room(0, host_bytes_needed=host_bytes_needed)
            assert no_eviction.ram_headroom_satisfied
            assert no_eviction.models_cleared == 0
            assert set(cache._cached_models) == {"tokenizer", "tiny"}

            host_samples: list[int] = []

            def host_headroom() -> int:
                available = host_bytes_needed if tokenizer_ref() is None else 0
                host_samples.append(available)
                return available

            with (
                patch.object(memory_manager, "_host_memory_available", side_effect=host_headroom),
                patch.object(torch.cuda, "memory_reserved", return_value=0),
                patch.object(torch.cuda, "memory_allocated", return_value=0),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
            ):
                result = cache.make_room(0, host_bytes_needed=host_bytes_needed)

            assert result.ram_headroom_satisfied
            assert result.models_cleared == 1
            assert "tokenizer" not in cache._cached_models
            assert "tiny" in cache._cached_models
            assert tokenizer_ref() is None
            assert host_samples[-1] == host_bytes_needed
    finally:
        cache.shutdown()


def test_integrated_cuda_public_make_room_evicts_zero_accounted_tokenizer_before_ceiling_refusal(
    mock_logger: MagicMock,
):
    from transformers import Qwen2Tokenizer

    from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            vocab = {"<|endoftext|>": 0, **{f"token_{i}": i + 1 for i in range(49_999)}}
            tokenizer = Qwen2Tokenizer(vocab=vocab)
            tokenizer_ref = weakref.ref(tokenizer)
            assert len(tokenizer) == 50_000
            assert calc_model_size_by_data(mock_logger, tokenizer) == 0
            cache.put("tokenizer", tokenizer, prefetch=True)
            del tokenizer

            tiny_model = torch.nn.Linear(1, 1, bias=False)
            cache.put("tiny", tiny_model, prefetch=True)
            del tiny_model
            cache._cached_models["tokenizer"].awaiting_first_use = False
            cache._cached_models["tiny"].awaiting_first_use = False
            assert cache._cached_models["tokenizer"].cached_model.total_bytes() == 0
            assert cache._cached_models["tiny"].cached_model.total_bytes() == 4
            assert tokenizer_ref() is not None

            host_samples: list[int] = []

            def available_after_eviction(*_args) -> int:
                available = 128 if tokenizer_ref() is None else 0
                host_samples.append(available)
                return available

            with (
                patch.object(
                    cache.memory_manager,
                    "_integrated_cuda_budget_limits",
                    side_effect=lambda *_args, host_scratch=0: (available_after_eviction(), 128),
                ),
                patch.object(
                    cache.memory_manager, "_get_physical_vram_available", side_effect=available_after_eviction
                ),
                MODEL_LOAD_LOCK.read_lock(),
            ):
                available = cache.make_room_in_vram(128)

            assert available == 128
            assert "tokenizer" not in cache._cached_models
            assert "tiny" in cache._cached_models
            assert tokenizer_ref() is None
            assert host_samples[-1] == 128
    finally:
        cache.shutdown()


def test_integrated_host_admission_drops_real_t5_tokenizer_before_ceiling_refusal(mock_logger: MagicMock):
    from transformers import T5Tokenizer

    from invokeai.backend.t5.t5_tokenizer import _TOKENIZER_DIR

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            tokenizer = T5Tokenizer.from_pretrained(_TOKENIZER_DIR, local_files_only=True)
            tokenizer_ref = weakref.ref(tokenizer)
            assert len(tokenizer) == 32_100
            cache.put("tokenizer", tokenizer, prefetch=True)
            del tokenizer

            entry = _entry(cache, "tokenizer")
            tokenizer_size = entry.cached_model.total_bytes()
            host_bytes_needed = tokenizer_size + 1
            assert tokenizer_size == len(tokenizer_ref())
            del entry

            def host_headroom() -> int:
                return 0 if tokenizer_ref() is not None else host_bytes_needed

            with (
                patch.object(memory_manager, "_host_memory_available", side_effect=host_headroom),
                patch.object(torch.cuda, "memory_reserved", return_value=0),
                patch.object(torch.cuda, "memory_allocated", return_value=0),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
            ):
                result = cache.make_room(0, host_bytes_needed=host_bytes_needed)

            assert result.ram_headroom_satisfied
            assert result.models_cleared == 1
            assert "tokenizer" not in cache._cached_models
            assert tokenizer_ref() is None
    finally:
        cache.shutdown()


def test_integrated_cuda_make_room_keeps_resident_tensor_when_device_request_is_impossible_with_t5_tokenizer(
    mock_logger: MagicMock,
):
    from transformers import T5Tokenizer

    from invokeai.backend.t5.t5_tokenizer import _TOKENIZER_DIR

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            cache.put("resident", torch.nn.Linear(2, 4, bias=False), prefetch=True)
            resident = _entry(cache, "resident")
            resident.cached_model._is_in_vram = True
            tokenizer = T5Tokenizer.from_pretrained(_TOKENIZER_DIR, local_files_only=True)
            cache.put("tokenizer", tokenizer, prefetch=True)
            del tokenizer

            with (
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(1024, 10)),
                patch.object(cache.memory_manager, "_get_physical_vram_available", return_value=10),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
                patch.object(torch.cuda, "memory_reserved", return_value=0),
                patch.object(torch.cuda, "memory_allocated", return_value=0),
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
                MODEL_LOAD_LOCK.read_lock(),
            ):
                available = cache.make_room_in_vram(128)

            assert available == 10
            assert cache._cached_models.get("resident") is resident
            assert resident.cached_model.is_in_vram()
            assert "tokenizer" in cache._cached_models
    finally:
        cache.shutdown()


@pytest.mark.parametrize("include_zero_accounted_tokenizer", [False, True], ids=["model-only", "with-tokenizer"])
def test_integrated_cuda_make_room_keeps_entries_when_device_request_is_impossible(
    mock_logger: MagicMock, include_zero_accounted_tokenizer: bool
):
    from transformers import Qwen2Tokenizer

    from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data

    cache = _make_cuda_cache(mock_logger, keep_ram_copy=False, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            cache.put("resident", torch.nn.Linear(2, 4, bias=False))
            resident = _entry(cache, "resident")
            resident.awaiting_first_use = False
            resident.cached_model._is_in_vram = True
            assert resident.cached_model.total_bytes() == 32

            if include_zero_accounted_tokenizer:
                tokenizer = Qwen2Tokenizer(vocab={"<|endoftext|>": 0})
                assert calc_model_size_by_data(mock_logger, tokenizer) == 0
                cache.put("tokenizer", tokenizer)
                cache._cached_models["tokenizer"].awaiting_first_use = False
                del tokenizer

            with (
                patch.object(cache.memory_manager, "_integrated_cuda_budget_limits", return_value=(1024, 10)),
                patch.object(cache.memory_manager, "_get_physical_vram_available", return_value=10),
                patch.object(cache.memory_manager, "_inactive_cuda_split_bytes", return_value=0),
                patch.object(torch.cuda, "memory_reserved", return_value=0),
                patch.object(torch.cuda, "memory_allocated", return_value=0),
                patch.object(TorchDevice, "empty_cache", return_value=EmptyCacheOutcome.RAN),
                MODEL_LOAD_LOCK.read_lock(),
            ):
                cache.make_room_in_vram(128)

            assert cache._cached_models.get("resident") is resident
            assert not resident.detached
            assert resident.cached_model.is_in_vram()
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("cap_gb", "request_gb", "already_reclaimable_gb", "segment_owner", "outcome"),
    [
        (None, 3, 0, "idle", "loaded"),
        (3, 3, 0, "idle", "loaded"),
        (2, 3, 0, "idle", "kept"),
        (None, 8, 2, "idle", "kept"),
        (None, 3, 0, "other", "kept"),
        (None, 3, 0, "both", "evicted-but-short"),
    ],
    ids=[
        "physical",
        "cap-fits",
        "cap-too-small",
        "reclaimable-already-counted",
        "cpu-only-entry",
        "segment-still-pinned",
    ],
)
def test_integrated_full_model_lock_can_reclaim_a_native_segment(
    mock_logger, cap_gb, request_gb, already_reclaimable_gb, segment_owner, outcome
):
    cache = _make_cuda_cache(mock_logger, max_vram_cache_size_gb=cap_gb, keep_ram_copy=False, working_mem_gb=0)
    try:
        with _patch_integrated_cuda():
            cache.put("idle", torch.nn.Linear(1, 1), prefetch=True)
            idle = cache._cached_models["idle"].cached_model
            idle._is_in_vram = segment_owner != "other"
            idle._total_bytes = GB
            del idle
            cache.put("target", torch.nn.Linear(1, 1))
            target = cache._cached_models["target"]
            target.cached_model._total_bytes = request_gb * GB

            # Each owner holds a 1 GiB live block. The 3 GiB of inactive splits can return only
            # after the last owner goes. CPU-only idle entries hold no block in this segment.
            def live_bytes():
                idle_live = segment_owner != "other" and "idle" in cache._cached_models
                return (int(idle_live) + int(segment_owner != "idle")) * GB

            segment_bytes = live_bytes() + 3 * GB
            reserved = segment_bytes + already_reclaimable_gb * GB
            host_free = GB

            def release():
                nonlocal reserved, host_free
                if live_bytes() == 0:
                    host_free += reserved
                    reserved = 0
                return EmptyCacheOutcome.RAN

            with (
                patch.object(cache.memory_manager, "_uses_cuda_async_pool", return_value=False),
                patch.object(memory_manager, "expandable_segments_enabled", return_value=False),
                patch.object(torch.cuda, "memory_reserved", side_effect=lambda _device: reserved),
                patch.object(torch.cuda, "memory_allocated", side_effect=lambda _device: live_bytes()),
                patch.object(
                    torch.cuda,
                    "memory_stats",
                    side_effect=lambda _device: {
                        "inactive_split_bytes.all.current": segment_bytes - live_bytes() if live_bytes() else 0
                    },
                ),
                patch.object(memory_manager, "_host_memory_available", side_effect=lambda: host_free),
                patch.object(TorchDevice, "empty_cache", side_effect=release),
                patch.object(target.cached_model.model, "to") as move,
            ):
                if outcome == "loaded":
                    assert cache.lock(target, None)
                    cache.unlock(target)
                    assert target.cached_model.is_in_vram()
                    move.assert_called_once_with(cache.execution_device)
                else:
                    with pytest.raises(torch.OutOfMemoryError, match="shares memory"):
                        cache.lock(target, None)
                    move.assert_not_called()
            assert ("idle" in cache._cached_models) == (outcome == "kept")
    finally:
        cache.shutdown()
