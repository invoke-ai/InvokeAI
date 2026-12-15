import logging
import threading
from unittest.mock import patch

import pytest
import torch

from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.load import load_base as load_base_module
from invokeai.backend.model_manager.load.load_base import LoadedModel, LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache, OffloadLedger
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.working_memory.estimate import WorkingMemoryEstimate, WorkingMemoryTerm


class ModelWithRequiredScale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.scale = torch.nn.Parameter(torch.ones(4))


class FakeCache:
    def __init__(self):
        self.lock_calls = 0
        self.unlock_calls = 0
        self.reserved: list[int | None] = []

    def lock(
        self,
        cache_record: CacheRecord,
        working_mem_bytes: int | None,
        max_move_bytes: int | None = None,
        offload_ledger: OffloadLedger | None = None,
    ) -> bool:
        del cache_record, max_move_bytes, offload_ledger
        self.lock_calls += 1
        self.reserved.append(working_mem_bytes)
        return True

    def unlock(self, cache_record: CacheRecord) -> None:
        del cache_record
        self.unlock_calls += 1


def test_model_on_device_repairs_required_tensors_for_partial_models():
    model = ModelWithRequiredScale()
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)
    loaded_model = LoadedModelWithoutConfig(
        cache_record=CacheRecord(key="test", cached_model=cached_model), cache=FakeCache()
    )

    with loaded_model.model_on_device():
        assert model.scale.device.type == "meta"
        assert all(param.device.type == "cpu" for param in model.linear.parameters())


def test_model_on_device_leaves_full_load_models_unchanged():
    model = torch.nn.Linear(4, 4)
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device("meta"), total_bytes=1, keep_ram_copy=False
    )
    loaded_model = LoadedModelWithoutConfig(
        cache_record=CacheRecord(key="test", cached_model=cached_model), cache=FakeCache()
    )

    with loaded_model.model_on_device() as (_, returned_model):
        assert returned_model is model
        assert all(param.device.type == "cpu" for param in model.parameters())


def _full_load_model(cache: FakeCache) -> LoadedModelWithoutConfig:
    cached_model = CachedModelOnlyFullLoad(
        model=torch.nn.Linear(4, 4), compute_device=torch.device("meta"), total_bytes=1, keep_ram_copy=False
    )
    return LoadedModelWithoutConfig(cache_record=CacheRecord(key="vae-key", cached_model=cached_model), cache=cache)


_ESTIMATE = WorkingMemoryEstimate(
    estimator="vae.flux2",
    version=1,
    features={"operation": "decode"},
    terms=(WorkingMemoryTerm.fitted("convolutions", "k_decode", 3 * 2**29 + 0.25, {"k_decode": 2.0}),),
    source="shipped:conv_backend=cudnn",
)


def test_a_working_memory_estimate_reserves_its_bytes_and_logs_where_they_came_from(caplog):
    cache = FakeCache()
    logger = "invokeai.backend.model_manager.load.load_base"
    # Created before the level is lowered: creating it sets the configured level, which would undo that.
    InvokeAILogger.get_logger(logger)

    with (
        caplog.at_level(logging.DEBUG, logger=logger),
        _full_load_model(cache).model_on_device(working_memory=_ESTIMATE),
    ):
        pass

    assert cache.reserved == [3 * 2**30]
    assert cache.unlock_calls == 1
    (record,) = [r for r in caplog.records if r.name == logger]
    assert "vae-key" in record.message
    assert "vae.flux2 reserves 3072 MB (shipped:conv_backend=cudnn)" in record.message


@pytest.mark.parametrize("target", [None, 0])
def test_an_estimate_and_a_byte_count_together_are_refused_before_locking(target):
    cache = FakeCache()

    with pytest.raises(ValueError, match="not both"):
        with _full_load_model(cache).model_on_device(1024, working_memory=_ESTIMATE, max_resident_bytes=target):
            pass

    assert cache.lock_calls == 0


def test_canceled_targeted_lock_releases_the_first_use_hold_and_allows_reentry():
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        shared_cpu_weights=None,
    )
    try:
        model = torch.nn.Linear(4, 4)
        cache.put("m", model)
        record, claim = cache.get_with_first_use_claim("m")
        loaded = LoadedModel(None, record, cache, claim)
        assert record.in_first_use_window
        with pytest.raises(CanceledException):
            with loaded.model_on_device(working_mem_bytes=1024, max_resident_bytes=0) as (weights, locked):
                assert weights is None and locked is model
                assert record.is_locked and not record.in_first_use_window
                raise CanceledException()

        assert cache.locks_held() == 0
        with loaded.model_in_ram() as pinned:
            assert pinned is model and record.is_locked
        assert not record.is_locked
    finally:
        cache.shutdown()


def test_cpu_temporary_host_allocation_skips_estimate_and_writer():
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        shared_cpu_weights=None,
    )
    try:
        cache.put("m", torch.nn.Linear(4, 4))
        loaded = LoadedModelWithoutConfig(cache.get("m"), cache)
        with loaded.temporary_host_allocation(lambda: pytest.fail("unexpected host estimate")):
            assert not MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
    finally:
        cache.shutdown()


def test_an_estimate_passed_as_a_byte_count_says_where_it_goes():
    """The positional slot is `working_mem_bytes`; an estimate there would fail deep inside the cache instead."""
    cache = FakeCache()

    with pytest.raises(TypeError, match="working_memory="):
        with _full_load_model(cache).model_on_device(_ESTIMATE):
            pass

    assert cache.lock_calls == 0


def test_supports_partial_loading_reflects_cached_model_type():
    partial_model = CachedModelWithPartialLoad(
        model=torch.nn.Linear(4, 4), compute_device=torch.device("meta"), keep_ram_copy=False
    )
    full_model = CachedModelOnlyFullLoad(
        model=torch.nn.Linear(4, 4), compute_device=torch.device("meta"), total_bytes=1, keep_ram_copy=False
    )

    loaded_partial_model = LoadedModelWithoutConfig(CacheRecord(key="partial", cached_model=partial_model), cache=None)
    assert loaded_partial_model.supports_partial_loading
    assert not LoadedModelWithoutConfig(
        CacheRecord(key="full", cached_model=full_model), cache=None
    ).supports_partial_loading


def test_dedicated_device_pin_does_not_wait_for_cold_load_writer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(load_base_module, "device_is_integrated_cuda", lambda _device: False)
    writer_holding = threading.Event()
    release_writer = threading.Event()

    def writer() -> None:
        with MODEL_LOAD_LOCK.write_lock():
            writer_holding.set()
            release_writer.wait(timeout=10)

    class CacheThatStartsWriter(FakeCache):
        def lock(self, cache_record, working_mem_bytes, max_move_bytes=None, offload_ledger=None):
            del cache_record, working_mem_bytes, max_move_bytes, offload_ledger
            self.lock_calls += 1
            self.writer_thread = threading.Thread(target=writer)
            self.writer_thread.start()
            return True

    cached_model = CachedModelWithPartialLoad(
        model=torch.nn.Linear(4, 4), compute_device=torch.device("meta"), keep_ram_copy=False
    )
    record = CacheRecord(key="partial", cached_model=cached_model)
    cache = CacheThatStartsWriter()
    loaded_model = LoadedModelWithoutConfig(record, cache=cache)
    pin_started = threading.Event()
    with (
        patch.object(loaded_model, "repair_required_tensors_on_device", side_effect=writer_holding.wait),
        patch.object(cached_model, "pin_streamed_weights", side_effect=pin_started.set),
    ):
        pin_thread = threading.Thread(target=loaded_model._lock_on_device, args=(None,))
        pin_thread.start()
        try:
            assert writer_holding.wait(timeout=10)
            assert pin_started.wait(timeout=5), "slow pinning must not wait on the global model-load lock"
        finally:
            release_writer.set()
            pin_thread.join(timeout=10)
    cache.writer_thread.join(timeout=10)
    assert not pin_thread.is_alive() and not cache.writer_thread.is_alive()
    assert pin_started.is_set()
    loaded_model._unlock()


def test_integrated_device_pin_waits_for_cold_load_writer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(load_base_module, "device_is_integrated_cuda", lambda _device: True)
    cached_model = CachedModelWithPartialLoad(
        model=torch.nn.Linear(4, 4), compute_device=torch.device("cuda"), keep_ram_copy=False
    )
    record = CacheRecord(key="partial", cached_model=cached_model)
    record.lock()
    loaded_model = LoadedModelWithoutConfig(record, cache=None)
    writer_holding = threading.Event()
    release_writer = threading.Event()
    read_lock_entered = threading.Event()
    pin_started = threading.Event()
    original_read_lock = MODEL_LOAD_LOCK.read_lock

    def read_lock():
        read_lock_entered.set()
        return original_read_lock()

    def writer() -> None:
        with MODEL_LOAD_LOCK.write_lock():
            writer_holding.set()
            release_writer.wait(timeout=5)

    writer_thread = threading.Thread(target=writer)
    writer_thread.start()
    assert writer_holding.wait(timeout=5)
    with (
        patch.object(MODEL_LOAD_LOCK, "read_lock", side_effect=read_lock),
        patch.object(cached_model, "pin_streamed_weights", side_effect=pin_started.set),
    ):
        pin_thread = threading.Thread(target=loaded_model._pin_streamed_weights_of_a_trimmed_lock, args=(1,))
        pin_thread.start()
        try:
            assert read_lock_entered.wait(timeout=5), "integrated pin did not take the model-load read lock"
            assert not pin_started.is_set(), "integrated pin started before the cold-load writer released its lock"
        finally:
            release_writer.set()
            pin_thread.join(timeout=5)
    writer_thread.join(timeout=5)
    assert not pin_thread.is_alive() and not writer_thread.is_alive()
    assert pin_started.is_set()
    record.unlock()


@pytest.mark.parametrize("integrated", [False, True])
def test_withdrawing_streaming_demand_holds_the_model_read_lock_only_on_integrated_cuda(monkeypatch, integrated):
    monkeypatch.setattr(load_base_module, "device_is_integrated_cuda", lambda _device: integrated)
    cached_model = CachedModelWithPartialLoad(
        model=torch.nn.Linear(4, 4), compute_device=torch.device("meta"), keep_ram_copy=False
    )
    record = CacheRecord(key="partial", cached_model=cached_model)

    class NoMoveCache(FakeCache):
        def hold_model_residency(self, record, target):
            return 0

    loaded = LoadedModelWithoutConfig(record, cache=NoMoveCache())
    read_locks = []

    def withdraw(*, withdraw_only):
        assert withdraw_only
        read_locks.append(MODEL_LOAD_LOCK._readers)

    monkeypatch.setattr(cached_model, "pin_streamed_weights", withdraw)
    record.lock()
    try:
        loaded.hold_resident_bytes(0)
        assert read_locks == [1 if integrated else 0]
    finally:
        record.unlock()


def test_enter_unlocks_if_repair_raises():
    class BrokenCachedModel(CachedModelWithPartialLoad):
        def repair_required_tensors_on_compute_device(self) -> int:
            raise RuntimeError("repair failed")

    model = ModelWithRequiredScale()
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    cached_model = BrokenCachedModel(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)
    fake_cache = FakeCache()
    loaded_model = LoadedModelWithoutConfig(
        cache_record=CacheRecord(key="test", cached_model=cached_model), cache=fake_cache
    )

    with pytest.raises(RuntimeError, match="repair failed"):
        loaded_model.__enter__()

    assert fake_cache.lock_calls == 1
    assert fake_cache.unlock_calls == 1
