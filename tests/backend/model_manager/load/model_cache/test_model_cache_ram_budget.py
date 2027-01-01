"""End-to-end tests of the global RamBudget driving eviction across per-device caches.

Validates that the budget counts a shared model once (not once-per-GPU), counts non-deduplicated
models per-instance, and that eviction is made against the global deduplicated total - including the
case where a cache cannot free RAM because another device still holds the model. Runs on CPU.
"""

import gc
import logging
import threading
import time
import weakref
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.cache_stats import CacheStats
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.memory_policy import calc_global_ram_budget
from invokeai.backend.model_manager.load.model_cache.model_cache import (
    GB,
    MIN_RAM_CACHE_BYTES,
    RAM_CACHE_BASELINE_BYTES,
    RAM_CACHE_SYSTEM_FRACTION,
    ModelCache,
)
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.util.calc_tensor_size import calc_tensor_size
from invokeai.backend.util.devices import EmptyCacheOutcome, TorchDevice
from tests.backend.model_manager.load.model_cache.cached_model.utils import DummyModule

# Persistent state-dict bytes of one DummyModule (what the shared store accounts for a shared model).
S = sum(calc_tensor_size(v) for v in DummyModule().state_dict().values())


@pytest.fixture
def mock_logger():
    logger = MagicMock()
    logger.getEffectiveLevel.return_value = logging.INFO
    return logger


@pytest.fixture(autouse=True)
def _collect_only_this_tests_objects():
    """These tests call gc.collect() to run finalizers, often once per loop iteration. A full collection walks
    the whole heap of the worker process, a third of a second deep into a session. Freezing what existed before
    the test leaves every collection to the objects the test created, which is where its garbage lives."""
    gc.freeze()
    yield
    gc.unfreeze()


def _make_cache(store, budget, logger, keep_ram_copy=True, partial=False) -> ModelCache:
    return ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=partial,
        keep_ram_copy_of_weights=keep_ram_copy,
        execution_device="cpu",
        storage_device="cpu",
        logger=logger,
        shared_cpu_weights=store,
        ram_budget=budget,
    )


def _use_and_release(cache: ModelCache, key: str):
    """Mirror a production load-use cycle: retrieve, lock for inference (CPU execution, so no
    VRAM move), unlock. The lock() ends the post-admission grace, leaving the entry an evictable
    idle resident."""
    record = cache.get(key)
    cache.lock(record, None)
    cache.unlock(record)
    return record


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    """Poll until predicate() is true - budget reconciles may run on a background thread."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_shared_model_counts_once_in_global_budget(mock_logger):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("m", DummyModule())
        one_device = budget.total_in_use()
        assert one_device == S

        cache_b.put("m", DummyModule())
        # Second device shares the weights -> the global budget total does NOT grow.
        assert budget.total_in_use() == one_device
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


@pytest.mark.parametrize("partial", [False, True])
def test_admission_reports_deduplicated_peer_bytes_and_local_events(mock_logger, monkeypatch, partial):
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda _: partial)
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=3 * S, shared_store=store)
    owner = _make_cache(store, budget, mock_logger, partial=partial)
    peer = _make_cache(store, budget, mock_logger, partial=partial)
    try:
        owner.put("shared", DummyModule(), prefetch=True)
        peer.put("shared", DummyModule(), prefetch=True)
        peer.put("other", DummyModule(), prefetch=True)
        owner.stats = CacheStats()
        peer.stats = CacheStats()
        local, remote = [], []
        owner.on_cache_models_cleared(lambda **event: local.append((event["models_cleared"], event["bytes_freed"])))
        peer.on_cache_models_cleared(lambda **event: remote.append((event["models_cleared"], event["bytes_freed"])))

        result = owner.make_room(2 * S)

        assert (result.models_cleared, result.bytes_freed) == (2, S)
        assert budget.total_in_use() == S
        assert set(peer._cached_models) == {"other"}
        assert local == [(1, 0)]
        assert remote == [(1, S)]
        assert owner.stats.cleared == peer.stats.cleared == 1
    finally:
        owner.shutdown()
        peer.shutdown()


def test_matching_put_releases_pin_if_injection_fails_after_peer_eviction(mock_logger, monkeypatch):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=8 * 8 * 4, shared_store=store)
    source = _make_cache(store, budget, mock_logger)
    dest = _make_cache(store, budget, mock_logger)
    try:
        source.put("m", torch.nn.Linear(8, 8, bias=False))
        _use_and_release(source, "m")
        canonical = store.peek("m")
        assert canonical is not None
        adopted = torch.nn.Linear(8, 8, bias=False)
        adopted.load_state_dict(canonical, assign=True)

        # Even a zero-byte reservation must attempt eviction when the budget is over its cap.
        budget.add_non_shared(1)

        def fail_injection(model):
            with pytest.raises(IndexError):
                source.get("m")
            assert store.peek("m") is canonical
            raise RuntimeError("custom-layer injection failed")

        monkeypatch.setattr(model_cache_module, "apply_custom_layers_to_model", fail_injection)
        with pytest.raises(RuntimeError, match="custom-layer injection failed"):
            dest.put("m", adopted)

        with pytest.raises(IndexError):
            dest.get("m")
        assert store.peek("m") is None
        assert budget.total_in_use() == 1
    finally:
        source.shutdown()
        dest.shutdown()


@pytest.mark.parametrize("case", ["independent", "fresh_weights", "private_buffer"])
def test_nonmatching_admission_reserves_full_size(mock_logger, case):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=356, shared_store=store)
    source = _make_cache(store, budget, mock_logger)
    dest = _make_cache(store, budget, mock_logger)
    try:
        source.put("m", torch.nn.Linear(8, 8, bias=False))
        _use_and_release(source, "m")
        canonical = store.peek("m")
        assert canonical is not None
        model = torch.nn.Linear(8, 8, bias=False)
        if case == "private_buffer":
            model.load_state_dict(canonical, assign=True)
            model.register_buffer("private", torch.ones(8), persistent=False)
        dest.put("other" if case == "independent" else "m", model)
        with pytest.raises(IndexError):
            source.get("m")
    finally:
        source.shutdown()
        dest.shutdown()
    assert store.total_bytes_in_use() == 0


def test_partial_loading_matching_admission_keeps_peer(mock_logger, monkeypatch):
    # Exercise the partial wrapper without selecting an accelerator.
    monkeypatch.setattr(memory_manager, "device_has_dedicated_vram", lambda _: True)
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=356, shared_store=store)
    source = _make_cache(store, budget, mock_logger, partial=True)
    dest = _make_cache(store, budget, mock_logger, partial=True)
    try:
        source.put("m", torch.nn.Linear(8, 8, bias=False))
        first = _use_and_release(source, "m")
        canonical = store.peek("m")
        assert canonical is not None
        model = torch.nn.Linear(8, 8, bias=False)
        model.load_state_dict(canonical, assign=True)
        dest.put("m", model)
        assert source.get("m") is first
        assert isinstance(dest.get("m").cached_model, CachedModelWithPartialLoad)
        assert store.refcount("m") == 2
        assert budget.total_in_use() == 256
    finally:
        source.shutdown()
        dest.shutdown()
    assert budget.total_in_use() == 0


def _collect_until(predicate, attempts: int = 5) -> bool:
    """gc.collect() until predicate() holds - finalizer chains can need more than one pass."""
    for _ in range(attempts):
        gc.collect()
        if predicate():
            return True
    return predicate()


def test_shutdown_releases_shared_weights_synchronously(mock_logger):
    """shutdown() must release its resident records' shared references itself: the finalizer
    fallback only enqueues, and at teardown there may be no later store operation to drain the
    queue - so relying on collection would leave the canonical tensors pinned indefinitely."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    assert store.refcount("m") == 1

    cache.shutdown()
    # No gc, no further store activity needed: the release was synchronous.
    assert store._entries.get("m") is None
    assert store._deferred_releases.qsize() == 0


def test_shutdown_evicts_unlocked_records(mock_logger):
    """shutdown() must route resident records through eviction, not merely release their
    shared-store references: a released-but-retained record keeps its tensors alive while the
    store (and budget) report zero - accounting that no longer describes reality."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    record = _use_and_release(cache, "m")
    wrapper_ref = weakref.ref(record.cached_model)
    del record

    cache.shutdown()
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0
    # The record is gone, so the tensors really are released: the zero accounting is true.
    assert _collect_until(lambda: wrapper_ref() is None)


def test_shutdown_eviction_notifies_observers_and_updates_stats(mock_logger):
    """shutdown() is an eviction path, so its cleared event must match other evictions."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    cache.stats = CacheStats()
    callback = MagicMock()
    cache.on_cache_models_cleared(callback)

    cache.shutdown()

    assert cache.stats.cleared == 1
    callback.assert_called_once()
    kwargs = callback.call_args.kwargs
    assert kwargs["models_cleared"] == 1
    assert kwargs["bytes_requested"] == 0
    assert kwargs["bytes_freed"] > 0


def test_abandoned_shutdown_record_eviction_notifies_observers_and_updates_stats(mock_logger):
    """Deferred stale eviction must expose the same clear event as synchronous eviction."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    cache.stats = CacheStats()
    callback = MagicMock()
    cache.on_cache_models_cleared(callback)

    cache.shutdown()
    del loaded_model

    assert _wait_until(lambda: "m" not in cache._cached_models)
    assert cache.stats.cleared == 1
    callback.assert_called_once()
    kwargs = callback.call_args.kwargs
    assert kwargs["models_cleared"] == 1
    assert kwargs["bytes_requested"] == 0
    assert kwargs["bytes_freed"] > 0


def test_budget_reconcile_eviction_notifies_observers_and_updates_stats(mock_logger):
    """Background budget eviction must expose the same clear event as direct eviction."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    cache.stats = CacheStats()
    callback = MagicMock()
    cache.on_cache_models_cleared(callback)

    budget.add_non_shared(S, cache=cache)
    cache.request_budget_reconcile()

    assert _wait_until(lambda: "m" not in cache._cached_models)
    assert cache.stats.cleared == 1
    callback.assert_called_once()
    kwargs = callback.call_args.kwargs
    assert kwargs["models_cleared"] == 1
    assert kwargs["bytes_requested"] == 0
    assert kwargs["bytes_freed"] > 0


def test_budget_reconcile_dropped_wrapper_is_reclaimable_at_the_trim(mock_logger, monkeypatch):
    """The shared-budget reconcile must actually free what it dropped: the last dropped entry's
    wrapper outliving the drop loop (a loop local) keeps its pages mapped past the reconcile's
    gc.collect()/empty_cache(), so the trim samples bytes the driver still holds. Release the
    wrapper before collection so reclaimability holds at the trim. One idle model and a reconcile
    its eviction satisfies: the wrapper must be reclaimable when the trim runs."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        _use_and_release(cache, "m")
        model_ref = weakref.ref(cache._cached_models["m"].cached_model)
        reclaimed_at_trim: list[bool] = []

        def observe_trim() -> EmptyCacheOutcome:
            reclaimed_at_trim.append(model_ref() is None)
            return EmptyCacheOutcome.RAN

        monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda _cls, **_kw: observe_trim()))
        budget.add_non_shared(S, cache=cache)
        cache.request_budget_reconcile()
        assert _wait_until(lambda: bool(reclaimed_at_trim)), "the reconcile never reached its trim after dropping"
        assert "m" not in cache._cached_models
        assert all(reclaimed_at_trim), "the last dropped wrapper outlived the reconcile's collection/trim"
    finally:
        cache.shutdown()


def test_shutdown_retains_locked_records_with_their_accounting(mock_logger):
    """A record locked by an in-flight generation at shutdown() keeps its shared-store reference:
    its tensors really are resident, so the store and budget must keep saying so. unlock() then
    evicts it through the ordinary stale path, releasing exactly once."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    record = cache.get("m")
    cache.lock(record, None)

    cache.shutdown()
    # Still locked: ownership and accounting are retained.
    assert "m" in cache._cached_models
    assert store.refcount("m") == 1
    assert budget.total_in_use() == S

    cache.unlock(record)
    # The last unlock evicts the stale-marked record and returns the accounting to zero.
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


def test_shutdown_evicts_unclaimed_admission_with_live_worker(mock_logger):
    """An unclaimed put() has no owner that can release its admission after shutdown()."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
    assert cache._cached_models["m"].awaiting_first_use

    cache.shutdown()
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


def test_stale_eviction_ignores_a_readmitted_record_under_the_same_key(mock_logger):
    """A stale-marked record can be detached while still locked (the VRAM-move error paths call
    _delete_cache_entry on a locked record) and the key re-admitted before its last unlock().
    The stale eviction must match the record by IDENTITY: a key-only match would pop the new
    record - detaching it from all accounting - and debit the budget for the old record's bytes."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    record_1 = cache.get("m")
    cache.lock(record_1, None)

    cache.shutdown()  # marks the locked record stale
    # Simulate the error-path delete of the locked record (see _move_model_to_vram/_ram), then a
    # post-shutdown re-admission of the same key (reachable: see the put()-after-shutdown() note).
    cache._delete_cache_entry(record_1)
    cache.put("m", DummyModule())
    record_2 = cache._cached_models["m"]
    assert record_2 is not record_1
    in_use_after_readmission = budget.total_in_use()
    assert in_use_after_readmission == S

    # The detached record's last unlock must not evict the re-admitted record or touch the budget.
    cache.unlock(record_1)
    assert cache._cached_models.get("m") is record_2
    assert store.refcount("m") == 1
    assert budget.total_in_use() == in_use_after_readmission


def test_no_duplicate_canonical_when_peer_reloads_after_shutdown(mock_logger):
    """The canonical entry must survive while a locked holder retains it, so a peer cache
    reloading the key after this cache's shutdown() adopts the SAME canonical tensors instead of
    registering a second copy alongside the still-resident one."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("m", DummyModule())
        record_a = cache_a.get("m")
        cache_a.lock(record_a, None)
        canonical_before = store.peek("m")

        cache_a.shutdown()
        cache_b.put("m", DummyModule())
        _use_and_release(cache_b, "m")
        # cache_b adopted the existing canonical: one copy in RAM, referenced by both holders.
        assert store.peek("m") is canonical_before
        assert store.refcount("m") == 2
        assert budget.total_in_use() == S

        cache_a.unlock(record_a)
        assert store.refcount("m") == 1
        assert budget.total_in_use() == S
    finally:
        cache_b.shutdown()


def test_shutdown_retains_record_inside_get_to_lock_window(mock_logger):
    """shutdown() racing the gap between get() and the LoadedModel's first lock must retain the
    record (JPPhoto review, 2026-08-13): a warm record is past its admission grace, so without
    the wrapper's first-use hold the sweep would evict it, releasing shared-store ownership while
    the holder proceeds to lock the detached record - and a peer's reload of the same key would
    then mint a duplicate canonical copy that the budget counts only once."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("m", DummyModule())
        _use_and_release(cache_a, "m")  # warm: past the admission grace, unlocked

        # A generation retrieves the model; shutdown() lands before it enters the context.
        loaded_model = LoadedModelWithoutConfig(cache_record=cache_a.get("m"), cache=cache_a)
        canonical_before = store.peek("m")
        cache_a.shutdown()

        record = cache_a._cached_models.get("m")
        assert record is loaded_model._cache_record, "shutdown() evicted the record mid-window"
        assert record.is_stale
        assert store.refcount("m") == 1
        assert budget.total_in_use() == S

        # A peer reloading the key while the holder is still using it adopts the SAME canonical.
        with loaded_model as _model:
            assert cache_a._cached_models.get("m") is loaded_model._cache_record, "locked a detached record"
            cache_b.put("m", DummyModule())
            _use_and_release(cache_b, "m")
            assert store.peek("m") is canonical_before, "peer reload minted a duplicate canonical"
            assert store.refcount("m") == 2
            assert budget.total_in_use() == S

        # Exiting the context is the record's last release: the stale mark set at shutdown()
        # evicts it with its accounting.
        assert "m" not in cache_a._cached_models
        assert store.refcount("m") == 1
        assert budget.total_in_use() == S
    finally:
        cache_b.shutdown()


def test_shutdown_retains_a_claimed_admission_for_its_in_flight_load(mock_logger):
    """A loader between its put() and its retrieval still holds the canonical tensors it just
    admitted, so shutdown() must retain that record. Evicting it would release shared-store
    ownership (and debit the budget) for bytes that are still resident - a peer's reload would
    then mint a duplicate canonical the budget counts once - and would fail the in-flight load
    with an IndexError from a retrieval that no longer finds its own model. Invoker.stop() stops
    the model manager BEFORE the session processor, whose workers are cancelled but not joined,
    so that load is genuinely still running."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        # The loader admits its model and still holds it; shutdown() lands before the retrieval.
        admission_claim = cache_a.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None, "the admission was not claimable"
        record = cache_a._cached_models["m"]
        canonical_before = store.peek("m")
        cache_a.shutdown()

        assert cache_a._cached_models.get("m") is record, "shutdown() evicted a record mid-admission"
        assert record.is_stale
        assert store.refcount("m") == 1
        assert budget.total_in_use() == S

        # A peer loading the key now adopts the same canonical rather than duplicating it.
        cache_b.put("m", DummyModule())
        _use_and_release(cache_b, "m")
        assert store.peek("m") is canonical_before, "peer reload minted a duplicate canonical"
        assert store.refcount("m") == 2

        # The loader's retrieval still finds its model, and hands the shield to its own claim.
        retrieved, first_use_claim = cache_a.get_with_first_use_claim("m")
        assert retrieved is record
        admission_claim.release()

        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache_a, first_use_claim=first_use_claim)
        with loaded_model as _model:
            assert cache_a._cached_models.get("m") is record, "locked a detached record"
        assert "m" not in cache_a._cached_models
        assert store.refcount("m") == 1
        assert budget.total_in_use() == S
    finally:
        cache_b.shutdown()


def test_a_cancelled_claimed_admission_is_evicted_at_shutdown(mock_logger):
    """JPPhoto's report in its own order (2026-08-30): a load that admits a model and is then
    cancelled before its retrieval leaves no wrapper, so no finalizer and no unlock() is ever
    coming, and after shutdown no further put() is guaranteed to run the sweep that was the
    put()-set grace's last backstop - the record, its shared-store reference and its budget charge
    used to stand until the cache object was collected. The admission claim is what ends it:
    dropping it releases the admission, so the shutdown sweep finds an ordinary idle record."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    admission_claim = cache.put("m", DummyModule(), claim_admission=True)
    assert admission_claim is not None
    record = cache._cached_models["m"]

    del admission_claim  # the load is cancelled between its put() and its retrieval
    gc.collect()
    assert _wait_until(lambda: not record.in_first_use_window), "the cancelled admission stayed shielded"

    cache.shutdown()
    assert "m" not in cache._cached_models, "shutdown() retained an admission nothing can release"
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


def test_a_dropped_admission_claim_lets_shutdown_evict_its_record(mock_logger):
    """The other half of the claimed admission: a load cancelled before its retrieval drops the
    claim, and that release is what evicts the record the shutdown sweep retained for it - with
    its shared-store reference and its budget bytes."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    admission_claim = cache.put("m", DummyModule(), claim_admission=True)
    assert admission_claim is not None
    record = cache._cached_models["m"]
    assert record.first_use_holds == 1
    assert not record.awaiting_first_use, "a claimed admission must use its claim instead of grace"

    cache.shutdown()
    assert cache._cached_models.get("m") is record

    del admission_claim  # the load was cancelled before it could retrieve the model
    gc.collect()
    assert _wait_until(lambda: "m" not in cache._cached_models), "a cancelled admission stayed resident"
    assert _wait_until(lambda: store.refcount("m") == 0), "the evicted record kept its shared-weights reference"
    assert _wait_until(lambda: budget.total_in_use() == 0), "the evicted record kept its budget bytes"


def test_a_dead_worker_falls_back_to_the_admission_claim(mock_logger):
    """A claimed admission remains protected by its claim after dead-worker recovery zeroes the
    worker-carried hold."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        admission_claim = cache.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None
        record = cache._cached_models["m"]
        assert record.first_use_holds == 1 and not record.awaiting_first_use

        _kill_worker_abnormally(cache, record)
        assert record.first_use_holds == 0, "premise broken: the recovery did not zero the hold"
        assert not record.awaiting_first_use, "the claim must not depend on the admission grace"

        # An asynchronous eviction sweep must still skip the record, and the loader's retrieval
        # must still find the model it admitted.
        cache.evict_unlocked_for_peer(lambda: False)
        assert "m" in cache._cached_models, "the admission was evicted out from under its loader"
        assert store.refcount("m") == 1
        retrieved, _claim = cache.get_with_first_use_claim("m")
        assert retrieved is record
    finally:
        cache.shutdown()


def test_a_failed_admission_claim_leaves_the_admission_fully_accounted(mock_logger, monkeypatch):
    """The claim is armed only once put() has committed. A raise while arming must not leave a
    resident, store-owning record that the budget never counted: the record's eventual eviction
    would then debit bytes that were never added, and the debit is clamped to what this cache has
    tracked - so it lands on a different, still-resident model's charge, permanently."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    # keep_ram_copy=False -> not deduplicated, so each model is charged to the non-shared total.
    cache = _make_cache(store, budget, mock_logger, keep_ram_copy=False)

    def boom(*args, **kwargs):
        raise MemoryError("no room for the claim")

    try:
        cache.put("resident", DummyModule())
        one_model = budget.total_in_use()
        assert one_model > 0

        monkeypatch.setattr(model_cache_module, "FirstUseClaim", boom)
        with pytest.raises(MemoryError):
            cache.put("claimed", DummyModule(), claim_admission=True)
        monkeypatch.undo()

        assert "claimed" in cache._cached_models, "premise: the admission itself completed"
        assert budget.total_in_use() == 2 * one_model, "a resident admission went uncounted"

        # Evicting it debits only its own bytes; the other model's charge survives.
        cache._delete_cache_entry(cache._cached_models["claimed"])
        assert budget.total_in_use() == one_model
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_shutdown_retains_a_mid_admission_record_after_a_worker_death_and_restart(mock_logger):
    """A worker death zeroes the admission's hold, and a replacement worker (started by any later
    retrieval or admission) must not affect the live admission claim that still owns the record."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        admission_claim = cache.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None
        record = cache._cached_models["m"]
        assert record.first_use_holds == 1 and not record.awaiting_first_use

        _kill_worker_abnormally(cache, record)
        assert record.first_use_holds == 0, "premise broken: the recovery did not zero the hold"

        # An unrelated admission restarts the worker - so shutdown() takes its live-worker path,
        # skipping the dead-worker recovery. The live claim remains the admission shield.
        cache.put("other", DummyModule())
        assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
        assert not record.awaiting_first_use, "a claimed admission must not use the grace"

        cache.shutdown()
        assert cache._cached_models.get("m") is record, "shutdown() evicted a record mid-admission"
        assert record.is_stale
        assert store.refcount("m") == 1

        # The loader comes back and finds its own model, as it would have before any of this.
        retrieved, _claim = cache.get_with_first_use_claim("m")
        assert retrieved is record
    finally:
        cache.shutdown()


def test_a_live_admission_survives_worker_hold_being_stripped(mock_logger):
    """With the worker-carried hold absent, the record is still shielded while its admission claim
    lives, and evicting it is only correct once that claim is gone."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    admission_claim = cache.put("m", DummyModule(), claim_admission=True)
    assert admission_claim is not None
    record = cache._cached_models["m"]

    record.first_use_holds = 0  # as dead-worker recovery would leave it
    assert not record.awaiting_first_use, "claimed admissions must not carry unowned grace"
    assert record.in_first_use_window, "the live admission claim stopped shielding its record"

    cache.evict_unlocked_for_peer(lambda: False)
    assert "m" in cache._cached_models, "a peer eviction took the record out from under its loader"
    cache.shutdown()
    assert cache._cached_models.get("m") is record, "shutdown() evicted a record mid-admission"

    del admission_claim  # the load ends; only now is the record nobody's
    gc.collect()
    assert _wait_until(lambda: "m" not in cache._cached_models), "the finished admission stayed resident"
    assert _wait_until(lambda: store.refcount("m") == 0), "the evicted record kept its shared-weights reference"
    assert _wait_until(lambda: budget.total_in_use() == 0), "the evicted record kept its budget bytes"


@pytest.mark.parametrize("death_before_shutdown", [True, False], ids=["death-then-shutdown", "shutdown-then-death"])
def test_a_live_admission_claim_survives_a_worker_death_and_shutdown(mock_logger, death_before_shutdown):
    """A claim that is still alive means a load that is still between its put() and its
    retrieval, and the dead-worker recovery must leave it alone even on a shut-down cache.

    Unlike a hold, this shield cannot be traded for certainty: evicting the record does not fall
    back to the tolerated detached path, it fails the load with an IndexError from a retrieval
    that no longer finds its own model (JPPhoto review, 2026-09-04). Both orderings of the two
    recoveries are covered - shutdown() running the recovery because the worker is already dead,
    and the dying worker running it after shutdown() saw it alive."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    admission_claim = cache.put("m", DummyModule(), claim_admission=True)
    assert admission_claim is not None
    record = cache._cached_models["m"]

    if death_before_shutdown:
        _kill_worker_abnormally(cache, record)
        cache.shutdown()
    else:
        cache.shutdown()
        _kill_worker_abnormally(cache, record)

    assert record.first_use_holds == 0, "premise broken: the recovery did not zero the hold"
    assert cache._cached_models.get("m") is record, "the admission was evicted out from under its running load"
    assert record.is_stale and record.admission_in_flight
    assert store.refcount("m") == 1
    assert budget.total_in_use() == S

    # The load carries on exactly as it would have: retrieves its record, hands the admission
    # claim over, wraps, uses, and the stale record is evicted by its own unlock().
    retrieved, first_use_claim = cache.get_with_first_use_claim("m")
    assert retrieved is record
    admission_claim.release()
    assert not record.admission_in_flight
    with LoadedModelWithoutConfig(cache_record=retrieved, cache=cache, first_use_claim=first_use_claim) as _model:
        pass
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


@pytest.mark.parametrize("replacement_starts", [False, True], ids=["no-worker", "replacement-worker"])
def test_a_claim_abandoned_after_shutdown_and_a_worker_death_is_reclaimed(mock_logger, monkeypatch, replacement_starts):
    """A shutdown cleanup worker reclaims a claim even when the normal worker died."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        admission_claim = cache.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None
        record = cache._cached_models["m"]
        _kill_worker_abnormally(cache, record)
        cache.shutdown()
        assert cache._cached_models.get("m") is record, "premise: retained for its live claim"

        # The load dies between its put() and its retrieval.
        del admission_claim
        assert _wait_until(lambda: "m" not in cache._cached_models)
        assert not record.admission_in_flight

        if not replacement_starts:
            _fail_deferred_worker_starts(monkeypatch)
        # The normal worker is independent of shutdown cleanup. A successful claimed admission
        # returns a claim; a refusal returns None.
        result = cache.put("next", DummyModule(), claim_admission=True)
        if replacement_starts:
            assert result is not None
            result.release()
            assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
        else:
            assert result is None, "a worker-less post-shutdown admission was not refused"
            assert cache._deferred_work_thread is None
        assert _wait_until(lambda: "m" not in cache._cached_models), "an unowned stale record was never reclaimed"
        assert _wait_until(lambda: store.refcount("m") == 0)
        expected = S if replacement_starts else 0  # "next" is admitted only when a worker started
        assert _wait_until(lambda: budget.total_in_use() == expected)
        assert ("next" in cache._cached_models) is replacement_starts
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_releasing_an_admission_claim_retires_its_shield(mock_logger):
    """The shield is the claim's liveness, so a spent claim must retire it explicitly: the loader
    releases at its retrieval, but the object itself lives on to the end of its frame - or for as
    long as a traceback holds that frame - and until then the record would stay invisible to every
    asynchronous eviction path."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        admission_claim = cache.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None
        record = cache._cached_models["m"]
        assert record.admission_in_flight

        # The loader retrieves, uses and releases the model; the claim object is still alive here.
        _use_and_release(cache, "m")
        admission_claim.release()
        assert not record.admission_in_flight, "a spent claim went on shielding its record"
        assert record.in_first_use_window is False

        cache.evict_unlocked_for_peer(lambda: False)
        assert "m" not in cache._cached_models, "a finished load's record stayed unreclaimable"
        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_a_failed_claim_construction_does_not_strand_its_hold(mock_logger, monkeypatch):
    """The hold is armed before the claim that owns its release exists. If constructing the claim
    raises - it allocates a weakref.finalize, and this cache runs at the RAM ceiling by design -
    the hold must be handed back: an orphaned hold shields its record from every eviction path,
    make_room, drop_model and shutdown's sweep included, for the life of the process."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    record = cache._cached_models["m"]

    def boom(*args, **kwargs):
        raise MemoryError("no room for the claim")

    monkeypatch.setattr(model_cache_module, "FirstUseClaim", boom)
    with pytest.raises(MemoryError):
        cache.get_with_first_use_claim("m")
    monkeypatch.undo()

    assert record.first_use_holds == 0, "a failed claim left its hold armed with no owner"
    cache.shutdown()
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


def test_claim_shields_the_record_from_the_lookup_onward(mock_logger):
    """The first-use hold must be armed by the lookup itself, not by the wrapper's constructor
    (JPPhoto review, 2026-08-30). The stretch in between is not a few instructions - the
    configured loader retrieves its record inside _load_and_cache and then does the shared-store
    shell registration and two returns - and a shutdown landing there would evict the record its
    holder is about to lock, releasing shared-store ownership while the tensors live on, so a
    peer's reload of the key would mint a duplicate canonical copy the budget counts once."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("m", DummyModule())
        _use_and_release(cache_a, "m")  # warm: past the admission grace, unlocked

        # The retrieval a load is about to wrap; shutdown() lands before the wrapper exists.
        record, claim = cache_a.get_with_first_use_claim("m")
        assert claim is not None
        assert record.first_use_holds == 1, "the lookup did not arm the shield"
        canonical_before = store.peek("m")
        cache_a.shutdown()

        assert cache_a._cached_models.get("m") is record, "shutdown() evicted the record before its wrapper existed"
        assert record.is_stale
        assert store.refcount("m") == 1
        assert budget.total_in_use() == S

        # The wrapper is built late, adopts the claim, and locks a still-attached record.
        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache_a, first_use_claim=claim)
        with loaded_model as _model:
            assert cache_a._cached_models.get("m") is record, "locked a detached record"
            cache_b.put("m", DummyModule())
            _use_and_release(cache_b, "m")
            assert store.peek("m") is canonical_before, "peer reload minted a duplicate canonical"
            assert store.refcount("m") == 2
            assert budget.total_in_use() == S

        # Exiting the context is the record's last release: the shutdown's stale mark evicts it.
        assert "m" not in cache_a._cached_models
        assert store.refcount("m") == 1
        assert budget.total_in_use() == S
    finally:
        cache_b.shutdown()


def test_an_unadopted_claim_releases_its_hold_when_dropped(mock_logger):
    """A claim is armed before any wrapper exists, so a load that raises in between must not leave
    the hold standing: dropping the claim is itself a complete release, and on a shut-down cache
    it evicts the record the sweep retained for it, with its accounting."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")

    record, claim = cache.get_with_first_use_claim("m")
    assert claim is not None and record.first_use_holds == 1

    cache.shutdown()
    assert cache._cached_models.get("m") is record, "shutdown() evicted the record out from under its claim"

    del claim  # the load raised before it could build a wrapper
    gc.collect()
    assert _wait_until(lambda: "m" not in cache._cached_models), "a dropped claim stranded its record"
    assert record.first_use_holds == 0
    assert _wait_until(lambda: store.refcount("m") == 0), "the evicted record kept its shared-weights reference"
    assert _wait_until(lambda: budget.total_in_use() == 0), "the evicted record kept its budget bytes"


def test_a_spent_claim_cannot_consume_a_later_holders_hold(mock_logger):
    """A claim releases exactly once. Once its wrapper has locked, the claim is spent, so its
    later collection must not decrement a hold a different, still-live holder armed in the
    meantime - that would unshield the second holder's window and let shutdown() evict the record
    out from under it."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")

    record, claim_a = cache.get_with_first_use_claim("m")
    wrapper_a = LoadedModelWithoutConfig(cache_record=record, cache=cache, first_use_claim=claim_a)
    with wrapper_a as _model:
        pass
    assert record.first_use_holds == 0, "the first lock did not release the adopted claim"

    # Holder B arms a fresh hold on the same record.
    record_b, claim_b = cache.get_with_first_use_claim("m")
    assert record_b is record and record.first_use_holds == 1

    del wrapper_a, claim_a
    gc.collect()
    assert not _wait_until(lambda: record.first_use_holds == 0, timeout=0.5), "a spent claim consumed a later hold"

    cache.shutdown()
    assert cache._cached_models.get("m") is record, "shutdown() evicted the record out from under holder B"

    del claim_b
    gc.collect()
    assert _wait_until(lambda: "m" not in cache._cached_models), "holder B's claim did not release"
    assert _wait_until(lambda: store.refcount("m") == 0), "the evicted record kept its shared-weights reference"
    assert _wait_until(lambda: budget.total_in_use() == 0), "the evicted record kept its budget bytes"


def test_abandoned_holder_reaches_zero_after_shutdown(mock_logger):
    """A record retained by the shutdown sweep for a wrapper that is then dropped un-entered must
    still reach zero (JPPhoto review, 2026-08-13): no unlock() is ever coming, so the wrapper's
    abandonment finalizer - carried by the deferred worker, which therefore must outlive
    shutdown() - is the only event left that can evict the record and release its shared-store
    reference and budget bytes."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)

    cache.shutdown()
    assert "m" in cache._cached_models, "shutdown() evicted the record out from under its holder"

    del loaded_model
    gc.collect()
    assert _wait_until(lambda: "m" not in cache._cached_models), "the abandoned record was never evicted"
    assert _wait_until(lambda: store.refcount("m") == 0), "the evicted record kept its shared-weights reference"
    assert _wait_until(lambda: budget.total_in_use() == 0), "the evicted record kept its budget bytes"


def test_cold_admission_sweep_does_not_clear_wrapper_holds(mock_logger):
    """put()'s stale-grace sweep must not unshield a live wrapper: a node may retrieve several
    models and only then enter their contexts, so another model's cold admission (and its
    make-room) can land inside a warm wrapper's get()->lock() window. The hold - unlike the
    put()-set grace - survives the sweep, so a shutdown() after that admission still retains the
    record for its holder."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("first", DummyModule())
    _use_and_release(cache, "first")
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("first"), cache=cache)
    record = loaded_model._cache_record
    assert record.first_use_holds == 1

    cache.put("second", DummyModule())  # sweeps stale grace flags; must leave holds alone
    assert record.first_use_holds == 1, "the cold admission cleared a live wrapper's hold"

    cache.shutdown()
    assert cache._cached_models.get("first") is record, "shutdown() evicted the held record"

    with loaded_model as _model:
        assert cache._cached_models.get("first") is record, "locked a detached record"
    assert "first" not in cache._cached_models
    assert store.refcount("first") == 0


def test_post_shutdown_admission_is_evicted_after_its_use(mock_logger):
    """put() after shutdown() (reachable: Invoker.stop() stops model_manager before
    session_processor) missed the shutdown sweep, so the record is marked stale at admission -
    its final release evicts it instead of leaving it resident until process exit."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("early", DummyModule())
    _use_and_release(cache, "early")
    cache.shutdown()

    cache.put("late", DummyModule())
    assert cache._cached_models["late"].is_stale, "a post-shutdown admission must be stale at birth"
    _use_and_release(cache, "late")
    assert "late" not in cache._cached_models
    assert store.refcount("late") == 0
    assert budget.total_in_use() == 0


def test_make_room_skips_held_records(mock_logger):
    """make_room (another model's cold load, or the keep-alive timeout's clear) must treat a
    record with a live first-use hold like a locked one: its wrapper is about to lock it, and
    evicting it would detach the record mid-window. Once the hold is consumed by the first lock,
    the record is ordinary evictable content again."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("held", DummyModule())
        _use_and_release(cache, "held")
        loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("held"), cache=cache)

        cache.make_room(10**12)
        assert "held" in cache._cached_models, "make_room evicted a held record mid-window"

        with loaded_model as _model:
            pass
        cache.make_room(10**12)
        assert "held" not in cache._cached_models
    finally:
        cache.shutdown()


def test_drop_model_defers_eviction_for_held_record(mock_logger):
    """drop_model() must defer a held record exactly as it defers a locked one: mark it stale and
    let the hold's release perform the eviction, instead of detaching the record from the holder
    about to lock it."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        _use_and_release(cache, "m")
        loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        record = loaded_model._cache_record

        dropped = cache.drop_model("m")
        assert dropped == 0, "drop_model evicted a held record instead of deferring"
        assert cache._cached_models.get("m") is record
        assert record.is_stale

        with loaded_model as _model:
            assert cache._cached_models.get("m") is record, "locked a detached record"
        assert "m" not in cache._cached_models
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_unlock_stale_eviction_defers_to_live_holder(mock_logger):
    """The last unlock() of a stale record must not evict it while another wrapper still holds it
    for its own upcoming lock - that wrapper's own release performs the eviction instead."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    record = cache.get("m")
    cache.lock(record, None)  # generation A is using the model
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)  # holder B

    cache.shutdown()  # marks the locked record stale
    cache.unlock(record)  # A finishes; B's hold defers the stale eviction
    assert cache._cached_models.get("m") is record, "unlock evicted a record another wrapper holds"

    with loaded_model as _model:
        assert cache._cached_models.get("m") is record, "locked a detached record"
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


def test_worker_death_zeroes_stranded_first_use_holds(mock_logger):
    """A hold whose abandonment release was dispatched into a dead worker is dropped for good -
    finalizers fire once - so the next worker start must zero the surviving holds: the
    alternative is a record shielded from every eviction path for the life of the process."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        record = loaded_model._cache_record
        assert record.first_use_holds == 1

        # The worker dies (the way a raising log handler would kill it) ...
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        # ... and the wrapper's abandonment release is dispatched into the void.
        del loaded_model
        gc.collect()
        assert record.first_use_holds == 1, "the release was not dropped - dead-worker premise broken"

        # The next admission starts a replacement worker, which clears the stranded hold.
        cache.put("next", DummyModule())
        assert record.first_use_holds == 0, "a stranded hold survived the worker restart"
    finally:
        cache.shutdown()


def test_stale_hold_release_cannot_steal_a_fresh_hold(mock_logger):
    """A release from before a dead-worker zeroing sweep must not decrement a hold armed after
    it: the zeroing bumps the record's hold epoch, and releases quote the epoch they were armed
    under. Without that, a surviving wrapper's late first-lock release would silently consume a
    different wrapper's fresh shield, and a shutdown() in that wrapper's window would evict the
    record out from under it - the exact defect the holds exist to prevent."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        _use_and_release(cache, "m")
        wrapper_a = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        record = wrapper_a._cache_record
        assert record.first_use_holds == 1

        # The worker dies; the next admission zeroes the stranded hold and bumps the epoch.
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        cache.put("x", DummyModule())
        assert record.first_use_holds == 0

        # A fresh wrapper arms a new-epoch hold under the healthy replacement worker.
        wrapper_b = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        assert record.first_use_holds == 1

        # Wrapper A's late first-lock release quotes the old epoch: it must be a no-op.
        with wrapper_a as _model:
            pass
        assert record.first_use_holds == 1, "a stale release consumed the fresh wrapper's hold"

        # And shutdown() in wrapper B's window therefore still retains the record for it.
        cache.shutdown()
        assert cache._cached_models.get("m") is record, "shutdown() evicted the record out from under its holder"
        with wrapper_b as _model:
            assert cache._cached_models.get("m") is record, "locked a detached record"
        assert "m" not in cache._cached_models
        assert store.refcount("m") == 0
    finally:
        cache.shutdown()


def test_stale_release_drained_after_worker_restart_is_rejected_by_epoch(mock_logger):
    """A release enqueued while the old worker was alive survives its death in the SimpleQueue
    (the queue is never cleared on restart) and is drained by the replacement worker AFTER
    dead-worker recovery zeroed the holds and bumped the epoch. The abandonment handler must
    reject it: the hold it quotes was already accounted for by the zeroing, so honoring it would
    consume a FRESH hold armed by a different wrapper under the healthy worker."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        _use_and_release(cache, "m")
        record = cache.get("m")
        epoch_before = cache.register_first_use_hold(record)  # wrapper A's hold
        assert epoch_before is not None and record.first_use_holds == 1

        # The worker dies; A's abandonment release is already sitting in the queue, undrained.
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)

        # The next admission runs recovery (zero + epoch bump) and starts the replacement worker.
        cache.put("x", DummyModule())
        assert record.first_use_holds == 0
        assert record.first_use_holds_epoch == epoch_before + 1

        # Wrapper B arms a fresh hold under the healthy worker.
        epoch_after = cache.register_first_use_hold(record)
        assert epoch_after == epoch_before + 1 and record.first_use_holds == 1

        # The replacement worker drains A's stale release (invoked directly here - it is exactly
        # what _run_deferred_work does with the surviving queue item): it must be a no-op.
        cache._release_abandoned_holder(record, True, epoch_before)
        assert record.first_use_holds == 1, "a stale queued release consumed the fresh wrapper's hold"

        # B's own release, quoting the current epoch, works normally.
        cache.release_first_use_hold(record, epoch_after)
        assert record.first_use_holds == 0
    finally:
        cache.shutdown()


def test_shutdown_clears_holds_stranded_by_a_dead_worker(mock_logger):
    """shutdown() must run the dead-worker hold recovery itself: a hold whose abandonment
    release was dropped by the dead-thread dispatch check has no other releaser - no unlock() is
    coming for a never-locked holder, and after shutdown no put() is guaranteed to run the usual
    next-start recovery - so without this the sweep would stale-retain the record, its
    shared-store refcount and its budget bytes for the life of the process."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    record = loaded_model._cache_record
    assert record.first_use_holds == 1

    # The worker dies; the wrapper is dropped and its release is dispatched into the void.
    cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
    assert cache._deferred_work_thread is not None
    cache._deferred_work_thread.join(timeout=10)
    del loaded_model
    gc.collect()
    assert record.first_use_holds == 1, "the release was not dropped - dead-worker premise broken"

    cache.shutdown()
    assert "m" not in cache._cached_models, "shutdown() stale-retained a record nothing can ever release"
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


class _WorkerKill(BaseException):
    """Deliberately not an ``Exception``: the deferred worker catches those per work item, so this
    escapes its loop the way an asynchronously raised BaseException - or a failure of the queue's
    own get() - would, i.e. the abnormal death the recovery path exists for."""


def _kill_worker_abnormally(cache: ModelCache, record) -> threading.Thread:
    """Kill the deferred worker without the orderly _DEFERRED_STOP, and wait for it to unwind."""
    worker = cache._deferred_work_thread
    assert worker is not None and worker.is_alive()
    with patch.object(cache, "_release_abandoned_holder", side_effect=_WorkerKill):
        cache._deferred_work_queue.put(model_cache_module._AbandonedHolderRelease(weakref.ref(record), False, 0))
        worker.join(timeout=10)
    assert not worker.is_alive(), "the worker did not die"
    return worker


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_abandoned_claim_after_worker_death_leaves_admission_evictable(mock_logger):
    """A claimed admission that is abandoned after its deferred worker dies must leave an
    otherwise idle record evictable."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        admission_claim = cache.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None
        record = cache._cached_models["m"]

        _kill_worker_abnormally(cache, record)
        del admission_claim
        gc.collect()

        assert not record.awaiting_first_use
        cache.evict_unlocked_for_peer(lambda: False)
        assert "m" not in cache._cached_models
        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_abandoned_claim_after_shutdown_and_worker_death_is_reclaimed_without_later_operation(mock_logger):
    """A shutdown-retained admission claim must not depend on a later cache operation to evict it."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        admission_claim = cache.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None
        record = cache._cached_models["m"]

        # The replacement/recovery path must keep working after the original worker dies.
        _kill_worker_abnormally(cache, record)
        cache.shutdown()
        assert cache._cached_models.get("m") is record

        del admission_claim
        gc.collect()

        assert _wait_until(lambda: "m" not in cache._cached_models), (
            "a shutdown-retained abandoned claim leaked without a later cache operation"
        )
        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_shutdown_cleanup_start_failure_falls_back_to_a_live_normal_worker(mock_logger, monkeypatch):
    """A terminal-thread start failure must still use the live normal worker."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    admission_claim = cache.put("m", DummyModule(), claim_admission=True)
    assert admission_claim is not None
    record = cache._cached_models["m"]
    real_thread_start = threading.Thread.start

    def fail_shutdown_worker_start(thread: threading.Thread) -> None:
        if thread.name == "model-cache-shutdown-deferred-work":
            raise RuntimeError("forced shutdown cleanup start failure")
        real_thread_start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_shutdown_worker_start)
    cache.shutdown()
    assert cache._shutdown_deferred_work_thread is None
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()

    del admission_claim
    assert _wait_until(lambda: "m" not in cache._cached_models)
    assert record.first_use_holds == 0
    assert _wait_until(lambda: store.refcount("m") == 0), "the evicted record kept its shared-weights reference"


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_make_room_keeps_live_claimed_admission_after_worker_death(mock_logger):
    """A live claimed admission remains protected from synchronous eviction after dead-worker
    recovery has removed the worker-carried hold."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        admission_claim = cache.put("m", DummyModule(), claim_admission=True)
        assert admission_claim is not None
        record = cache._cached_models["m"]

        _kill_worker_abnormally(cache, record)
        assert record.first_use_holds == 0
        assert record.admission_in_flight

        cache.make_room(10**12)
        assert cache._cached_models.get("m") is record

        admission_claim.release()
    finally:
        cache.shutdown()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_stale_record_is_not_returned_after_dead_worker_recovery(mock_logger):
    """A stale record whose first-use wrapper was abandoned after worker death must not be
    returned by the next load after the worker is revived."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        _use_and_release(cache, "m")
        record, first_use_claim = cache.get_with_first_use_claim("m")
        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache, first_use_claim=first_use_claim)
        cache.drop_model("m")

        _kill_worker_abnormally(cache, record)
        del loaded_model, first_use_claim
        gc.collect()

        with pytest.raises(IndexError):
            cache.get_with_first_use_claim("m")
        assert "m" not in cache._cached_models
        assert store.refcount("m") == 0
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_post_shutdown_admission_gets_no_first_use_grace(mock_logger):
    """put() after shutdown() must not arm the post-admission grace.

    The grace's backstop releaser is the sweep at the top of the NEXT put(), and after shutdown no
    further put() is guaranteed. A load cancelled between put() and the LoadedModel's construction
    leaves no wrapper, hence no finalizer either - so an armed flag would stand for the life of the
    process, hiding the record from every asynchronous eviction path while its bytes stay charged
    to the shared budget."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("early", DummyModule())
    _use_and_release(cache, "early")
    cache.shutdown()
    # The worker deliberately outlives shutdown(), so worker liveness is not what withholds the
    # grace here.
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()

    cache.put("late", DummyModule())  # ... and this load is cancelled before it ever calls get()
    record = cache._cached_models["late"]
    assert not record.awaiting_first_use, "a post-shutdown admission armed a grace nothing can release"
    assert not record.in_first_use_window

    # Unshielded, so the asynchronous paths can take the abandoned record back.
    assert cache.evict_unlocked_for_peer(lambda: False) == 1
    assert "late" not in cache._cached_models
    assert store.refcount("late") == 0
    assert budget.total_in_use() == 0


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_worker_death_after_shutdown_recovers_its_stranded_holds(mock_logger, monkeypatch):
    """A worker that dies *after* shutdown()'s liveness check must run the recovery itself.

    shutdown() retains a record whose wrapper is still inside its get()->lock() window, counting on
    the worker to carry the wrapper's abandonment release. If the worker then dies, that release is
    dropped by the dead-thread dispatch check, no unlock() is coming for a never-locked holder, and
    a shut-down cache takes no further admission to run the next-start recovery - so the record,
    its shared-store reference and its budget bytes would be stranded for the life of the
    process."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    record = loaded_model._cache_record
    assert record.first_use_holds == 1

    # The last record's holder is gone and its release was lost with the worker.
    cache.put("last", DummyModule())
    cache.register_first_use_hold(cache.get("last"))
    last = weakref.ref(cache.get("last").cached_model)
    reclaimed_at_trim = []

    def observe_trim() -> EmptyCacheOutcome:
        reclaimed_at_trim.append(last() is None)
        return EmptyCacheOutcome.RAN

    monkeypatch.setattr(TorchDevice, "empty_cache", observe_trim)

    # shutdown() sees a live worker, so it retains the held record for its holder.
    cache.shutdown()
    assert cache._cached_models.get("m") is record
    assert store.refcount("m") == 1

    _kill_worker_abnormally(cache, record)
    assert reclaimed_at_trim == [True]

    assert record.first_use_holds == 0, "the dying worker left its stranded hold standing"
    assert "m" not in cache._cached_models, "a record nothing can ever release stayed resident"
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0
    assert cache._deferred_work_thread is None, "the dead worker was left in the slot as if healthy"

    # The surviving wrapper is still live; dropping it must not disturb the settled accounting.
    del loaded_model
    gc.collect()
    assert budget.total_in_use() == 0


def test_dying_worker_recovery_leaves_a_replacement_workers_shields_alone(mock_logger):
    """The dying worker's recovery is scoped by identity: once a replacement has taken the slot,
    the shields standing are the replacement's, and _ensure_deferred_worker already cleared
    whatever the dead thread stranded. A late unwind must not zero them."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        _use_and_release(cache, "m")
        loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        record = loaded_model._cache_record
        assert record.first_use_holds == 1

        # A thread that is not the current worker reports its death.
        cache._recover_from_dead_worker(threading.current_thread())
        assert record.first_use_holds == 1, "an impostor's recovery zeroed the live worker's holds"
        assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()

        # And the hold still works: shutdown() retains the record for its holder.
        cache.shutdown()
        assert cache._cached_models.get("m") is record
        with loaded_model as _model:
            pass
        assert "m" not in cache._cached_models
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_dying_worker_does_not_unshield_a_live_caches_fresh_admission(mock_logger):
    """A worker death must not turn into a failed load on a cache that is still running.

    The dying worker is `is_alive()` for as long as it unwinds, so a cold load landing in that
    window starts no replacement worker and is admitted with the ordinary post-admission grace.
    That grace's backstop is the sweep at the top of the NEXT put(), not the worker, and the
    loader has not even called get() yet - clearing it from the dying frame would leave the record
    exposed to a reconcile and the loader's get() raising IndexError."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("resident", DummyModule())
        record = _use_and_release(cache, "resident")
        worker = cache._deferred_work_thread
        assert worker is not None

        # Hold the worker inside its dying recovery so the admission below lands mid-unwind.
        entered = threading.Event()
        released = threading.Event()
        real_recover = cache._recover_from_dead_worker

        def gated(dying_worker):
            entered.set()
            assert released.wait(timeout=10)
            real_recover(dying_worker)

        with (
            patch.object(cache, "_release_abandoned_holder", side_effect=_WorkerKill),
            patch.object(cache, "_recover_from_dead_worker", side_effect=gated),
        ):
            cache._deferred_work_queue.put(model_cache_module._AbandonedHolderRelease(weakref.ref(record), False, 0))
            assert entered.wait(timeout=10), "the worker never reached its recovery"

            # A cold load lands while the worker is still alive-but-unwinding.
            assert worker.is_alive()
            cache.put("loading", DummyModule())
            admitted = cache._cached_models["loading"]
            assert admitted.awaiting_first_use, "premise broken: the admission was not graced"

            released.set()
            worker.join(timeout=10)

        assert admitted.awaiting_first_use, "the dying worker unshielded a load still between put() and get()"
        # The loader's get() therefore still finds its model.
        assert cache.get("loading") is admitted
    finally:
        cache.shutdown()


def test_a_post_shutdown_admission_that_revives_the_worker_does_not_sweep_live_holders(mock_logger):
    """put()'s unowned-stale sweep is for the case where nothing is coming. When the admission's
    own worker revival succeeds, something IS coming - the replacement drains the kept
    abandonment releases, which are the only evidence of which holders are actually gone - and
    the holds the revival just zeroed make a live wrapper's record indistinguishable from an
    abandoned one. Sweeping there would release shared-store ownership of tensors a live wrapper
    still holds (the duplicate-canonical accounting lie), so the sweep must key on the worker
    being absent AFTER the revival attempt, not on shutdown alone."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    wrapper = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    record = wrapper._cache_record
    assert record.first_use_holds == 1

    cache.shutdown()
    assert cache._cached_models.get("m") is record and record.is_stale

    # The worker is lost without running its own recovery; the next admission finds it dead,
    # zeroes the hold, and starts a replacement.
    cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
    assert cache._deferred_work_thread is not None
    cache._deferred_work_thread.join(timeout=10)
    cache.put("next", DummyModule())
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
    assert record.first_use_holds == 0, "premise: the revival zeroed the live wrapper's hold"

    assert cache._cached_models.get("m") is record, "the sweep evicted a record a live wrapper still holds"
    assert store.refcount("m") == 1, "shared-store ownership was released while the tensors live on"

    # The wrapper's own use still settles the record.
    with wrapper as _model:
        pass
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0


def test_dead_worker_recovery_at_admission_keeps_a_retained_records_accounting(mock_logger):
    """The recovery run when an admission finds the worker dead must not evict a record whose
    tensors live wrappers still hold.

    Releasing store ownership while the weights live on is the accounting lie shutdown() itself
    refuses to make: the store stops counting bytes that are still resident, so a peer's reload of
    the key mints a duplicate canonical while the budget counts one. Lifting the stranded shield
    is enough - a replacement worker is started two lines later, and the ordinary eviction paths
    are all still reachable."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    wrapper_a = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    record = wrapper_a._cache_record

    # shutdown() retains the record for its holder ...
    cache.shutdown()
    assert cache._cached_models.get("m") is record

    # ... and the worker is then lost without running its own recovery (a fork, or a death this
    # admission races).
    cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
    assert cache._deferred_work_thread is not None
    cache._deferred_work_thread.join(timeout=10)

    # A second wrapper's construction runs the dead-worker recovery from _ensure_deferred_worker.
    wrapper_b = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    assert cache._cached_models.get("m") is record, "the recovery detached a record wrappers still hold"
    assert store.refcount("m") == 1, "shared-store ownership was released while the tensors live on"
    assert budget.total_in_use() == S
    assert record.first_use_holds == 1, "the replacement worker's hold was not armed for wrapper B"

    # And the record still settles to zero once that holder is done with it.
    with wrapper_b as _model:
        pass
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0
    del wrapper_a


def test_shutdown_evicts_unclaimed_grace_after_live_recovery(mock_logger):
    """A live cache keeps unclaimed grace for its next put(); shutdown evicts it immediately."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    record = cache._cached_models["m"]
    assert record.awaiting_first_use

    cache._recover_stranded_shields()
    assert record.awaiting_first_use, "a live cache's grace was lifted before it lost its backstop"

    # shutdown() evicts the unclaimed record instead of stale-retaining its grace.
    cache.shutdown()
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


def test_queued_abandonment_release_does_not_pin_its_record(mock_logger):
    """A release sitting in the deferred queue must pin nothing.

    Such an item can outlive every chance to drain it: _dispatch_deferred's liveness gate is
    unsynchronized, so a finalizer that read the worker slot just before it was retired still
    enqueues against a thread that is alive only because it is unwinding, and on a shut-down cache
    nothing drains the queue again. A strong reference to the CacheRecord would hold that model's
    whole CPU state dict for the life of the process while the store and the budget both reported
    the bytes released."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("parked", DummyModule())
    parked = _use_and_release(cache, "parked")
    cache.put("m", DummyModule())
    record = _use_and_release(cache, "m")
    record_ref = weakref.ref(record)
    module_ref = weakref.ref(record.cached_model.model)

    # Park the worker on an earlier item so the release below stays queued behind it.
    entered = threading.Event()
    unblock = threading.Event()

    def park(*_args):
        entered.set()
        assert unblock.wait(timeout=10)

    with patch.object(cache, "_release_abandoned_holder", side_effect=park):
        cache._deferred_work_queue.put(model_cache_module._AbandonedHolderRelease(weakref.ref(parked), False, 0))
        assert entered.wait(timeout=10), "the worker never picked up the parking item"

        # The real dispatch path, with a worker that is alive but will never get to this item.
        cache.release_first_use_grace(record, held_first_use=True, hold_epoch=record.first_use_holds_epoch)
        assert cache._deferred_work_queue.qsize() == 1, "premise broken: the release was not queued"

        cache.shutdown()
        assert "m" not in cache._cached_models
        assert store.refcount("m") == 0

        # The accounting says those bytes are gone, so they must really be gone.
        del record
        assert _collect_until(lambda: record_ref() is None), "the queued release pinned the CacheRecord"
        assert module_ref() is None, "the evicted model is still resident in RAM"
        assert cache._deferred_work_queue.qsize() == 1, "premise broken: the item was drained after all"

        unblock.set()


def test_post_shutdown_prefetch_admission_is_refused(mock_logger):
    """A prefetch admission into a shut-down cache must not be admitted at all.

    Prefetch means nothing will ever retrieve this record, so it has no releaser: no get() ->
    lock() -> unlock() to run the stale eviction, no wrapper whose finalizer could carry an
    abandonment release, and no claim to expire. Unlike an ordinary post-shutdown admission -- kept
    because its loader really is still coming for it -- there is nobody to keep it for, so
    admitting it would pin the model, its shared-store reference and its budget bytes until the
    process exits."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("early", DummyModule())
    _use_and_release(cache, "early")
    cache.shutdown()
    # The worker deliberately outlives shutdown(), so worker liveness is not what refuses this.
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()

    cache.put("late", DummyModule(), prefetch=True)
    assert "late" not in cache._cached_models, "a prefetch nothing can ever release was admitted"
    assert store.refcount("late") == 0
    assert budget.total_in_use() == 0

    # The refusal is scoped to prefetch: an ordinary admission is still kept for the loader that
    # is going to come back for it.
    cache.put("in_flight", DummyModule())
    assert "in_flight" in cache._cached_models

    # And the refusal comes *after* the worker revival, not instead of it: a post-shutdown
    # prefetch is still one of the events that restores the worker the shutdown-retained records
    # depend on for their abandonment releases.
    cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
    cache._deferred_work_thread.join(timeout=10)
    assert not cache._deferred_work_thread.is_alive()
    cache.put("later", DummyModule(), prefetch=True)
    assert "later" not in cache._cached_models
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive(), (
        "a post-shutdown prefetch was refused before it could revive the worker"
    )


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_shutdown_lifts_a_grace_the_dying_worker_left_standing(mock_logger):
    """The dying worker deliberately leaves a live cache's admission grace alone - the sweep at the
    top of the next put() is still its backstop. shutdown() is where that backstop runs out, and it
    must lift the grace even though the dying worker retired the worker slot on its way out. Keying
    that lift on a dead thread still sitting in the slot would skip exactly the case the dying
    recovery handed to it, stranding the record, its shared-store reference and its budget bytes
    for the life of the process."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("resident", DummyModule())
    resident = _use_and_release(cache, "resident")

    # A load admitted and then cancelled before get(): no wrapper is ever built, so no finalizer
    # will ever exist to release this grace.
    cache.put("orphan", DummyModule())
    orphan = cache._cached_models["orphan"]
    assert orphan.awaiting_first_use

    _kill_worker_abnormally(cache, resident)
    assert cache._deferred_work_thread is None, "premise broken: the dying worker kept the slot"
    assert orphan.awaiting_first_use, "the grace was lifted while the next put() was still its backstop"

    cache.shutdown()
    assert "orphan" not in cache._cached_models, "shutdown() stale-retained a grace nothing can release"
    assert store.refcount("orphan") == 0
    assert budget.total_in_use() == 0


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_worker_start_retries_a_recovery_that_failed_partway(mock_logger):
    """A dying worker's recovery can itself fail - a logging handler that raises is one of the ways
    the worker dies in the first place - and it has already retired the worker slot by then. The
    next worker start must re-run the recovery rather than key on a dead thread still sitting in
    the slot, or the hold it never reached stays shielded for good."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    record = loaded_model._cache_record
    assert record.first_use_holds == 1

    with patch.object(cache, "_clear_stranded_first_use_holds", side_effect=RuntimeError("logging handler blew up")):
        _kill_worker_abnormally(cache, record)
    assert record.first_use_holds == 1, "premise broken: the recovery did not fail"
    assert cache._deferred_work_thread is None

    # The next worker start re-runs the recovery.
    cache.put("next", DummyModule())
    assert record.first_use_holds == 0, "a recovery that failed partway was never retried"

    # And with the hold gone, the record settles instead of being shielded for good.
    del loaded_model
    cache.shutdown()
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0


def test_failed_worker_recovery_does_not_fail_the_next_admission(mock_logger):
    """A transient recovery failure must leave the cache operation usable and retryable."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        _use_and_release(cache, "m")
        loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        record = loaded_model._cache_record
        assert record.first_use_holds == 1

        with patch.object(cache, "_clear_stranded_first_use_holds", side_effect=RuntimeError("transient failure")):
            _kill_worker_abnormally(cache, record)
            assert record.first_use_holds == 1

            # Deferred cleanup is best effort: a failed recovery must not fail an unrelated load.
            cache.put("next", DummyModule())

        assert cache._deferred_work_thread is None
        # A later admission retries recovery and starts the worker once the failure is gone.
        cache.put("after-retry", DummyModule())
        assert record.first_use_holds == 0
        assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
        del loaded_model
    finally:
        cache.shutdown()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_abandonment_release_survives_the_worker_that_should_have_carried_it(mock_logger):
    """A shutdown cleanup worker must reclaim a holder after the normal worker is gone."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    record = loaded_model._cache_record
    assert record.first_use_holds == 1

    # shutdown() retains the held record rather than evicting it out from under the live wrapper.
    cache.shutdown()
    assert cache._cached_models.get("m") is record and record.is_stale

    # The normal worker then dies without running its own recovery. The shutdown-specific worker
    # remains available for the wrapper's finalizer.
    cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
    assert cache._deferred_work_thread is not None
    cache._deferred_work_thread.join(timeout=10)
    del loaded_model
    assert _wait_until(lambda: "m" not in cache._cached_models), (
        "the shutdown cleanup worker did not retire the abandoned record"
    )
    assert _wait_until(lambda: store.refcount("m") == 0)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_kept_release_respects_a_hold_armed_under_the_replacement_worker(mock_logger):
    """The other half of the same rule: keeping the release must not become a licence to evict.

    A kept item is drained by a worker that started long after it was enqueued, so it must act on
    the record's evidence at drain time rather than on the state its holder left behind. Here a
    second wrapper arms a fresh hold in the very `register_first_use_hold` frame that starts the
    replacement worker -- so the drain cannot land between the recovery's zeroing and the new hold
    -- and the drained release must leave that record alone. Retiring it would release
    shared-store ownership while the tensors live on, which is the accounting lie that lets a
    peer's reload mint a duplicate canonical the budget counts once.

    What this does NOT claim is that a kept release protects every live holder. Once dead-worker
    recovery has zeroed the holds and no wrapper has re-armed one, a record whose holder is gone
    is indistinguishable from one a live wrapper is still holding, and the release evicts it --
    the same trade _evict_stale_unshielded_entries already makes on the abnormal-death path, and
    for the same reason: a permanently shielded record is worse than an unshielded one."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    wrapper_a = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
    record = wrapper_a._cache_record
    assert record.first_use_holds == 1

    cache.shutdown()
    assert cache._cached_models.get("m") is record and record.is_stale

    released = threading.Event()
    entered = threading.Event()
    unblock = threading.Event()
    real_release = cache._release_abandoned_holder

    def _park(cache_entry, held_first_use, hold_epoch):
        entered.set()
        assert unblock.wait(timeout=10)
        try:
            real_release(cache_entry, held_first_use, hold_epoch)
        finally:
            released.set()

    # The normal worker dies without recovery, but the shutdown worker receives A's finalizer. Park
    # it while a new wrapper arms a fresh hold; A's old epoch must not consume B's hold.
    with patch.object(cache, "_release_abandoned_holder", side_effect=_park):
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        del wrapper_a
        assert entered.wait(timeout=10), "the shutdown worker did not receive the abandonment"

        # register_first_use_hold is synchronized and starts the replacement normal worker itself,
        # so its recovery zeroes the old epoch before B's fresh hold is armed.
        wrapper_b = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        assert record.first_use_holds == 1, "premise broken: wrapper B never armed a hold"
        unblock.set()
        assert released.wait(timeout=10), "the shutdown worker never finished the old release"

    assert cache._cached_models.get("m") is record, "a record a live wrapper still holds was retired"
    assert store.refcount("m") == 1, "shared-store ownership was released while the tensors live on"

    # And it still settles once that holder is done with it.
    with wrapper_b as _model:
        pass
    assert _wait_until(lambda: "m" not in cache._cached_models)
    assert _wait_until(lambda: store.refcount("m") == 0)


def test_a_refused_prefetch_does_not_retain_an_orphaned_grace(mock_logger):
    """Post-shutdown prefetch refusal leaves no earlier unclaimed admission resident."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    # A load cancelled between put() and get(): the grace stands with no wrapper to release it.
    cache.put("orphaned", DummyModule())
    assert cache._cached_models["orphaned"].awaiting_first_use

    cache.shutdown()
    # The worker is alive across shutdown(), but unclaimed grace is not a shutdown shield.
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
    assert "orphaned" not in cache._cached_models
    assert store.refcount("orphaned") == 0

    cache.put("late", DummyModule(), prefetch=True)
    assert "late" not in cache._cached_models, "a prefetch nothing can ever release was admitted"
    assert budget.total_in_use() == 0


def _fail_deferred_worker_starts(monkeypatch) -> None:
    """Make every attempt to start the model-cache deferred worker raise, the way thread/pid
    exhaustion (RLIMIT_NPROC, a container's pids.max) does."""
    real_thread_start = threading.Thread.start

    def fail_worker_start(thread: threading.Thread) -> None:
        if thread.name in {"model-cache-deferred-work", "model-cache-shutdown-deferred-work"}:
            raise RuntimeError("forced thread start failure")
        real_thread_start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_worker_start)


def test_a_worker_less_post_shutdown_admission_is_refused(mock_logger, monkeypatch):
    """JPPhoto round-7 blocker: a claimed admission into a shut-down cache with no startable
    worker has no releaser - no worker to drain the eviction its finalizer queues, and no
    guaranteed future cache operation to stand in for one - so a load that dies before
    retrieving it pins the record, its store reference and its budget bytes for the life of the
    cache object. Every admission is now refused in that state (claimed, plain, and prefetch),
    so nothing that could be stranded is ever admitted. A load racing shutdown into a
    thread-exhausted process is failing regardless: its retrieval raises IndexError, exactly as
    a refused prefetch's would."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        _fail_deferred_worker_starts(monkeypatch)
        cache.shutdown()
        assert cache._deferred_work_thread is None

        assert cache.put("claimed", DummyModule(), claim_admission=True) is None
        assert cache.put("plain", DummyModule()) is None
        assert cache.put("prefetch", DummyModule(), prefetch=True) is None
        assert cache._cached_models == {}, "an admission was accepted that nothing could release"
        assert budget.total_in_use() == 0

        # The loader-style flow fails cleanly rather than corrupting state: put() returns None,
        # and the retrieval that follows raises IndexError as it would for any missing key.
        assert cache.put("m", DummyModule(), claim_admission=True) is None
        with pytest.raises(IndexError):
            cache.get_with_first_use_claim("m")
        assert "m" not in cache._cached_models
        assert budget.total_in_use() == 0

        # The refusal is scoped to a DEAD worker: while the worker shutdown() kept is alive, the
        # graceful path still admits and later cleans up (test_shutdown_retains_*), so this only
        # ever fires under thread exhaustion.
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_shutdown_cleanup_survives_an_orderly_normal_worker_stop(mock_logger, monkeypatch):
    """Shutdown cleanup must reclaim a wrapper after the normal worker is stopped."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        record = _use_and_release(cache, "m")
        wrapper = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
        assert record.first_use_holds == 1
        cache.shutdown()  # worker alive -> m retained for its live wrapper
        assert cache._cached_models.get("m") is record and record.is_stale

        # Worker exits WITHOUT running its own recovery (an orderly stop models a fork / raced
        # death: the slot still holds the now-dead thread, and the holds are NOT zeroed).
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        del wrapper
        assert _wait_until(lambda: "m" not in cache._cached_models)
        assert record.first_use_holds == 0, "the terminal worker did not release the abandoned hold"

        # A later admission still refuses cleanly when the normal worker cannot be restarted.
        _fail_deferred_worker_starts(monkeypatch)
        assert cache.put("next", DummyModule(), claim_admission=True) is None
        assert "next" not in cache._cached_models
        assert budget.total_in_use() == 0
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_grace_only_abandonments_do_not_grow_the_queue_while_no_worker_runs(mock_logger, monkeypatch):
    """JPPhoto's round-6 blocker: a record whose put()-set grace still stands, retrieved warm
    and dropped un-entered over and over while no worker can be started, enqueued one kept item
    per drop - the grace was only ever cleared by the worker, so nothing stopped them coming.
    The grace is now cleared by the abandonment itself, lock-free, and a non-stale record then
    owes the queue nothing."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        record = cache._cached_models["m"]
        assert record.awaiting_first_use
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        _fail_deferred_worker_starts(monkeypatch)

        for _ in range(20):
            loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)
            del loaded_model
            gc.collect()
        assert cache._deferred_work_queue.qsize() == 0, "grace-only abandonments accumulated in the queue"
        assert not record.awaiting_first_use, "the grace outlived the wrapper that was dropped under it"
        assert "m" in cache._cached_models
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_stale_record_abandonments_are_coalesced_to_one_queued_item(mock_logger, monkeypatch):
    """The stale half of the same bound: a stale record's abandonment does owe the queue an
    eviction (it needs the lock), but one queued eviction is as good as any number. Repeated
    hold-less drops while no worker runs must leave a single item, and a restarted cleanup worker
    that drains it must re-arm the gate so a later abandonment can queue again."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("m", DummyModule())
        record = _use_and_release(cache, "m")
        cache.lock(record, None)  # in use across shutdown, so it is stale-retained
        cache.shutdown()
        assert record.is_stale
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        cache._ensure_shutdown_deferred_worker()
        cache._shutdown_deferred_work_queue.put(model_cache_module._SHUTDOWN_DEFERRED_STOP)
        assert cache._shutdown_deferred_work_thread is not None
        cache._shutdown_deferred_work_thread.join(timeout=10)
        _fail_deferred_worker_starts(monkeypatch)

        for _ in range(20):
            _record, claim = cache.get_with_first_use_claim("m")
            del claim
            gc.collect()
        assert cache._shutdown_deferred_work_queue.qsize() == 1, "stale-record abandonments were not coalesced"
        assert record.abandonment_release_pending

        # Drained by a replacement worker: the record is still locked, so it survives, and the
        # gate is re-armed so the next abandonment reaches the handler again.
        monkeypatch.undo()
        with patch.object(cache, "_release_abandoned_holder", wraps=cache._release_abandoned_holder) as handler:
            cache.put("next", DummyModule())
            cache._ensure_shutdown_deferred_worker()
            assert _wait_until(lambda: handler.call_count == 1)
            assert _wait_until(lambda: not record.abandonment_release_pending), "the drain left the gate closed"
            assert cache._cached_models.get("m") is record
            _record, claim = cache.get_with_first_use_claim("m")
            del claim
            gc.collect()
            assert _wait_until(lambda: handler.call_count == 2), "the gate stayed closed after the drain"
            assert _wait_until(lambda: not record.abandonment_release_pending)

        cache.unlock(record)
        assert "m" not in cache._cached_models
        assert store.refcount("m") == 0
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_shutdown_marks_stale_before_a_racing_hold_less_abandonment_decides(mock_logger, monkeypatch):
    """Adversarial finding on the lock-free grace release: shutdown() used to read a record's
    shield and mark it stale in two steps. A hold-less holder dropped between them clears the
    grace lock-free, reads the record as not stale, and queues nothing; the mark then retains a
    record with no lock, no shield, no queued item and a live worker that will never be asked
    to evict it. shutdown() now marks first, so the finalizer either sees the mark and queues
    the eviction, or has already cleared its shield by the time shutdown() looks.

    The interleaving is forced by dropping the holder from inside the shield read shutdown()
    performs - a finalizer can fire on any thread at any decref, and running it on the shutdown
    thread between its read and its write is the same ordering."""
    from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord

    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        # An unrelated warm record, so a later warm get can revive the worker WITHOUT put()'s
        # grace sweep.
        cache.put("other", DummyModule())
        _use_and_release(cache, "other")
        cache.put("m", DummyModule())
        record = cache._cached_models["m"]
        assert record.awaiting_first_use

        # Worker lost, restarts failing: a holder retrieves the graced record hold-less.
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        _fail_deferred_worker_starts(monkeypatch)
        holder = [LoadedModelWithoutConfig(cache_record=cache.get("m"), cache=cache)]
        assert holder[0]._first_use_hold_epoch is None and holder[0]._first_use_finalizer is not None

        # Threads start again; a warm get elsewhere revives the worker, leaving m's grace standing.
        monkeypatch.undo()
        _record, other_claim = cache.get_with_first_use_claim("other")
        other_claim.release()
        assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
        assert record.awaiting_first_use, "premise: no put() ran, so the grace still stands"

        real_window = CacheRecord.in_first_use_window

        def window_then_drop_holder(self):
            value = real_window.fget(self)
            if self is record and holder:
                holder.clear()
                gc.collect()
            return value

        with patch.object(CacheRecord, "in_first_use_window", property(window_then_drop_holder)):
            cache.shutdown()

        assert _wait_until(lambda: "m" not in cache._cached_models), (
            "a record left stale, unshielded and unqueued by a racing abandonment was never evicted"
        )
        assert _wait_until(lambda: store.refcount("m") == 0)
        assert _wait_until(lambda: budget.total_in_use() == 0)
    finally:
        monkeypatch.undo()
        cache.shutdown()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("handler_failure", [_WorkerKill, RuntimeError], ids=["worker-dies", "worker-survives"])
def test_a_lost_in_flight_item_reopens_the_coalescing_gate(mock_logger, handler_failure):
    """The coalescing gate is closed by the abandonment that queues the item and must be opened
    the moment the cleanup worker dequeues it - not by the handler, which a raise skips. Otherwise
    every later hold-less abandonment of the record is swallowed and the record can never be
    reclaimed through the queue again. Both handler failure classes are covered, and the cleanup
    worker must survive them."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    record = _use_and_release(cache, "m")
    cache.lock(record, None)  # in use across shutdown, so it is stale-retained
    cache.shutdown()
    assert record.is_stale

    # A hold-less abandonment (the retrieval claim of a warm get) closes the gate and queues the
    # item; the shutdown worker fails while draining it. It must survive even a BaseException from
    # the handler because no later cache operation is guaranteed.
    handled = threading.Event()

    def failing_handler(*args, **kwargs):
        handled.set()
        raise handler_failure()

    with patch.object(cache, "_release_abandoned_holder", side_effect=failing_handler):
        with patch.object(cache, "register_first_use_hold", return_value=None):
            _record, claim = cache.get_with_first_use_claim("m")
        worker = cache._shutdown_deferred_work_thread
        assert worker is not None and worker.is_alive()
        assert claim is not None and claim._hold_epoch is None
        del claim
        gc.collect()
        assert handled.wait(timeout=10), "premise: the item never reached the handler"
        assert _wait_until(lambda: cache._shutdown_deferred_work_queue.qsize() == 0)
        assert worker.is_alive(), "shutdown cleanup must survive handler failures"
    assert cache._shutdown_deferred_work_queue.qsize() == 0, "premise: the item was dequeued, i.e. lost"
    assert _wait_until(lambda: not record.abandonment_release_pending), "a lost item left the gate closed"

    # The normal worker and the shutdown worker remain independent; a later hold-less abandonment
    # still reaches the shutdown worker.
    cache.put("next", DummyModule())
    assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
    with patch.object(cache, "_release_abandoned_holder", wraps=cache._release_abandoned_holder) as handler:
        with patch.object(cache, "register_first_use_hold", return_value=None):
            _record, claim = cache.get_with_first_use_claim("m")
        del claim
        gc.collect()
        assert _wait_until(lambda: handler.call_count == 1), "the abandonment was swallowed by a closed gate"
    cache.unlock(record)
    assert "m" not in cache._cached_models
    assert store.refcount("m") == 0


def test_hold_recovery_unshields_every_record_before_reporting_any(mock_logger):
    """A logging handler that raises is one of the ways the deferred worker dies in the first
    place, so the recovery must unshield every record before it reports any of them. Logging inside
    the loop would let that same handler abort the sweep partway, leaving the records it never
    reached shielded with nothing left to unshield them."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        wrappers = []
        for key in ("a", "b"):
            cache.put(key, DummyModule())
            _use_and_release(cache, key)
            wrappers.append(LoadedModelWithoutConfig(cache_record=cache.get(key), cache=cache))
        assert all(w._cache_record.first_use_holds == 1 for w in wrappers)

        raising_logger = MagicMock()
        raising_logger.getEffectiveLevel.return_value = logging.INFO
        raising_logger.warning.side_effect = RuntimeError("logging handler blew up")
        with patch.object(cache, "_logger", raising_logger):
            with pytest.raises(RuntimeError):
                cache._clear_stranded_first_use_holds()

        assert [w._cache_record.first_use_holds for w in wrappers] == [0, 0], (
            "a raising log handler aborted the sweep partway, leaving a record shielded for good"
        )
    finally:
        cache.shutdown()


def test_dropped_cache_releases_shared_weights_on_collection(mock_logger):
    """A cache dropped without shutdown() must not strand its shared-weights references:
    the store's refcount and bytes - and therefore the budget total - must return to zero once the
    cache is collected."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)  # keep_ram_copy=True -> shared weights
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    assert store.refcount("m") == 1
    assert budget.total_in_use() == S

    # Holding the per-device policy must not strand the cache or its weights.
    memory = cache.memory_manager
    cache_ref = weakref.ref(cache)
    del cache
    assert _collect_until(lambda: cache_ref() is None)
    with pytest.raises(ReferenceError):
        memory._get_ram_in_use()
    assert store.refcount("m") == 0
    assert store.total_bytes_in_use() == 0
    assert budget.total_in_use() == 0


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_dead_worker_still_evicts_after_recovery_failure(mock_logger):
    """A failed shield recovery must not skip the shutdown stale-record sweep."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("orphan", DummyModule())
        _use_and_release(cache, "orphan")
        loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("orphan"), cache=cache)
        record = loaded_model._cache_record
        assert record.first_use_holds == 1

        # shutdown() retains the record because its admission grace is still active. The worker
        # then dies, and the recovery warning is made to fail after the slot is retired.
        cache.shutdown()
        mock_logger.log.side_effect = RuntimeError("logging handler blew up")
        with patch.object(cache, "_clear_stranded_first_use_holds", wraps=cache._clear_stranded_first_use_holds):
            _kill_worker_abnormally(cache, record)

        assert "orphan" not in cache._cached_models, "recovery failure skipped stale eviction"
        assert store.refcount("orphan") == 0
        assert budget.total_in_use() == 0
        del loaded_model
    finally:
        cache.shutdown()


def test_collection_release_is_deferred_not_taken_under_the_store_lock(mock_logger):
    """The collection-time release must only ENQUEUE: it runs in GC context, where taking the
    store's non-reentrant lock (e.g. while another frame on the same thread is inside acquire())
    would self-deadlock the process. The queue is drained by the next store operation."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")

    cache_ref = weakref.ref(cache)
    del cache
    assert _collect_until(lambda: cache_ref() is None)
    # The finalizer has fired, but it must not have touched the entries directly: the refcount is
    # still 1 when read without the public (draining) API, and the release sits in the queue.
    assert store._entries["m"].refcount == 1
    assert store._deferred_releases.qsize() == 1
    # The next public operation applies it.
    assert store.refcount("m") == 0
    assert store._deferred_releases.qsize() == 0


def test_normal_eviction_and_collection_release_exactly_once(mock_logger):
    """An entry evicted through _delete_cache_entry (which calls release_shared_weights) must not
    be released AGAIN when its wrapper is later collected - the second device's reference would be
    freed out from under it."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    cache_a.put("m", DummyModule())
    cache_b.put("m", DummyModule())
    _use_and_release(cache_a, "m")
    _use_and_release(cache_b, "m")
    assert store.refcount("m") == 2

    # Normal eviction on cache_a releases its reference synchronously (and detaches the fallback).
    assert cache_a.evict_unlocked_for_peer(lambda: False) == 1
    assert store.refcount("m") == 1

    # Collecting cache_a afterwards must not decrement again on cache_b's behalf.
    ref_a = weakref.ref(cache_a)
    del cache_a
    assert _collect_until(lambda: ref_a() is None)
    assert store.refcount("m") == 1
    assert budget.total_in_use() == S

    ref_b = weakref.ref(cache_b)
    del cache_b
    assert _collect_until(lambda: ref_b() is None)
    assert store.refcount("m") == 0
    assert budget.total_in_use() == 0


def test_dropped_cache_releases_a_retired_shared_entry(mock_logger):
    """invalidate() moves a still-referenced entry to the retired list, matched later by state-dict
    identity. A holder that is collected (rather than evicted) must still free the retired entry's
    accounting via the deferred release."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("m", DummyModule())
    _use_and_release(cache, "m")
    assert store.invalidate("m") == 1
    assert store.retired_bytes() == S

    cache_ref = weakref.ref(cache)
    del cache
    assert _collect_until(lambda: cache_ref() is None)
    assert store.retired_bytes() == 0
    assert store.total_bytes_in_use() == 0
    assert budget.total_in_use() == 0


def test_collected_partial_load_wrapper_releases_shared_weights(mock_logger):
    """CachedModelWithPartialLoad (the partial-loading wrapper) has the same collection-time
    release as CachedModelOnlyFullLoad."""
    from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
        CachedModelWithPartialLoad,
    )

    store = SharedCpuWeightsStore()
    wrapped = CachedModelWithPartialLoad(
        model=DummyModule(),
        compute_device=torch.device("cpu"),
        keep_ram_copy=True,
        shared_store=store,
        cache_key="m",
    )
    assert store.refcount("m") == 1

    wrapped_ref = weakref.ref(wrapped)
    del wrapped
    assert _collect_until(lambda: wrapped_ref() is None)
    assert store.refcount("m") == 0
    assert store.total_bytes_in_use() == 0


def test_non_shared_model_counts_per_device(mock_logger):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    # keep_ram_copy=False -> not deduplicated, so each device's copy is real RAM.
    cache_a = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    cache_b = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    try:
        cache_a.put("m", DummyModule())
        one = budget.total_in_use()
        assert one > 0
        cache_b.put("m", DummyModule())
        # Two independent copies -> counted twice.
        assert budget.total_in_use() == 2 * one
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_model_in_ram_pins_warm_non_shared_model_against_peer_eviction(mock_logger):
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    try:
        cache.put("lora", DummyModule())
        record = _use_and_release(cache, "lora")
        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache)
        charged_bytes = budget.total_in_use()

        with loaded_model.model_in_ram():
            assert record.is_locked
            assert cache.evict_unlocked_for_peer(lambda: False) == 0
            assert "lora" in cache._cached_models
            assert budget.total_in_use() == charged_bytes

        assert not record.is_locked
        assert cache.evict_unlocked_for_peer(lambda: False) == 1
        assert budget.total_in_use() == 0
    finally:
        cache.shutdown()


def test_model_in_ram_on_a_cold_record_ends_the_grace_and_detaches_the_finalizer(mock_logger):
    """A pin on a never-locked record must clear awaiting_first_use and detach the first-use
    finalizer - otherwise the warm-path-only coverage leaves both lines of lock_in_ram dead code."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    try:
        cache.put("lora", DummyModule())
        record = cache.get("lora")
        assert record.awaiting_first_use  # cold: still in the post-admission grace

        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache)
        assert loaded_model._first_use_finalizer is not None

        with loaded_model.model_in_ram():
            assert record.is_locked
            assert not record.awaiting_first_use
            # The grace has been consumed by the pin; the finalizer must be dropped (and the
            # wrapper's first-use hold released) so a later GC of the handle does not queue a
            # redundant release.
            assert loaded_model._first_use_finalizer is None
            assert record.first_use_holds == 0

        assert not record.is_locked
        # Post-pin, the record is ordinary evictable cache content.
        assert cache.evict_unlocked_for_peer(lambda: False) == 1
    finally:
        cache.shutdown()


def test_keep_alive_timer_start_failure_does_not_leak_a_pin(mock_logger, monkeypatch):
    """Timer.start() raising (thread/pid exhaustion) inside @record_activity must not propagate:
    lock_in_ram has already incremented the lock count, and the caller's unlock-pairing try block
    in model_in_ram() has not been entered yet - an exception here would pin the record forever."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    cache._keep_alive_minutes = 5  # arm the timer path
    try:
        cache.put("lora", DummyModule())
        record = cache.get("lora")
        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache)

        def raising_start(self):
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Timer, "start", raising_start)

        with loaded_model.model_in_ram():
            assert record.is_locked

        assert not record.is_locked  # the unlock paired with the lock; nothing leaked
        assert cache._timeout_timer is None
        assert any(
            call.args[0] == logging.WARNING and "keep-alive timer" in call.args[1]
            for call in mock_logger.log.call_args_list
        )
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_reconcile_hook_failure_does_not_leak_a_pin(mock_logger, monkeypatch):
    """The synchronized-decorator's post-release reconcile runs inside the caller's frame after the
    method body - a raise there (e.g. from a clear callback) escapes
    lock_in_ram() after the lock count was incremented, before model_in_ram()'s unlock-pairing try
    block. It must be swallowed and logged; the pending flag persists so the next release retries."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    try:
        cache.put("lora", DummyModule())
        record = cache.get("lora")
        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache)

        def raising_reconcile(blocking=True):
            raise RuntimeError("CUDA error: device-side assert triggered")

        monkeypatch.setattr(cache, "_reconcile_budget_if_pending", raising_reconcile)

        with loaded_model.model_in_ram():
            assert record.is_locked

        assert not record.is_locked  # the unlock paired with the lock; nothing leaked
        # PrefixedLoggerAdapter forwards exception() through Logger.log at ERROR level.
        assert any(
            call.args[0] == logging.ERROR and "reconciling" in call.args[1] for call in mock_logger.log.call_args_list
        )
    finally:
        monkeypatch.undo()
        cache.shutdown()


def test_global_budget_evicts_lru_in_single_cache(mock_logger):
    # Budget fits one model but not two -> putting the second evicts the first.
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("a", DummyModule())
        cache.put("b", DummyModule())
        assert "a" not in cache._cached_models  # evicted to make room for b
        assert "b" in cache._cached_models
        assert "a" not in store and store.refcount("b") == 1
        assert budget.total_in_use() == S
    finally:
        cache.shutdown()


def test_get_vram_in_use_queries_this_caches_execution_device(mock_logger):
    """Regression: _get_vram_in_use must query its own execution device, not the process-current one.

    In multi-GPU mode each worker calls torch.cuda.set_device for its GPU, so a no-argument
    memory_allocated() can read a different device. That breaks the cancellation in
    _get_vram_available and inflates "available" VRAM, so the cache never offloads and OOMs while
    ignoring device_working_mem_gb.
    """
    import torch

    mc = "invokeai.backend.model_manager.load.model_cache.model_cache"
    with (
        patch(f"{mc}.torch.cuda.mem_get_info", return_value=(10 * GB, 48 * GB)),
        patch(f"{mc}.torch.cuda.get_device_properties", return_value=MagicMock(total_memory=48 * GB)),
        patch(f"{mc}.torch.cuda.memory_allocated", return_value=42) as mock_alloc,
    ):
        cache = ModelCache(
            execution_device_working_mem_gb=3.0,
            enable_partial_loading=True,
            keep_ram_copy_of_weights=True,
            execution_device="cuda:1",
            storage_device="cpu",
            logger=mock_logger,
        )
        try:
            assert cache.memory_manager._get_vram_in_use() == 42
            mock_alloc.assert_called_with(torch.device("cuda:1"))
        finally:
            cache.shutdown()


def test_max_vram_cache_reserves_per_operation_working_memory(mock_logger):
    """An explicit cache cap must still leave room for decode/diffusion activations.

    The capped-branch arithmetic is device-independent, so use a CPU cache to keep this test
    runnable on CI hosts without a CUDA driver.
    """
    cache = ModelCache(
        execution_device_working_mem_gb=3.0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        max_vram_cache_size_gb=16.0,
        execution_device="cpu",
        storage_device="cpu",
        logger=mock_logger,
    )
    try:
        with patch.object(cache.memory_manager, "_get_vram_in_use", return_value=2 * GB):
            assert cache.memory_manager._get_vram_available(working_mem_bytes=5 * GB) == 9 * GB
    finally:
        cache.shutdown()


def test_loaded_model_unload_drops_cache_entry_when_move_fails(mock_logger):
    """A failed expert trim must not leave a half-moved model cache hit."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.put("broken", DummyModule())
        record = cache.get("broken")
        loaded_model = LoadedModelWithoutConfig(cache_record=record, cache=cache)
        with patch.object(record.cached_model, "full_unload_from_vram", side_effect=RuntimeError("move failed")):
            with pytest.raises(RuntimeError, match="move failed"):
                loaded_model.unload_from_vram(1)
        assert "broken" not in cache._cached_models
    finally:
        cache.shutdown()


def test_cuda_cache_init_queries_total_vram_without_mem_get_info(mock_logger):
    """CUDA cache sizing must not call the VRAM-holding mem_get_info API during idle startup."""
    import torch

    mc = "invokeai.backend.model_manager.load.model_cache.model_cache"
    with (
        patch(
            f"{mc}.torch.cuda.get_device_properties",
            return_value=MagicMock(total_memory=48 * GB, is_integrated=False),
        ) as mock_props,
        patch(f"{mc}.torch.cuda.mem_get_info", return_value=(10 * GB, 48 * GB)) as mock_mem_get_info,
    ):
        cache = ModelCache(
            execution_device_working_mem_gb=3.0,
            enable_partial_loading=True,
            keep_ram_copy_of_weights=True,
            execution_device="cuda:1",
            storage_device="cpu",
            logger=mock_logger,
        )
        try:
            assert mock_props.call_args_list == [call(1), call(torch.device("cuda:1"))]
            mock_mem_get_info.assert_not_called()
        finally:
            cache.shutdown()


def _mock_total_ram(total_bytes: int):
    """Patch psutil.virtual_memory().total as seen by model_cache."""
    vm = MagicMock()
    vm.total = total_bytes
    return patch(
        "invokeai.backend.model_manager.load.model_cache.memory_manager.psutil.virtual_memory",
        return_value=vm,
    )


def test_system_ram_headroom_is_fraction_minus_baseline():
    # On a 96 GB box, the default cap is 50% - 2 GB = 46 GB, leaving real headroom for the OS.
    with _mock_total_ram(96 * GB):
        headroom = ModelCache.calc_system_ram_headroom_bytes()
    assert headroom == int(96 * GB * RAM_CACHE_SYSTEM_FRACTION) - RAM_CACHE_BASELINE_BYTES
    assert headroom == 46 * GB
    # And it must leave at least half the system for everything else.
    assert headroom <= 96 * GB * 0.5


def test_system_ram_headroom_respects_floor_on_tiny_systems():
    # A machine with almost no RAM still gets the absolute minimum, never a negative/zero budget.
    with _mock_total_ram(2 * GB):
        headroom = ModelCache.calc_system_ram_headroom_bytes()
    assert headroom == MIN_RAM_CACHE_BYTES


def test_headroom_clamps_summed_multi_gpu_budget():
    # Reproduces the multi-GPU blowup: two 45 GB per-device caches sum to 90 GB, which would leave
    # only ~6 GB on a 96 GB machine. The headroom cap must clamp the budget below that sum.
    per_device_cache_bytes = 45 * GB
    summed = 2 * per_device_cache_bytes  # 90 GB, as the old code used verbatim
    with _mock_total_ram(96 * GB):
        headroom = ModelCache.calc_system_ram_headroom_bytes()
    clamped = min(summed, headroom)
    assert clamped == headroom < summed
    assert clamped == 46 * GB


def test_integrated_only_global_budget_does_not_sum_shared_pools():
    caches = [
        MagicMock(execution_device="cuda:0", local_ram_cache_size_bytes=7 * GB),
        MagicMock(execution_device="cuda:1", local_ram_cache_size_bytes=7 * GB),
    ]
    with patch(
        "invokeai.backend.model_manager.load.model_cache.memory_policy.device_is_integrated_cuda", return_value=True
    ):
        assert calc_global_ram_budget(caches, None, 46 * GB).max_bytes == 7 * GB


def test_global_budget_keeps_explicit_cap_and_mixed_devices_conservative():
    integrated = MagicMock(execution_device="cuda:0", local_ram_cache_size_bytes=7 * GB)
    dedicated = MagicMock(execution_device="cuda:1", local_ram_cache_size_bytes=20 * GB)
    with patch(
        "invokeai.backend.model_manager.load.model_cache.memory_policy.device_is_integrated_cuda",
        side_effect=lambda device: device == "cuda:0",
    ):
        assert calc_global_ram_budget([integrated, dedicated], None, 10 * GB).max_bytes == 10 * GB
        assert calc_global_ram_budget([integrated, dedicated], 5.0, 10 * GB).max_bytes == 5 * GB


def test_cache_stats_reflect_shared_global_budget(mock_logger):
    """Two distinct caches attached to the same RamBudget report system-wide stats: each cache's
    cache_size is the SAME single global limit, and each high_watermark observes the SAME global
    usage. An aggregator must therefore take the max of these fields - summing them would report
    an N-GPU system's capacity and high-water usage N times too large."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 10), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.stats = CacheStats()
        cache_b.stats = CacheStats()
        # Each per-device cache reports the shared global capacity, not a per-device slice.
        assert cache_a.stats.cache_size == budget.max_bytes
        assert cache_b.stats.cache_size == budget.max_bytes

        cache_a.put("m", DummyModule())
        cache_b.put("m", DummyModule())
        cache_a.get("m")
        cache_b.get("m")
        # Both watermarks sample the same deduplicated global usage (S, counted once), so the true
        # system high watermark is their max - not their sum.
        assert cache_a.stats.high_watermark == S
        assert cache_b.stats.high_watermark == S
        # cache_used is system-wide for the same reason, and is the field the aggregate reports as
        # *current* usage. Asserted here because it is the one the aggregate takes a max() over:
        # a cache that stops syncing it silently pins the reported usage for the whole system.
        assert cache_a.stats.cache_used == S
        assert cache_b.stats.cache_used == S
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_admission_syncs_stats_before_returning(mock_logger):
    """put() must report the admitted model immediately, not on the next get() or eviction.

    Nothing else runs between an admission and the /models/stats read (or the per-invocation
    models_cached figure) on an idle device, so a sync skipped here lags by every model admitted
    since the last retrieval."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 10), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    try:
        cache.stats = CacheStats()
        cache.put("a", DummyModule())
        assert cache.stats.in_cache == 1
        assert cache.stats.cache_used == S
        cache.put("b", DummyModule())
        assert cache.stats.in_cache == 2
        assert cache.stats.cache_used == 2 * S
    finally:
        cache.shutdown()


def test_peer_eviction_syncs_the_evicted_caches_stats(mock_logger):
    """A cache evicted on behalf of a peer must re-sync its own stats.

    evict_unlocked_for_peer() is reached from another device's make_room, not from one of this
    cache's synchronized methods, so nothing else re-syncs it. If it does not sync, the evicted
    cache keeps advertising its pre-eviction cache_used/in_cache until its device next runs a
    session — and because /models/stats aggregates cache_used with max() across per-device caches,
    a single stale idle cache reports peak usage for the entire system, which reads as a cache
    that never releases memory."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 10), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.stats = CacheStats()
        # A prior clear in this session must not be overwritten by the peer eviction's count.
        cache_b.stats = CacheStats(cleared=2)
        cache_a.put("a1", DummyModule())
        cache_b.put("b1", DummyModule())
        _use_and_release(cache_a, "a1")
        _use_and_release(cache_b, "b1")
        # Two distinct models resident across the two devices: global usage is 2S, and b holds one.
        assert budget.total_in_use() == 2 * S
        assert cache_b.stats.in_cache == 1
        assert cache_b.stats.cache_used == 2 * S

        # The multi-GPU path: a's own evictable entries are exhausted, so it asks b to shed.
        # `is_satisfied` never returns True, so b drops every unlocked entry it has.
        assert cache_b.evict_unlocked_for_peer(is_satisfied=lambda: False) == 1
        assert "b1" not in cache_b._cached_models
        assert budget.total_in_use() == S

        assert cache_b.stats.in_cache == 0
        assert cache_b.stats.cache_used == S
        # Peer evictions are real evictions and must be counted; otherwise `cleared` only ever
        # reflects the requesting cache and under-reports system-wide.
        assert cache_b.stats.cleared == 3
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_peer_eviction_releases_record_before_resampling_headroom(mock_logger):
    """A peer eviction must drop its local record before asking whether one model was enough."""

    class SizedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.Parameter(torch.empty(10_368, dtype=torch.uint8), requires_grad=False)

    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    first_model = SizedModel()
    first_model_ref = weakref.ref(first_model)
    try:
        cache.put("first", first_model)
        del first_model
        cache.put("second", SizedModel())
        _use_and_release(cache, "first")
        _use_and_release(cache, "second")

        assert first_model_ref() is not None
        assert cache.evict_unlocked_for_peer(lambda: first_model_ref() is None) == 1
        assert "first" not in cache._cached_models
        assert "second" in cache._cached_models
    finally:
        cache.shutdown()


def test_budget_reconcile_syncs_the_reconciling_caches_stats(mock_logger):
    """The deferred-reconcile path drops entries outside any synchronized method too, so it owes
    the same stat sync as evict_unlocked_for_peer (same defect, second door)."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 10), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_b.stats = CacheStats()
        cache_a.put("a1", DummyModule())
        cache_b.put("b1", DummyModule())
        _use_and_release(cache_a, "a1")
        _use_and_release(cache_b, "b1")
        assert cache_b.stats.in_cache == 1
        assert cache_b.stats.cache_used == 2 * S

        # Drive the budget negative so a pending reconcile actually evicts, then ask b to honor it
        # exactly as a peer's post-admission request would. The cap is lowered directly because
        # RamBudget exposes max_bytes read-only; reaching this state through admissions would only
        # add setup without exercising anything more.
        budget._max_bytes = int(S * 0.5)
        cache_b.request_budget_reconcile()

        assert _wait_until(lambda: "b1" not in cache_b._cached_models)
        assert cache_b.stats.in_cache == 0
        assert cache_b.stats.cache_used == budget.total_in_use()
        assert cache_b.stats.cleared == 1
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_eviction_coordinates_across_device_caches(mock_logger):
    """RAM held only by another device's cache must still be evictable: after this cache drops its
    own reference to a shared model, the peer cache's (unlocked, idle) reference is evicted too, so
    the global budget stays under max_bytes instead of exceeding it for as long as the peer stays
    idle."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("shared", DummyModule())
        cache_b.put("shared", DummyModule())  # both devices hold "shared" (refcount 2, counted once)
        # Mirror production: each model is retrieved and locked for use, then released - the
        # lock() clears the post-admission grace, leaving the entries as evictable idle residents.
        _use_and_release(cache_a, "shared")
        _use_and_release(cache_b, "shared")
        assert budget.total_in_use() == S

        cache_a.put("new", DummyModule())  # triggers make_room; "shared" is a's only droppable entry
        # a dropped its ref to "shared"; that alone frees nothing (b still held it), so make_room
        # asks b - idle, entry unlocked - to drop its reference too, releasing the shared weights.
        assert "shared" not in cache_a._cached_models
        assert "shared" not in cache_b._cached_models
        assert store.refcount("shared") == 0
        assert "new" in cache_a._cached_models
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_contended_peer_reconciles_budget_after_its_operation_completes(mock_logger):
    """A peer whose cache lock is held at the moment of a cross-cache eviction request must not
    leave the budget exceeded indefinitely: the request is recorded on the busy peer, and the
    peer sheds its unlocked entries as soon as its current (lock-holding) operation completes -
    in production every operation releases the lock through the synchronized-decorator reconcile
    hook, which the holder thread emulates here. No other cache access may be needed to trigger
    the reconcile (JPPhoto merge blocker, 2026-07-22)."""
    import threading

    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("shared", DummyModule())
        cache_b.put("shared", DummyModule())
        # Mirror production: each model is used and released - the lock() clears the
        # post-admission grace, leaving b's entry an evictable idle resident.
        _use_and_release(cache_a, "shared")
        _use_and_release(cache_b, "shared")
        assert budget.total_in_use() == S

        # Simulate b being mid-operation on another thread: its lock is contended when a's
        # make_room asks it to evict. (RLock is reentrant, so the hold must come from a
        # different thread than the one running a's put.)
        holding = threading.Event()
        release = threading.Event()

        def hold_lock() -> None:
            with cache_b._lock:
                holding.set()
                assert release.wait(timeout=10)
            # The synchronized-decorator hook that ends every real cache operation:
            cache_b._reconcile_budget_if_pending()

        holder = threading.Thread(target=hold_lock)
        holder.start()
        assert holding.wait(timeout=10)

        cache_a.put("new", DummyModule())
        # b was busy: its unlocked "shared" entry could not be dropped, so the budget is
        # transiently exceeded - but the reconcile request has been recorded on b.
        assert "shared" in cache_b._cached_models
        assert budget.total_in_use() == 2 * S

        # b's operation completes; its lock-release hook must reconcile without any
        # further access to cache_b.
        release.set()
        holder.join(timeout=10)

        assert "shared" not in cache_b._cached_models
        assert store.refcount("shared") == 0
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_reconcile_request_after_peer_finished_operation_is_not_lost(mock_logger):
    """Lost-wakeup regression: the peer's busy operation can release its lock and run its
    (no-op - flag not yet set) reconcile hook BEFORE the requester records the reconcile
    request. If the peer then stays idle, no future lock release exists to honor the request,
    so request_budget_reconcile must attempt the reconcile inline. The interleaving is forced
    by delaying the request until the peer's operation has fully finished, and the budget must
    return under its cap with no subsequent access to the peer cache (JPPhoto merge blocker,
    2026-07-25)."""
    import threading

    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("shared", DummyModule())
        cache_b.put("shared", DummyModule())
        # Mirror production: each model is used and released - the lock() clears the
        # post-admission grace, leaving b's entry an evictable idle resident.
        _use_and_release(cache_a, "shared")
        _use_and_release(cache_b, "shared")
        assert budget.total_in_use() == S

        holding = threading.Event()
        release = threading.Event()

        def hold_lock() -> None:
            # b's "busy operation": holds the lock (so evict_unlocked_for_peer fails), then
            # releases and runs the synchronized-decorator hook - with the request flag still
            # unset, a no-op. After this thread finishes, b is idle forever.
            with cache_b._lock:
                holding.set()
                assert release.wait(timeout=10)
            cache_b._reconcile_budget_if_pending()

        holder = threading.Thread(target=hold_lock)
        holder.start()
        assert holding.wait(timeout=10)

        # Delay the reconcile request until b's operation has completely finished (lock
        # released, hook run, thread dead) - the exact window in which a flag-only request
        # would be lost.
        original_request = cache_b.request_budget_reconcile

        def request_after_peer_finished() -> None:
            release.set()
            holder.join(timeout=10)
            assert not holder.is_alive()
            original_request()

        cache_b.request_budget_reconcile = request_after_peer_finished  # type: ignore[method-assign]

        cache_a.put("new", DummyModule())

        # No subsequent cache access: the request itself must have reconciled the budget.
        assert "shared" not in cache_b._cached_models
        assert store.refcount("shared") == 0
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_peer_eviction_skips_locked_entries(mock_logger):
    """A peer's LOCKED entry (a model in active use on that device) is never evicted from under it.
    The new model is still admitted -> transiently over budget until the peer's lock releases, same
    as the single-cache behavior when everything is locked."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("shared", DummyModule())
        cache_b.put("shared", DummyModule())
        cache_b._cached_models["shared"].lock()

        cache_a.put("new", DummyModule())
        # b's entry was locked, so the shared weights could not be freed.
        assert "shared" not in cache_a._cached_models
        assert "shared" in cache_b._cached_models
        assert store.refcount("shared") == 1
        assert "new" in cache_a._cached_models
        assert budget.total_in_use() == 2 * S  # transiently over the 1.4*S cap
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_manual_release_in_cached_model_keys_honors_pending_reconcile(mock_logger):
    """cached_model_keys() manages the cache lock manually; its release must process a pending
    budget-reconcile request just like the synchronized-decorator hook does. Otherwise a request
    arriving while it holds the lock is stranded: the requester's inline attempt fails on the
    contended lock, the manual release runs no hook, and an idle cache leaves the budget exceeded
    indefinitely (JPPhoto review, 2026-07-27). The release hands the work to a background
    reconcile thread (it must not stall this method - see
    test_cached_model_keys_returns_without_waiting_for_reconcile_work), so the outcome is
    awaited with a deadline."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("shared", DummyModule())
        cache_b.put("shared", DummyModule())
        _use_and_release(cache_a, "shared")
        _use_and_release(cache_b, "shared")

        inside = threading.Event()
        proceed = threading.Event()

        class PausingDict(dict):
            """Pauses cached_model_keys inside its lock, on its first key iteration."""

            paused = False

            def __iter__(self):
                if not PausingDict.paused:
                    PausingDict.paused = True
                    inside.set()
                    assert proceed.wait(timeout=10)
                return super().__iter__()

        cache_b._cached_models = PausingDict(cache_b._cached_models)

        holder = threading.Thread(target=cache_b.cached_model_keys)
        holder.start()
        assert inside.wait(timeout=10)

        # While b's lock is held inside cached_model_keys: a's admission overshoots the budget
        # and records a reconcile request on b (the request's inline attempt fails on the
        # contended lock).
        cache_a.put("new", DummyModule())
        assert budget.total_in_use() == 2 * S  # transiently exceeded
        assert "shared" in cache_b._cached_models

        proceed.set()
        holder.join(timeout=10)
        assert not holder.is_alive()

        # cached_model_keys' release handed the pending request to a background reconcile
        # thread - no other cache access needed, only time.
        assert _wait_until(lambda: "shared" not in cache_b._cached_models)
        assert store.refcount("shared") == 0
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_manual_release_in_evict_unlocked_for_peer_honors_pending_reconcile(mock_logger):
    """evict_unlocked_for_peer() also manages the cache lock manually; a reconcile request that
    arrives while it holds the lock must be processed when it releases, since the requester's
    inline attempt failed on the contended lock (JPPhoto review, 2026-07-27)."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("shared", DummyModule())
        cache_b.put("shared", DummyModule())
        _use_and_release(cache_a, "shared")
        _use_and_release(cache_b, "shared")

        inside = threading.Event()
        proceed = threading.Event()
        paused = [False]

        def satisfied_after_pause() -> bool:
            # The first check runs inside b's lock: rendezvous there, then report "satisfied"
            # so this peer-eviction pass evicts nothing itself.
            if not paused[0]:
                paused[0] = True
                inside.set()
                assert proceed.wait(timeout=10)
            return True

        holder = threading.Thread(target=lambda: cache_b.evict_unlocked_for_peer(is_satisfied=satisfied_after_pause))
        holder.start()
        assert inside.wait(timeout=10)

        cache_a.put("new", DummyModule())
        assert budget.total_in_use() == 2 * S  # transiently exceeded
        assert "shared" in cache_b._cached_models

        proceed.set()
        holder.join(timeout=10)
        assert not holder.is_alive()

        assert "shared" not in cache_b._cached_models
        assert store.refcount("shared") == 0
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_manual_release_after_a_peers_commit_bound_honors_pending_reconcile(mock_logger, monkeypatch):
    """A peer's commit bound holds this cache's lock by hand too; a reconcile request that finds it held must be
    processed when it is released."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("shared", DummyModule())
        cache_b.put("shared", DummyModule())
        _use_and_release(cache_a, "shared")
        _use_and_release(cache_b, "shared")

        inside = threading.Event()
        proceed = threading.Event()
        has_unevictable_entry = cache_b.memory_manager.has_unevictable_entry

        def has_unevictable_entry_after_pause() -> bool:
            inside.set()
            assert proceed.wait(timeout=10)
            return has_unevictable_entry()

        monkeypatch.setattr(cache_b.memory_manager, "has_unevictable_entry", has_unevictable_entry_after_pause)
        holder = threading.Thread(target=cache_b._releasable_commit_bound_for_peer)
        holder.start()
        assert inside.wait(timeout=10)

        cache_a.put("new", DummyModule())
        assert budget.total_in_use() == 2 * S  # transiently exceeded
        assert "shared" in cache_b._cached_models

        proceed.set()
        holder.join(timeout=10)
        assert not holder.is_alive()

        assert "shared" not in cache_b._cached_models
        assert budget.total_in_use() == S
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_reconcile_clear_does_not_wipe_concurrent_request(mock_logger):
    """The satisfied-path clear() in _reconcile_budget_if_pending races a concurrent requester:
    a peer counts its admission (driving the budget negative) and sets the flag just before the
    clear lands, then its own inline attempt observes the just-wiped flag and returns. The
    reconciler must detect the wiped request - the budget is negative again after its clear -
    restore the flag, and keep reconciling (JPPhoto review, 2026-07-27)."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_b.put("evictable", DummyModule())
        _use_and_release(cache_b, "evictable")
        assert budget.total_in_use() == S  # under the 1.4*S cap

        fired = [False]

        class RacingEvent(threading.Event):
            """On the first clear(): a peer admission lands and sets the flag - which this
            clear then wipes. That is exactly the interleaving under test."""

            def clear(self) -> None:
                if not fired[0]:
                    fired[0] = True
                    budget.add_non_shared(S)  # the peer's admission, counted pre-set...
                    self.set()  # ...and its request flag, set post-admission
                super().clear()

        cache_b._budget_reconcile_pending = RacingEvent()
        cache_b._budget_reconcile_pending.set()  # a previously recorded, now-satisfied request

        # A lock release runs the reconcile hook: it sees the budget satisfied and clears the
        # flag - colliding with the racing request. (The requester's inline attempt is emulated
        # by the no-op it becomes once it observes the wiped flag.)
        cache_b._reconcile_budget_if_pending()

        assert "evictable" not in cache_b._cached_models
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_b.shutdown()


def test_reconcile_post_eviction_clear_does_not_wipe_concurrent_request(mock_logger):
    """The same set-versus-clear race, entered through the eviction path: the reconciler
    satisfies the budget by evicting and then retires the flag, colliding with a concurrent
    admission's freshly set request (JPPhoto review, 2026-07-27)."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 2.5), shared_store=store)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_b.put("evictable_1", DummyModule())
        _use_and_release(cache_b, "evictable_1")
        cache_b.put("evictable_2", DummyModule())
        _use_and_release(cache_b, "evictable_2")
        assert budget.total_in_use() == 2 * S

        fired = [False]

        class RacingEvent(threading.Event):
            def clear(self) -> None:
                if not fired[0]:
                    fired[0] = True
                    budget.add_non_shared(S)
                    self.set()
                super().clear()

        cache_b._budget_reconcile_pending = RacingEvent()

        # A peer admission overshoots (2*S resident + S non-shared > 2.5*S cap) and requests a
        # reconcile. Evicting evictable_1 satisfies the budget; the post-eviction clear then
        # collides with a second concurrent admission's request (the RacingEvent).
        budget.add_non_shared(S)
        cache_b.request_budget_reconcile()

        assert "evictable_1" not in cache_b._cached_models
        assert "evictable_2" not in cache_b._cached_models
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_b.shutdown()


def test_admitting_cache_reconciles_its_own_overshoot_after_unlock(mock_logger):
    """When the overshoot is held by the ADMITTING cache's own locked entry and its peers have
    nothing to evict, the admitting cache itself must carry the pending request: the unlock that
    eventually frees the entry reconciles the budget. With peer-only requests, the unlock hook
    runs with the flag unset and the budget stays exceeded indefinitely (JPPhoto review,
    2026-07-27)."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)  # stays empty: peers have nothing to evict
    try:
        cache_a.put("locked_model", DummyModule())
        record = cache_a.get("locked_model")
        cache_a.lock(record, None)  # in use on this device (CPU execution -> no VRAM move)

        cache_a.put("new", DummyModule())
        # The locked entry cannot be evicted and b holds nothing: transiently exceeded.
        assert budget.total_in_use() == 2 * S

        cache_a.unlock(record)
        # unlock()'s release hook processes this cache's own pending request - no peer action,
        # no further model load.
        assert "locked_model" not in cache_a._cached_models
        assert "new" in cache_a._cached_models
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_pending_reconcile_cannot_evict_just_admitted_model_before_first_use(mock_logger):
    """A reconcile request pending while put() runs (a peer's request that found this cache
    busy) is processed by put()'s own release hook - before the loader can call get(). The hook
    must never evict the model that was just admitted: the loader retrieves it via get()
    immediately after put() returns (load_default.py), and evicting it first would break the
    in-flight load with an IndexError. The post-admission grace (CacheRecord.awaiting_first_use)
    shields it until it is locked for use."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("locked_model", DummyModule())
        record = cache_a.get("locked_model")
        cache_a.lock(record, None)

        # A peer's reconcile request arrived while this cache was busy: the flag is pending
        # when put() runs.
        cache_a._budget_reconcile_pending.set()

        # Overshoots the budget with "new" as the only unlocked entry. put()'s release hook
        # processes the pending request before put() returns - it must skip the just-admitted
        # model.
        cache_a.put("new", DummyModule())
        assert "new" in cache_a._cached_models
        new_record = cache_a.get("new")  # the loader's immediate retrieval must succeed
        assert new_record.key == "new"
        # The in-use model was never touched.
        assert "locked_model" in cache_a._cached_models
    finally:
        cache_a.shutdown()


def test_pending_reconcile_cannot_evict_model_between_get_and_lock(mock_logger):
    """The admission grace must survive get(): get() is synchronized, so its own lock-release
    hook can run a pending reconcile before returning to the caller - if the grace ended inside
    get(), the hook would evict the very record the call just selected, detaching a live model
    from the cache and its RAM accounting and forcing a reload on the next request. The record
    must stay cached from put() through get() and the subsequent lock() (JPPhoto review,
    2026-07-27)."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("locked_model", DummyModule())
        record = cache_a.get("locked_model")
        cache_a.lock(record, None)

        # A peer's reconcile request stays pending throughout the load (the locked model keeps
        # the budget exceeded, so no hook can retire it).
        cache_a._budget_reconcile_pending.set()

        cache_a.put("new", DummyModule())  # budget exceeded; "new" is the only unlocked entry
        new_record = cache_a.get("new")
        # get()'s own release hook ran the pending reconcile - it must not have evicted the
        # record it just returned.
        assert "new" in cache_a._cached_models
        cache_a.lock(new_record, None)
        assert "new" in cache_a._cached_models  # still cached once locked for inference
        cache_a.unlock(new_record)
        # After use the grace is gone: the still-pending request may now evict it normally.
        assert "new" not in cache_a._cached_models
    finally:
        cache_a.shutdown()


def test_prefetched_record_without_get_is_evictable_by_reconcile(mock_logger):
    """StableDiffusionLoader._load_from_singlefile() proactively put()s the pipeline submodels
    it was not asked for; nothing ever get()s or lock()s them. Such prefetch admissions must not
    receive the post-admission grace: with it, budget reconciles would skip the records
    indefinitely and an idle cache could keep the shared budget exceeded forever (JPPhoto
    review, 2026-07-27)."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        # A put()-only preload, exactly as the single-file pipeline loader admits the submodels
        # that were not requested.
        cache_b.put("prefetched_submodel", DummyModule(), prefetch=True)
        assert budget.total_in_use() == S

        # A peer's admission overshoots the budget and requests a reconcile here.
        budget.add_non_shared(S)
        cache_b.request_budget_reconcile()

        assert "prefetched_submodel" not in cache_b._cached_models
        assert store.refcount("prefetched_submodel") == 0
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_b.shutdown()


def test_next_admission_sweeps_stale_grace_from_prior_load(mock_logger):
    """A graced record whose loader never came back for it (the load errored between put() and
    get(), or the LoadedModel was dropped before lock()) must not keep its shield forever: cold
    loads are serialized, so the next admission on the same cache clears stale grace flags,
    making the orphan evictable by the still-pending reconcile."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 2.5), shared_store=store)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_b.put("orphan", DummyModule())  # graced; its load died before get()
        cache_b.put("next", DummyModule())  # the next admission sweeps the stale flag
        _use_and_release(cache_b, "next")

        # A peer's overshoot: with the orphan's grace swept, the reconcile can evict it.
        budget.add_non_shared(int(S * 2))
        cache_b.request_budget_reconcile()

        assert "orphan" not in cache_b._cached_models
    finally:
        cache_b.shutdown()


def test_abandoned_loaded_model_releases_first_use_grace(mock_logger):
    """A LoadedModel dropped before its first lock must release the admission grace immediately.
    Otherwise an idle cache can shield the abandoned record from a peer's budget reconcile
    indefinitely."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("abandoned", DummyModule())
        loaded_model = LoadedModelWithoutConfig(cache_record=cache_a.get("abandoned"), cache=cache_a)

        # The live wrapper keeps the record protected while a peer admission exceeds the budget.
        cache_b.put("peer", DummyModule())
        assert "abandoned" in cache_a._cached_models
        assert budget.total_in_use() == 2 * S

        # Dropping the never-locked wrapper is the only subsequent cache-A lifecycle event. The
        # release is handed to a background thread (the finalizer must not do locking work on the
        # collecting thread - see ModelCache.release_first_use_grace), so poll for the outcome.
        del loaded_model
        gc.collect()

        assert _wait_until(lambda: "abandoned" not in cache_a._cached_models)
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_deferred_worker_start_failure_does_not_fail_the_admission(mock_logger, monkeypatch):
    """Thread exhaustion must degrade deferred work, not take the model load down with it.

    put() runs under MODEL_LOAD_LOCK's write lock while completing a load, so a RuntimeError from
    Thread.start() (RLIMIT_NPROC, a container's pids.max) escaping it would fail the generation.
    Deferred work is only an optimization, and the next admission retries the start.
    """
    store = SharedCpuWeightsStore()
    # Room for both admissions, so the second does not evict the first and the stale-flag sweep
    # below is actually observable.
    budget = RamBudget(max_bytes=int(S * 4), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    real_thread_start = threading.Thread.start
    failed_once = False

    def fail_first_worker_start(thread: threading.Thread) -> None:
        nonlocal failed_once
        # Identify the worker by name: _ensure_deferred_worker only publishes the thread to
        # cache._deferred_work_thread once start() has succeeded, so identity is unusable here.
        if thread.name == "model-cache-deferred-work" and not failed_once:
            failed_once = True
            raise RuntimeError("forced thread start failure")
        real_thread_start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_first_worker_start)
    try:
        cache.put("model", DummyModule())

        assert failed_once, "the worker start was never attempted"
        assert "model" in cache._cached_models
        assert budget.total_in_use() == S
        assert cache._deferred_work_thread is None
        # PrefixedLoggerAdapter forwards through Logger.log, so assert on the level, not .warning.
        assert any(call.args and call.args[0] == logging.WARNING for call in mock_logger.log.call_args_list)

        # With no worker, dispatch is dropped rather than queued into a void.
        cache._dispatch_deferred(model_cache_module._DEFERRED_RECONCILE)
        assert cache._deferred_work_queue.qsize() == 0

        # The next admission retries the start and clears the stale grace flag itself.
        cache.put("model2", DummyModule())
        assert cache._deferred_work_thread is not None and cache._deferred_work_thread.is_alive()
        assert not cache._cached_models["model"].awaiting_first_use
    finally:
        cache.shutdown()


def test_deferred_worker_survives_shutdown_and_exits_on_collection(mock_logger):
    """shutdown() must NOT stop the deferred worker: a record the shutdown sweep retained because
    a live LoadedModel wrapper had not locked it yet has no future unlock() if that wrapper is
    simply dropped - the wrapper's abandonment release is carried by the shutdown cleanup worker.
    Both workers exit when the cache itself is collected (via their finalizers), not before."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    cache.put("model", DummyModule())
    loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("model"), cache=cache)

    cache.shutdown()
    worker = cache._deferred_work_thread
    shutdown_worker = cache._shutdown_deferred_work_thread
    assert worker is not None
    # join() with a timeout rather than a bare is_alive() check: a worker that shutdown() told to
    # stop may not have consumed the sentinel yet, and a racy alive-reading would pass anyway.
    worker.join(timeout=2)
    assert worker.is_alive(), "shutdown() stopped the deferred worker"
    assert shutdown_worker is not None and shutdown_worker.is_alive()

    del loaded_model

    cache_ref = weakref.ref(cache)
    del cache
    assert _wait_until(lambda: (gc.collect(), cache_ref() is None)[1]), "the cache was not collected"
    worker.join(timeout=10)
    assert not worker.is_alive(), "the worker outlived its collected cache"
    shutdown_worker.join(timeout=10)
    assert not shutdown_worker.is_alive(), "the shutdown worker outlived its collected cache"


@pytest.mark.parametrize("finalizer_order", ["before_cache_release", "after_cache_release"])
def test_grace_release_from_finalizer_never_blocks_and_still_reconciles(mock_logger, finalizer_order):
    """The finalizer's one-shot release must neither block nor be lost.

    Exercise both relevant orders: the finalizer runs while another cache operation owns the
    lock, or after that operation has released the lock and checked for pending reconciliation.
    Neither order gets another cache operation to rescue a lost wakeup, so the deferred worker
    is the only thing that can carry the release through.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    holding = threading.Event()
    release = threading.Event()
    finalized = threading.Event()

    def hold_cache_lock() -> None:
        with cache_a._lock:
            holding.set()
            assert release.wait(timeout=10)
        cache_a._reconcile_budget_if_pending()

    def finalize_wrapper() -> None:
        nonlocal loaded_model
        loaded_model = None
        gc.collect()
        finalized.set()

    holder = threading.Thread(target=hold_cache_lock)
    finalizer = threading.Thread(target=finalize_wrapper)
    try:
        cache_a.put("abandoned", DummyModule())
        loaded_model = LoadedModelWithoutConfig(cache_record=cache_a.get("abandoned"), cache=cache_a)
        cache_b.put("peer", DummyModule())
        assert cache_a._budget_reconcile_pending.is_set()
        assert budget.total_in_use() == 2 * S

        holder.start()
        assert holding.wait(timeout=10)

        if finalizer_order == "before_cache_release":
            finalizer.start()
            assert finalized.wait(timeout=10), "grace finalizer deadlocked while cache lock was held"
            finalizer.join(timeout=10)
            release.set()
            holder.join(timeout=10)
        else:
            release.set()
            holder.join(timeout=10)
            finalizer.start()
            assert finalized.wait(timeout=10), "grace finalizer deadlocked after cache lock was released"
            finalizer.join(timeout=10)

        assert not holder.is_alive()
        assert not finalizer.is_alive()
        assert _wait_until(lambda: "abandoned" not in cache_a._cached_models, timeout=2)
        assert budget.total_in_use() == S
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        release.set()
        holder.join(timeout=10)
        if finalizer.ident is not None:
            finalizer.join(timeout=10)
        cache_a.shutdown()
        cache_b.shutdown()


class _ReentryReportingLock:
    """Stand-in for a non-reentrant `threading.Lock` that reports same-thread re-acquisition
    instead of deadlocking on it, so a lock-order violation fails the test rather than hanging it.
    """

    def __init__(self, violations: list[str]) -> None:
        self._lock = threading.Lock()
        self._owner: int | None = None
        self._violations = violations

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._owner == threading.get_ident():
            self._violations.append(f"re-acquired on thread {threading.current_thread().name}")
            raise RuntimeError("non-reentrant lock re-acquired by its holding thread")
        acquired = self._lock.acquire(blocking, timeout)
        if acquired:
            self._owner = threading.get_ident()
        return acquired

    def release(self) -> None:
        self._owner = None
        self._lock.release()

    def __enter__(self) -> "_ReentryReportingLock":
        self.acquire()
        return self

    def __exit__(self, *args: object) -> None:
        self.release()


def test_grace_release_does_not_take_cache_lock_on_the_collecting_thread(mock_logger):
    """The grace release runs from a weakref.finalize callback, i.e. at an arbitrary
    garbage-collection point in an arbitrary thread - including one that already holds the
    SharedCpuWeightsStore lock (`acquire()` sums tensor sizes inside its critical section, so a
    generational collection can fire there, and `put()` reaches it via the cached-model wrapper).

    If the callback takes the cache lock, the synchronized release hook reads
    RamBudget.available() -> SharedCpuWeightsStore.total_bytes_in_use(), which needs the store lock
    the collecting thread is already holding. Both store and budget locks are non-reentrant, so the
    thread deadlocks against itself and wedges the process (every other cache then blocks on the
    store lock at its next eviction). Guard: collecting an abandoned wrapper while holding the
    store lock must return promptly, and the release must still happen afterwards.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    # The whole point of this test is WHERE the collection happens, so automatic collection must
    # not pre-empt it: the setup below allocates freely (DummyModule alone is ~70 tracked objects),
    # and a gen-0 pass landing before the collector thread starts would reclaim the cycle on the
    # main thread with no store lock held, making the test pass vacuously - or trip the setup
    # assertions, depending on the ambient allocation count. Disable automatic gc for the setup and
    # let only the explicit collect below reclaim the cycle.
    gc.disable()
    try:
        cache_a.put("abandoned", DummyModule())
        loaded_model = LoadedModelWithoutConfig(cache_record=cache_a.get("abandoned"), cache=cache_a)

        # Trap the wrapper in a reference cycle so only the cyclic collector can reclaim it, which
        # is what an exception traceback does to an errored loader's local - precisely the
        # abandoned case the grace release exists for. This forces the callback to run inside
        # gc.collect() rather than at a refcount-zero decref.
        cycle: dict[str, object] = {"wrapper": loaded_model}
        cycle["self"] = cycle
        del loaded_model, cycle

        # A peer admission drives the shared budget over cap and leaves a reconcile pending on
        # cache A, so the release hook has real work to do.
        cache_b.put("peer", DummyModule())
        assert cache_a._budget_reconcile_pending.is_set()
        assert "abandoned" in cache_a._cached_models
        assert cache_a._cached_models["abandoned"].awaiting_first_use

        # The store's real lock is non-reentrant, so a violation would hang the process (and this
        # test's teardown) rather than fail it. Swap in a lock that reports same-thread
        # re-acquisition instead of blocking on it, so the defect surfaces as a failed assertion.
        violations: list[str] = []
        store._lock = _ReentryReportingLock(violations)

        collected = threading.Event()

        def collect_holding_store_lock() -> None:
            with store._lock:
                gc.collect()
            collected.set()

        collector = threading.Thread(target=collect_holding_store_lock, daemon=True)
        collector.start()
        assert collected.wait(timeout=20), (
            "the grace-release finalizer deadlocked the collecting thread against the shared-store lock"
        )
        collector.join(timeout=5)
        assert violations == [], (
            "the grace-release finalizer re-entered the shared-store lock on the collecting thread "
            f"(would deadlock on the real non-reentrant lock): {violations}"
        )

        # The release itself still has to happen, just off the collecting thread.
        assert _wait_until(lambda: "abandoned" not in cache_a._cached_models)
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        gc.enable()
        cache_a.shutdown()
        cache_b.shutdown()


def test_cached_model_keys_returns_without_waiting_for_reconcile_work(mock_logger, monkeypatch):
    """cached_model_keys() feeds the session queue's dequeue-affinity heuristic and must never
    stall. Its manual-release hook therefore hands a pending budget reconcile to a background
    thread instead of running it inline: reconciliation evicts models and calls gc.collect(),
    which can pause for seconds (JPPhoto review, 2026-07-27). gc.collect() is blocked here to
    prove the lookup does not wait for the reconcile work."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_b = _make_cache(store, budget, mock_logger)
    release_gc = threading.Event()
    try:
        cache_b.put("victim", DummyModule())
        _use_and_release(cache_b, "victim")

        # A peer's admission overshoots the budget; its request found this cache busy, so only
        # the pending flag was left behind.
        budget.add_non_shared(S)
        cache_b._budget_reconcile_pending.set()

        real_collect = memory_manager.gc.collect

        def blocking_collect(*args, **kwargs):
            assert release_gc.wait(timeout=10)
            return real_collect(*args, **kwargs)

        monkeypatch.setattr(memory_manager.gc, "collect", blocking_collect)

        result = []
        lookup = threading.Thread(target=lambda: result.append(cache_b.cached_model_keys()))
        lookup.start()
        lookup.join(timeout=5)
        # The lookup returned even though the reconcile's gc.collect() is still blocked.
        assert not lookup.is_alive()
        assert result

        release_gc.set()
        # The background thread completes the reconcile on its own.
        assert _wait_until(lambda: "victim" not in cache_b._cached_models)
        assert _wait_until(lambda: not cache_b._budget_reconcile_pending.is_set())
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        release_gc.set()
        cache_b.shutdown()


@pytest.mark.parametrize("request_order", ["before_lookup", "while_lookup_holds_lock"])
def test_cached_model_keys_never_blocks_and_still_reconciles(mock_logger, request_order):
    """cached_model_keys() must preserve its nonblocking contract without leaving an idle cache
    permanently over budget: the reconcile it observes at release time is handed to the deferred
    worker rather than run inline or dropped.

    Exercise a request already pending at lookup entry and one racing with the lookup while its
    manually managed lock is held.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_b = _make_cache(store, budget, mock_logger)
    inside = threading.Event()
    proceed = threading.Event()
    results: list[set[str]] = []
    errors: list[BaseException] = []

    class PausingDict(dict):
        paused = False

        def __iter__(self):
            if not PausingDict.paused:
                PausingDict.paused = True
                inside.set()
                assert proceed.wait(timeout=10)
            return super().__iter__()

    def lookup() -> None:
        try:
            results.append(cache_b.cached_model_keys())
        except BaseException as error:
            errors.append(error)

    lookup_thread = threading.Thread(target=lookup)
    try:
        cache_b.put("victim", DummyModule())
        _use_and_release(cache_b, "victim")
        budget.add_non_shared(S)

        if request_order == "before_lookup":
            cache_b._budget_reconcile_pending.set()
            lookup_thread.start()
            lookup_thread.join(timeout=10)
            assert not lookup_thread.is_alive(), "cached_model_keys deadlocked with a pending reconcile"
        else:
            cache_b._cached_models = PausingDict(cache_b._cached_models)
            lookup_thread.start()
            assert inside.wait(timeout=10)
            cache_b.request_budget_reconcile()
            proceed.set()
            lookup_thread.join(timeout=10)
            assert not lookup_thread.is_alive()

        recovered = _wait_until(
            lambda: "victim" not in cache_b._cached_models and not cache_b._budget_reconcile_pending.is_set(),
            timeout=2,
        )
        assert (errors, results, recovered) == ([], [set()], True)
        assert budget.total_in_use() <= budget.max_bytes
    finally:
        proceed.set()
        if lookup_thread.ident is not None:
            lookup_thread.join(timeout=10)
        cache_b.shutdown()


def test_deferred_worker_does_not_pin_the_record_it_just_released(mock_logger):
    """The worker must drop its reference to a processed CacheRecord before blocking again.

    Releasing the grace lets the synchronized release hook evict the record: it leaves
    _cached_models AND its bytes are subtracted from the RamBudget. If the worker's frame still
    referenced it while parked in queue.get(), the budget would report RAM it had not actually
    freed, and the model would stay resident until some unrelated item was queued behind it.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("abandoned", DummyModule())
        record = cache_a.get("abandoned")
        module_ref = weakref.ref(record.cached_model.model)
        record_ref = weakref.ref(record)

        # Push the shared budget over its cap so the release hook actually evicts the record.
        cache_b.put("peer", DummyModule())
        assert cache_a._budget_reconcile_pending.is_set()

        cache_a.release_first_use_grace(record)
        del record

        # Poll the budget rather than reading it the instant the key disappears: _delete_cache_entry
        # pops from _cached_models before it releases the weights, so the two are briefly out of step.
        assert _wait_until(lambda: "abandoned" not in cache_a._cached_models)
        assert _wait_until(lambda: budget.total_in_use() == S)

        # The budget now says those bytes are gone; they must really be gone. No further queue
        # traffic is generated here - that is the point.
        assert _wait_until(lambda: (gc.collect(), record_ref() is None)[1]), "worker pinned the CacheRecord"
        assert module_ref() is None, "evicted model is still resident in RAM"
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_deferred_worker_is_revived_after_an_unexpected_death(mock_logger):
    """A worker lost to an unexpected error must not silently disable deferred work forever.

    Thread objects cannot be restarted and Thread.ident is never cleared, so a liveness check -
    not a "was it ever started" check - is what keeps a later put() able to recover.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger)
    cache_b = _make_cache(store, budget, mock_logger)
    try:
        cache_a.put("first", DummyModule())
        first_worker = cache_a._deferred_work_thread
        assert first_worker is not None and first_worker.is_alive()

        # Kill the worker the way a raising log handler would: the sentinel makes it return.
        cache_a._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        first_worker.join(timeout=10)
        assert not first_worker.is_alive()
        assert first_worker.ident is not None  # so an `ident is None` guard would never recover

        # The dead-worker drop is covered by test_deferred_dispatch_is_dropped_when_no_worker_is_running;
        # keeping it out of this test lets this one fail on the revival defect itself.

        # The next admission revives it, and deferred work flows again.
        _use_and_release(cache_a, "first")
        cache_a.put("second", DummyModule())
        revived = cache_a._deferred_work_thread
        assert revived is not None and revived is not first_worker and revived.is_alive()

        record = cache_a.get("second")
        cache_b.put("peer", DummyModule())
        cache_a.release_first_use_grace(record)
        del record
        assert _wait_until(lambda: "second" not in cache_a._cached_models), "revived worker did no work"
    finally:
        cache_a.shutdown()
        cache_b.shutdown()


def test_deferred_dispatch_is_dropped_when_no_worker_is_running(mock_logger):
    """Only the worker drains the queue, so dispatching without one would grow it without bound.

    cached_model_keys() runs on every dequeue, so an idle-device cache that never admitted a model
    (and therefore has no worker and nothing to evict) would otherwise accumulate one queued
    reconcile per dequeue for the life of the process.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 1.4), shared_store=store)
    idle_cache = _make_cache(store, budget, mock_logger)
    busy_cache = _make_cache(store, budget, mock_logger)
    try:
        # Peer RAM keeps the shared budget exceeded, so the request cannot retire itself.
        busy_cache.put("peer", DummyModule())
        _use_and_release(busy_cache, "peer")
        budget.add_non_shared(S)
        idle_cache._budget_reconcile_pending.set()
        assert budget.available() < 0
        assert idle_cache._deferred_work_thread is None

        for _ in range(200):
            assert idle_cache.cached_model_keys() == set()
        assert idle_cache._deferred_work_queue.qsize() == 0

        # The same must hold for a cache whose worker has died (shutdown() no longer stops the
        # worker, so simulate a death the way a raising log handler would cause one).
        busy_cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert busy_cache._deferred_work_thread is not None
        busy_cache._deferred_work_thread.join(timeout=10)
        assert not busy_cache._deferred_work_thread.is_alive()
        # The request must be pending, or cached_model_keys' release hook short-circuits before it
        # ever reaches the dispatch guard and the loop below proves nothing.
        busy_cache._budget_reconcile_pending.set()
        depth = busy_cache._deferred_work_queue.qsize()
        for _ in range(200):
            busy_cache.cached_model_keys()
        assert busy_cache._deferred_work_queue.qsize() == depth
    finally:
        idle_cache.shutdown()
        busy_cache.shutdown()


def test_post_shutdown_activity_does_not_arm_a_keep_alive_timer(mock_logger):
    """shutdown() is idempotent, so nothing after it may arm a timer a later shutdown won't cancel."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 4), shared_store=store)
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=mock_logger,
        shared_cpu_weights=store,
        ram_budget=budget,
        keep_alive_minutes=60,
    )
    try:
        cache.put("model", DummyModule())
        assert cache._timeout_timer is not None

        cache.shutdown()
        assert cache._timeout_timer is None

        cache.put("after", DummyModule())
        assert cache._timeout_timer is None, "a shut-down cache re-armed its keep-alive timer"
    finally:
        if cache._timeout_timer is not None:
            cache._timeout_timer.cancel()


def test_dropped_cache_is_collectable_and_its_worker_exits(mock_logger):
    """A ModelCache released without shutdown() must not be kept alive by its own worker thread.

    A running thread is reachable from threading._active and keeps its target alive, so a worker
    holding a bound method would pin the cache - and every model in it - in RAM for the life of the
    process. The worker takes a weakref and a finalizer wakes it when the cache goes away.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 8), shared_store=store)

    def workers() -> set[threading.Thread]:
        return {t for t in threading.enumerate() if t.name == "model-cache-deferred-work"}

    # Identity, not a count: a worker from an earlier test in this process may still be winding
    # down, and one starting as another exits leaves the count unchanged. Threads also start
    # asynchronously, so the set is converged on rather than sampled at one instant.
    before = workers()
    cache = _make_cache(store, budget, mock_logger)
    module = DummyModule()
    cache.put("model", module)
    assert _wait_until(lambda: workers() - before), "the cache never started its worker"

    cache_ref = weakref.ref(cache)
    module_ref = weakref.ref(module)
    del cache, module
    gc.collect()

    assert cache_ref() is None, "the worker thread kept the ModelCache alive"
    assert module_ref() is None, "the dropped cache's model is still resident in RAM"
    # The finalizer wakes the parked worker so it exits rather than leaking a thread per cache.
    assert _wait_until(lambda: not workers() - before), "the worker thread outlived its cache"


def test_dropped_non_shared_cache_releases_only_its_budget_charge(mock_logger):
    """Collecting a cache must remove only its non-shared bytes from the surviving global budget."""
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 8), shared_store=store)
    cache_a = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    cache_b = _make_cache(store, budget, mock_logger, keep_ram_copy=False)
    cache_a.put("model-a", DummyModule())
    cache_bytes = budget.total_in_use()
    cache_b.put("model-b", DummyModule())
    budget.add_non_shared(S)
    assert budget.total_in_use() == cache_bytes * 2 + S

    cache_a_ref = weakref.ref(cache_a)
    del cache_a

    assert _wait_until(lambda: (gc.collect(), cache_a_ref() is None)[1]), "the cache was not collected"
    assert budget.total_in_use() == cache_bytes + S

    cache_b_ref = weakref.ref(cache_b)
    del cache_b

    assert _wait_until(lambda: (gc.collect(), cache_b_ref() is None)[1]), "the cache was not collected"
    assert budget.total_in_use() == S


def test_admission_without_a_worker_gets_no_first_use_grace_or_holds(mock_logger, monkeypatch):
    """A record must never be shielded from eviction with nothing left able to unshield it.

    put() (and register_first_use_hold) first try to revive a dead worker, so the no-worker state
    only persists when the thread cannot be started at all (RLIMIT_NPROC, a container's pids.max).
    Granting the grace - or arming a wrapper hold - there would leave the record permanently
    invisible to the asynchronous eviction paths while its bytes stayed charged to the shared
    budget, because the releases both travel through the worker.
    """
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=int(S * 8), shared_store=store)
    cache = _make_cache(store, budget, mock_logger)
    real_thread_start = threading.Thread.start

    def fail_worker_start(thread: threading.Thread) -> None:
        if thread.name == "model-cache-deferred-work":
            raise RuntimeError("forced thread start failure")
        real_thread_start(thread)

    try:
        cache.put("normal", DummyModule())
        assert cache._cached_models["normal"].awaiting_first_use, "a healthy admission keeps its grace"
        _use_and_release(cache, "normal")

        # Kill the worker, then fail every restart so the cache truly has none.
        cache._deferred_work_queue.put(model_cache_module._DEFERRED_STOP)
        assert cache._deferred_work_thread is not None
        cache._deferred_work_thread.join(timeout=10)
        monkeypatch.setattr(threading.Thread, "start", fail_worker_start)

        cache.put("late", DummyModule())
        record = cache._cached_models["late"]
        assert not record.awaiting_first_use, "admitted with a grace no worker can ever release"

        # A wrapper constructed now must not arm a hold (its finalizer's release would be
        # dropped), and must therefore not register the finalizer either.
        loaded_model = LoadedModelWithoutConfig(cache_record=cache.get("late"), cache=cache)
        assert record.first_use_holds == 0, "armed a hold no worker can ever release"
        assert loaded_model._first_use_finalizer is None

        # A retrieval that asks for a claim gets one that owns the window but carries no hold:
        # there is nothing to carry a hold's release, and a hold-less claim shields nothing.
        record_again, claim = cache.get_with_first_use_claim("late")
        assert record_again is record
        assert claim is not None and claim._hold_epoch is None
        assert record.first_use_holds == 0
        assert not record.in_first_use_window

        # Being unshielded, the record is reachable by the synchronous eviction path.
        cache._delete_cache_entry(record)
        assert "late" not in cache._cached_models
    finally:
        monkeypatch.undo()
        cache.shutdown()
