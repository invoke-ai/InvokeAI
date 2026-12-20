"""Pool registry and shared host limiter lifetime regressions."""

import gc
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import WeakValueDictionary, ref

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(pool, "_POOLS", {})
    monkeypatch.setattr(pool, "_SLOT_LOCKS", WeakValueDictionary())
    queue = SimpleNamespace(_remote_worker_stopping=False)
    services = SimpleNamespace(session_queue=queue, logger=Mock())
    instance = pool._RemoteWorkerPool(services, "default", "alice")
    key = (id(queue), "default", "alice")
    pool._POOLS[key] = instance
    return services, instance, key


def test_empty_pool_is_reclaimed_without_affecting_other_pool(registry):
    services, instance, key = registry
    other = pool._RemoteWorkerPool(services, "default", "bob")
    other_key = (key[0], "default", "bob")
    pool._POOLS[other_key] = other
    pool._reclaim_idle_pool(instance)
    assert pool._POOLS == {other_key: other}


def test_active_or_reserved_pool_is_not_reclaimed(registry):
    _, instance, key = registry
    instance._starting = 1
    pool._reclaim_idle_pool(instance)
    assert pool._POOLS[key] is instance
    instance._starting = 0
    instance._active_item_ids.add(10)
    pool._reclaim_idle_pool(instance)
    assert pool._POOLS[key] is instance
    instance._active_item_ids.clear()
    thread = Mock()
    thread.is_alive.return_value = True
    instance._lanes[("worker", 0)] = thread
    pool._reclaim_idle_pool(instance)
    assert pool._POOLS[key] is instance
    thread.is_alive.return_value = False
    pool._reclaim_idle_pool(instance)
    assert key not in pool._POOLS


def test_reclaim_cannot_remove_replacement_pool(registry):
    services, instance, key = registry
    replacement = pool._RemoteWorkerPool(services, "default", "alice")
    pool._POOLS[key] = replacement
    pool._reclaim_idle_pool(instance)
    assert pool._POOLS[key] is replacement


def test_startup_reservation_survives_concurrent_reclaim(registry, monkeypatch):
    services, instance, key = registry
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    item = SimpleNamespace(queue_id="default", user_id="alice")
    services.session_queue.get_queue_item = Mock(return_value=item)
    monkeypatch.setattr(
        pool, "_settings_for_queue_item", lambda _: SimpleNamespace(mode="Distributed", workers=(worker,))
    )
    entered = threading.Event()
    release = threading.Event()
    result = []

    def ensure(_workers):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(instance, "ensure_workers", ensure)
    thread = threading.Thread(target=lambda: result.append(pool.ensure_remote_worker_pool(services, 1)))
    thread.start()
    try:
        assert entered.wait(5)
        pool._reclaim_idle_pool(instance)
        assert pool._POOLS[key] is instance
        assert instance._starting == 1
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert result == [True]
    assert instance._starting == 0
    assert key not in pool._POOLS


def test_failed_startup_releases_pool_reservation(registry, monkeypatch):
    services, instance, key = registry
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    services.session_queue.get_queue_item = Mock(return_value=SimpleNamespace(queue_id="default", user_id="alice"))
    monkeypatch.setattr(
        pool, "_settings_for_queue_item", lambda _: SimpleNamespace(mode="Distributed", workers=(worker,))
    )
    monkeypatch.setattr(instance, "ensure_workers", Mock(side_effect=RuntimeError("startup failed")))
    with pytest.raises(RuntimeError, match="startup failed"):
        pool.ensure_remote_worker_pool(services, 1)
    assert not instance._starting
    assert key not in pool._POOLS


def test_registered_lane_exit_reclaims_pool(registry, monkeypatch):
    _, instance, key = registry
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    lane_key = (pool._worker_key(worker.url), 0)
    instance._lanes[lane_key] = threading.current_thread()
    monkeypatch.setattr(instance, "_run_lane", Mock())
    instance._run_registered_lane(worker, lane_key)
    assert key not in pool._POOLS


def test_host_limiter_survives_other_pool_retirement(registry, monkeypatch):
    services, first, _ = registry
    second = pool._RemoteWorkerPool(services, "default", "bob")
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    key = pool._worker_key(worker.url)

    class FakeThread:
        def __init__(self, **kwargs):
            self.started = False

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

    monkeypatch.setattr(pool.threading, "Thread", FakeThread)
    monkeypatch.setattr(pool, "_configured_remote_capacity", lambda *_: 2)
    first.ensure_workers((worker,))
    second.ensure_workers((worker,))
    slots = first._host_slots[key]
    assert slots is second._host_slots[key]
    assert slots.acquire(blocking=False)
    assert slots.acquire(blocking=False)
    for lane_key, thread in tuple(first._lanes.items()):
        first._forget_lane_locked(lane_key, thread)
    assert not first._host_slots
    assert pool._slot_lock(worker) is slots
    assert not pool._slot_lock(worker).acquire(blocking=False)
    slots.release()
    slots.release()
    weak = ref(slots)
    del slots
    for lane_key, thread in tuple(second._lanes.items()):
        second._forget_lane_locked(lane_key, thread)
    gc.collect()
    assert weak() is None
    assert key not in pool._SLOT_LOCKS


def test_host_registry_reclaims_unreferenced_destination(registry):
    worker = pool.WorkerSpec("http://unused.test", "Unused", 1)
    slots = pool._slot_lock(worker)
    weak = ref(slots)
    del slots
    gc.collect()
    assert weak() is None
    assert not pool._SLOT_LOCKS


@pytest.mark.parametrize("cancel_before_start", [False, True])
def test_deferred_worker_retains_permanent_failure_history(registry, monkeypatch, cancel_before_start):
    services, instance, key = registry

    first = pool.WorkerSpec("http://worker.test", "Worker A", 1)
    second = pool.WorkerSpec("http://other-worker.test", "Worker B", 2)

    item = SimpleNamespace(
        item_id=321,
        queue_id="default",
        user_id="alice",
        status="waiting",
    )

    services.session_queue.get_queue_item = Mock(return_value=item)

    settings = pool.PoolSettings(
        mode="Remote Only",
        workers=(first, second),
        result_destination="gallery",
        local_gallery_board_id="",
        keep_remote_copies=False,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=7200,
        poll_interval_seconds=0.25,
        timeout_seconds=60,
    )

    monkeypatch.setattr(pool, "_settings_for_queue_item", lambda _: settings)

    instance._permanent_failures[item.item_id] = {pool._worker_key(first.url)}

    # The first worker has retired before the deferred
    # second worker can start.
    assert not instance._lanes
    assert not instance._active_item_ids

    state = pool._PoolScheduler()
    request = (item.item_id, pool._worker_key(second.url))
    state.pending[request] = None

    monkeypatch.setattr(pool, "_SCHEDULERS", {key[0]: state})

    pool._reclaim_idle_pool(instance)

    observed = []

    def ensure_workers(self, workers):
        assert workers == (second,)
        observed.append(set(self._permanent_failures.get(item.item_id, set())))

    monkeypatch.setattr(pool._RemoteWorkerPool, "ensure_workers", ensure_workers)

    if cancel_before_start:
        item.status = "canceled"

    pool._run_pool_scheduler(services, state)

    expected = [] if cancel_before_start else [{pool._worker_key(first.url)}]

    assert observed == expected
    assert key not in pool._POOLS
    assert key[0] not in pool._SCHEDULERS
