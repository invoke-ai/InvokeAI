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
    services = SimpleNamespace(
        session_queue=queue, logger=Mock(), configuration=SimpleNamespace(multiuser=False, remote_workers_enabled=True)
    )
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
    item = SimpleNamespace(item_id=1, queue_id="default", user_id="alice", status="pending")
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
    services.session_queue.get_queue_item = Mock(
        return_value=SimpleNamespace(item_id=1, queue_id="default", user_id="alice", status="pending")
    )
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


def test_retiring_lane_preserves_retry_turn_until_wakeup_publication(registry, monkeypatch):
    services, instance, key = registry
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    worker_key = pool._worker_key(worker.url)
    lane_key = (worker_key, 0)
    instance._retry_turns[1] = 2
    state = pool._PoolScheduler()
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    deregistered, publish = threading.Event(), threading.Event()
    monkeypatch.setattr(instance, "_pending_worker_ids", lambda *_: [2])

    def defer(item_ids, _services, destination):
        assert item_ids == [2] and destination == worker_key
        deregistered.set()
        assert publish.wait(5)
        with pool._POOL_LOCK:
            state.pending[(2, worker_key)] = None
            pool._SCHEDULERS[key[0]] = state

    monkeypatch.setattr(pool, "_defer_worker_lanes", defer)
    monkeypatch.setattr(instance, "_run_lane", lambda worker: instance._yield_registered_lane(worker, set()))
    thread = threading.Thread(target=instance._run_registered_lane, args=(worker, lane_key))
    instance._lanes[lane_key] = thread
    thread.start()
    try:
        assert deregistered.wait(5)
        assert not instance._lanes
        assert key[0] not in pool._SCHEDULERS
        pool._reclaim_idle_pool(instance)
        assert pool._POOLS[key] is instance
    finally:
        publish.set()
        thread.join(5)
    assert not thread.is_alive()
    assert instance._starting == 0
    assert pool._POOLS[key] is instance
    assert instance._retry_turns == {1: 2}
    assert state.pending == {(2, worker_key): None}
    pool._SCHEDULERS.pop(key[0])
    pool._reclaim_idle_pool(instance)
    assert key not in pool._POOLS


def test_supervisor_reclaims_canceled_turn_history_while_other_wakeups_continue(registry, monkeypatch):
    services, instance, key = registry
    instance._retry_turns[1] = 2
    clock = [100.0]
    roots = {1: 0}
    services.session_queue.get_root_queue_item_priorities = Mock(side_effect=lambda *_: dict(roots))
    state = pool._PoolScheduler()
    state.pending.update({2: None, 3: None, 4: None})
    monkeypatch.setattr(pool, "_SCHEDULERS", {key[0]: state})
    monkeypatch.setattr(pool.time, "monotonic", lambda: clock[0])
    seen = []

    def schedule(_services, request):
        seen.append(request)
        if request == 2:
            assert pool._POOLS[key] is instance
        elif request == 3:
            assert pool._POOLS[key] is instance
            assert instance._retry_turns == {1: 2}
            roots.clear()  # The previously attempted root was canceled.
        else:
            # The scheduler is still running, not just its retirement cleanup.
            assert pool._SCHEDULERS[key[0]] is state
            assert key not in pool._POOLS
        clock[0] += 6.0

    monkeypatch.setattr(pool, "_schedule_item", schedule)
    pool._run_pool_scheduler(services, state)
    assert seen == [2, 3, 4]
    assert not instance._retry_turns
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


@pytest.mark.parametrize("already_scheduled", [False, True])
def test_distributed_helper_returns_while_capacity_probe_is_blocked(registry, monkeypatch, already_scheduled):
    from invokeai.app.invocations.remote_worker.remote_nodes import AAARemoteWorkerDispatchInvocation

    services, instance, key = registry
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    item = SimpleNamespace(item_id=1, queue_id="default", user_id="alice", status="in_progress")
    services.session_queue.get_queue_item = Mock(return_value=item)
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_LANE_THREAD_BUDGET", pool._LaneThreadBudget())
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 1)
    monkeypatch.setattr(
        pool, "_settings_for_queue_item", lambda _: SimpleNamespace(mode="Distributed", workers=(worker,))
    )
    entered, release, local_advanced = threading.Event(), threading.Event(), threading.Event()
    lane = Mock()
    monkeypatch.setattr(instance, "_run_lane", lane)
    probe_threads = []

    def probe(*_args):
        probe_threads.append(threading.current_thread())
        entered.set()
        if not release.wait(10):
            raise RuntimeError("test did not release capacity probe")
        return 1

    monkeypatch.setattr(pool, "_configured_remote_capacity", probe)
    invocation = AAARemoteWorkerDispatchInvocation(id="dispatch", dispatch_mode="Distributed", remote_url=worker.url)
    context = SimpleNamespace(_services=services, _data=SimpleNamespace(queue_item=item))
    results = []

    def local_render():
        results.append(invocation.invoke(context).started)
        local_advanced.set()

    local = threading.Thread(target=local_render, daemon=True)
    scheduler = None
    stopper = threading.Thread(target=pool.stop_remote_worker_pools, args=(services,), daemon=True)
    try:
        if already_scheduled:
            assert pool.schedule_remote_worker_pools([1], services)
            assert entered.wait(5)
        local.start()
        assert entered.wait(5)
        assert local_advanced.wait(5), "Local generation must not wait for the remote capacity probe"
        assert results == [True]
        with pool._POOL_LOCK:
            scheduler = pool._SCHEDULERS[key[0]].thread
        assert probe_threads == [scheduler]
        assert instance._guard.acquire(blocking=False), "Capacity probe must not hold the lane registry lock"
        instance._guard.release()
        # Shutdown before the probe finishes: the stale response must not start a lane.
        stopper.start()
        assert instance._stop_event.wait(5)
    finally:
        release.set()
        if local.ident is not None:
            local.join(5)
        if stopper.ident is None:
            pool.stop_remote_worker_pools(services)
        else:
            stopper.join(5)
    assert not local.is_alive() and not stopper.is_alive()
    assert scheduler is not None and not scheduler.is_alive()
    assert not instance._starting_workers
    lane.assert_not_called()
    assert not pool._POOLS and not pool._SCHEDULERS


def test_concurrent_startup_defers_duplicate_probe_without_holding_registry_lock(registry, monkeypatch):
    _, instance, _ = registry
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    monkeypatch.setattr(pool, "_LANE_THREAD_BUDGET", pool._LaneThreadBudget())
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 1)
    entered, release, deferred = threading.Event(), threading.Event(), threading.Event()

    def blocked_probe(*_args):
        entered.set()
        if not release.wait(10):
            raise RuntimeError("test did not release capacity probe")
        return 1

    probe = Mock(side_effect=blocked_probe)
    monkeypatch.setattr(pool, "_configured_remote_capacity", probe)
    monkeypatch.setattr(instance, "_defer_pending_worker", lambda _: deferred.set())
    first = threading.Thread(target=instance.ensure_workers, args=((worker,),), daemon=True)
    second = threading.Thread(target=instance.ensure_workers, args=((worker,),), daemon=True)
    first.start()
    try:
        assert entered.wait(5)
        second.start()
        assert deferred.wait(5), "A duplicate wakeup must defer instead of blocking on the probe"
        assert probe.call_count == 1
        instance._stop_event.set()
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert not instance._starting_workers and not instance._lanes
    assert not instance._capacity_cache


@pytest.mark.parametrize("status", ["completed", "failed", "canceled"])
def test_delayed_helper_wakeup_does_not_probe_settled_item(registry, monkeypatch, status):
    services, _, _ = registry
    services.session_queue.get_queue_item = Mock(return_value=SimpleNamespace(status=status))
    read_settings = Mock()
    monkeypatch.setattr(pool, "_settings_for_queue_item", read_settings)
    assert not pool.ensure_remote_worker_pool(services, 1)
    read_settings.assert_not_called()


def test_worker_lane_start_failure_retries_eligible_work(registry, monkeypatch):
    services, _, key = registry
    worker = pool.WorkerSpec("http://worker.test", "Worker", 1)
    item = SimpleNamespace(item_id=1, queue_id="default", user_id="alice", status="pending")
    services.session_queue.get_queue_item = Mock(return_value=item)
    services.session_queue.get_root_queue_item_priorities = Mock(return_value={1: 0})
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_LANE_THREAD_BUDGET", pool._LaneThreadBudget())
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 1)
    monkeypatch.setattr(pool, "_configured_remote_capacity", lambda *_: 1)
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0)
    settings = pool.PoolSettings(
        mode="Distributed",
        workers=(worker,),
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
    original_start = threading.Thread.start
    lane_starts = 0
    ran = threading.Event()
    schedulers = []

    def start(thread):
        nonlocal lane_starts
        if thread.name == "invokeai-remote-pool-start":
            schedulers.append(thread)
        else:
            lane_starts += 1
            if lane_starts == 1:
                raise RuntimeError("temporary lane start failure")
        original_start(thread)

    def run_lane(_self, _worker):
        item.status = "completed"
        ran.set()

    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(pool._RemoteWorkerPool, "_run_lane", run_lane)
    try:
        assert pool.schedule_remote_worker_pools([1], services)
        assert ran.wait(5)
        assert lane_starts == 2
        assert len(schedulers) == 1
        schedulers[0].join(5)
        assert not schedulers[0].is_alive()
        assert key[0] not in pool._SCHEDULERS
    finally:
        pool.stop_remote_worker_pools(services)
