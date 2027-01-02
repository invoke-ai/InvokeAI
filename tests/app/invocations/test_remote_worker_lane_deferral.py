"""Delayed worker wakeups share the existing bounded scheduler."""

import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool
from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError


def test_deferred_worker_requests_are_delayed_and_deduplicated(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.1)
    now = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: now[0]))
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    # Prevent the scheduler starting until all wakeups have been recorded.
    with monkeypatch.context() as patch:
        patch.setattr(pool.threading.Thread, "start", Mock(side_effect=RuntimeError("test")))
        pool._defer_worker_lanes([1, 1], remote_scheduler_services, "http://a.test")
        with pool._POOL_LOCK:
            state = pool._SCHEDULERS[id(remote_scheduler_services.session_queue)]
            first_due = state.pending[(1, "http://a.test")]
            assert first_due == now[0] + 0.1
        pool._defer_worker_lanes([1], remote_scheduler_services, "http://a.test")
        pool._defer_worker_lanes([1], remote_scheduler_services, "http://b.test")
        with pool._POOL_LOCK:
            assert len(state.pending) == 2
            assert state.pending[(1, "http://a.test")] == first_due
            assert state.pending[(1, "http://b.test")] == first_due
    # Queue polling must respect the startup cooldown, then recover without another wakeup.
    pool.retry_remote_worker_scheduler(remote_scheduler_services)
    ensure.assert_not_called()
    with pool._POOL_LOCK:
        assert state.thread is None
    now[0] += 0.1
    pool.retry_remote_worker_scheduler(remote_scheduler_services)
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert [(c.args[1], c.kwargs["worker_key"]) for c in ensure.call_args_list] == [
        (1, "http://a.test"),
        (1, "http://b.test"),
    ]


def test_immediate_submission_can_overtake_delayed_request(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    # Observe entry into the actual condition wait, rather than relying on
    # two submissions happening within a short wall-clock interval.
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 60.0)
    observed = []
    immediate = threading.Event()
    waiting = threading.Event()
    state = pool._PoolScheduler()
    original_wait = state.wakeup.wait

    def observe_wait(timeout=None):
        waiting.set()
        return original_wait(timeout=timeout)

    monkeypatch.setattr(state.wakeup, "wait", observe_wait)
    with pool._POOL_LOCK:
        pool._SCHEDULERS[id(remote_scheduler_services.session_queue)] = state

    def ensure(_services, item_id, *, worker_key=None):
        observed.append((item_id, worker_key))
        if item_id == 2:
            immediate.set()

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool._defer_worker_lanes([1], remote_scheduler_services, "http://a.test")
    assert waiting.wait(5), "Scheduler did not enter delayed wait"
    pool.schedule_remote_worker_pools([2], remote_scheduler_services)
    assert immediate.wait(5), "Immediate request did not wake scheduler"
    with pool._POOL_LOCK:
        assert observed == [(2, None)]
        # Make the deferred request due explicitly, without waiting 60s.
        state.pending[(1, "http://a.test")] = 0.0
        state.wakeup.notify()
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert observed == [(2, None), (1, "http://a.test")]


@pytest.mark.parametrize("rescan", [False, True])
def test_due_admission_retries_do_not_starve_other_scheduler_work(remote_scheduler_services, monkeypatch, rescan):
    services = remote_scheduler_services
    clock = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    worker_key = "http://a.test"
    for item_id in (1, 2):
        pool._defer_worker_lanes([item_id], services, worker_key, retry_delay=2.0)
    state = pool._SCHEDULERS[id(services.session_queue)]
    clock[0] += 2.0
    calls = []
    services.session_queue.get_recoverable_remote_worker_item_ids.return_value = [3]

    def ensure(_services, item_id, *, worker_key=None):
        calls.append(item_id)
        assert len(calls) <= 10, "Ready ordinary work or recovery scan starved"
        clock[0] += 2.5
        if item_id in (1, 2) and 3 not in calls:
            pool._defer_worker_lanes([item_id], services, worker_key, retry_delay=2.0)
        if len(calls) == 1:
            if rescan:
                pool._request_pool_rescan(services)
                clock[0] += pool._DEFERRED_LANE_RETRY_SECONDS
            else:
                pool.schedule_remote_worker_pools([3], services)

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    monkeypatch.setattr(state.wakeup, "wait", lambda timeout: clock.__setitem__(0, clock[0] + timeout))
    pool._run_pool_scheduler(services, state)
    assert 3 in calls[:3]
    assert not pool._SCHEDULERS
    if rescan:
        services.session_queue.get_recoverable_remote_worker_item_ids.assert_called_once()


def test_due_admission_retry_receives_service_under_ordinary_submission_pressure(
    remote_scheduler_services, monkeypatch
):
    services = remote_scheduler_services
    clock = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    pool.schedule_remote_worker_pools([1, 2], services)
    pool._defer_worker_lanes([3], services, "http://a.test", retry_delay=2.0)
    state = pool._SCHEDULERS[id(services.session_queue)]
    clock[0] += 2.0
    calls = []

    def ensure(_services, item_id, *, worker_key=None):
        calls.append((item_id, worker_key))
        assert len(calls) <= 10, "Due admission retry starved"
        if not any(item == 3 for item, _ in calls):
            pool.schedule_remote_worker_pools([item_id + 10], services)

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool._run_pool_scheduler(services, state)
    assert calls[:3] == [(1, None), (2, None), (3, "http://a.test")]
    assert not pool._SCHEDULERS


def test_admission_deadline_churn_preserves_live_fences_and_bounded_recovery(remote_scheduler_services, monkeypatch):
    services = remote_scheduler_services
    clock = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_MAX_PENDING_SCHEDULE_IDS", 3)
    monkeypatch.setattr(pool, "_MAX_ADMISSION_RETRIES", 4)
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    worker_key = "http://a.test"
    # Model canceled/deleted roots while the scheduler cannot drain. Only the
    # last two roots survive, and both still have unexpired eligibility fences.
    for item_id in range(1, 65):
        pool._defer_worker_lanes([item_id], services, worker_key, retry_delay=2.0)
        state = pool._SCHEDULERS[id(services.session_queue)]
        assert len(state.admission_retries) <= 2
        assert len(state.pending) <= 3
        clock[0] += 1.0
    assert state.rescan
    assert state.admission_retries == {(63, worker_key): 164.0, (64, worker_key): 165.0}
    services.session_queue.get_recoverable_remote_worker_item_ids.return_value = [63, 64]
    scheduled = []

    def ensure(_services, item_id, *, worker_key=None):
        # A rescan can inspect live roots, but eligibility is independent.
        worker = SimpleNamespace(url="http://a.test")
        if item_id not in pool._admission_retry_exclusions(services, worker):
            scheduled.append(item_id)

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    monkeypatch.setattr(state.wakeup, "wait", lambda timeout: clock.__setitem__(0, clock[0] + timeout))
    pool._run_pool_scheduler(services, state)
    assert sorted(set(scheduled)) == [63, 64]
    assert not state.admission_retries
    assert not pool._SCHEDULERS


def test_admission_deadline_capacity_waits_without_evicting_live_fences(remote_scheduler_services, monkeypatch):
    services = remote_scheduler_services
    clock = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_MAX_ADMISSION_RETRIES", 2)
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", Mock(return_value=True))
    worker_key = "http://a.test"
    pool._defer_worker_lanes([1], services, worker_key, retry_delay=2.0)
    pool._defer_worker_lanes([2], services, worker_key, retry_delay=2.0)
    state = pool._SCHEDULERS[id(services.session_queue)]
    clock[0] += 0.5
    waits = []

    def wait(timeout):
        assert state.admission_retries == {(1, worker_key): 102.0, (2, worker_key): 102.0}
        waits.append(timeout)
        clock[0] += timeout

    monkeypatch.setattr(state.wakeup, "wait", wait)
    pool._defer_worker_lanes([3], services, worker_key, retry_delay=2.0)
    assert waits == [1.5]
    assert state.admission_retries == {(3, worker_key): 104.0}
    assert state.pending == {(1, worker_key): None, (2, worker_key): None}
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    monkeypatch.setattr(state.wakeup, "wait", lambda timeout: clock.__setitem__(0, clock[0] + timeout))
    pool._run_pool_scheduler(services, state)
    assert [c.args[1] for c in ensure.call_args_list] == [1, 2, 3]
    assert not pool._SCHEDULERS


def test_deferred_retries_do_not_create_additional_scheduler_threads(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.02)
    threads = []

    def ensure(_services, item_id, *, worker_key=None):
        threads.append(threading.current_thread())
        assert worker_key == "http://b.test"
        if len(threads) < 3:
            pool._defer_worker_lanes([item_id], remote_scheduler_services, worker_key)

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool._defer_worker_lanes([1], remote_scheduler_services, "http://b.test")
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert len(threads) == 3
    assert len(set(threads)) == 1


def test_mixed_request_overflow_recovers_all_persisted_roots(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    monkeypatch.setattr(pool, "_MAX_PENDING_SCHEDULE_IDS", 2)
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.01)
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    remote_scheduler_services.session_queue.get_recoverable_remote_worker_item_ids.return_value = [1, 2, 3]
    pool._defer_worker_lanes([1, 2, 3], remote_scheduler_services, "http://a.test")
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert [c.args[1] for c in ensure.call_args_list] == [1, 2, 3]
    assert all(not c.kwargs for c in ensure.call_args_list)
    remote_scheduler_services.session_queue.get_recoverable_remote_worker_item_ids.assert_called_once()


@pytest.mark.parametrize("worker_key", [None, "http://a.test"])
def test_scheduler_retries_lookup_failure_but_drops_deleted_root(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch, worker_key
):
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.01)
    queue = remote_scheduler_services.session_queue
    queue.get_queue_item = Mock(
        side_effect=[RuntimeError("database unavailable"), SessionQueueItemNotFoundError("deleted")]
    )
    ensure = Mock(wraps=pool.ensure_remote_worker_pool)
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    if worker_key is None:
        pool.schedule_remote_worker_pools([1], remote_scheduler_services)
    else:
        pool._defer_worker_lanes([1], remote_scheduler_services, worker_key)
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert queue.get_queue_item.call_count == 2
    assert [(call.args[1], call.kwargs.get("worker_key")) for call in ensure.call_args_list] == [(1, worker_key)] * 2
    assert not pool._POOLS


def test_shutdown_discards_delayed_wakeup(remote_scheduler_services, monkeypatch):
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 60.0)
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    state = pool._PoolScheduler()
    waiting = threading.Event()
    original_wait = state.wakeup.wait

    def observe_wait(timeout=None):
        waiting.set()
        return original_wait(timeout=timeout)

    monkeypatch.setattr(state.wakeup, "wait", observe_wait)
    with pool._POOL_LOCK:
        pool._SCHEDULERS[id(remote_scheduler_services.session_queue)] = state
    pool._defer_worker_lanes([1], remote_scheduler_services, "http://a.test")
    assert waiting.wait(5)
    thread = state.thread
    pool.stop_remote_worker_pools(remote_scheduler_services)
    assert thread is not None and not thread.is_alive()
    ensure.assert_not_called()
    assert not pool._SCHEDULERS


def settings(workers):
    return pool.PoolSettings(
        mode="Remote Only",
        workers=workers,
        result_destination="gallery",
        local_gallery_board_id="",
        keep_remote_copies=False,
        auto_transfer_missing_models=False,
        model_transfer_host="",
        model_transfer_timeout_seconds=60,
        poll_interval_seconds=0.75,
        timeout_seconds=120,
    )


def test_targeted_retry_uses_only_current_authorized_worker(remote_scheduler_services, monkeypatch):
    first = pool.WorkerSpec("http://a.test", "A", 1)
    second = pool.WorkerSpec("http://b.test", "B", 2)
    current = settings((first, second))
    item = SimpleNamespace(item_id=1, status="waiting", queue_id="default", user_id="alice")
    remote_scheduler_services.session_queue.get_queue_item = Mock(return_value=item)
    monkeypatch.setattr(pool, "_settings_for_queue_item", lambda _: current)
    ensure = Mock()
    monkeypatch.setattr(pool._RemoteWorkerPool, "ensure_workers", ensure)
    assert pool.ensure_remote_worker_pool(remote_scheduler_services, 1, worker_key=pool._worker_key(second.url))
    ensure.assert_called_once_with((second,))
    ensure.reset_mock()
    current = replace(current, workers=(first,))
    assert not pool.ensure_remote_worker_pool(remote_scheduler_services, 1, worker_key=pool._worker_key(second.url))
    ensure.assert_not_called()


@pytest.mark.parametrize("status", ["completed", "canceled", "failed", "in_progress"])
def test_targeted_retry_ignores_no_longer_pending_item(remote_scheduler_services, monkeypatch, status):
    remote_scheduler_services.session_queue.get_queue_item = Mock(return_value=SimpleNamespace(status=status))
    read_settings = Mock()
    monkeypatch.setattr(pool, "_settings_for_queue_item", read_settings)
    assert not pool.ensure_remote_worker_pool(remote_scheduler_services, 1, worker_key="http://a.test")
    read_settings.assert_not_called()
    assert not pool._POOLS


@pytest.mark.parametrize(
    "mode,status,root_item_id,should_park",
    [
        ("Remote Only", "pending", None, True),
        ("Remote Only", "pending", 1, True),
        ("Remote Only", "waiting", None, False),
        ("Remote Only", "in_progress", None, False),
        ("Remote Only", "pending", 99, False),
        ("Distributed", "pending", None, False),
    ],
)
def test_scheduler_parks_only_pending_remote_only_roots(
    remote_scheduler_services, monkeypatch, mode, status, root_item_id, should_park
):
    worker = pool.WorkerSpec("http://a.test", "A", 1)
    current = replace(settings((worker,)), mode=mode)

    item = SimpleNamespace(
        item_id=1,
        status=status,
        root_item_id=root_item_id,
        queue_id="default",
        user_id="alice",
    )

    queue = remote_scheduler_services.session_queue
    queue.get_queue_item = Mock(return_value=item)
    queue.transition_queue_item_if_status = Mock()
    monkeypatch.setattr(pool, "_settings_for_queue_item", lambda _: current)

    def ensure(_instance, workers):
        assert workers == (worker,)

        # Parking must already have occurred even if no lane
        # can be allocated at this point.
        if should_park:
            queue.transition_queue_item_if_status.assert_called_once_with(1, "waiting", ("pending",), queue_item=item)
        else:
            queue.transition_queue_item_if_status.assert_not_called()

    monkeypatch.setattr(pool._RemoteWorkerPool, "ensure_workers", ensure)

    assert pool.ensure_remote_worker_pool(remote_scheduler_services, 1)

    queue.get_queue_item.assert_called_once_with(1)


def test_scheduler_parking_does_not_override_concurrent_claim(remote_scheduler_services, monkeypatch):
    worker = pool.WorkerSpec("http://a.test", "A", 1)

    item = SimpleNamespace(
        item_id=1,
        status="pending",
        root_item_id=None,
        queue_id="default",
        user_id="alice",
    )

    queue = remote_scheduler_services.session_queue
    queue.get_queue_item = Mock(return_value=item)
    queue.transition_queue_item_if_status = Mock(return_value=None)

    monkeypatch.setattr(pool, "_settings_for_queue_item", lambda _: settings((worker,)))
    monkeypatch.setattr(pool._RemoteWorkerPool, "ensure_workers", Mock())

    pool.ensure_remote_worker_pool(remote_scheduler_services, 1)

    queue.transition_queue_item_if_status.assert_called_once_with(1, "waiting", ("pending",), queue_item=item)
