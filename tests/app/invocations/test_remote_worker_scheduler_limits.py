"""Bound asynchronous scheduler work without losing persisted queue items."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from invokeai.app.invocations.remote_worker import worker_pool as pool


def test_burst_coalesces_pending_items_and_uses_one_scheduler(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    seen = []
    threads = set()

    def ensure(_services, item_id):
        threads.add(threading.current_thread())
        seen.append(item_id)
        if item_id == 1:
            entered.set()
            assert release.wait(5)

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool.schedule_remote_worker_pools([1], remote_scheduler_services)
    try:
        assert entered.wait(5)
        for _ in range(40):
            pool.schedule_remote_worker_pools([2, 3, 2], remote_scheduler_services)
        with pool._POOL_LOCK:
            state = pool._SCHEDULERS[id(remote_scheduler_services.session_queue)]
            assert list(state.pending) == [2, 3]
            assert state.thread in threads
    finally:
        release.set()
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert seen == [1, 2, 3]
    assert len(threads) == 1
    remote_scheduler_services.session_queue.get_recoverable_remote_worker_item_ids.assert_not_called()


def test_overflow_recovers_persisted_items_and_accepts_new_arrivals(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    scanning, finish_scan = threading.Event(), threading.Event()
    seen = []

    def ensure(_services, item_id):
        seen.append(item_id)
        if item_id == 1:
            entered.set()
            assert release.wait(5)

    def recover():
        scanning.set()
        assert finish_scan.wait(5)
        return [2, 3, 4, 5, 6]

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    monkeypatch.setattr(pool, "_MAX_PENDING_SCHEDULE_IDS", 3)
    remote_scheduler_services.session_queue.get_recoverable_remote_worker_item_ids.side_effect = recover
    pool.schedule_remote_worker_pools([1], remote_scheduler_services)
    try:
        assert entered.wait(5)
        pool.schedule_remote_worker_pools([2, 3, 4, 5, 6], remote_scheduler_services)
        with pool._POOL_LOCK:
            state = pool._SCHEDULERS[id(remote_scheduler_services.session_queue)]
            assert state.rescan and not state.pending
        release.set()
        assert scanning.wait(5)
        pool.schedule_remote_worker_pools([7], remote_scheduler_services)
    finally:
        release.set()
        finish_scan.set()
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert seen == [1, 2, 3, 4, 5, 6, 7]


def test_scheduler_continues_after_item_error_and_restarts_after_idle(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.01)
    ensure = Mock(side_effect=[RuntimeError("test failure"), True, True, True])
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool.schedule_remote_worker_pools([1, 2], remote_scheduler_services)
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert [call.args[1] for call in ensure.call_args_list] == [1, 2, 1]
    pool.schedule_remote_worker_pools([3], remote_scheduler_services)
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert [call.args[1] for call in ensure.call_args_list] == [1, 2, 1, 3]
    remote_scheduler_services.logger.warning.assert_called_once()


def test_shutdown_stops_scheduler_even_without_worker_pools(remote_scheduler_services, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    seen = []

    def ensure(_services, item_id):
        seen.append(item_id)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool.schedule_remote_worker_pools([1, 2], remote_scheduler_services)
    stopper = threading.Thread(target=pool.stop_remote_worker_pools, args=(remote_scheduler_services,))
    try:
        assert entered.wait(5)
        with pool._POOL_LOCK:
            scheduler = pool._SCHEDULERS[id(remote_scheduler_services.session_queue)].thread
        stopper.start()
        deadline = time.monotonic() + 5
        while not remote_scheduler_services.session_queue._remote_worker_stopping and time.monotonic() < deadline:
            time.sleep(0.005)
        assert remote_scheduler_services.session_queue._remote_worker_stopping
        pool.schedule_remote_worker_pools([3], remote_scheduler_services)
    finally:
        release.set()
        if stopper.ident is not None:
            stopper.join(5)
    assert not stopper.is_alive()
    assert scheduler is not None and not scheduler.is_alive()
    assert seen == [1]
    assert not pool._SCHEDULERS


def test_scheduler_retries_failed_overflow_scan(remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch):
    monkeypatch.setattr(pool, "_MAX_PENDING_SCHEDULE_IDS", 1)
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    recover = remote_scheduler_services.session_queue.get_recoverable_remote_worker_item_ids
    recover.side_effect = [RuntimeError("temporary database failure"), [1, 2]]
    pool.schedule_remote_worker_pools([1, 2], remote_scheduler_services)
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert recover.call_count == 2
    assert [call.args[1] for call in ensure.call_args_list] == [1, 2]


def test_thread_start_failure_recovers_without_new_submission(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    original_start = threading.Thread.start
    starts = 0

    def start(thread):
        nonlocal starts
        starts += 1
        if starts == 1:
            raise RuntimeError("temporary thread start failure")
        original_start(thread)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", start)
        assert pool.schedule_remote_worker_pools([1], remote_scheduler_services)
    remote_scheduler_wait_idle(remote_scheduler_services)
    assert starts == 2
    ensure.assert_called_once_with(remote_scheduler_services, 1)


def test_repeated_thread_start_failure_recovers_on_queue_poll(
    remote_scheduler_wait_idle, remote_scheduler_services, monkeypatch
):
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    now = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.25)
    with monkeypatch.context() as patch:
        start = Mock(side_effect=RuntimeError("no thread"))
        patch.setattr(threading.Thread, "start", start)
        assert not pool.schedule_remote_worker_pools([1], remote_scheduler_services)
        assert start.call_count == 2
        with pool._POOL_LOCK:
            state = pool._SCHEDULERS[id(remote_scheduler_services.session_queue)]
            assert state.thread is None and list(state.pending) == [1]
        pool.retry_remote_worker_scheduler(remote_scheduler_services)
        assert start.call_count == 2  # No further start attempt during the cooldown.
    now[0] += 0.25
    pool.retry_remote_worker_scheduler(remote_scheduler_services)
    remote_scheduler_wait_idle(remote_scheduler_services)
    ensure.assert_called_once_with(remote_scheduler_services, 1)


def test_failed_scheduler_start_does_not_recover_after_shutdown(remote_scheduler_services, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("no thread")))
        assert not pool.schedule_remote_worker_pools([1], remote_scheduler_services)
    pool.stop_remote_worker_pools(remote_scheduler_services)
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool.retry_remote_worker_scheduler(remote_scheduler_services)
    ensure.assert_not_called()
    assert not pool._SCHEDULERS


def test_scheduler_handles_uninitialized_queue_service(monkeypatch):
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    service = SimpleNamespace(logger=Mock())
    thread = Mock()
    monkeypatch.setattr(pool.threading, "Thread", thread)

    assert not pool.schedule_remote_worker_pools([1, 2], service)

    thread.assert_not_called()
    assert not pool._SCHEDULERS
    service.logger.warning.assert_called_once()
