"""Bound asynchronous scheduler work without losing persisted queue items."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool


def wait_idle(services):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with pool._POOL_LOCK:
            if id(services.session_queue) not in pool._SCHEDULERS:
                return
        time.sleep(0.005)
    pytest.fail("scheduler failed to become idle")


@pytest.fixture
def services(monkeypatch):
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_POOLS", {})
    service = SimpleNamespace(
        session_queue=SimpleNamespace(
            _remote_worker_stopping=False,
            get_recoverable_remote_worker_item_ids=Mock(return_value=[]),
        ),
        logger=Mock(),
    )
    yield service
    pool.stop_remote_worker_pools(service)


def test_burst_coalesces_pending_items_and_uses_one_scheduler(services, monkeypatch):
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
    pool.schedule_remote_worker_pools([1], services)
    try:
        assert entered.wait(5)
        for _ in range(40):
            pool.schedule_remote_worker_pools([2, 3, 2], services)
        with pool._POOL_LOCK:
            state = pool._SCHEDULERS[id(services.session_queue)]
            assert list(state.pending) == [2, 3]
            assert state.thread in threads
    finally:
        release.set()
    wait_idle(services)
    assert seen == [1, 2, 3]
    assert len(threads) == 1
    services.session_queue.get_recoverable_remote_worker_item_ids.assert_not_called()


def test_overflow_recovers_persisted_items_and_accepts_new_arrivals(services, monkeypatch):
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
    services.session_queue.get_recoverable_remote_worker_item_ids.side_effect = recover
    pool.schedule_remote_worker_pools([1], services)
    try:
        assert entered.wait(5)
        pool.schedule_remote_worker_pools([2, 3, 4, 5, 6], services)
        with pool._POOL_LOCK:
            state = pool._SCHEDULERS[id(services.session_queue)]
            assert state.rescan and not state.pending
        release.set()
        assert scanning.wait(5)
        pool.schedule_remote_worker_pools([7], services)
    finally:
        release.set()
        finish_scan.set()
    wait_idle(services)
    assert seen == [1, 2, 3, 4, 5, 6, 7]


def test_scheduler_continues_after_item_error_and_restarts_after_idle(services, monkeypatch):
    ensure = Mock(side_effect=[RuntimeError("test failure"), True, True])
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool.schedule_remote_worker_pools([1, 2], services)
    wait_idle(services)
    pool.schedule_remote_worker_pools([3], services)
    wait_idle(services)
    assert [call.args[1] for call in ensure.call_args_list] == [1, 2, 3]
    services.logger.warning.assert_called_once()


def test_shutdown_stops_scheduler_even_without_worker_pools(services, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    seen = []

    def ensure(_services, item_id):
        seen.append(item_id)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    pool.schedule_remote_worker_pools([1, 2], services)
    stopper = threading.Thread(target=pool.stop_remote_worker_pools, args=(services,))
    try:
        assert entered.wait(5)
        with pool._POOL_LOCK:
            scheduler = pool._SCHEDULERS[id(services.session_queue)].thread
        stopper.start()
        deadline = time.monotonic() + 5
        while not services.session_queue._remote_worker_stopping and time.monotonic() < deadline:
            time.sleep(0.005)
        assert services.session_queue._remote_worker_stopping
        pool.schedule_remote_worker_pools([3], services)
    finally:
        release.set()
        if stopper.ident is not None:
            stopper.join(5)
    assert not stopper.is_alive()
    assert scheduler is not None and not scheduler.is_alive()
    assert seen == [1]
    assert not pool._SCHEDULERS


def test_scheduler_retries_failed_overflow_scan(services, monkeypatch):
    monkeypatch.setattr(pool, "_MAX_PENDING_SCHEDULE_IDS", 1)
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    recover = services.session_queue.get_recoverable_remote_worker_item_ids
    recover.side_effect = [RuntimeError("temporary database failure"), [1, 2]]
    pool.schedule_remote_worker_pools([1, 2], services)
    wait_idle(services)
    assert recover.call_count == 2
    assert [call.args[1] for call in ensure.call_args_list] == [1, 2]


def test_thread_start_failure_preserves_pending_wakeup(services, monkeypatch):
    ensure = Mock()
    monkeypatch.setattr(pool, "ensure_remote_worker_pool", ensure)
    with monkeypatch.context() as patch:
        patch.setattr(pool.threading.Thread, "start", Mock(side_effect=RuntimeError("no thread")))
        pool.schedule_remote_worker_pools([1], services)
        with pool._POOL_LOCK:
            state = pool._SCHEDULERS[id(services.session_queue)]
            assert state.thread is None and list(state.pending) == [1]
    pool.schedule_remote_worker_pools([2], services)
    wait_idle(services)
    assert [call.args[1] for call in ensure.call_args_list] == [1, 2]


def test_scheduler_handles_uninitialized_queue_service(monkeypatch):
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    service = SimpleNamespace(logger=Mock())
    thread = Mock()
    monkeypatch.setattr(pool.threading, "Thread", thread)

    pool.schedule_remote_worker_pools([1, 2], service)

    thread.assert_not_called()
    assert not pool._SCHEDULERS
    service.logger.warning.assert_called_once()
