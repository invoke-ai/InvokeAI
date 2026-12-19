"""Physical thread limits and deferred lane handoff."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker import remote_nodes
from invokeai.app.invocations.remote_worker import worker_pool as pool


def test_live_thread_budget_is_shared_and_shrink_preserves_existing():
    budget = pool._LaneThreadBudget()
    release = threading.Event()
    threads = [threading.Thread(target=release.wait, daemon=True) for _ in range(3)]
    try:
        assert budget.start(threads[0], 2)
        assert budget.start(threads[1], 2)
        assert not budget.start(threads[2], 1)
        assert not budget.start(threads[2], 2)
        assert threads[0].is_alive() and threads[1].is_alive()
        assert not threads[2].is_alive()
    finally:
        release.set()
        for thread in threads[:2]:
            thread.join(timeout=5)
    assert budget.start(threads[2], 1)
    threads[2].join(timeout=5)
    assert not threads[2].is_alive()


def test_failed_thread_start_does_not_consume_budget():
    budget = pool._LaneThreadBudget()
    failed = Mock()
    failed.start.side_effect = RuntimeError("thread startup failed")
    with pytest.raises(RuntimeError, match="startup failed"):
        budget.start(failed, 1)
    thread = threading.Thread(target=lambda: None)
    assert budget.start(thread, 1)
    thread.join(timeout=5)


def test_concurrent_start_cannot_exceed_budget():
    budget = pool._LaneThreadBudget()
    release = threading.Event()
    barrier = threading.Barrier(5)
    threads = [threading.Thread(target=release.wait, daemon=True) for _ in range(4)]
    results = []

    def start(thread):
        barrier.wait(timeout=5)
        results.append(budget.start(thread, 2))

    callers = [threading.Thread(target=start, args=(thread,)) for thread in threads]
    try:
        for caller in callers:
            caller.start()
        barrier.wait(timeout=5)
        for caller in callers:
            caller.join(timeout=5)
        assert results.count(True) == 2
        assert results.count(False) == 2
        assert sum(thread.is_alive() for thread in threads) == 2
    finally:
        release.set()
        for caller in callers:
            caller.join(timeout=5)
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=5)


@pytest.fixture
def environment(monkeypatch):
    monkeypatch.setattr(pool, "_LANE_THREAD_BUDGET", pool._LaneThreadBudget())
    monkeypatch.setattr(pool, "_EXECUTION_SLOTS", pool._RemoteExecutionSlots())
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 1)
    monkeypatch.setattr(pool, "_POOLS", {})
    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_SLOT_LOCKS", {})
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.02)
    a = pool.WorkerSpec("http://a.test", "A", 1)
    b = pool.WorkerSpec("http://b.test", "B", 2)
    workers = {"alice": a, "bob": b}
    items = {
        1: SimpleNamespace(item_id=1, status="waiting", queue_id="default", user_id="alice"),
        2: SimpleNamespace(item_id=2, status="waiting", queue_id="default", user_id="bob"),
    }
    guard = threading.Lock()
    queue = SimpleNamespace(
        _remote_worker_stopping=False,
        get_queue_item=lambda item_id: items[item_id],
        get_recoverable_remote_worker_item_ids=lambda: list(items),
        transition_queue_item_if_status=Mock(),
    )
    services = SimpleNamespace(session_queue=queue, logger=Mock())
    monkeypatch.setattr(pool, "_configured_remote_capacity", lambda *_: 1)
    monkeypatch.setattr(
        pool,
        "_settings_for_queue_item",
        lambda item: pool.PoolSettings(
            workers=(workers[item.user_id],),
            mode="Remote Only",
            result_destination="gallery",
            local_gallery_board_id="",
            keep_remote_copies=False,
            auto_transfer_missing_models=False,
            model_transfer_host="",
            model_transfer_timeout_seconds=60,
            poll_interval_seconds=0.75,
            timeout_seconds=120,
        ),
    )
    monkeypatch.setattr(pool, "_park_remote_only_items", lambda *_: None)
    monkeypatch.setattr(pool, "_queue_is_paused", lambda *_: False)
    monkeypatch.setattr(pool, "_local_worker_reservation", lambda *_: (0, None))
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: SimpleNamespace(get_current_item=lambda: None))

    def ids(_services, *, queue_id, user_id, statuses):
        with guard:
            return [item_id for item_id, item in items.items() if item.user_id == user_id and item.status in statuses]

    def claim(_services, *, queue_id, user_id, worker, excluded, local_reservation):
        with guard:
            for item in items.values():
                if item.user_id == user_id and item.status == "waiting" and item.item_id not in excluded:
                    item.status = "in_progress"
                    return item, SimpleNamespace(mode="Remote Only"), worker
        return None

    monkeypatch.setattr(pool, "_queue_item_ids", ids)
    monkeypatch.setattr(pool, "_claim_for_worker", claim)
    yield services, items, workers
    pool.stop_remote_worker_pools(services)


def test_saturated_second_user_is_deferred_until_first_job_finishes(environment, monkeypatch):
    services, items, _ = environment
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def run(_services, item, *_args):
        if item.item_id == 1:
            entered.set()
            assert release.wait(5)
        item.status = "completed"
        if item.item_id == 2:
            finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)
        assert pool.ensure_remote_worker_pool(services, 2)
        assert items[2].status == "waiting"
        assert not finished.is_set()
        release.set()
        assert finished.wait(5)
    finally:
        release.set()


def test_offline_lane_yields_to_healthy_worker(environment, monkeypatch):
    services, items, workers = environment
    probing, finished = threading.Event(), threading.Event()

    def client(url, _user):
        def probe():
            if url == workers["alice"].url:
                probing.set()
                raise RuntimeError("offline")

        return SimpleNamespace(get_current_item=probe)

    monkeypatch.setattr(remote_nodes, "_remote_client", client)

    def run(_services, item, *_args):
        assert item.item_id == 2
        item.status = "completed"
        finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    assert pool.ensure_remote_worker_pool(services, 1)
    assert probing.wait(5)
    assert pool.ensure_remote_worker_pool(services, 2)
    assert finished.wait(8), "An unavailable worker must yield its thread under contention"
    assert items[1].status == "waiting"


def test_deferred_wakeup_skips_canceled_root_and_schedules_remaining(environment, monkeypatch):
    services, items, workers = environment
    items[2].status = "canceled"
    items[3] = SimpleNamespace(item_id=3, status="waiting", queue_id="default", user_id="bob")
    defer = Mock()
    monkeypatch.setattr(pool, "_defer_worker_lanes", defer)
    instance = pool._RemoteWorkerPool(services, "default", "bob")
    instance._defer_pending_worker(workers["bob"])
    defer.assert_called_once_with([3], services, pool._worker_key(workers["bob"].url))


def test_yield_removes_lane_before_scheduler_wakeup(environment, monkeypatch):
    services, items, workers = environment
    instance = pool._RemoteWorkerPool(services, "default", "alice")
    worker = workers["alice"]
    key = (pool._worker_key(worker.url), 0)
    instance._lanes[key] = threading.current_thread()
    items[3] = SimpleNamespace(item_id=3, status="waiting", queue_id="default", user_id="alice")
    observed = []

    def defer(ids, _services, _worker_key):
        assert key not in instance._lanes
        assert instance._guard.acquire(blocking=False)
        instance._guard.release()
        observed.extend(ids)

    monkeypatch.setattr(pool, "_defer_worker_lanes", defer)
    instance._yield_registered_lane(worker, {1})
    assert observed == [3]


def test_busy_user_yields_between_jobs_when_another_user_waits(environment, monkeypatch):
    services, items, _ = environment
    items[3] = SimpleNamespace(item_id=3, status="waiting", queue_id="default", user_id="alice")
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    order = []

    def run(_services, item, *_args):
        order.append(item.item_id)
        if item.item_id == 1:
            entered.set()
            assert release.wait(5)
        item.status = "completed"
        if len(order) == 3:
            finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)
        assert pool.ensure_remote_worker_pool(services, 2)
        release.set()
        assert finished.wait(8)
        assert order == [1, 2, 3]
    finally:
        release.set()
