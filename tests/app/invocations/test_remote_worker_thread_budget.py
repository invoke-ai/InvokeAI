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
    services = SimpleNamespace(session_queue=queue, logger=Mock(), configuration=SimpleNamespace(multiuser=False))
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
    monkeypatch.setattr(pool, "_queue_is_paused", lambda *_: False)
    monkeypatch.setattr(pool, "_local_worker_reservation", lambda *_: (0, None))
    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: SimpleNamespace(get_current_item=lambda: None))

    def ids(_services, *, queue_id, user_id, statuses):
        with guard:
            return {
                item_id: 0 for item_id, item in items.items() if item.user_id == user_id and item.status in statuses
            }

    def claim(_services, *, queue_id, user_id, worker, excluded, local_reservation, **_kwargs):
        with guard:
            for item in items.values():
                if item.user_id == user_id and item.status == "waiting" and item.item_id not in excluded:
                    item.status = "in_progress"
                    return item, SimpleNamespace(mode="Remote Only"), worker
        return None

    monkeypatch.setattr(pool, "_queue_root_priorities", ids)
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


def test_busy_user_yields_after_terminal_failure_when_another_user_waits(environment, monkeypatch):
    services, items, _ = environment
    queue = services.session_queue

    items[3] = SimpleNamespace(item_id=3, status="waiting", queue_id="default", user_id="alice")

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    order = []
    threads = set()

    original_claim = pool._claim_for_worker

    def claim(*args, **kwargs):
        result = original_claim(*args, **kwargs)
        if result is None:
            return None
        item, _, worker = result
        return item, pool._settings_for_queue_item(item), worker

    monkeypatch.setattr(pool, "_claim_for_worker", claim)

    def transition(item_id, status, expected, **kwargs):
        item = items[item_id]
        if item.status not in expected:
            return None
        sequence = getattr(item, "status_sequence", 0)
        if kwargs.get("expected_status_sequence", sequence) != sequence:
            return None
        item.status = status
        item.status_sequence = sequence + 1
        return item

    queue.transition_queue_item_if_status.side_effect = transition

    def run(_services, item, *_args):
        threads.add(threading.current_thread())
        order.append(item.item_id)

        if item.item_id == 1:
            entered.set()
            assert release.wait(5)
            raise pool.RemoteModelUnavailableError("Required model unavailable")

        item.status = "completed"

        if len(order) == 3:
            finished.set()

        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)

    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)

        # Bob requests the sole lane while Alice still owns it.
        assert pool.ensure_remote_worker_pool(services, 2)
        assert items[2].status == "waiting"

        release.set()

        assert finished.wait(8)
        assert items[1].status == "failed"
        assert items[2].status == "completed"
        assert items[3].status == "completed"

        # A settled failure must not prevent contention-based yielding.
        assert order == [1, 2, 3]
    finally:
        release.set()
        pool.stop_remote_worker_pools(services)
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_busy_worker_yields_to_alternate_after_permanent_rejection(environment, monkeypatch):
    from dataclasses import replace

    services, items, workers = environment
    queue = services.session_queue
    first = workers["alice"]
    alternate = workers["bob"]

    items[2].user_id = "alice"
    items[3] = SimpleNamespace(item_id=3, status="waiting", queue_id="default", user_id="alice")

    second_started = threading.Event()
    alternate_deferred = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    order = []
    observed_failures = []
    threads = set()

    original_settings = pool._settings_for_queue_item

    def settings_for_item(item):
        settings = original_settings(item)
        if item.item_id == 1:
            return replace(settings, workers=(first, alternate))
        return settings

    monkeypatch.setattr(pool, "_settings_for_queue_item", settings_for_item)

    original_claim = pool._claim_for_worker

    def claim(*args, **kwargs):
        # The shared fixture scopes by account. Also respect each
        # item's configured worker destinations in this scenario.
        worker = kwargs["worker"]
        kwargs["excluded"] = kwargs["excluded"] | {
            item.item_id for item in items.values() if worker not in settings_for_item(item).workers
        }

        result = original_claim(*args, **kwargs)

        if result is None:
            return None

        item, _, worker = result
        return item, settings_for_item(item), worker

    monkeypatch.setattr(pool, "_claim_for_worker", claim)

    def transition(item_id, status, expected, **kwargs):
        item = items[item_id]
        if item.status not in expected:
            return None

        sequence = getattr(item, "status_sequence", 0)

        if kwargs.get("expected_status_sequence", sequence) != sequence:
            return None

        item.status = status
        item.status_sequence = sequence + 1
        return item

    queue.transition_queue_item_if_status.side_effect = transition

    original_ensure = pool._RemoteWorkerPool._ensure_worker
    original_defer = pool._RemoteWorkerPool._defer_pending_worker

    def ensure_worker(instance, worker):
        if worker == alternate:
            threads.add(threading.current_thread())

            # Establish contention while A is executing its second job.
            assert second_started.wait(5)

        return original_ensure(instance, worker)

    def defer_pending(instance, worker, *args, **kwargs):
        original_defer(instance, worker, *args, **kwargs)

        if worker == alternate:
            alternate_deferred.set()

    monkeypatch.setattr(pool._RemoteWorkerPool, "_ensure_worker", ensure_worker)
    monkeypatch.setattr(pool._RemoteWorkerPool, "_defer_pending_worker", defer_pending)

    def run(_services, item, _settings, worker):
        threads.add(threading.current_thread())
        order.append((worker.url, item.item_id))

        if item.item_id == 1 and worker == first:
            raise pool.RemoteModelUnavailableError("Required model unavailable on first worker")

        if item.item_id == 2:
            assert worker == first
            second_started.set()
            assert release.wait(5)

        if item.item_id == 1 and worker == alternate:
            key = (id(queue), "default", "alice")

            with pool._POOL_LOCK:
                instance = pool._POOLS[key]

            with instance._claim_guard:
                observed_failures.append(set(instance._permanent_failures.get(1, set())))

        item.status = "completed"

        if all(item.status == "completed" for item in items.values()):
            finished.set()

        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)

    try:
        assert pool.ensure_remote_worker_pool(services, 1, worker_key=pool._worker_key(first.url))

        assert second_started.wait(5)
        assert alternate_deferred.wait(5)
        assert items[1].status == "waiting"

        release.set()

        assert finished.wait(8)
        assert observed_failures == [{pool._worker_key(first.url)}]

        assert order == [
            (first.url, 1),
            (first.url, 2),
            (alternate.url, 1),
            (first.url, 3),
        ]
    finally:
        second_started.set()
        release.set()
        pool.stop_remote_worker_pools(services)

        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=5)
                assert not thread.is_alive()


@pytest.mark.parametrize("native_completes", [True, False])
def test_distributed_fallback_does_not_prevent_contended_lane_yield(environment, monkeypatch, native_completes):
    from dataclasses import replace

    services, items, _ = environment
    queue = services.session_queue
    items[1].status = "pending"
    items[3] = SimpleNamespace(item_id=3, status="waiting", queue_id="default", user_id="alice")

    original_settings = pool._settings_for_queue_item

    def settings_for_item(item):
        settings = original_settings(item)
        if item.item_id == 1:
            return replace(settings, mode="Distributed")
        return settings

    monkeypatch.setattr(pool, "_settings_for_queue_item", settings_for_item)

    def transition(item_id, status, expected, **kwargs):
        item = items[item_id]
        sequence = getattr(item, "status_sequence", 0)
        if item.status not in expected:
            return None
        if kwargs.get("expected_status_sequence", sequence) != sequence:
            return None
        item.status = status
        item.status_sequence = sequence + 1
        return item

    queue.transition_queue_item_if_status.side_effect = transition

    def claim(services, *, queue_id, user_id, worker, excluded, local_reservation, **_kwargs):
        assert local_reservation == 0
        for item_id, item, settings, job_worker in pool._iter_worker_candidates(
            services,
            queue_id=queue_id,
            user_id=user_id,
            worker=worker,
            excluded=excluded,
        ):
            claimed = transition(item_id, "in_progress", (item.status,))
            if claimed is not None:
                return claimed, settings, job_worker
        return None

    monkeypatch.setattr(pool, "_claim_for_worker", claim)

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    order = []
    fallback_status = []
    threads = set()

    def run(_services, item, *_args):
        threads.add(threading.current_thread())
        order.append(item.item_id)

        if item.item_id == 1 and order.count(1) == 1:
            entered.set()
            assert release.wait(5)
            raise pool.RemoteModelUnavailableError("Remote model unavailable")

        if item.item_id == 2:
            fallback_status.append(items[1].status)

            if native_completes:
                # Simulate the native processor taking the pending fallback.
                assert transition(1, "in_progress", ("pending",)) is not None
                assert transition(1, "completed", ("in_progress",)) is not None

        item.status = "completed"

        if all(item.status == "completed" for item in items.values()):
            finished.set()

        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)

    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)

        assert pool.ensure_remote_worker_pool(services, 2)
        assert items[2].status == "waiting"

        release.set()
        assert finished.wait(8)

        assert fallback_status == ["pending"]
        if native_completes:
            assert order == [1, 2, 3]
        else:
            # The contending account receives its turn before any remote retry.
            assert order[:2] == [1, 2]
            assert sorted(order[2:]) == [1, 3]
            assert all(item.status == "completed" for item in items.values())
    finally:
        release.set()
        pool.stop_remote_worker_pools(services)
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_deferred_account_obtains_capacity_during_continuous_submissions(environment, monkeypatch):
    services, items, _ = environment
    clock = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.25)
    # Drive the actual scheduler explicitly; only the passage of time and GPU
    # execution are controlled. Real physical lane threads own the permits.
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", lambda *_: True)
    entered = threading.Event()
    bob_started = threading.Event()
    release = threading.Event()
    threads = []
    arrivals = []
    bob_arrivals = []
    budget = pool._LANE_THREAD_BUDGET
    original_start = budget.start

    def start(thread, limit):
        entered.clear()
        started = original_start(thread, limit)
        if started:
            threads.append(thread)
            assert entered.wait(5)
        return started

    monkeypatch.setattr(budget, "start", start)

    def execute_lane(instance, _worker):
        item = next(item for item in items.values() if item.user_id == instance.user_id and item.status == "waiting")
        item.status = "in_progress"
        if instance.user_id == "bob":
            bob_arrivals.append(len(arrivals))
            bob_started.set()
        entered.set()
        if instance.user_id == "alice" and not bob_started.is_set():
            assert release.wait(5)
        item.status = "completed"

    monkeypatch.setattr(pool._RemoteWorkerPool, "_run_lane", execute_lane)
    original_schedule = pool._schedule_item

    def schedule(services, request):
        item_id = request if isinstance(request, int) else request[0]
        original_schedule(services, request)
        if bob_started.is_set():
            for thread in threads:
                thread.join(5)
                assert not thread.is_alive()
            return
        if item_id == 2:
            # Bob has requested the last permit. Alice's physical lane exits
            # before Bob's next poll, then a fresh Alice submission arrives.
            release.set()
            for thread in threads:
                thread.join(5)
                assert not thread.is_alive()
            release.clear()
            if len(arrivals) < 6:
                new_id = 3 + len(arrivals)
                arrivals.append(new_id)
                items[new_id] = SimpleNamespace(item_id=new_id, status="waiting", queue_id="default", user_id="alice")
                assert pool.schedule_remote_worker_pools([new_id], services)
        else:
            # The contender's ordinary retry deadline expires while the
            # competing lane owns capacity again (if it could reacquire it).
            clock[0] += 0.25

    monkeypatch.setattr(pool, "_schedule_item", schedule)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert pool.schedule_remote_worker_pools([2], services)
        state = pool._SCHEDULERS[id(services.session_queue)]

        def advance(timeout):
            clock[0] += timeout

        monkeypatch.setattr(state.wakeup, "wait", advance)
        pool._run_pool_scheduler(services, state)
        assert bob_started.is_set()
        assert all(item.status == "completed" for item in items.values())
        assert bob_arrivals == [1], f"Bob only acquired capacity after {bob_arrivals[0]} competing submissions"
    finally:
        release.set()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()


@pytest.mark.parametrize("scenario", ["canceled", "fenced", "failed_start", "overflow", "inflight_overflow"])
def test_capacity_turn_revalidates_and_preserves_other_contenders(environment, monkeypatch, scenario):
    services, items, workers = environment
    workers["charlie"] = pool.WorkerSpec("http://c.test", "C", 3)
    items[3] = SimpleNamespace(item_id=3, status="waiting", queue_id="default", user_id="charlie")
    clock = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.25)
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", lambda *_: True)
    entered, release = threading.Event(), threading.Event()
    threads = []
    order = []
    failed_starts = []
    overflow_injected = []
    budget = pool._LANE_THREAD_BUDGET
    original_start = budget.start

    def start(thread, limit):
        if scenario == "failed_start" and "-B-" in thread.name and not failed_starts:
            failed_starts.append(True)
            raise RuntimeError("Simulated lane thread-start failure")
        entered.clear()
        started = original_start(thread, limit)
        if started:
            threads.append(thread)
            assert entered.wait(5)
        return started

    monkeypatch.setattr(budget, "start", start)

    def execute_lane(instance, _worker):
        item = next(item for item in items.values() if item.user_id == instance.user_id and item.status == "waiting")
        item.status = "in_progress"
        order.append((item.item_id, clock[0]))
        entered.set()
        if item.item_id == 1:
            assert release.wait(5)
        item.status = "completed"

    monkeypatch.setattr(pool._RemoteWorkerPool, "_run_lane", execute_lane)
    original_schedule = pool._schedule_item

    def schedule(services, request):
        item_id = request if isinstance(request, int) else request[0]
        if scenario == "inflight_overflow" and item_id == 2 and not overflow_injected:
            overflow_injected.append(True)
            # Publish a duplicate ordinary hint and overflow the bounded queue
            # while Bob's capacity turn is being serviced, before its next denial.
            pool._defer_worker_lanes([2], services, pool._worker_key(workers["bob"].url))
            assert pool.schedule_remote_worker_pools([4], services)
        original_schedule(services, request)
        if scenario in {"canceled", "inflight_overflow"} and item_id == 2:
            # Cancellation must be re-read without waiting for a permit.
            release.set()
        if release.is_set():
            for thread in threads:
                thread.join(5)
                assert not thread.is_alive()

    monkeypatch.setattr(pool, "_schedule_item", schedule)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert pool.ensure_remote_worker_pool(services, 2)
        assert pool.ensure_remote_worker_pool(services, 3)
        state = pool._SCHEDULERS[id(services.session_queue)]
        if scenario == "canceled":
            items[2].status = "canceled"
        elif scenario == "fenced":
            pool._defer_worker_lanes([2], services, pool._worker_key(workers["bob"].url), retry_delay=2.0)
        elif scenario in {"overflow", "inflight_overflow"}:
            monkeypatch.setattr(pool, "_MAX_PENDING_SCHEDULE_IDS", 2)
            items[4] = SimpleNamespace(item_id=4, status="waiting", queue_id="default", user_id="alice")
            # Recovery can discover the newest root first. It must not erase
            # the earlier capacity contenders that are already waiting.
            services.session_queue.get_recoverable_remote_worker_item_ids = lambda: [4, 3, 2, 1]
            if scenario == "overflow":
                assert pool.schedule_remote_worker_pools([4], services)
        if scenario not in {"canceled", "inflight_overflow"}:
            release.set()
            threads[0].join(5)
            assert not threads[0].is_alive()
        monkeypatch.setattr(state.wakeup, "wait", lambda timeout: clock.__setitem__(0, clock[0] + timeout))
        pool._run_pool_scheduler(services, state)
        expected = {
            "canceled": [1, 3],
            "fenced": [1, 3, 2],
            "failed_start": [1, 3, 2],
            "overflow": [1, 2, 3, 4],
            "inflight_overflow": [1, 2, 3, 4],
        }
        assert [item_id for item_id, _ in order] == expected[scenario]
        if scenario == "fenced":
            assert order[-1][1] >= 102.0
        if scenario == "failed_start":
            assert failed_starts == [True]
        assert all(item.status in {"completed", "canceled"} for item in items.values())
        assert not pool._SCHEDULERS
    finally:
        release.set()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()


@pytest.mark.parametrize("overflow", [False, True])
def test_capacity_wait_does_not_delay_configuration_settlement(environment, monkeypatch, overflow):
    from dataclasses import replace

    services, items, _ = environment
    clock = [100.0]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))
    monkeypatch.setattr(pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.25)
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", lambda *_: True)
    entered, release = threading.Event(), threading.Event()
    threads = []
    settlement_times = []
    budget = pool._LANE_THREAD_BUDGET
    original_start = budget.start

    def start(thread, limit):
        entered.clear()
        started = original_start(thread, limit)
        if started:
            threads.append(thread)
            assert entered.wait(5)
        return started

    monkeypatch.setattr(budget, "start", start)

    def execute_lane(instance, _worker):
        item = next(item for item in items.values() if item.user_id == instance.user_id and item.status == "waiting")
        item.status = "in_progress"
        entered.set()
        if item.item_id == 1:
            assert release.wait(5)
        item.status = "completed"

    monkeypatch.setattr(pool._RemoteWorkerPool, "_run_lane", execute_lane)
    # A newly submitted Remote Only root has no authorized destinations.
    # Its failure needs a queue transition, not a physical lane permit.
    items[3] = SimpleNamespace(
        item_id=3,
        status="waiting",
        queue_id="default",
        user_id="bob",
        session=SimpleNamespace(graph=SimpleNamespace(nodes={})),
    )
    old_settings = pool._settings_for_queue_item
    settings = old_settings(items[2])
    monkeypatch.setattr(
        pool,
        "_settings_for_queue_item",
        lambda item: replace(settings, workers=()) if item.item_id == 3 else old_settings(item),
    )
    monkeypatch.setattr(pool, "_helper_for_queue_item", lambda _: object())
    monkeypatch.setattr(pool, "_settings_from_helper", lambda _: settings)
    monkeypatch.setattr(pool, "_has_saved_workflow_call", lambda _: False)
    monkeypatch.setattr(pool, "_destination_policy", lambda: None)

    def settle(item_id, status, expected, **kwargs):
        assert item_id == 3 and status == "failed" and items[item_id].status in expected
        assert kwargs["error_type"] == "RemoteWorkerConfigurationError"
        items[item_id].status = status
        settlement_times.append(clock[0])
        return items[item_id]

    services.session_queue.transition_queue_item_if_status = settle

    def finish():
        release.set()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()

    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert pool.ensure_remote_worker_pool(services, 2)
        if overflow:
            monkeypatch.setattr(pool, "_MAX_PENDING_SCHEDULE_IDS", 1)
            services.session_queue.get_recoverable_remote_worker_item_ids = lambda: [3, 2, 1]
        assert pool.schedule_remote_worker_pools([3], services)
        state = pool._SCHEDULERS[id(services.session_queue)]
        assert state.rescan == overflow

        def advance(timeout):
            clock[0] += timeout
            if clock[0] >= 105.0:
                release.set()

        monkeypatch.setattr(state.wakeup, "wait", advance)
        original_schedule = pool._schedule_item

        def schedule(services, request):
            if release.is_set():
                finish()
            original_schedule(services, request)
            if release.is_set():
                finish()

        monkeypatch.setattr(pool, "_schedule_item", schedule)
        pool._run_pool_scheduler(services, state)
        assert items[1].status == items[2].status == "completed"
        assert items[3].status == "failed"
        assert settlement_times == [100.0], "Configuration rejection waited for physical lane capacity"
        assert not pool._SCHEDULERS
    finally:
        finish()
