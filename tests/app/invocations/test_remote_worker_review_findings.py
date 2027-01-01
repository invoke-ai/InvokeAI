"""Reproductions for the 29 December 2026 review findings on PR #9642."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool
from tests.app.invocations.test_remote_worker_thread_budget import environment  # noqa: F401


@pytest.mark.parametrize(
    ("mode", "later_priority", "canceled", "expected"),
    [
        pytest.param("round_robin", 0, False, [1, 2, 3], id="round_robin"),
        pytest.param("FIFO", 0, False, [1, 2, 3], id="FIFO"),
        # Priority never jumps another user's turn in round robin, but does in FIFO.
        pytest.param("round_robin", 10, False, [1, 2, 3], id="round_robin-priority"),
        pytest.param("FIFO", 10, False, [1, 3, 2], id="FIFO-priority"),
        # A canceled job must not keep its lane's place in line and stall the host.
        pytest.param("round_robin", 0, True, [1, 3], id="waiter-canceled"),
    ],
)
def test_released_host_slot_goes_to_the_next_eligible_account(
    environment,  # noqa: F811
    monkeypatch,
    mode,
    later_priority,
    canceled,
    expected,
):
    services, items, workers = environment
    services.configuration = SimpleNamespace(multiuser=True, session_queue_mode=mode)
    services.users = SimpleNamespace(get=lambda _user_id: SimpleNamespace(is_active=True))
    workers["bob"] = workers["alice"]
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 16)
    entered, release, bob_waiting, finished = (threading.Event() for _ in range(4))
    order: list[int] = []

    acquire = pool._RemoteHostSlots.acquire

    def observed_acquire(self, *args, **kwargs):
        acquired = acquire(self, *args, **kwargs)
        # Alice's only lane holds the slot, so a refusal is Bob's lane arriving.
        if not acquired and entered.is_set():
            bob_waiting.set()
        return acquired

    monkeypatch.setattr(pool._RemoteHostSlots, "acquire", observed_acquire)

    def run(_services, item, *_args):
        order.append(item.item_id)
        if item.item_id == 1:
            entered.set()
            assert release.wait(5)
        item.status = "completed"
        if len(order) == len(expected):
            finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)
        assert pool.ensure_remote_worker_pool(services, 2)
        assert bob_waiting.wait(5)
        items[3] = SimpleNamespace(
            item_id=3, status="waiting", queue_id="default", user_id="alice", priority=later_priority
        )
        if canceled:
            items[2].status = "canceled"
        release.set()
        assert finished.wait(8)
        assert order == expected
    finally:
        release.set()


@pytest.mark.parametrize("round_robin", [True, False], ids=["round_robin", "FIFO"])
def test_two_free_host_slots_follow_the_queue_policy(round_robin):
    slots = pool._RemoteHostSlots()
    slots.set_capacity(2)
    waiters = [pool._SlotWaiter(user, 0, item_id, round_robin) for user, item_id in [("a", 1), ("a", 1), ("b", 3)]]
    lanes = [ThreadPoolExecutor(max_workers=1) for _ in waiters]
    try:
        for lane, waiter in zip(lanes, waiters, strict=True):
            lane.submit(slots.wait_in_line, waiter).result(5)
        alice, alice_second, bob = lanes
        # In turns, Bob takes the second slot. In FIFO, Alice's older work takes both.
        assert bob.submit(slots.acquire).result(5) is round_robin
        assert alice.submit(slots.acquire).result(5)
        assert alice_second.submit(slots.acquire).result(5) is not round_robin
    finally:
        for lane in lanes:
            lane.shutdown()


@pytest.mark.parametrize("one_at_a_time", [False, True], ids=["enqueued-together", "enqueued-one-at-a-time"])
@pytest.mark.parametrize("batch", [8, 16, 32, 64])
def test_queue_reads_grow_linearly_while_a_batch_waits_for_capacity(
    environment,  # noqa: F811
    monkeypatch,
    batch,
    one_at_a_time,
):
    services, items, workers = environment
    # Hold the scheduler still, so every read counted here precedes the first retry poll.
    monkeypatch.setattr(pool, "_start_pool_scheduler_locked", lambda *_: True)
    del items[2]
    ids = list(range(2, batch + 2))
    backlog = {
        item_id: SimpleNamespace(item_id=item_id, status="waiting", queue_id="default", user_id="bob")
        for item_id in ids
    }
    if not one_at_a_time:
        items.update(backlog)
    entered, release = threading.Event(), threading.Event()
    reads: list[int] = []
    original_get = services.session_queue.get_queue_item

    def get(item_id):
        if items[item_id].user_id == "bob":
            reads.append(item_id)
        return original_get(item_id)

    services.session_queue.get_queue_item = get

    def run(_services, item, *_args):
        entered.set()
        assert release.wait(5)
        item.status = "completed"
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)
        for item_id in ids:
            items[item_id] = backlog[item_id]
            pool.ensure_remote_worker_pool(services, item_id)
        assert len(reads) <= 2 * batch, f"{len(reads)} full reads for a batch of {batch}"
        # Every waiting root keeps its own wakeup, so canceling one cannot strand the rest.
        key = pool._worker_key(workers["bob"].url)
        pending = pool._SCHEDULERS[id(services.session_queue)].pending
        assert {(item_id, key) for item_id in ids} <= set(pending)
    finally:
        release.set()


def test_every_job_of_a_deferred_batch_still_runs(environment, monkeypatch):  # noqa: F811
    services, items, _ = environment
    for item_id in range(3, 15):
        items[item_id] = SimpleNamespace(item_id=item_id, status="waiting", queue_id="default", user_id="bob")
    entered, release, finished = (threading.Event() for _ in range(3))
    order: list[int] = []

    def run(_services, item, *_args):
        order.append(item.item_id)
        if item.item_id == 1:
            entered.set()
            assert release.wait(5)
        item.status = "completed"
        if len(order) == len(items):
            finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)
        for item_id in range(2, 15):
            pool.ensure_remote_worker_pool(services, item_id)
        release.set()
        assert finished.wait(10), f"stranded after {order}"
        assert sorted(order) == list(items)
    finally:
        release.set()


def test_round_robin_turns_are_remembered_after_a_host_goes_idle(monkeypatch):
    monkeypatch.setattr(pool, "_LAST_SERVED", {})
    pool._record_service("alice")
    # A fresh limiter stands for a host whose earlier lanes have all retired.
    slots = pool._RemoteHostSlots()
    lanes = [ThreadPoolExecutor(max_workers=1) for _ in range(2)]
    try:
        for lane, user, item_id in zip(lanes, ["alice", "bob"], [1, 2], strict=True):
            lane.submit(slots.wait_in_line, pool._SlotWaiter(user, 0, item_id, True)).result(5)
        alice, bob = lanes
        assert not alice.submit(slots.acquire).result(5)
        assert bob.submit(slots.acquire).result(5)
    finally:
        for lane in lanes:
            lane.shutdown()
