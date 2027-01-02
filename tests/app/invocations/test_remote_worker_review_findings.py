"""Reproductions for the 29 December 2026 review findings on PR #9642."""

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from invokeai.app.invocations.remote_worker import remote_nodes
from invokeai.app.invocations.remote_worker import worker_pool as pool
from tests.app.invocations.test_remote_worker_thread_budget import environment  # noqa: F401

CLAIM_FOR_WORKER = pool._claim_for_worker
LOCAL_WORKER_RESERVATION = pool._local_worker_reservation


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


@pytest.fixture
def lanes():
    """Three lanes, each with its own thread, as the host slots identify waiters by thread."""
    executors = [ThreadPoolExecutor(max_workers=1) for _ in range(3)]
    yield [lambda function, *args, lane=lane: lane.submit(function, *args).result(5) for lane in executors]
    for executor in executors:
        executor.shutdown()


def wait_in_line(slots, lane, user, item_id, round_robin):
    waiter = pool._SlotWaiter(user, 0, item_id, round_robin, slots.claim_count())
    lane(slots.wait_in_line, waiter)


@pytest.mark.parametrize("bob_first", [False, True], ids=["alice-polls-first", "bob-polls-first"])
@pytest.mark.parametrize(
    ("round_robin", "alice_next", "bob_job", "second"),
    [
        pytest.param(True, 2, 3, "bob", id="round_robin"),
        # Alice's two oldest jobs are both older than Bob's, so a FIFO batch may take both slots.
        pytest.param(False, 2, 3, "alice", id="FIFO-batch"),
        pytest.param(False, 3, 2, "bob", id="FIFO-interleaved"),
    ],
)
def test_two_free_host_slots_follow_the_queue_policy(
    lanes, monkeypatch, round_robin, alice_next, bob_job, second, bob_first
):
    monkeypatch.setattr(pool, "_LAST_SERVED", {})
    slots = pool._RemoteHostSlots()
    slots.set_capacity(2)
    alice, alice_second, bob = lanes
    wait_in_line(slots, alice, "alice", 1, round_robin)
    wait_in_line(slots, alice_second, "alice", 1, round_robin)
    wait_in_line(slots, bob, "bob", bob_job, round_robin)

    def poll():
        order = [("bob", bob), ("alice", alice_second)] if bob_first else [("alice", alice_second), ("bob", bob)]
        return [user for user, lane in order if lane(slots.acquire)]

    assert not bob(slots.acquire)
    assert alice(slots.acquire)
    # Alice has not claimed yet, so neither her second lane nor Bob can know whose turn is next.
    assert poll() == []
    alice(slots.record_claim, "alice")
    # Both lanes chose their jobs before that claim.
    assert poll() == []
    wait_in_line(slots, alice_second, "alice", alice_next, round_robin)
    wait_in_line(slots, bob, "bob", bob_job, round_robin)
    assert poll() == [second]


@pytest.mark.parametrize("first_to_refresh", ["alice", "bob"])
def test_a_contested_slot_waits_until_every_rival_has_chosen_again(lanes, first_to_refresh):
    slots = pool._RemoteHostSlots()
    slots.set_capacity(2)
    bob, bob_second, alice = lanes
    wait_in_line(slots, bob, "bob", 3, False)
    wait_in_line(slots, bob_second, "bob", 3, False)
    assert bob(slots.acquire)
    wait_in_line(slots, alice, "alice", 2, False)
    bob(slots.record_claim, "bob")

    # Bob's next job is now his retried job 1, older than Alice's job 2.
    refreshes = [(alice, "alice", 2), (bob_second, "bob", 1)]
    if first_to_refresh == "bob":
        refreshes.reverse()
    wait_in_line(slots, *refreshes[0], False)
    assert not alice(slots.acquire)
    assert not bob_second(slots.acquire)
    wait_in_line(slots, *refreshes[1], False)
    assert not alice(slots.acquire)
    assert bob_second(slots.acquire)


def test_a_rival_that_leaves_instead_of_choosing_again_does_not_hold_the_slot(lanes):
    slots = pool._RemoteHostSlots()
    slots.set_capacity(2)
    bob, bob_second, alice = lanes
    wait_in_line(slots, bob, "bob", 1, False)
    wait_in_line(slots, bob_second, "bob", 1, False)
    assert bob(slots.acquire)
    bob(slots.record_claim, "bob")
    wait_in_line(slots, alice, "alice", 2, False)
    assert not alice(slots.acquire)
    bob_second(slots.leave_line)
    assert alice(slots.acquire)


def test_a_lease_released_without_a_claim_costs_no_turn(lanes, monkeypatch):
    monkeypatch.setattr(pool, "_LAST_SERVED", {})
    slots = pool._RemoteHostSlots()
    alice, _, bob = lanes
    wait_in_line(slots, alice, "alice", 1, True)
    wait_in_line(slots, bob, "bob", 2, True)
    assert alice(slots.acquire)
    alice(slots.release)
    assert pool._LAST_SERVED == {}
    # Bob need not wait for the account that gave its lease back.
    assert bob(slots.acquire)
    bob(slots.release)
    wait_in_line(slots, bob, "bob", 2, True)
    wait_in_line(slots, alice, "alice", 1, True)
    assert not bob(slots.acquire)
    assert alice(slots.acquire)


def test_one_account_may_prepare_several_leases_at_once(lanes):
    slots = pool._RemoteHostSlots()
    slots.set_capacity(2)
    for lane in lanes[:2]:
        wait_in_line(slots, lane, "alice", 1, True)
        assert lane(slots.acquire)


def enable_accounts(services, mode):
    services.configuration = SimpleNamespace(multiuser=True, session_queue_mode=mode)
    services.users = SimpleNamespace(get=lambda _user_id: SimpleNamespace(is_active=True))


def queued(item_id, user_id, **fields):
    return SimpleNamespace(item_id=item_id, status="waiting", queue_id="default", user_id=user_id, **fields)


@pytest.mark.parametrize("mode", ["round_robin", "FIFO"])
def test_two_released_host_slots_serve_both_accounts_despite_slow_probes(environment, monkeypatch, mode):  # noqa: F811
    services, items, workers = environment
    enable_accounts(services, mode)
    workers["carol"] = workers["bob"] = workers["alice"]
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 16)
    monkeypatch.setattr(pool, "_configured_remote_capacity", lambda *_: 2)
    monkeypatch.setattr(
        remote_nodes, "_remote_client", lambda *_: SimpleNamespace(get_current_item=lambda: time.sleep(0.1))
    )
    items.clear()
    items.update({1: queued(1, "carol"), 2: queued(2, "carol")})
    busy, release, finished = threading.Barrier(3), threading.Event(), threading.Event()
    order: list[int] = []

    def run(_services, item, *_args):
        order.append(item.item_id)
        if item.user_id == "carol":
            busy.wait(5)
            assert release.wait(5)
        else:
            time.sleep(0.3)
        item.status = "completed"
        if len(order) == 6:
            finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    waiting = threading.Event()
    wait_in_line = pool._RemoteHostSlots.wait_in_line

    def observed_wait(self, waiter):
        wait_in_line(self, waiter)
        if {"alice", "bob"} <= {other.user_id for other in tuple(self._waiting.values())}:
            waiting.set()

    monkeypatch.setattr(pool._RemoteHostSlots, "wait_in_line", observed_wait)
    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        busy.wait(5)
        items.update({3: queued(3, "alice"), 4: queued(4, "bob"), 5: queued(5, "alice"), 6: queued(6, "alice")})
        pool.ensure_remote_worker_pool(services, 3)
        pool.ensure_remote_worker_pool(services, 4)
        assert waiting.wait(5)
        release.set()
        assert finished.wait(10), f"stranded after {order}"
        assert set(order[2:4]) == {3, 4}, order
    finally:
        release.set()


@pytest.fixture
def claims(environment, monkeypatch):  # noqa: F811
    """Use the production claim selection, which the shared environment replaces."""
    services, items, workers = environment
    items.clear()
    monkeypatch.setattr(pool, "_claim_for_worker", CLAIM_FOR_WORKER)
    settings = pool._settings_for_queue_item
    monkeypatch.setattr(
        pool,
        "_settings_for_queue_item",
        lambda item: replace(settings(item), mode=getattr(item, "mode", "Remote Only")),
    )

    def transition(item_id, status, expected, **_kwargs):
        if items[item_id].status not in expected:
            return None
        items[item_id].status = status
        return items[item_id]

    services.session_queue.transition_queue_item_if_status = transition
    return services, items, workers


@pytest.mark.parametrize("local_reservation", [0, 1, 2, 3])
@pytest.mark.parametrize("turns", [{}, {1: 4}, {1: 4, 2: 4}])
def test_a_lane_waits_with_the_job_it_would_claim(claims, turns, local_reservation):
    services, items, workers = claims
    for item_id, mode in [(1, "Distributed"), (2, "Remote Only"), (3, "Distributed"), (4, "Distributed")]:
        items[item_id] = queued(item_id, "alice", mode=mode)
        if mode == "Distributed":
            items[item_id].status = "pending"
    scope = {"queue_id": "default", "user_id": "alice", "worker": workers["alice"], "excluded": set()}
    head: list[tuple[int, int]] = []
    assert pool._has_eligible_item(services, **scope, head=head, turns=dict(turns), local_reservation=local_reservation)
    claimed = pool._claim_for_worker(services, **scope, turns=dict(turns), local_reservation=local_reservation)
    assert [item_id for _, item_id in head] == ([claimed[0].item_id] if claimed else [])


def test_work_reserved_for_local_workers_keeps_a_lane_ready_without_a_job_to_rank(claims):
    services, items, workers = claims
    items[1] = queued(1, "alice", mode="Distributed")
    items[1].status = "pending"
    scope = {"queue_id": "default", "user_id": "alice", "worker": workers["alice"], "excluded": set()}
    head: list[tuple[int, int]] = []
    assert pool._has_eligible_item(services, **scope, head=head, local_reservation=1)
    assert head == []


def test_a_lane_does_not_claim_a_different_job_than_it_waited_with(claims):
    services, items, workers = claims
    items[3] = queued(3, "alice")
    scope = {"queue_id": "default", "user_id": "alice", "worker": workers["alice"], "excluded": set()}
    # Job 1 was canceled, or claimed by a Local worker, after the lane chose it.
    assert pool._claim_for_worker(services, **scope, expected_item_id=1) is None
    assert items[3].status == "waiting"
    assert pool._claim_for_worker(services, **scope, expected_item_id=3)[0].item_id == 3


def test_a_retried_job_does_not_lend_its_age_to_a_newer_one(claims, monkeypatch):
    services, items, workers = claims
    enable_accounts(services, "FIFO")
    workers["carol"] = workers["bob"] = workers["alice"]
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 16)
    items[9] = queued(9, "carol")
    entered, release, finished = (threading.Event() for _ in range(3))
    order: list[int] = []

    def run(_services, item, *_args):
        order.append(item.item_id)
        if item.item_id == 9:
            entered.set()
            assert release.wait(5)
        item.status = "completed"
        if len(order) == 4:
            finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    try:
        assert pool.ensure_remote_worker_pool(services, 9)
        assert entered.wait(5)
        items.update({1: queued(1, "alice"), 2: queued(2, "bob"), 3: queued(3, "alice")})
        alice = pool._RemoteWorkerPool(services, "default", "alice")
        # Job 1 has used its turn, so Alice's next claim is job 3.
        alice._retry_turns[1] = 3
        pool._POOLS[(id(services.session_queue), "default", "alice")] = alice
        pool.ensure_remote_worker_pool(services, 1)
        pool.ensure_remote_worker_pool(services, 2)
        time.sleep(0.3)
        release.set()
        assert finished.wait(10), f"stranded after {order}"
        assert order == [9, 2, 3, 1]
    finally:
        release.set()


def test_local_preference_still_expires_while_another_account_holds_the_host(claims, monkeypatch):
    services, items, workers = claims
    enable_accounts(services, "FIFO")
    workers["bob"] = workers["alice"]
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 16)
    monkeypatch.setattr(pool, "_LOCAL_PREFERENCE_GRACE_SECONDS", 0.2)
    # An idle Local worker that never claims anything.
    monkeypatch.setattr(pool, "_local_worker_reservation", LOCAL_WORKER_RESERVATION)
    services.session_processor = SimpleNamespace(get_available_local_worker_count=lambda: 1)
    items[1] = queued(1, "alice", mode="Distributed")
    items[1].status = "pending"
    items.update({item_id: queued(item_id, "bob") for item_id in range(2, 22)})
    finished = threading.Event()
    order: list[int] = []

    def run(_services, item, *_args):
        order.append(item.item_id)
        time.sleep(0.05)
        item.status = "completed"
        if len(order) == len(items):
            finished.set()
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)
    assert pool.ensure_remote_worker_pool(services, 2)
    assert pool.ensure_remote_worker_pool(services, 1)
    assert finished.wait(15), f"stranded after {order}"
    assert order.index(1) < len(order) - 1, order


@pytest.fixture
def contested_host(claims, monkeypatch):
    """One slot shared by Alice and Bob, with an idle Local worker that never claims anything."""
    services, items, workers = claims
    enable_accounts(services, "FIFO")
    workers["bob"] = workers["alice"]
    monkeypatch.setattr(pool, "_configured_global_capacity", lambda: 16)
    monkeypatch.setattr(pool, "_local_worker_reservation", LOCAL_WORKER_RESERVATION)

    def roots(_services, *, queue_id, user_id, statuses):
        """Order roots as the queue does; the shared environment ignores priority."""
        found = {
            item_id: getattr(item, "priority", 0)
            for item_id, item in tuple(items.items())
            if item.user_id == user_id and item.status in statuses
        }
        return dict(sorted(found.items(), key=lambda root: (-root[1], root[0])))

    monkeypatch.setattr(pool, "_queue_root_priorities", roots)
    idle = [1]
    services.session_processor = SimpleNamespace(get_available_local_worker_count=lambda: idle[0])
    started: dict[int, float] = {}

    def run(_services, item, *_args):
        started[item.item_id] = time.monotonic()
        time.sleep(0.05)
        item.status = "completed"
        return "completed"

    monkeypatch.setattr(pool, "_run_remote_job", run)

    def finish():
        deadline = time.monotonic() + 20
        while any(item.status != "completed" for item in items.values()):
            assert time.monotonic() < deadline, f"stranded after {list(started)}"
            time.sleep(0.01)
        return list(started)

    return services, items, idle, started, finish


def distributed(item_id, user_id, **fields):
    item = queued(item_id, user_id, mode="Distributed", **fields)
    item.status = "pending"
    return item


def test_local_preference_expires_while_the_account_loses_with_other_work(contested_host, monkeypatch):
    services, items, _, _, finish = contested_host
    monkeypatch.setattr(pool, "_LOCAL_PREFERENCE_GRACE_SECONDS", 0.2)
    items[1] = distributed(1, "alice", priority=10)
    items.update({item_id: queued(item_id, "bob", priority=5) for item_id in range(2, 22)})
    items[100] = queued(100, "alice", priority=0)
    assert pool.ensure_remote_worker_pool(services, 2)
    assert pool.ensure_remote_worker_pool(services, 1)
    order = finish()
    # Job 1 outranks Bob's work once an idle Local worker has had its chance to take it.
    assert order.index(1) < 15, order
    assert order[-1] == 100


def test_waiting_with_remote_only_work_does_not_use_up_local_preference(contested_host, monkeypatch):
    services, items, _, started, finish = contested_host
    monkeypatch.setattr(pool, "_LOCAL_PREFERENCE_GRACE_SECONDS", 0.5)
    items.update({item_id: queued(item_id, "bob", priority=5) for item_id in range(2, 32)})
    items[100] = queued(100, "alice", priority=0)
    assert pool.ensure_remote_worker_pool(services, 2)
    assert pool.ensure_remote_worker_pool(services, 100)
    time.sleep(0.8)
    assert 100 not in started
    arrived = time.monotonic()
    items[101] = distributed(101, "alice", priority=10)
    finish()
    assert started[101] - arrived >= 0.45


def test_a_lease_taken_without_a_job_is_given_back_when_a_rival_arrives(contested_host, monkeypatch):
    services, items, idle, _, finish = contested_host
    monkeypatch.setattr(pool, "_LOCAL_PREFERENCE_GRACE_SECONDS", 30)
    probing, bob_waiting, release = (threading.Event() for _ in range(3))

    def probe():
        probing.set()
        assert release.wait(5)

    monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: SimpleNamespace(get_current_item=probe))
    join = pool._RemoteHostSlots.wait_in_line

    def observed_wait(self, waiter):
        join(self, waiter)
        if waiter.user_id == "bob":
            bob_waiting.set()

    monkeypatch.setattr(pool._RemoteHostSlots, "wait_in_line", observed_wait)
    try:
        # Alice's only job is reserved for the Local worker, so she waits without a job to rank.
        items[2] = distributed(2, "alice")
        assert pool.ensure_remote_worker_pool(services, 2)
        assert probing.wait(5)
        items[1] = queued(1, "bob")
        assert pool.ensure_remote_worker_pool(services, 1)
        assert bob_waiting.wait(5)
        idle[0] = 0
        release.set()
        assert finish() == [1, 2]
    finally:
        release.set()


def test_a_claim_during_job_selection_makes_the_choice_stale(claims, monkeypatch):
    services, items, workers = claims
    enable_accounts(services, "FIFO")
    worker = workers["bob"]
    items.update({1: queued(1, "bob"), 3: queued(3, "bob")})
    bob = pool._RemoteWorkerPool(services, "default", "bob")
    bob._retry_turns[1] = 3
    slots = pool._slot_lock(worker)
    exclusions = pool._admission_retry_exclusions
    claimed: list[bool] = []

    def claim_and_requeue(*args):
        # Bob's other lane claims job 3, which is then safely requeued behind job 1.
        if not claimed:
            claimed.append(True)
            with bob._claim_guard:
                bob._retry_turns[3] = 3
                slots.record_claim("bob")
        return exclusions(*args)

    monkeypatch.setattr(pool, "_admission_retry_exclusions", claim_and_requeue)
    waiters = []

    def observed_wait(waiter):
        waiters.append(waiter)
        if len(waiters) == 2:
            bob._stop_event.set()

    monkeypatch.setattr(slots, "wait_in_line", observed_wait)
    monkeypatch.setattr(slots, "acquire", lambda blocking=False: False)
    bob._run_lane(worker)
    first, second = waiters
    assert first.item_id == 3 and first.claims != slots.claim_count()
    assert second.item_id == 1 and second.claims == slots.claim_count()


@pytest.mark.parametrize("capacity_wait", [False, True])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rescan", [False, True])
@pytest.mark.parametrize("existing", ["absent", "immediate", "delayed", "armed-turn", "serviced-turn", "admission"])
def test_a_skipped_wakeup_would_have_changed_nothing(monkeypatch, existing, rescan, full, capacity_wait):
    request = (1, "worker")
    state = pool._PoolScheduler()
    if existing == "admission":
        state.admission_retries[request] = 50.0
    elif existing != "absent":
        state.pending[request] = {
            "immediate": None,
            "delayed": 10.0,
            "armed-turn": pool._CapacityWait(10.0),
            "serviced-turn": pool._CapacityWait(None),
        }[existing]
    if full:
        filler = ((item_id, "worker") for item_id in itertools.count(2))
        while len(state.pending) < pool._MAX_PENDING_SCHEDULE_IDS:
            state.pending[next(filler)] = None
    state.rescan = rescan

    def snapshot():
        pending = [
            (key, (v.deadline, v.retry_due) if isinstance(v, pool._CapacityWait) else v)
            for key, v in state.pending.items()
        ]
        return pending, dict(state.admission_retries), state.rescan

    skipped = pool._has_equivalent_wakeup_locked(state, request, capacity_wait)
    before = snapshot()
    pool._add_pool_request_locked(state, request, pool._CapacityWait(20.0) if capacity_wait else 20.0)
    assert not skipped or snapshot() == before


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


@pytest.mark.parametrize("fault", ["scheduler-exits", "scheduler-cannot-start", "arrivals-while-full"])
def test_a_deferred_batch_recovers_without_another_submission(environment, monkeypatch, fault):  # noqa: F811
    services, items, _ = environment
    jobs = [2, 3, 4, 5, 6, 7]
    items.update({item_id: queued(item_id, "bob") for item_id in jobs})
    entered, release, finished, failed = (threading.Event() for _ in range(4))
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
    schedule, start = pool._schedule_item, threading.Thread.start

    def exit_once(services, request):
        if not failed.is_set():
            failed.set()
            raise SystemExit
        schedule(services, request)

    attempts: list[threading.Thread] = []

    def start_twice_failed(thread):
        # Both immediate attempts fail, leaving recovery to native polling.
        if thread.name == "invokeai-remote-pool-start" and not failed.is_set():
            attempts.append(thread)
            if len(attempts) == 2:
                failed.set()
            raise RuntimeError("can't start new thread")
        start(thread)

    try:
        assert pool.ensure_remote_worker_pool(services, 1)
        assert entered.wait(5)
        if fault == "scheduler-exits":
            monkeypatch.setattr(pool, "_schedule_item", exit_once)
        elif fault == "scheduler-cannot-start":
            monkeypatch.setattr(threading.Thread, "start", start_twice_failed)
        for item_id in jobs:
            pool.ensure_remote_worker_pool(services, item_id)
        if fault == "arrivals-while-full":
            for item_id in range(8, 20):
                items[item_id] = queued(item_id, "bob")
                pool.ensure_remote_worker_pool(services, item_id)
                time.sleep(0.01)
        else:
            assert failed.wait(5)
        release.set()
        deadline = time.monotonic() + 15
        while not finished.wait(0.05) and time.monotonic() < deadline:
            # Native dequeue polls this while the server is idle.
            pool.retry_remote_worker_scheduler(services)
        assert sorted(order) == list(items)
    finally:
        release.set()
