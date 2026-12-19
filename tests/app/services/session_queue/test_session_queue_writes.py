"""The session queue's writes on every backend: enqueueing, claiming, status changes, bulk cancels and deletes, sessions
and history, including what each does while another transaction is in flight.

On MySQL and MariaDB transactions run side by side, so every check-then-write of the queue is one conditional
statement or runs under a lock; the race tests hold one transaction open and show the other waits for it or loses
cleanly. On SQLite every transaction excludes the others, so those tests pass there trivially.
"""

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any, Literal, Optional, cast

import pytest
from pydantic_core import to_jsonable_python
from sqlalchemy import insert, select, update

from invokeai.app.invocations.call_saved_workflow import CallSavedWorkflowInvocation
from invokeai.app.invocations.remote_worker.remote_nodes import AAARemoteWorkerDispatchInvocation
from invokeai.app.invocations.remote_worker.worker_pool import WorkerSpec, _claim_for_worker
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.events.events_common import (
    BatchEnqueuedEvent,
    QueueItemsCanceledEvent,
    QueueItemStatusChangedEvent,
)
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_queue import session_queue_default
from invokeai.app.services.session_queue.session_queue_common import Batch, EnqueueProjectNotFoundError
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.queries import session_queue as queue_queries
from invokeai.app.services.shared.database.queries.locks import DatabaseLock
from invokeai.app.services.shared.database.queries.session_queue import SessionQueueQueries
from invokeai.app.services.shared.database.schema.session_queue import session_queue
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.shared.execution_state_migration import dump_execution_state
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from tests.fixtures.races import waiting, when_called, while_in_flight
from tests.test_nodes import PromptTestInvocation, TestEventService

QUEUE = "default"


@pytest.fixture
def accounts(database: Database) -> None:
    with database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [
                {"user_id": user, "email": f"{user}@example.com", "username": user.title(), "password_hash": "-"}
                for user in ("alice", "bob", "carol")
            ],
        )


@pytest.fixture
def events() -> TestEventService:
    return TestEventService()


def _service(database: Database, events: TestEventService, **config: Any) -> SessionQueue:
    configuration = InvokeAIAppConfig(use_memory_db=True, **config)
    services = SimpleNamespace(
        configuration=configuration,
        events=events,
        logger=logging.getLogger("queue"),
        model_manager=None,
        working_memory_calibration=None,
    )
    queue = SessionQueue(database)
    queue.start(cast(Invoker, SimpleNamespace(services=services)))
    return queue


@pytest.fixture
def queue(database: Database, events: TestEventService, accounts: None) -> SessionQueue:
    return _service(database, events)


def _batch(prompt: str = "test", runs: int = 1, *, key: Optional[str] = None, origin: Optional[str] = None) -> Batch:
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt=prompt))
    return Batch(graph=graph, runs=runs, idempotency_key=key, origin=origin)


def _remote_worker_batch(
    mode: Literal["Distributed", "Remote Only"],
    runs: int = 1,
    *,
    remote_url: str = "http://remote-worker.test:9090",
    key: str | None = None,
) -> Batch:
    graph = Graph()
    graph.add_node(
        AAARemoteWorkerDispatchInvocation(
            id="__irw_remote_worker_dispatch__",
            dispatch_mode=mode,
            remote_url=remote_url,
        )
    )
    graph.add_node(PromptTestInvocation(id="prompt", prompt="test"))
    return Batch(graph=graph, runs=runs, idempotency_key=key)


def _item(
    database: Database,
    *,
    status: str = "pending",
    user_id: str = "alice",
    priority: int = 0,
    origin: Optional[str] = None,
    destination: Optional[str] = None,
    parent_item_id: Optional[int] = None,
    root_item_id: Optional[int] = None,
    prompt: str = "",
    created_at: str = "2026-01-01 00:00:00.000",
    started_at: Optional[str] = None,
) -> int:
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt=prompt))
    session = GraphExecutionState(graph=graph)
    values = {
        "queue_id": QUEUE,
        "batch_id": "batch",
        "session_id": session.id,
        "session": json.dumps(dump_execution_state(session), default=to_jsonable_python),
        "status": status,
        "priority": priority,
        "user_id": user_id,
        "origin": origin,
        "destination": destination,
        "parent_item_id": parent_item_id,
        "root_item_id": root_item_id,
        "created_at": created_at,
        "started_at": started_at,
    }
    with database.begin(write=True) as conn:
        return int(conn.execute(insert(session_queue).values(**values)).inserted_primary_key[0])


def _row(database: Database, item_id: int) -> Optional[dict[str, Any]]:
    with database.begin(write=False) as conn:
        row = conn.execute(select(session_queue).where(session_queue.c.item_id == item_id)).first()
    return row._asdict() if row is not None else None


def _status_events(events: TestEventService) -> list[tuple[int, str]]:
    return [(event.item_id, event.status) for event in events.events if isinstance(event, QueueItemStatusChangedEvent)]


class TestEnqueue:
    def test_an_enqueue_stamps_its_items_and_a_retry_with_its_key_returns_them(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        batch = _batch(runs=2, key="k")
        first = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))
        again = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

        assert (first.enqueued, len(first.item_ids), again.item_ids) == (2, 2, first.item_ids)
        row = _row(database, first.item_ids[0])
        assert row is not None and row["created_at"] == row["updated_at"] and row["status"] == "pending"
        assert queue.get_enqueue_receipt(QUEUE, "k", "alice") is not None
        assert [type(event) for event in events.events].count(BatchEnqueuedEvent) == 1

    def test_an_enqueue_takes_only_what_fits_and_prepends_above_the_pending(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        queue = _service(database, events, max_queue_size=3)
        asyncio.run(queue.enqueue_batch(QUEUE, _batch(runs=2), False, "alice"))
        prepended = asyncio.run(queue.enqueue_batch(QUEUE, _batch(runs=2), True, "bob"))

        assert (prepended.enqueued, prepended.priority) == (1, 1)
        assert queue.get_queue_status(QUEUE).pending == 3

    def test_an_enqueue_for_a_project_of_another_account_is_refused(self, queue: SessionQueue) -> None:
        batch = _batch().model_copy(update={"project_id": "not-alices"})

        with pytest.raises(EnqueueProjectNotFoundError):
            asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

    def test_an_enqueue_waits_for_one_admitting(self, database: Database, queue: SessionQueue) -> None:
        # Two enqueues counting the pending items side by side could both fit into the last free place.
        errors = while_in_flight(
            database,
            lambda q: q.locks.acquire(DatabaseLock.SESSION_QUEUE_ADMISSION),
            lambda: asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")),
        )

        assert errors == []
        assert queue.get_queue_status(QUEUE).pending == 1

    def test_an_enqueue_and_a_retry_share_the_media_protection(self, database: Database, queue: SessionQueue) -> None:
        # The intermediates cleanup holds it exclusively between its check and its delete.
        errors = while_in_flight(
            database,
            lambda q: q.locks.acquire(DatabaseLock.MEDIA_PROTECTION),
            lambda: asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")),
        )

        assert errors == []


class TestRemoteOnlyAdmission:
    @pytest.mark.parametrize("url", ["", "ftp://worker", "not-a-url", "http://user:password@worker"])
    def test_rejects_invalid_remote_only_submission(self, queue: SessionQueue, url: str) -> None:
        from invokeai.app.invocations.remote_worker.worker_pool import RemoteWorkerConfigurationError

        batch = _remote_worker_batch("Remote Only", remote_url=url)
        with pytest.raises(RemoteWorkerConfigurationError):
            asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

        assert queue.get_root_queue_item_ids(QUEUE, "alice", ("pending", "waiting")) == []

    def test_distributed_without_workers_can_render_locally(self, queue: SessionQueue, monkeypatch) -> None:
        from invokeai.app.services.config import config_default

        config = config_default.DefaultInvokeAIAppConfig(remote_workers_enabled=True)
        monkeypatch.setattr(config_default, "get_config", lambda: config)

        batch = _remote_worker_batch("Distributed", remote_url="")
        result = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))
        claimed = queue.dequeue(device="cuda:0")

        assert claimed is not None
        assert claimed.item_id == result.item_ids[0]
        assert claimed.device == "cuda:0"

    def test_existing_empty_remote_only_item_cannot_claim_local_gpu(self, queue: SessionQueue, monkeypatch) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool

        # Seed an invalid persisted item without admission validation.
        with monkeypatch.context() as patch:
            patch.setattr(worker_pool, "validate_remote_worker_batch", lambda graph: None)
            result = asyncio.run(
                queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", remote_url=""), False, "alice")
            )

        assert queue.dequeue(device="cuda:0") is None
        assert queue.dequeue(device="cuda:1") is None

        item = queue.get_queue_item(result.item_ids[0])
        assert item.status == "waiting"
        assert item.device is None

    def test_existing_enqueue_receipt_remains_recoverable(self, queue: SessionQueue, monkeypatch) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool

        batch = _remote_worker_batch("Remote Only", remote_url="", key="legacy-remote-only")

        with monkeypatch.context() as patch:
            patch.setattr(worker_pool, "validate_remote_worker_batch", lambda graph: None)
            original = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

        replay = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

        assert replay.item_ids == original.item_ids
        assert replay.batch.batch_id == original.batch.batch_id


class TestRemoteWorkerBatchParameters:
    @pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("dispatch_mode", "Distributed"),
            ("remote_url", ""),
            ("additional_remote_urls", "invalid-url"),
        ],
    )
    def test_batch_cannot_override_dispatch_configuration(
        self,
        queue: SessionQueue,
        mode: Literal["Distributed", "Remote Only"],
        field_name: str,
        value: str,
    ) -> None:
        from invokeai.app.invocations.remote_worker.worker_pool import RemoteWorkerConfigurationError
        from invokeai.app.services.session_queue.session_queue_common import BatchDatum

        original = _remote_worker_batch(mode)
        batch = Batch(
            graph=original.graph,
            runs=1,
            data=[
                [
                    BatchDatum(
                        node_path="__irw_remote_worker_dispatch__",
                        field_name=field_name,
                        items=[value],
                    )
                ]
            ],
        )

        with pytest.raises(RemoteWorkerConfigurationError, match="Batch parameters cannot modify"):
            asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

        assert queue.get_root_queue_item_ids(QUEUE, "alice", ("pending", "waiting")) == []

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_normal_prompt_batching_remains_supported(self, queue: SessionQueue) -> None:
        from invokeai.app.services.session_queue.session_queue_common import BatchDatum

        original = _remote_worker_batch("Remote Only")
        batch = Batch(
            graph=original.graph,
            runs=1,
            data=[
                [
                    BatchDatum(
                        node_path="prompt",
                        field_name="prompt",
                        items=["first prompt", "second prompt"],
                    )
                ]
            ],
        )

        result = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

        assert len(result.item_ids) == 2
        assert queue.dequeue(device="cuda:0") is None
        assert queue.dequeue(device="cuda:1") is None


class TestRemoteWorkerScheduling:
    @pytest.mark.usefixtures("approved_remote_worker")
    def test_remote_batch_schedules_all_admitted_items(self, queue: SessionQueue, monkeypatch) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        schedule = Mock()
        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)

        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", runs=3), False, "alice"))

        assert len(result.item_ids) == 3
        schedule.assert_called_once()
        assert schedule.call_args.args[0] == result.item_ids

    def test_normal_batch_does_not_schedule_remote_workers(self, queue: SessionQueue, monkeypatch) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        schedule = Mock()
        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)

        asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice"))

        schedule.assert_not_called()

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_retry_schedules_new_item_not_original(self, queue: SessionQueue, monkeypatch) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        schedule = Mock()
        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)

        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))

        original_id = result.item_ids[0]
        queue.cancel_queue_item(original_id)
        schedule.reset_mock()

        retry = queue.retry_items_by_id(QUEUE, [original_id])

        assert len(retry.retried_items) == 1
        new_id = retry.retried_items[0].item_id
        assert new_id != original_id

        schedule.assert_called_once()
        assert schedule.call_args.args[0] == [new_id]
        assert queue.get_queue_item(new_id).status == "pending"

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_recovery_schedules_pending_and_waiting_roots(self, queue: SessionQueue, monkeypatch) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        schedule = Mock()
        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)

        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", runs=3), False, "alice"))

        pending, waiting, canceled = result.item_ids

        assert queue.transition_queue_item_if_status(waiting, "waiting", ("pending",)) is not None
        queue.cancel_queue_item(canceled)
        schedule.reset_mock()

        queue.recover_remote_worker_pools()

        schedule.assert_called_once()
        assert set(schedule.call_args.args[0]) == {pending, waiting}


class TestDequeue:
    @pytest.mark.usefixtures("approved_remote_worker")
    def test_remote_only_never_claims_either_local_gpu(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", runs=2), False, "alice"))

        # Both local worker threads observe Remote Only items but must NOT claim them.
        assert queue.dequeue(device="cuda:0") is None
        assert queue.dequeue(device="cuda:1") is None
        assert _status_events(events) == [(item_id, "waiting") for item_id in result.item_ids]
        for item_id in result.item_ids:
            row = _row(database, item_id)
            assert row is not None and row["status"] == "waiting" and row["device"] is None

        # The first waiting item remains claimable by a real remote lane.
        worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
        # The pool uses the queue service directly; no actual GPU or HTTP worker is required here.
        services = SimpleNamespace(session_queue=queue)
        claimed = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
        assert claimed is not None and claimed[0].item_id == result.item_ids[0]
        row = _row(database, result.item_ids[0])
        assert row is not None and row["status"] == "in_progress" and row["device"] == "remote:Remote 1"

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_remote_only_does_not_block_an_ordinary_local_job(self, database: Database, queue: SessionQueue) -> None:
        remote = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
        local = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice"))

        claimed = queue.dequeue(device="cuda:1")
        assert claimed is not None and claimed.item_id == local.item_ids[0]
        assert claimed.device == "cuda:1"
        parked = _row(database, remote.item_ids[0])
        assert parked is not None and parked["status"] == "waiting" and parked["device"] is None

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_distributed_work_is_still_claimable_locally(self, queue: SessionQueue) -> None:
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Distributed"), False, "alice"))
        claimed = queue.dequeue(device="cuda:0")
        assert claimed is not None and claimed.item_id == result.item_ids[0]
        assert claimed.device == "cuda:0"

    def test_a_claim_records_its_start_and_device_and_signals_once(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        item_id = _item(database)

        claimed = queue.dequeue(device="cuda:1")

        assert claimed is not None and (claimed.item_id, claimed.status, claimed.device) == (
            item_id,
            "in_progress",
            "cuda:1",
        )
        row = _row(database, item_id)
        assert row is not None and row["started_at"] is not None and row["status_sequence"] == 1
        assert _status_events(events) == [(item_id, "in_progress")]
        assert queue.dequeue() is None

    def test_two_workers_never_claim_one_item(
        self, database: Database, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The second worker claims the item the first one chose, before the first claims it: the first then
        # loses its claim and takes the next item.
        first_item, second_item = _item(database), _item(database)
        real = SessionQueue._apply_device_affinity
        claimed_by_other: list[Any] = []

        def other_worker_first(self: SessionQueue, candidate: Any, resident_keys: set[str]) -> Any:
            if not claimed_by_other:
                claimed_by_other.append(None)
                claimed_by_other[0] = queue.dequeue(device="other")
            return real(self, candidate, resident_keys)

        monkeypatch.setattr(SessionQueue, "_apply_device_affinity", other_worker_first)

        mine = queue.dequeue(device="mine")

        other = claimed_by_other[0]
        assert other is not None and mine is not None
        assert {other.item_id, mine.item_id} == {first_item, second_item}
        assert (other.device, mine.device) == ("other", "mine")

    def test_round_robin_serves_the_account_served_longest_ago(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        queue = _service(database, events, multiuser=True, session_queue_mode="round_robin")
        _item(database, user_id="alice", status="completed", started_at="2026-01-02 00:00:00.000")
        _item(database, user_id="bob", status="completed", started_at="2026-01-01 00:00:00.000")
        _item(database, user_id="alice", priority=5)
        _item(database, user_id="bob", priority=0)
        bobs_best = _item(database, user_id="bob", priority=1)

        served = queue.dequeue()

        assert served is not None and served.item_id == bobs_best

    def test_a_worker_prefers_an_item_whose_models_it_has_loaded(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        queue = _service(database, events, multiuser=True, session_queue_mode="round_robin")
        cache = SimpleNamespace(cached_model_keys=lambda: ["model-key-b"])
        queue._SessionQueue__invoker.services.model_manager = SimpleNamespace(  # type: ignore[attr-defined]
            load=SimpleNamespace(ram_caches={"cuda:0": cache})
        )
        _item(database, prompt="model-key-a")
        warm = _item(database, prompt="model-key-b")

        served = queue.dequeue(device="cuda:0")

        assert served is not None and served.item_id == warm


class TestStatusChanges:
    def test_a_finish_stamps_its_time_and_a_finished_item_stays_finished(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        item_id = _item(database, status="in_progress")

        completed = queue.complete_queue_item(item_id)
        canceled = queue.cancel_queue_item(item_id)

        assert (completed.status, canceled.status) == ("completed", "completed")
        row = _row(database, item_id)
        assert row is not None and row["completed_at"] is not None and row["status_sequence"] == 1
        assert _status_events(events) == [(item_id, "completed")]

    def test_a_status_change_racing_another_loses_cleanly(self, database: Database, queue: SessionQueue) -> None:
        # The other transaction completes the item but has not committed: the cancel waits, then finds it finished.
        item_id = _item(database, status="in_progress")
        outcomes: list[tuple[Any, bool]] = []

        def cancel() -> None:
            outcomes.append(queue._transition_queue_item_status(item_id, "canceled"))

        errors = while_in_flight(database, lambda q: q.session_queue.transition(item_id, "completed"), cancel)

        assert errors == []
        ((item, changed),) = outcomes
        assert (item.status, changed) == ("completed", False)

    def test_a_move_to_in_progress_stamps_its_start(self, database: Database) -> None:
        item_id = _item(database, status="waiting")

        exists, changed = database.queries.session_queue.transition(item_id, "in_progress", device="cpu")

        assert exists and changed is not None
        assert (changed["status"], changed["device"], changed["completed_at"]) == ("in_progress", "cpu", None)
        assert changed["started_at"] is not None

    def test_startup_cancels_interrupted_chains(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        root = _item(database, status="waiting")
        child = _item(database, status="in_progress", parent_item_id=root, root_item_id=root)
        sibling = _item(database, status="pending", parent_item_id=root, root_item_id=root)
        unrelated = _item(database, status="pending")

        _service(database, events)

        statuses = {item_id: (_row(database, item_id) or {})["status"] for item_id in (root, child, sibling, unrelated)}
        assert statuses == {root: "canceled", child: "canceled", sibling: "canceled", unrelated: "pending"}


class TestBulk:
    def test_cancel_by_origin_takes_its_wildcards_as_written_and_signals_running_items_one_by_one(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        waiting = _item(database, origin="canvas_1", user_id="alice")
        bobs = _item(database, origin="Canvas_2", user_id="bob")
        running = _item(database, origin="canvas_3", status="in_progress")
        _item(database, origin="canvasX", user_id="alice")
        _item(database, origin="canvas_4", status="completed")

        result = queue.cancel_by_queue_id(QUEUE, origin_prefix="canvas_")

        assert result.canceled == 3
        bulk = [event for event in events.events if isinstance(event, QueueItemsCanceledEvent)]
        assert [event.canceled_item_ids_by_user for event in bulk] == [{"alice": [waiting], "bob": [bobs]}]
        assert _status_events(events) == [(running, "canceled")]

    def test_cancel_by_batch_cancels_only_the_batchs_items(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        first = asyncio.run(queue.enqueue_batch(QUEUE, _batch(runs=2), False, "alice"))
        second = asyncio.run(queue.enqueue_batch(QUEUE, _batch(runs=2), False, "alice"))

        result = queue.cancel_by_batch_ids(QUEUE, [first.batch.batch_id])

        assert result.canceled == 2
        assert [queue.get_queue_item(item_id).status for item_id in first.item_ids] == ["canceled", "canceled"]
        assert [queue.get_queue_item(item_id).status for item_id in second.item_ids] == ["pending", "pending"]

    def test_cancel_all_except_current_spares_the_running_chain(self, database: Database, queue: SessionQueue) -> None:
        root = _item(database, status="waiting")
        _item(database, status="in_progress", parent_item_id=root, root_item_id=root)
        next_child = _item(database, status="pending", parent_item_id=root, root_item_id=root)
        other = _item(database, status="pending")

        result = queue.cancel_all_except_current(QUEUE)

        assert result.canceled == 1
        assert (_row(database, other) or {})["status"] == "canceled"
        assert (_row(database, next_child) or {})["status"] == "pending"

    def test_delete_by_destination_deletes_running_items_after_canceling_them(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        running = _item(database, destination="canvas", status="in_progress")
        waiting = _item(database, destination="canvas")
        kept = _item(database, destination="gallery")

        result = queue.delete_by_destination(QUEUE, "canvas")

        assert result.deleted == 2
        assert (_row(database, running), _row(database, waiting)) == (None, None)
        assert _row(database, kept) is not None
        bulk = [event for event in events.events if isinstance(event, QueueItemsCanceledEvent)]
        assert [event.canceled_item_ids for event in bulk] == [[waiting]]

    def test_clear_cancels_the_accounts_running_items_and_deletes_only_its_own(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        alices = [_item(database, status="in_progress"), _item(database)]
        bobs = _item(database, user_id="bob", status="in_progress")

        result = queue.clear(QUEUE, user_id="alice")

        assert result.deleted == 2
        assert [_row(database, item_id) for item_id in alices] == [None, None]
        assert (_row(database, bobs) or {})["status"] == "in_progress"
        assert _status_events(events) == [(alices[0], "canceled")]

    def test_prune_keeps_history_an_active_workflow_call_still_needs(
        self, database: Database, queue: SessionQueue
    ) -> None:
        root = _item(database, status="waiting")
        needed = _item(database, status="completed", parent_item_id=root, root_item_id=root)
        old = [_item(database, status=status) for status in ("completed", "failed", "canceled")]
        pending = _item(database)

        assert queue.prune(QUEUE).deleted == 3
        assert [_row(database, item_id) for item_id in old] == [None, None, None]
        assert all(_row(database, item_id) is not None for item_id in (root, needed, pending))

    def test_history_is_pruned_to_its_latest_items(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        finished = [_item(database, status="completed") for _ in range(4)]
        with database.begin(write=True) as conn:
            for day, item_id in enumerate(finished):
                conn.execute(
                    update(session_queue)
                    .where(session_queue.c.item_id == item_id)
                    .values(completed_at=f"2026-01-0{day + 1} 00:00:00.000")
                )

        _service(database, events, max_queue_history=2)

        assert [_row(database, item_id) is not None for item_id in finished] == [False, False, True, True]


class TestSessions:
    def test_every_session_write_moves_the_revision(self, database: Database, queue: SessionQueue) -> None:
        item_id = _item(database, status="in_progress")
        session = queue.get_queue_item(item_id).session

        queue.save_queue_item_session(item_id, session)
        queue.save_queue_item_session(item_id, session)

        assert (_row(database, item_id) or {})["session_revision"] == 2
        assert queue._save_queue_item_session_if_active(item_id, session) is True
        queue.complete_queue_item(item_id)
        assert queue._save_queue_item_session_if_active(item_id, session) is False

    def test_a_session_write_shares_the_media_protection(self, database: Database, queue: SessionQueue) -> None:
        item_id = _item(database, status="in_progress")
        session = queue.get_queue_item(item_id).session

        errors = while_in_flight(
            database,
            lambda q: q.locks.acquire(DatabaseLock.MEDIA_PROTECTION),
            lambda: queue.save_queue_item_session(item_id, session),
        )

        assert errors == []

    def test_a_parent_waits_for_its_children_only_with_the_session_it_was_read_with(self, database: Database) -> None:
        item_id = _item(database, status="in_progress")
        stored = (_row(database, item_id) or {})["session"]

        stale = database.queries.session_queue.wait_for_children(item_id, session="{}", expected_session="other")
        waited = database.queries.session_queue.wait_for_children(item_id, session="{}", expected_session=stored)

        row = _row(database, item_id) or {}
        assert (stale, waited) == (False, True)
        assert (row["status"], row["session"], row["session_revision"]) == ("waiting", "{}", 1)

    def test_a_retry_enqueues_failed_roots_once(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        failed = _item(database, status="failed")
        _item(database, status="pending")

        result = queue.retry_items_by_id(QUEUE, [failed, failed, 404])

        assert result.retried_item_ids == [failed]
        assert queue.get_queue_status(QUEUE).pending == 2


def _session_json(session: GraphExecutionState) -> str:
    return json.dumps(dump_execution_state(session), default=to_jsonable_python)


def _waiting_parent(database: Database, children: int = 2) -> tuple[int, list[GraphExecutionState]]:
    """An item in progress whose session waits on a workflow call with `children` child sessions to enqueue."""
    graph = Graph()
    graph.add_node(CallSavedWorkflowInvocation(id="call-node", workflow_id="workflow-a"))
    parent_session = GraphExecutionState(graph=graph)
    invocation = parent_session.next()
    frame = parent_session.build_workflow_call_frame(invocation.id, invocation.workflow_id)
    parent_session.begin_waiting_on_workflow_call(frame)
    child_sessions = [parent_session.create_child_workflow_execution_state(Graph(), frame) for _ in range(children)]
    parent_session.attach_waiting_workflow_call_child_sessions(child_sessions)
    parent = _item(database, status="in_progress")
    with database.begin(write=True) as conn:
        conn.execute(
            update(session_queue).where(session_queue.c.item_id == parent).values(session=_session_json(parent_session))
        )
    return parent, child_sessions


def _pending_values(parent: Optional[int] = None) -> dict[str, Any]:
    session = GraphExecutionState(graph=Graph())
    return {
        "queue_id": QUEUE,
        "batch_id": "other",
        "session_id": session.id,
        "session": _session_json(session),
        "status": "pending",
        "user_id": "bob",
        "parent_item_id": parent,
        "root_item_id": parent,
    }


class TestRaces:
    """What a write does while another transaction is in flight; on SQLite the other one has to wait anyway."""

    def test_capacity_is_recounted_after_admission_waits(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        # An enqueue that counted the free places before another filled them must not overfill the queue.
        queue = _service(database, events, max_queue_size=2)

        def fill(q: Queries) -> None:
            q.locks.acquire(DatabaseLock.SESSION_QUEUE_ADMISSION)
            for _ in range(2):
                q.session_queue.insert_item(_pending_values())

        errors = while_in_flight(
            database, fill, lambda: asyncio.run(queue.enqueue_batch(QUEUE, _batch(runs=2), False, "alice"))
        )

        assert errors == []
        assert queue.get_queue_status(QUEUE).pending == 2

    def test_an_all_or_none_enqueue_takes_no_place_once_its_items_no_longer_fit(
        self, database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Another admission takes two of three places between the enqueue's survey and its own admission, where one of
        # its two items would still fit. Committed in between, the fill is seen only by the recount, on every backend.
        queue = _service(database, events, max_queue_size=3)
        prepare = session_queue_default.prepare_values_to_insert

        def fill(q: Queries) -> None:
            q.locks.acquire(DatabaseLock.SESSION_QUEUE_ADMISSION)
            for _ in range(2):
                q.session_queue.insert_item(_pending_values())

        def prepare_while_another_admits(*args: Any, **kwargs: Any) -> Any:
            database.queries.run(fill)
            return prepare(*args, **kwargs)

        monkeypatch.setattr(session_queue_default, "prepare_values_to_insert", prepare_while_another_admits)
        batch = _batch(runs=2, key="whole")

        result = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice", all_or_none=True))

        assert (result.requested, result.enqueued, result.item_ids) == (2, 0, [])
        assert queue.get_queue_status(QUEUE).pending == 2
        assert queue.get_enqueue_receipt(QUEUE, "whole", "alice") is None

    @pytest.mark.parametrize("lock", [DatabaseLock.SESSION_QUEUE_ADMISSION, DatabaseLock.MEDIA_PROTECTION])
    def test_a_retry_waits_for_the_admission_and_the_cleanup(
        self, database: Database, queue: SessionQueue, lock: DatabaseLock
    ) -> None:
        failed = _item(database, status="failed")

        errors = while_in_flight(
            database, lambda q: q.locks.acquire(lock), lambda: queue.retry_items_by_id(QUEUE, [failed])
        )

        assert errors == []

    @pytest.mark.parametrize("lock", [DatabaseLock.SESSION_QUEUE_ADMISSION, DatabaseLock.MEDIA_PROTECTION])
    def test_a_child_enqueue_waits_for_the_admission_and_the_cleanup(
        self, database: Database, queue: SessionQueue, lock: DatabaseLock
    ) -> None:
        parent, child_sessions = _waiting_parent(database)

        errors = while_in_flight(
            database,
            lambda q: q.locks.acquire(lock),
            lambda: queue.enqueue_workflow_call_children(
                queue.get_queue_item(parent), [(session, None) for session in child_sessions]
            ),
        )

        assert errors == []

    def test_a_child_completion_shares_the_media_protection(self, database: Database, queue: SessionQueue) -> None:
        parent, child_sessions = _waiting_parent(database)
        children = queue.enqueue_workflow_call_children(
            queue.get_queue_item(parent), [(session, None) for session in child_sessions]
        )
        queue.complete_queue_item(children[0].item_id)

        errors = while_in_flight(
            database,
            lambda q: q.locks.acquire(DatabaseLock.MEDIA_PROTECTION),
            lambda: queue.record_workflow_call_child_completion(parent, children[0].item_id, {"r": 1}),
        )

        assert errors == []

    def test_two_children_completing_at_once_both_record(
        self, database: Database, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The second records into the session the first wrote, not into the one both read.
        parent, child_sessions = _waiting_parent(database)
        children = queue.enqueue_workflow_call_children(
            queue.get_queue_item(parent), [(session, None) for session in child_sessions]
        )
        for child in children:
            queue.complete_queue_item(child.item_id)
        results: list[Any] = []
        ended = when_called(
            monkeypatch,
            SessionQueueQueries,
            "set_session",
            lambda: results.append(queue.record_workflow_call_child_completion(parent, children[1].item_id, {"r": 2})),
        )

        results.append(queue.record_workflow_call_child_completion(parent, children[0].item_id, {"r": 1}))

        assert ended() == []
        execution = queue.get_queue_item(parent).session.waiting_workflow_call_execution
        assert execution is not None
        assert set(execution.completed_child_item_ids) == {children[0].item_id, children[1].item_id}
        assert sum(result is not None and result.should_resume for result in results) == 1

    def test_a_bulk_cancel_does_not_report_an_item_claimed_meanwhile(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        # The claim in flight wins: the bulk cancel must neither name the item in its event nor count it twice.
        claimed = _item(database)
        outcomes: list[Any] = []

        errors = while_in_flight(
            database,
            lambda q: q.session_queue.claim(claimed, "gpu"),
            lambda: outcomes.append(queue.cancel_by_queue_id(QUEUE)),
        )

        assert errors == []
        (result,) = outcomes
        bulk = [event for event in events.events if isinstance(event, QueueItemsCanceledEvent)]
        assert (result.canceled, [item for event in bulk for item in event.canceled_item_ids]) == (1, [])
        assert (_row(database, claimed) or {})["status"] == "canceled"

    def test_a_claim_waits_for_a_cancel_of_everything_but_the_running_chains(
        self, database: Database, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The cancel locks its rows before it reads which chains run: a worker claiming one of them meanwhile waits,
        # and then finds it canceled, instead of starting a child whose parent the cancel takes away.
        _item(database, status="in_progress", user_id="bob")
        parent = _item(database, status="waiting")
        child = _item(database, parent_item_id=parent, root_item_id=parent)
        real_current_chain = queue_queries._current_chain
        claims: list[Any] = []

        def current_chain_then_claim(conn: Any, queue_id: str) -> set[int]:
            if not claims:
                claims.append(waiting(lambda: database.queries.session_queue.claim(child, "gpu")))
            return real_current_chain(conn, queue_id)

        monkeypatch.setattr(queue_queries, "_current_chain", current_chain_then_claim)

        queue.cancel_all_except_current(QUEUE)

        assert claims[0]() == []
        assert [(_row(database, item_id) or {})["status"] for item_id in (parent, child)] == ["canceled", "canceled"]

    @pytest.mark.parametrize("operation", ["cancel", "delete"])
    def test_the_children_a_running_item_enqueues_meanwhile_are_spared(
        self, database: Database, queue: SessionQueue, operation: str
    ) -> None:
        # The running item enqueues its children and waits for them while the cancel or delete is in flight: the
        # chains are read after the rows are locked, so the children and the parent count as running.
        parent = _item(database, status="in_progress")
        children: list[int] = []

        def enqueue_children(q: Queries) -> None:
            children.extend(q.session_queue.insert_item(_pending_values(parent)) for _ in range(2))
            q.session_queue.transition(parent, "waiting")

        change = queue.cancel_all_except_current if operation == "cancel" else queue.delete_all_except_current

        errors = while_in_flight(database, enqueue_children, lambda: change(QUEUE))

        assert errors == []
        assert [(_row(database, item_id) or {}).get("status") for item_id in children] == ["pending", "pending"]


class TestStamps:
    def test_a_bulk_cancel_and_a_startup_cancel_stamp_completion(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        queue = _service(database, events)
        bulk = _item(database)
        queue.cancel_by_queue_id(QUEUE)
        interrupted = _item(database, status="in_progress")

        _service(database, events)

        for item_id in (bulk, interrupted):
            row = _row(database, item_id) or {}
            assert row["status"] == "canceled" and row["completed_at"] is not None

    def test_a_status_change_moves_updated_at(self, database: Database, queue: SessionQueue) -> None:
        item_id = _item(database, status="in_progress")
        with database.begin(write=True) as conn:
            conn.execute(
                update(session_queue)
                .where(session_queue.c.item_id == item_id)
                .values(updated_at="2020-01-01 00:00:00.000")
            )

        queue.complete_queue_item(item_id)

        assert (_row(database, item_id) or {})["updated_at"] > "2020-01-01 00:00:00.000"


class TestScopes:
    def test_a_prune_of_an_account_keeps_the_others_history(self, database: Database, queue: SessionQueue) -> None:
        alices = _item(database, status="completed")
        bobs = _item(database, status="completed", user_id="bob")

        assert queue.prune(QUEUE, user_id="alice").deleted == 1
        assert (_row(database, alices), _row(database, bobs) is not None) == (None, True)

    def test_delete_all_except_current_keeps_history(self, database: Database, queue: SessionQueue) -> None:
        done = _item(database, status="completed")
        waiting_item = _item(database)

        assert queue.delete_all_except_current(QUEUE).deleted == 1
        assert (_row(database, done) is not None, _row(database, waiting_item)) == (True, None)

    def test_capacity_counts_only_pending_items(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        queue = _service(database, events, max_queue_size=1)
        _item(database, status="completed")

        assert asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).enqueued == 1

    def test_startup_keeps_finished_chain_items_and_cancels_lone_waiting_items_and_orphans(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        root = _item(database, status="waiting")
        done_child = _item(database, status="completed", parent_item_id=root, root_item_id=root)
        next_child = _item(database, status="pending", parent_item_id=root, root_item_id=root)
        orphan_parent = _item(database, status="waiting", parent_item_id=10**9)
        orphan_child = _item(database, status="pending", parent_item_id=orphan_parent)

        _service(database, events)

        statuses = [
            (_row(database, item_id) or {})["status"]
            for item_id in (root, done_child, next_child, orphan_parent, orphan_child)
        ]
        assert statuses == ["canceled", "completed", "canceled", "canceled", "canceled"]

    def test_fifo_serves_the_highest_priority_first(
        self, database: Database, events: TestEventService, accounts: None
    ) -> None:
        queue = _service(database, events, session_queue_mode="FIFO")
        _item(database, priority=0)
        high = _item(database, priority=5)

        served = queue.dequeue()

        assert served is not None and served.item_id == high

    def test_a_status_event_carries_its_batch_counts(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        first, _ = _item(database), _item(database)

        queue.cancel_queue_item(first)

        (event,) = [event for event in events.events if isinstance(event, QueueItemStatusChangedEvent)]
        assert (event.batch_status.batch_id, event.batch_status.canceled, event.batch_status.pending) == ("batch", 1, 1)

    def test_an_enqueue_event_goes_to_its_owner(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "bob"))

        (event,) = [event for event in events.events if isinstance(event, BatchEnqueuedEvent)]
        assert event.user_id == "bob"


class TestExtraExecutionLanes:
    """Worker-pool database queries/claims must preserve the normal queue's concurrency rules."""

    def test_root_candidates_are_user_and_status_scoped(self, database: Database, queue: SessionQueue) -> None:
        first = _item(database, user_id="alice", priority=3)
        second = _item(database, user_id="alice", status="waiting")
        _item(database, user_id="bob", priority=9)
        _item(database, user_id="alice", status="completed")
        _item(database, user_id="alice", parent_item_id=first, root_item_id=first)
        assert queue.get_root_queue_item_ids("default", "alice", ("pending", "waiting")) == [first, second]
        assert queue.get_root_queue_item_ids("default", "alice", ()) == []

    def test_parking_and_claiming_waiting_item(self, database: Database, queue: SessionQueue) -> None:
        item_id = _item(database)
        assert queue.transition_queue_item_if_status(item_id, "waiting", ("pending",)) is not None
        assert queue.dequeue() is None  # Remote Only waiting items are not local work.
        claimed = queue.transition_queue_item_if_status(item_id, "in_progress", ("waiting",), device="remote:R1")
        assert claimed is not None and claimed.status == "in_progress" and claimed.device == "remote:R1"
        queue.cancel_queue_item(item_id)
        assert queue.transition_queue_item_if_status(item_id, "pending", ("in_progress",)) is None
        assert queue.get_queue_item(item_id).status == "canceled"

    def test_two_lanes_claim_same_item_once(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        import threading

        item_id = _item(database)
        barrier = threading.Barrier(6)
        results: list[bool] = []
        errors: list[Exception] = []

        def attempt() -> None:
            try:
                barrier.wait(timeout=10)
                claimed = queue.transition_queue_item_if_status(
                    item_id, "in_progress", ("pending",), device="remote:R1"
                )
                results.append(claimed is not None)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=attempt) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert not errors
        assert len(results) == 6 and results.count(True) == 1
        assert _status_events(events).count((item_id, "in_progress")) == 1


class TestRemoteWorkerStartupRecovery:
    @pytest.mark.usefixtures("approved_remote_worker")
    def test_only_unstarted_remote_only_items_are_restored(self, queue: SessionQueue, monkeypatch) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())

        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", runs=5), False, "alice"))

        parked, interrupted_waiting, active, pending, canceled = result.item_ids

        queue.transition_queue_item_if_status(parked, "waiting", ("pending",))

        queue.transition_queue_item_if_status(interrupted_waiting, "in_progress", ("pending",))
        queue.transition_queue_item_if_status(interrupted_waiting, "waiting", ("in_progress",))

        queue.transition_queue_item_if_status(active, "in_progress", ("pending",), device="remote:Worker")

        queue.cancel_queue_item(canceled)

        ordinary = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids[0]

        queue.transition_queue_item_if_status(ordinary, "waiting", ("pending",))

        queue._restore_unstarted_remote_only_items()
        queue._set_in_progress_to_canceled()

        assert queue.get_queue_item(parked).status == "pending"
        assert queue.get_queue_item(pending).status == "pending"
        assert queue.get_queue_item(interrupted_waiting).status == "canceled"
        assert queue.get_queue_item(active).status == "canceled"
        assert queue.get_queue_item(canceled).status == "canceled"
        assert queue.get_queue_item(ordinary).status == "canceled"


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_security_rejects_unauthorized_remote_batch_before_enqueue(queue: SessionQueue, monkeypatch, mode) -> None:
    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

    policy = WorkerDestinationPolicy([], {})
    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: policy)
    batch = _remote_worker_batch(mode, remote_url="http://192.168.1.100:9090")
    with pytest.raises(worker_pool.RemoteWorkerConfigurationError, match="not authorized"):
        asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))
    assert queue.dequeue(device="cuda:0") is None


@pytest.fixture
def approved_remote_worker(monkeypatch):
    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

    policy = WorkerDestinationPolicy(
        ["http://remote-worker.test:9090"],
        {"remote-worker.test": ["192.0.2.10"]},
    )
    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: policy)


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_retry_skips_revoked_worker_without_blocking_local_retry(queue: SessionQueue, monkeypatch, mode) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

    schedule = Mock()
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    remote_id = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode), False, "alice")).item_ids[0]
    local_id = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids[0]
    queue.cancel_queue_item(remote_id)
    queue.cancel_queue_item(local_id)
    schedule.reset_mock()
    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: WorkerDestinationPolicy([], {}))

    retry = queue.retry_items_by_id(QUEUE, [remote_id])
    assert not retry.retried_items
    assert all(not call.args[0] for call in schedule.call_args_list)
    schedule.reset_mock()
    assert queue.get_queue_item(remote_id).status == "canceled"
    assert queue.dequeue(device="cuda:0") is None

    retry = queue.retry_items_by_id(QUEUE, [remote_id, local_id])
    assert len(retry.retried_items) == 1
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None
    assert claimed.item_id == retry.retried_items[0].item_id
    assert claimed.retried_from_item_id == local_id
    assert queue.get_queue_item(remote_id).status == "canceled"


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("status", ["pending", "waiting"])
def test_revoked_unstarted_remote_only_job_fails_atomically(queue: SessionQueue, monkeypatch, status) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
    item_id = result.item_ids[0]
    if status == "waiting":
        assert queue.transition_queue_item_if_status(item_id, "waiting", ("pending",)) is not None
    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: WorkerDestinationPolicy([], {}))
    services = SimpleNamespace(session_queue=queue)
    assert worker_pool.ensure_remote_worker_pool(services, item_id) is False
    item = queue.get_queue_item(item_id)
    assert item.status == "failed"
    assert item.device is None
    assert item.error_type == "RemoteWorkerConfigurationError"
    assert "no longer authorized" in item.error_message
    assert worker_pool.ensure_remote_worker_pool(services, item_id) is False
    assert queue.dequeue(device="cuda:0") is None


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("status", ["canceled", "in_progress", "waiting"])
def test_revoked_job_failure_does_not_overwrite_started_or_canceled_item(
    queue: SessionQueue, monkeypatch, status
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
    item_id = result.item_ids[0]
    if status == "canceled":
        queue.cancel_queue_item(item_id)
    else:
        assert (
            queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",), device="remote:Worker")
            is not None
        )
        if status == "waiting":
            assert queue.transition_queue_item_if_status(item_id, "waiting", ("in_progress",)) is not None
    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: WorkerDestinationPolicy([], {}))
    assert worker_pool.ensure_remote_worker_pool(SimpleNamespace(session_queue=queue), item_id) is False
    # Exercise the database guard itself, even if the scheduler observes the newer status first.
    assert (
        queue.transition_queue_item_if_status(
            item_id,
            "failed",
            ("pending", "waiting"),
            error_type="RemoteWorkerConfigurationError",
            error_message="Revoked",
            require_unstarted=True,
        )
        is None
    )
    item = queue.get_queue_item(item_id)
    assert item.status == status
    assert item.error_type != "RemoteWorkerConfigurationError"


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_master_switch_rejects_queue_submission(queue: SessionQueue, monkeypatch, mode) -> None:
    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.services.config import config_default

    url = "http://192.168.1.100:9090"
    config = config_default.DefaultInvokeAIAppConfig(remote_workers_enabled=False, remote_worker_allowed_urls=[url])
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    with pytest.raises(worker_pool.RemoteWorkerConfigurationError, match="disabled by the administrator"):
        asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode, remote_url=url), False, "alice"))
    assert queue.dequeue(device="cuda:0") is None
    local_id = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids[0]
    assert queue.dequeue(device="cuda:0").item_id == local_id


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_master_switch_rechecks_persisted_jobs(queue: SessionQueue, monkeypatch, mode) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.services.config import config_default

    url = "http://192.168.1.100:9090"
    config = config_default.DefaultInvokeAIAppConfig(remote_workers_enabled=True, remote_worker_allowed_urls=[url])
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    item_id = asyncio.run(
        queue.enqueue_batch(QUEUE, _remote_worker_batch(mode, remote_url=url), False, "alice")
    ).item_ids[0]
    config.remote_workers_enabled = False
    assert not worker_pool.ensure_remote_worker_pool(SimpleNamespace(session_queue=queue), item_id)
    if mode == "Remote Only":
        item = queue.get_queue_item(item_id)
        assert item.status == "failed"
        assert "disabled by the administrator" in item.error_message
        assert queue.dequeue(device="cuda:0") is None
    else:
        assert queue.dequeue(device="cuda:0").item_id == item_id
