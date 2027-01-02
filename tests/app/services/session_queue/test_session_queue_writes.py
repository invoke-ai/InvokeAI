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
from invokeai.app.services.config import config_default
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.events.events_common import (
    BatchEnqueuedEvent,
    QueueClearedEvent,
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
    config.setdefault("remote_workers_enabled", config_default.get_config().remote_workers_enabled)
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
    remote_only: bool = False,
) -> int:
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt=prompt))
    if remote_only:
        graph.add_node(
            AAARemoteWorkerDispatchInvocation(
                id="__irw_remote_worker_dispatch__",
                dispatch_mode="Remote Only",
                remote_url="http://remote-worker.test:9090",
            )
        )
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


def test_matches_in_progress_claim_reads_current_identity(database: Database, queue: SessionQueue) -> None:
    item_id = _item(database, status="in_progress")

    def matches(sequence=0, user_id="alice", queue_id=QUEUE):
        return queue.matches_in_progress_claim(
            item_id=item_id, queue_id=queue_id, user_id=user_id, status_sequence=sequence
        )

    assert matches()
    assert not matches(sequence=1)
    assert not matches(user_id="bob")
    assert not matches(queue_id="other")
    with database.begin(write=True) as conn:
        conn.execute(
            update(session_queue).where(session_queue.c.item_id == item_id).values(status="waiting", status_sequence=1)
        )
    assert not matches()
    assert not matches(sequence=1)
    with database.begin(write=True) as conn:
        conn.execute(
            update(session_queue)
            .where(session_queue.c.item_id == item_id)
            .values(status="in_progress", status_sequence=2)
        )
    assert not matches()
    assert matches(sequence=2)
    queue.cancel_queue_item(item_id)
    assert not matches(sequence=2)
    assert not matches(sequence=3)
    queue.clear(QUEUE, user_id="alice")
    assert not matches(sequence=3)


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

        assert queue.get_root_queue_item_priorities(QUEUE, "alice", ("pending", "waiting")) == {}

    def test_distributed_without_workers_can_render_locally(self, queue: SessionQueue, monkeypatch) -> None:
        from invokeai.app.services.config import config_default

        config = config_default.DefaultInvokeAIAppConfig(remote_workers_enabled=True)
        monkeypatch.setattr(config_default, "get_config", lambda: config)
        queue._SessionQueue__invoker.services.configuration.remote_workers_enabled = True  # type: ignore[attr-defined]

        batch = _remote_worker_batch("Distributed", remote_url="")
        result = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))
        claimed = queue.dequeue(device="cuda:0")

        assert claimed is not None
        assert claimed.item_id == result.item_ids[0]
        assert claimed.device == "cuda:0"

    @pytest.mark.usefixtures("approved_remote_worker")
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

        assert queue.get_root_queue_item_priorities(QUEUE, "alice", ("pending", "waiting")) == {}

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

    @pytest.mark.usefixtures("approved_remote_worker")
    @pytest.mark.parametrize("mode", [None, "Distributed", "Remote Only"])
    def test_committed_enqueue_survives_notification_failure(
        self, queue: SessionQueue, events: TestEventService, monkeypatch, mode
    ) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        schedule = Mock()
        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
        key = "enqueue-notification-failure"
        batch = _remote_worker_batch(mode, key=key) if mode else _batch(key=key)
        with monkeypatch.context() as patch:
            patch.setattr(events, "emit_batch_enqueued", Mock(side_effect=RuntimeError("notification unavailable")))
            with pytest.raises(RuntimeError, match="notification unavailable"):
                asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))

        receipt = queue.get_enqueue_receipt(QUEUE, key, "alice")
        assert receipt is not None and len(receipt.item_ids) == 1
        [item_id] = receipt.item_ids
        assert queue.get_queue_item(item_id).status == "pending"
        replay = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))
        assert replay.item_ids == [item_id]
        if mode is None:
            schedule.assert_not_called()
        else:
            schedule.assert_called_once()
            assert schedule.call_args.args[0] == [item_id]

    @pytest.mark.usefixtures("approved_remote_worker")
    @pytest.mark.parametrize("fault", ["queue_full", "rate_limited", "lookup_once", "schedule_once", "requeue_event"])
    def test_remote_only_recovers_without_another_submission(
        self, queue: SessionQueue, events: TestEventService, monkeypatch, fault
    ) -> None:
        import threading
        from unittest.mock import Mock
        from weakref import WeakValueDictionary

        from invokeai.app.invocations.remote_worker import remote_nodes, worker_pool
        from invokeai.app.invocations.remote_worker.remote_client import (
            RemoteConfig,
            RemoteHTTPError,
            RemoteInvokeClient,
        )

        services = queue._SessionQueue__invoker.services  # type: ignore[attr-defined]
        monkeypatch.setattr(services, "session_queue", queue, raising=False)
        monkeypatch.setattr(worker_pool, "_POOLS", {})
        monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
        monkeypatch.setattr(worker_pool, "_SLOT_LOCKS", WeakValueDictionary())
        monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
        monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
        monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 1)
        monkeypatch.setattr(worker_pool, "_DEFERRED_LANE_RETRY_SECONDS", 0.01)
        monkeypatch.setattr(worker_pool, "_ADMISSION_RETRY_SECONDS", 0.05)

        client = RemoteInvokeClient(RemoteConfig(base_url="http://remote-worker.test:9090", user_id="alice"))
        monkeypatch.setattr(client, "_ensure_auth_mode", lambda: None)
        monkeypatch.setattr(client, "get_current_item", Mock(return_value=None))
        monkeypatch.setattr(client, "get_generation_worker_capacity", Mock(return_value=1))
        monkeypatch.setattr(remote_nodes, "_remote_client", lambda *_: client)

        accepted = {"requested": 1, "enqueued": 1, "item_ids": [42]}
        responses = [accepted]
        if fault == "queue_full":
            responses.insert(0, {"requested": 1, "enqueued": 0, "item_ids": []})
        elif fault in {"rate_limited", "requeue_event"}:
            responses.insert(0, RemoteHTTPError(429, "/api/v1/queue/default/enqueue_batch", "Queue full"))
        submit = Mock(side_effect=responses)
        monkeypatch.setattr(client, "_request_json", submit)

        completed = threading.Event()
        executions = []

        def run_job(_services, item, _settings, _worker):
            # Run the real admission classifier; only the remote transport and
            # rendering are simulated. Local claims and settlement use the real DB.
            assert client.enqueue_graph({"nodes": {}, "edges": []}) == 42
            executions.append(item.item_id)
            assert queue.complete_queue_item(item.item_id, queue_item=item).status == "completed"
            completed.set()
            return "completed"

        monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
        injected = False
        if fault == "lookup_once":
            original_get = queue.get_queue_item

            def get_item(*args, **kwargs):
                nonlocal injected
                if not injected and threading.current_thread().name == "invokeai-remote-pool-start":
                    injected = True
                    raise RuntimeError("temporary queue read failure")
                return original_get(*args, **kwargs)

            monkeypatch.setattr(queue, "get_queue_item", get_item)
        elif fault == "schedule_once":
            original_capacity = worker_pool._configured_remote_capacity

            def capacity(*args):
                nonlocal injected
                if not injected:
                    injected = True
                    raise RuntimeError("temporary scheduling failure")
                return original_capacity(*args)

            monkeypatch.setattr(worker_pool, "_configured_remote_capacity", capacity)
        elif fault == "requeue_event":
            original_emit = events.emit_queue_item_status_changed

            def emit(item, *args, **kwargs):
                nonlocal injected
                if not injected and item.status == "waiting" and submit.call_count == 1:
                    injected = True
                    raise RuntimeError("requeue notification unavailable")
                return original_emit(item, *args, **kwargs)

            monkeypatch.setattr(events, "emit_queue_item_status_changed", emit)

        try:
            result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
            [item_id] = result.item_ids
            assert completed.wait(10), f"{fault}: local item remained {queue.get_queue_item(item_id).status}"
            assert queue.get_queue_item(item_id).status == "completed"
            assert executions == [item_id]
            assert submit.call_count == len(responses)
            if fault in {"lookup_once", "schedule_once", "requeue_event"}:
                assert injected
        finally:
            worker_pool.stop_remote_worker_pools(services)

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

    @pytest.mark.usefixtures("approved_remote_worker")
    @pytest.mark.parametrize("park_kind", ["local", "scheduler"])
    @pytest.mark.parametrize("fault", ["read_once", "read_persistent", "emit_before", "emit_after"])
    def test_committed_parking_survives_notification_failure(
        self,
        database: Database,
        queue: SessionQueue,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
        park_kind: str,
        fault: str,
    ) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
        monkeypatch.setattr(worker_pool, "_POOLS", {})
        monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
        services = queue._SessionQueue__invoker.services  # type: ignore[attr-defined]
        monkeypatch.setattr(services, "session_queue", queue, raising=False)
        start_lanes = Mock()
        monkeypatch.setattr(worker_pool._RemoteWorkerPool, "ensure_workers", start_lanes)
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
        item_id = result.item_ids[0]
        original_status_events = list(_status_events(events))
        calls = 0

        with monkeypatch.context() as patch:
            if fault.startswith("read_"):
                original_read = queue.get_queue_status

                def read(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    row = _row(database, item_id)
                    assert row is not None and row["status"] == "waiting"
                    if calls == 1 or fault == "read_persistent":
                        raise RuntimeError("status read unavailable after parking")
                    return original_read(*args, **kwargs)

                patch.setattr(queue, "get_queue_status", read)
            else:
                original_emit = events.emit_queue_item_status_changed

                def emit(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if fault == "emit_after":
                        original_emit(*args, **kwargs)
                    raise RuntimeError("parking event delivery unavailable")

                patch.setattr(events, "emit_queue_item_status_changed", emit)

            if park_kind == "local":
                assert queue.dequeue(device="cuda:0") is None
            else:
                assert worker_pool.ensure_remote_worker_pool(services, item_id)
                start_lanes.assert_called_once()

        assert calls == (2 if fault.startswith("read_") else 1)
        published = fault in {"read_once", "emit_after"}
        assert _status_events(events) == original_status_events + ([(item_id, "waiting")] if published else [])
        row = _row(database, item_id)
        assert row is not None and row["status"] == "waiting" and row["status_sequence"] == 1
        worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
        claimed = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
        assert claimed is not None and claimed[0].item_id == item_id
        assert queue.dequeue(device="cuda:0") is None
        queue.complete_queue_item(item_id, queue_item=claimed[0])
        assert queue.get_queue_item(item_id).status == "completed"

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_queue_poll_recovers_retained_scheduler_without_new_submission(
        self, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool

        services = queue._SessionQueue__invoker.services  # type: ignore[attr-defined]
        monkeypatch.setattr(services, "session_queue", queue, raising=False)
        monkeypatch.setattr(worker_pool, "_POOLS", {})
        monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
        monkeypatch.setattr(worker_pool, "_DEFERRED_LANE_RETRY_SECONDS", 0)
        start_lanes = Mock()
        monkeypatch.setattr(worker_pool._RemoteWorkerPool, "ensure_workers", start_lanes)
        original_start = threading.Thread.start
        allow_start = False
        schedulers = []

        def start(thread):
            if thread.name == "invokeai-remote-pool-start":
                if not allow_start:
                    raise RuntimeError("temporary scheduler resource exhaustion")
                schedulers.append(thread)
            original_start(thread)

        monkeypatch.setattr(threading.Thread, "start", start)
        try:
            result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
            item_id = result.item_ids[0]
            assert queue.dequeue(device="cuda:0") is None
            assert queue.get_queue_item(item_id).status == "waiting"
            start_lanes.assert_not_called()
            allow_start = True
            assert queue.dequeue(device="cuda:0") is None
            assert len(schedulers) == 1
            schedulers[0].join(5)
            assert not schedulers[0].is_alive()
            start_lanes.assert_called_once()
            assert queue.get_queue_item(item_id).status == "waiting"
        finally:
            worker_pool.stop_remote_worker_pools(services)

    @pytest.mark.usefixtures("approved_remote_worker", "accounts")
    @pytest.mark.parametrize("revocation", ["deactivated", "deleted"])
    @pytest.mark.parametrize("timing", ["offline", "before_schedule"])
    def test_remote_owner_revocation_stops_probes_and_releases_capacity(
        self,
        database: Database,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
        revocation: str,
        timing: str,
    ) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import remote_nodes, worker_pool
        from invokeai.app.services.users.users_common import UserUpdateRequest
        from invokeai.app.services.users.users_default import UserService

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", lambda *_args, **_kwargs: None)
        queue = _service(database, events, max_queue_size=2)
        alice = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
        bob = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "bob"))
        assert queue.dequeue(device="cuda:0") is None
        [alice_id] = alice.item_ids
        [bob_id] = bob.item_ids
        assert queue.get_queue_item(alice_id).status == "waiting"
        assert queue.get_queue_item(bob_id).status == "waiting"
        users_service = UserService(database)
        services = SimpleNamespace(
            configuration=SimpleNamespace(multiuser=True),
            users=users_service,
            session_queue=queue,
            logger=logging.getLogger("queue"),
        )
        worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
        monkeypatch.setattr(worker_pool, "_SLOT_LOCKS", {})
        monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
        pool = worker_pool._RemoteWorkerPool(services, QUEUE, "alice")
        client = Mock()

        def revoke():
            if revocation == "deactivated":
                users_service.update("alice", UserUpdateRequest(is_active=False))
            else:
                users_service.delete("alice")

        def offline():
            # Revoke while the first availability request is in flight. If the
            # worker comes back, a second request would succeed: it must not run.
            revoke()
            client.get_current_item.side_effect = None
            raise RuntimeError("worker offline")

        client.get_current_item.side_effect = offline
        factory = Mock(return_value=client)
        monkeypatch.setattr(remote_nodes, "_remote_client", factory)
        monkeypatch.setattr(pool._stop_event, "wait", lambda *_args: False)
        if timing == "offline":
            pool._run_lane(worker)
            factory.assert_called_once_with(worker.url, "alice")
            client.get_current_item.assert_called_once()
        else:
            revoke()
            assert not worker_pool.ensure_remote_worker_pool(services, alice_id)
            factory.assert_not_called()
        assert queue.get_queue_item(alice_id).status == "canceled"
        assert queue.get_queue_item(bob_id).status == "waiting"
        assert queue.get_admission_backlog_count(QUEUE) == 1
        with pytest.raises(worker_pool.RemoteOwnerRevokedError):
            worker_pool._configured_remote_capacity(worker, "alice", services)
        assert factory.call_count == (1 if timing == "offline" else 0)

    @pytest.mark.usefixtures("approved_remote_worker", "accounts")
    @pytest.mark.parametrize("registered_pool", [False, True])
    @pytest.mark.parametrize("enabled", [False, True])
    def test_account_event_cancels_parked_remote_only_without_touching_other_owners(
        self,
        database: Database,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
        registered_pool: bool,
        enabled: bool,
    ) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool
        from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor
        from invokeai.app.services.users.users_common import UserUpdateRequest
        from invokeai.app.services.users.users_default import UserService

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", lambda *_args, **_kwargs: None)
        queue = _service(database, events, max_queue_size=2)
        alice = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
        bob = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "bob"))
        assert queue.dequeue(device="cuda:0") is None
        config = queue._SessionQueue__invoker.services.configuration  # type: ignore[attr-defined]
        config.remote_workers_enabled = enabled
        users_service = UserService(database)
        services = SimpleNamespace(
            configuration=SimpleNamespace(multiuser=True, remote_workers_enabled=enabled),
            users=users_service,
            session_queue=queue,
            logger=logging.getLogger("queue"),
        )
        pools = {}
        if registered_pool:
            pools[(id(queue), QUEUE, "alice")] = worker_pool._RemoteWorkerPool(services, QUEUE, "alice")
        monkeypatch.setattr(worker_pool, "_POOLS", pools)
        assert queue.get_recoverable_remote_worker_item_ids(user_id="alice") == alice.item_ids
        users_service.update("alice", UserUpdateRequest(is_active=False))
        processor = SimpleNamespace(_workers=[], _invoker=SimpleNamespace(services=services))
        event = ("user_access_changed", SimpleNamespace(user_id="alice", is_active=False))
        asyncio.run(DefaultSessionProcessor._on_user_access_changed(processor, event))
        assert queue.get_queue_item(alice.item_ids[0]).status == "canceled"
        assert queue.get_queue_item(bob.item_ids[0]).status == "waiting"
        assert queue.get_admission_backlog_count(QUEUE) == (1 if enabled else 0)

    @pytest.mark.usefixtures("accounts")
    def test_disabled_account_revocation_cancels_native_work_without_remote_registry(
        self, database: Database, events: TestEventService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool
        from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor
        from invokeai.app.services.users.users_common import UserUpdateRequest
        from invokeai.app.services.users.users_default import UserService

        queue = _service(database, events, remote_workers_enabled=False)
        running, pending = asyncio.run(queue.enqueue_batch(QUEUE, _batch(runs=2), False, "alice")).item_ids
        [other] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "bob")).item_ids
        claimed = queue.dequeue(device="cuda:0")
        assert claimed is not None and claimed.item_id == running
        assert not queue.remote_worker_runtime_used
        assert queue.get_recoverable_remote_worker_item_ids(user_id="alice", dispatch_only=True) == []

        snapshot = Mock(side_effect=AssertionError("Disabled native revocation entered the remote registry"))
        monkeypatch.setattr(worker_pool, "active_remote_item_ids", snapshot)
        users_service = UserService(database)
        services = SimpleNamespace(
            configuration=SimpleNamespace(multiuser=True, remote_workers_enabled=False),
            users=users_service,
            session_queue=queue,
            logger=logging.getLogger("queue"),
        )
        users_service.update("alice", UserUpdateRequest(is_active=False))
        processor = SimpleNamespace(
            _workers=[SimpleNamespace(queue_item=claimed)], _invoker=SimpleNamespace(services=services)
        )
        event = ("user_access_changed", SimpleNamespace(user_id="alice", is_active=False))
        asyncio.run(DefaultSessionProcessor._on_user_access_changed(processor, event))

        snapshot.assert_not_called()
        assert queue.get_queue_item(running).status == "canceled"
        # Native pending jobs retain their ordinary dequeue-time revocation policy.
        assert queue.get_queue_item(pending).status == "pending"
        assert queue.get_queue_item(other).status == "pending"

    @pytest.mark.usefixtures("approved_remote_worker", "accounts")
    def test_disabled_restart_revocation_cancels_only_persisted_remote_only_roots(
        self, database: Database, events: TestEventService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool
        from invokeai.app.invocations.remote_worker.early_dispatch import AUTOMATIC_REMOTE_WORKER_NODE_TYPE
        from invokeai.app.services.session_processor.session_processor_default import DefaultSessionProcessor
        from invokeai.app.services.users.users_common import UserUpdateRequest
        from invokeai.app.services.users.users_default import UserService

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
        queue = _service(database, events, remote_workers_enabled=True)
        [remote] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice")).item_ids
        [other] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "bob")).item_ids
        [distributed] = asyncio.run(
            queue.enqueue_batch(QUEUE, _remote_worker_batch("Distributed"), False, "alice")
        ).item_ids
        [native] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
        [marker] = asyncio.run(
            queue.enqueue_batch(QUEUE, _batch(prompt=AUTOMATIC_REMOTE_WORKER_NODE_TYPE), False, "alice")
        ).item_ids

        queue = _service(database, events, remote_workers_enabled=False)
        assert not queue.remote_worker_runtime_used
        assert set(queue.get_recoverable_remote_worker_item_ids(user_id="alice", dispatch_only=True)) == {
            remote,
            distributed,
            marker,
        }
        snapshot = Mock(side_effect=AssertionError("Disabled restart entered the remote registry"))
        monkeypatch.setattr(worker_pool, "active_remote_item_ids", snapshot)
        users_service = UserService(database)
        services = SimpleNamespace(
            configuration=SimpleNamespace(multiuser=True, remote_workers_enabled=False),
            users=users_service,
            session_queue=queue,
            logger=logging.getLogger("queue"),
        )
        users_service.update("alice", UserUpdateRequest(is_active=False))
        processor = SimpleNamespace(_workers=[], _invoker=SimpleNamespace(services=services))
        event = ("user_access_changed", SimpleNamespace(user_id="alice", is_active=False))
        asyncio.run(DefaultSessionProcessor._on_user_access_changed(processor, event))

        snapshot.assert_not_called()
        assert queue.get_queue_item(remote).status == "canceled"
        for item_id in (other, distributed, native, marker):
            assert queue.get_queue_item(item_id).status == "pending"

    @pytest.mark.usefixtures("approved_remote_worker", "accounts")
    @pytest.mark.parametrize("restart", [False, True])
    @pytest.mark.parametrize("release", ["claim", "cancel", "delete"])
    def test_parked_remote_only_reserves_admission_capacity(
        self, database: Database, events: TestEventService, monkeypatch: pytest.MonkeyPatch, restart: bool, release: str
    ) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool

        # Keep the worker offline; exercise the real queue's local-dequeue parking path.
        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", lambda *_args, **_kwargs: None)
        queue = _service(database, events, max_queue_size=1)
        first = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
        [parked_id] = first.item_ids
        assert queue.dequeue(device="cuda:0") is None
        assert queue.get_queue_item(parked_id).status == "waiting"
        if restart:
            queue = _service(database, events, max_queue_size=1)
            assert queue.get_queue_item(parked_id).status == "pending"
            assert queue.is_full(QUEUE).is_full
            assert queue.dequeue(device="cuda:0") is None
            assert queue.get_queue_item(parked_id).status == "waiting"

        # Capacity is global across users; pending status must retain its original UI meaning.
        assert queue.get_queue_status(QUEUE).pending == 0
        assert queue.is_full(QUEUE).is_full
        second = _batch(key="second")
        rejected = asyncio.run(queue.enqueue_batch(QUEUE, second, False, "bob", all_or_none=True))
        assert rejected.enqueued == 0 and rejected.item_ids == []
        assert queue.get_enqueue_receipt(QUEUE, "second", "bob") is None
        failed = _item(database, status="failed", user_id="bob")
        assert not queue.retry_items_by_id(QUEUE, [failed]).retried_items

        if release == "claim":
            worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
            claimed = _claim_for_worker(
                SimpleNamespace(session_queue=queue), queue_id=QUEUE, user_id="alice", worker=worker, excluded=set()
            )
            assert claimed is not None and claimed[0].item_id == parked_id
        elif release == "cancel":
            queue.cancel_queue_item(parked_id)
        else:
            queue.delete_queue_item(parked_id)

        assert not queue.is_full(QUEUE).is_full
        accepted = asyncio.run(queue.enqueue_batch(QUEUE, second, False, "bob", all_or_none=True))
        assert accepted.enqueued == 1

    @pytest.mark.usefixtures("approved_remote_worker", "accounts")
    @pytest.mark.parametrize("mode", ["Remote Only", "Distributed"])
    @pytest.mark.parametrize("fill_released_slot", [False, True])
    @pytest.mark.parametrize("restart", [False, True])
    def test_requeued_remote_work_still_counts_against_capacity(
        self,
        database: Database,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
        mode: Literal["Remote Only", "Distributed"],
        fill_released_slot: bool,
        restart: bool,
    ) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", lambda *_args, **_kwargs: None)
        queue = _service(database, events, max_queue_size=1)
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode), False, "alice"))
        [item_id] = result.item_ids
        worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
        services = SimpleNamespace(session_queue=queue, logger=logging.getLogger("queue"))
        claimed = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
        assert claimed is not None and claimed[0].item_id == item_id
        assert queue.get_admission_backlog_count(QUEUE) == 0
        assert not queue.is_full(QUEUE).is_full

        if fill_released_slot:
            other = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "bob"))
            [other_id] = other.item_ids
            assert queue.get_admission_backlog_count(QUEUE) == 1

        # Returning already-admitted work must not be discarded when another user filled the slot.
        assert worker_pool._requeue(services, claimed[0], claimed[1], "worker unavailable")
        assert queue.get_queue_item(item_id).status == ("waiting" if mode == "Remote Only" else "pending")
        if restart:
            before = queue.get_queue_item(item_id)
            queue = _service(database, events, max_queue_size=1)
            services.session_queue = queue
            restored = queue.get_queue_item(item_id)
            assert restored.status == "pending"
            assert restored.session.id == before.session.id
            assert restored.started_at == before.started_at and restored.device == before.device
            assert not worker_pool._has_primary_execution_progress(restored)

        assert queue.get_admission_backlog_count(QUEUE) == (2 if fill_released_slot else 1)
        assert queue.is_full(QUEUE).is_full
        rejected = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "bob"))
        assert rejected.enqueued == 0 and rejected.item_ids == []

        if fill_released_slot:
            assert queue.get_queue_item(other_id).status == "pending"
            queue.cancel_queue_item(other_id)
            assert queue.get_admission_backlog_count(QUEUE) == 1
            assert queue.is_full(QUEUE).is_full
            rejected = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "bob"))
            assert rejected.enqueued == 0 and rejected.item_ids == []

        if restart:
            if mode == "Remote Only":
                assert queue.dequeue(device="cuda:0") is None
                assert queue.get_queue_item(item_id).status == "waiting"
            retried = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
            assert retried is not None and retried[0].item_id == item_id
            assert queue.get_admission_backlog_count(QUEUE) == 0

        queue.cancel_queue_item(item_id)
        assert queue.get_admission_backlog_count(QUEUE) == 0
        assert not queue.is_full(QUEUE).is_full
        accepted = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "bob"))
        assert accepted.enqueued == 1

    @pytest.mark.usefixtures("approved_remote_worker", "accounts")
    @pytest.mark.parametrize("state", ["interrupted", "native_wait", "remote_wait_with_progress"])
    def test_restart_does_not_restore_interrupted_or_partially_executed_remote_only_roots(
        self, database: Database, events: TestEventService, monkeypatch: pytest.MonkeyPatch, state: str
    ) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool
        from invokeai.app.invocations.remote_worker.remote_nodes import RemoteWorkerDispatchOutput

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", lambda *_args, **_kwargs: None)
        queue = _service(database, events)
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
        [item_id] = result.item_ids
        device = "cuda:0" if state == "native_wait" else "remote:Remote 1"
        claimed = queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",), device=device)
        assert claimed is not None
        if state == "remote_wait_with_progress":
            session = claimed.session
            node = session.next()
            assert isinstance(node, AAARemoteWorkerDispatchInvocation)
            session.complete(node.id, RemoteWorkerDispatchOutput(started=False))
            queue.save_queue_item_session(item_id, session)
        if state != "interrupted":
            queue.suspend_queue_item(item_id)
            assert queue.get_queue_item(item_id).status == "waiting"

        queue = _service(database, events)
        assert queue.get_queue_item(item_id).status == "canceled"
        assert queue.get_admission_backlog_count(QUEUE) == 0
        assert item_id not in queue.get_recoverable_remote_worker_item_ids()

    @pytest.mark.usefixtures("approved_remote_worker", "accounts")
    @pytest.mark.parametrize("batched", [False, True])
    def test_parked_remote_only_blocks_child_admission_until_released(
        self, database: Database, events: TestEventService, monkeypatch: pytest.MonkeyPatch, batched: bool
    ) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool
        from invokeai.app.services.session_queue.session_queue_common import TooManySessionsError

        monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", lambda *_args, **_kwargs: None)
        queue = _service(database, events, max_queue_size=1)
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice"))
        [parked_id] = result.item_ids
        assert queue.dequeue(device="cuda:0") is None
        parent_id, child_sessions = _waiting_parent(database, children=1)
        parent = queue.get_queue_item(parent_id)

        def admit_child():
            if batched:
                return queue.enqueue_workflow_call_children(parent, [(child_sessions[0], None)])[0]
            return queue.enqueue_workflow_call_child(parent, child_sessions[0])

        with pytest.raises(TooManySessionsError, match="remaining queue capacity"):
            admit_child()
        assert queue.get_queue_status(QUEUE).pending == 0
        queue.cancel_queue_item(parked_id)
        child = admit_child()
        assert child.status == "pending"

    @pytest.mark.usefixtures("accounts")
    @pytest.mark.parametrize("remote_workers_enabled", [False, True])
    def test_running_workflow_waits_and_history_do_not_consume_admission_capacity(
        self, database: Database, events: TestEventService, remote_workers_enabled: bool
    ) -> None:
        queue = _service(database, events, max_queue_size=1, remote_workers_enabled=remote_workers_enabled)
        root = _item(database, status="waiting", started_at="2026-01-01 00:00:00.000")
        _item(database, status="waiting", parent_item_id=root, root_item_id=root)
        _item(database, status="in_progress", parent_item_id=root, root_item_id=root)
        _item(database, status="completed")
        _item(database, status="failed")
        assert queue.get_admission_backlog_count(QUEUE) == 0
        assert queue.is_full(QUEUE).is_full is not remote_workers_enabled
        result = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice"))
        assert result.enqueued == 1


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

    @pytest.mark.usefixtures("approved_remote_worker")
    @pytest.mark.parametrize("claim_kind", ["local", "distributed", "remote_only", "guarded"])
    @pytest.mark.parametrize(
        "fault", ["batch_read_once", "queue_read_once", "read_persistent", "emit_before", "emit_after"]
    )
    def test_committed_claim_survives_notification_failure(
        self,
        database: Database,
        queue: SessionQueue,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
        claim_kind: str,
        fault: str,
    ) -> None:
        if claim_kind in {"distributed", "remote_only"}:
            mode = "Distributed" if claim_kind == "distributed" else "Remote Only"
            item_id = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode), False, "alice")).item_ids[0]
            if claim_kind == "remote_only":
                assert queue.dequeue() is None
            worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
        else:
            item_id = _item(database)

        original_status_events = list(_status_events(events))
        calls = 0

        with monkeypatch.context() as patch:
            if fault in {"batch_read_once", "queue_read_once", "read_persistent"}:
                method = "get_batch_status" if fault == "batch_read_once" else "get_queue_status"
                original_read = getattr(queue, method)

                def read(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    row = _row(database, item_id)
                    assert row is not None and row["status"] == "in_progress"
                    if calls == 1 or fault == "read_persistent":
                        raise RuntimeError("status read unavailable after commit")
                    return original_read(*args, **kwargs)

                patch.setattr(queue, method, read)
            else:
                original_emit = events.emit_queue_item_status_changed

                def emit(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if fault == "emit_after":
                        original_emit(*args, **kwargs)
                    raise RuntimeError("event delivery unavailable")

                patch.setattr(events, "emit_queue_item_status_changed", emit)

            if claim_kind == "local":
                claimed = queue.dequeue(device="cuda:0")
            elif claim_kind == "guarded":
                claimed = queue.transition_queue_item_if_status(
                    item_id, "in_progress", ("pending",), device="remote:R1"
                )
            else:
                result = _claim_for_worker(
                    SimpleNamespace(session_queue=queue), queue_id=QUEUE, user_id="alice", worker=worker, excluded=set()
                )
                assert result is not None
                claimed = result[0]

        assert claimed is not None and claimed.item_id == item_id and claimed.status == "in_progress"
        assert calls == (2 if fault in {"batch_read_once", "queue_read_once", "read_persistent"} else 1)
        published = fault in {"batch_read_once", "queue_read_once", "emit_after"}
        assert _status_events(events) == original_status_events + ([(item_id, "in_progress")] if published else [])
        row = _row(database, item_id)
        assert row is not None and row["status"] == "in_progress"
        assert row["status_sequence"] == claimed.status_sequence
        assert queue.dequeue(device="cuda:1") is None
        assert queue.transition_queue_item_if_status(item_id, "in_progress", ("pending", "waiting")) is None
        queue.complete_queue_item(item_id, queue_item=claimed)
        assert queue.get_queue_item(item_id).status == "completed"
        assert _status_events(events)[-1] == (item_id, "completed")

    @pytest.mark.usefixtures("approved_remote_worker")
    @pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
    def test_remote_lane_owns_claim_after_failed_status_read(
        self, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch, mode: Literal["Distributed", "Remote Only"]
    ) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool

        item_id = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode), False, "alice")).item_ids[0]
        if mode == "Remote Only":
            assert queue.dequeue() is None
        services = queue._SessionQueue__invoker.services  # type: ignore[attr-defined]
        monkeypatch.setattr(services, "session_queue", queue, raising=False)
        worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
        pool = worker_pool._RemoteWorkerPool(services, QUEUE, "alice")
        original_read = queue.get_queue_status
        reads = 0
        executions = []

        def read(*args, **kwargs):
            nonlocal reads
            reads += 1
            if reads == 1:
                raise RuntimeError("status read unavailable after commit")
            return original_read(*args, **kwargs)

        def run_job(_services, item, *_args):
            pool._stop_event.set()
            executions.append(item.item_id)
            assert item.status == "in_progress"
            assert pool._active_item_ids == {item_id}
            assert queue.dequeue(device="cuda:1") is None
            return queue.complete_queue_item(item.item_id, queue_item=item).status

        monkeypatch.setattr(queue, "get_queue_status", read)
        monkeypatch.setattr(
            worker_pool, "_authorized_remote_client", lambda *_: SimpleNamespace(get_current_item=lambda: None)
        )
        monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)
        pool._run_lane(worker)

        assert executions == [item_id]
        assert reads == 3  # Failed claim read, retried claim read, completion read.
        assert queue.get_queue_item(item_id).status == "completed"
        assert not pool._active_item_ids

    def test_guarded_claim_hydrates_before_writing(
        self, database: Database, queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        item_id = _item(database)

        def unavailable(_item_id):
            raise RuntimeError("execution snapshot unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(queue, "_get_queue_item_with_load_status", unavailable)
            with pytest.raises(RuntimeError, match="execution snapshot unavailable"):
                queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",))
        row = _row(database, item_id)
        assert row is not None and row["status"] == "pending" and row["started_at"] is None
        assert queue.dequeue() is not None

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

    def test_clear_deletes_and_notifies_only_the_accounts_affected_items(
        self, database: Database, queue: SessionQueue, events: TestEventService
    ) -> None:
        alices = [
            _item(database, status="in_progress"),
            _item(database, status="in_progress"),
            _item(database),
        ]
        bob_running = _item(database, user_id="bob", status="in_progress")
        bob_pending = _item(database, user_id="bob")

        result = queue.clear(QUEUE, user_id="alice")

        assert result.deleted == 3
        assert all(_row(database, item_id) is None for item_id in alices)
        assert (_row(database, bob_running) or {})["status"] == "in_progress"
        assert (_row(database, bob_pending) or {})["status"] == "pending"
        assert _status_events(events) == []
        bulk = [event for event in events.events if isinstance(event, QueueItemsCanceledEvent)]
        assert [event.canceled_item_ids_by_user for event in bulk] == [{"alice": alices}]
        cleared = [event for event in events.events if isinstance(event, QueueClearedEvent)]
        assert [(event.queue_id, event.user_id) for event in cleared] == [(QUEUE, "alice")]

    def test_clear_prevents_pending_items_from_being_claimed_after_cancellation(
        self,
        database: Database,
        queue: SessionQueue,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        running = _item(database, status="in_progress")
        pending = [_item(database), _item(database)]
        claims: list[int | None] = []
        dispatch = events.dispatch

        def dispatch_and_claim(event: Any) -> None:
            dispatch(event)
            if (isinstance(event, QueueItemsCanceledEvent) and running in event.canceled_item_ids) or (
                isinstance(event, QueueItemStatusChangedEvent)
                and event.item_id == running
                and event.status == "canceled"
            ):
                claimed = queue.dequeue()
                claims.append(claimed.item_id if claimed is not None else None)

        monkeypatch.setattr(events, "dispatch", dispatch_and_claim)

        result = queue.clear(QUEUE)

        assert result.deleted == 3
        assert all(_row(database, item_id) is None for item_id in [running, *pending])
        assert claims == [None]

    def test_failed_clear_preserves_queue_items(
        self,
        database: Database,
        queue: SessionQueue,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        running = _item(database, status="in_progress")
        pending = _item(database)
        delete = queue_queries._delete

        def fail_after_delete(*args: Any, **kwargs: Any) -> int:
            delete(*args, **kwargs)
            raise RuntimeError("simulated deletion failure")

        monkeypatch.setattr(queue_queries, "_delete", fail_after_delete)

        with pytest.raises(RuntimeError, match="simulated deletion failure"):
            queue.clear(QUEUE)

        assert (_row(database, running) or {})["status"] == "in_progress"
        assert (_row(database, pending) or {})["status"] == "pending"
        assert events.events == []

    def test_clear_notifies_after_deletion_and_preserves_subsequent_enqueue(
        self,
        database: Database,
        queue: SessionQueue,
        events: TestEventService,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        running = _item(database, status="in_progress")
        pending = _item(database)
        admitted: list[int] = []
        dispatch = events.dispatch

        def dispatch_and_enqueue(event: Any) -> None:
            dispatch(event)
            if not admitted and (
                isinstance(event, QueueItemsCanceledEvent)
                or (isinstance(event, QueueItemStatusChangedEvent) and event.status == "canceled")
            ):
                result = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice"))
                admitted.extend(result.item_ids)

        monkeypatch.setattr(events, "dispatch", dispatch_and_enqueue)

        result = queue.clear(QUEUE)

        assert result.deleted == 2
        assert _row(database, running) is None
        assert _row(database, pending) is None
        assert len(admitted) == 1
        assert (_row(database, admitted[0]) or {})["status"] == "pending"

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

    @pytest.mark.parametrize("workflow", [False, True], ids=["normal", "workflow-children"])
    def test_clear_waits_for_admission_and_deletes_committed_items(
        self,
        database: Database,
        queue: SessionQueue,
        events: TestEventService,
        workflow: bool,
    ) -> None:
        parent = _item(database, status="in_progress")
        admitted: list[int] = []
        outcomes: list[Any] = []

        def admit(q: Queries) -> None:
            q.locks.acquire(DatabaseLock.SESSION_QUEUE_ADMISSION)
            values = _pending_values(parent if workflow else None)
            values["user_id"] = "alice"
            admitted.append(q.session_queue.insert_item(values))
            if workflow:
                q.session_queue.transition(parent, "waiting")

        errors = while_in_flight(
            database,
            admit,
            lambda: outcomes.append(queue.clear(QUEUE)),
        )

        assert errors == []
        assert len(outcomes) == 1
        assert outcomes[0].deleted == 2
        assert _row(database, parent) is None
        assert _row(database, admitted[0]) is None

        canceled_ids = {
            item_id
            for event in events.events
            if isinstance(event, QueueItemsCanceledEvent)
            for item_id in event.canceled_item_ids
        }
        canceled_ids.update(
            event.item_id
            for event in events.events
            if isinstance(event, QueueItemStatusChangedEvent) and event.status == "canceled"
        )
        assert canceled_ids == {parent, admitted[0]}

    def test_a_claim_waits_for_clear_and_cannot_claim_the_deleted_item(
        self,
        database: Database,
        queue: SessionQueue,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pending = _item(database)
        claims: list[Any] = []

        ended = when_called(
            monkeypatch,
            SessionQueueQueries,
            "delete_scope",
            lambda: claims.append(database.queries.session_queue.claim(pending, "gpu")),
        )

        result = queue.clear(QUEUE)

        assert ended() == []
        assert result.deleted == 1
        assert claims == [None]
        assert _row(database, pending) is None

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

    @pytest.mark.parametrize(
        "status,remote_workers_enabled", [("pending", False), ("pending", True), ("waiting", True)]
    )
    def test_an_all_or_none_enqueue_takes_no_place_once_its_items_no_longer_fit(
        self,
        database: Database,
        events: TestEventService,
        accounts: None,
        monkeypatch: pytest.MonkeyPatch,
        status: str,
        remote_workers_enabled: bool,
    ) -> None:
        # Another admission takes two of three places between the enqueue's survey and its own admission, where one of
        # its two items would still fit. Committed in between, the fill is seen only by the recount, on every backend.
        queue = _service(database, events, max_queue_size=3, remote_workers_enabled=remote_workers_enabled)
        prepare = session_queue_default.prepare_values_to_insert

        def fill(q: Queries) -> None:
            q.locks.acquire(DatabaseLock.SESSION_QUEUE_ADMISSION)
            for _ in range(2):
                q.session_queue.insert_item({**_pending_values(), "status": status})

        def prepare_while_another_admits(*args: Any, **kwargs: Any) -> Any:
            database.queries.run(fill)
            return prepare(*args, **kwargs)

        monkeypatch.setattr(session_queue_default, "prepare_values_to_insert", prepare_while_another_admits)
        batch = _batch(runs=2, key="whole")

        result = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice", all_or_none=True))

        assert (result.requested, result.enqueued, result.item_ids) == (2, 0, [])
        assert queue.get_admission_backlog_count(QUEUE) == 2
        assert getattr(queue.get_queue_status(QUEUE), status) == 2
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

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_resumed_distributed_session_remains_local(self, queue: SessionQueue) -> None:
        from invokeai.app.invocations.remote_worker import worker_pool
        from invokeai.app.invocations.remote_worker.remote_nodes import RemoteWorkerDispatchOutput

        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Distributed"), False, "alice"))
        item_id = result.item_ids[0]
        worker = WorkerSpec("http://remote-worker.test:9090", "Remote 1", 1)
        services = SimpleNamespace(session_queue=queue)
        item = queue.dequeue(device="cuda:0")
        assert item is not None and item.item_id == item_id
        session = item.session
        node = session.next()
        assert node is not None and isinstance(node, AAARemoteWorkerDispatchInvocation)
        session.complete(node.id, RemoteWorkerDispatchOutput(started=False))
        queue.save_queue_item_session(item_id, session)
        queue.suspend_queue_item(item_id)
        queue.resume_queue_item(item_id)

        # Rehydrate the persisted execution state; the primary must continue
        # at the remaining node instead of replaying the completed helper.
        assert not worker_pool._has_eligible_item(services, queue_id=QUEUE, user_id="alice", worker=worker)
        pool = worker_pool._RemoteWorkerPool(services, QUEUE, "alice")
        assert pool._pending_worker_ids(worker) == []
        assert _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set()) is None
        assert not worker_pool.ensure_remote_worker_pool(services, item_id)
        resumed = queue.dequeue(device="cuda:1")
        assert resumed is not None and resumed.item_id == item_id
        assert resumed.session.results
        remaining = resumed.session.next()
        assert isinstance(remaining, PromptTestInvocation)

    @pytest.mark.usefixtures("approved_remote_worker")
    def test_stale_fresh_claim_loses_after_primary_suspends_and_resumes(self, queue: SessionQueue, monkeypatch) -> None:
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Distributed"), False, "alice"))
        item_id = result.item_ids[0]
        worker = WorkerSpec("http://remote-worker.test:9090", "Remote 1", 1)
        services = SimpleNamespace(session_queue=queue)
        transition = queue.transition_queue_item_if_status

        def resume_before_claim(*args, **kwargs):
            local = queue.dequeue(device="cuda:0")
            assert local is not None and local.item_id == item_id
            queue.suspend_queue_item(item_id)
            queue.resume_queue_item(item_id)
            return transition(*args, **kwargs)

        monkeypatch.setattr(queue, "transition_queue_item_if_status", resume_before_claim)
        assert _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set()) is None
        resumed = queue.get_queue_item(item_id)
        assert resumed.status == "pending" and resumed.device == "cuda:0"

    @pytest.mark.usefixtures("approved_remote_worker")
    @pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
    def test_remote_requeue_without_primary_execution_remains_claimable(self, queue: SessionQueue, mode) -> None:
        result = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode), False, "alice"))
        item_id = result.item_ids[0]
        worker = WorkerSpec("http://remote-worker.test:9090", "Remote 1", 1)
        services = SimpleNamespace(session_queue=queue)
        claimed = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
        assert claimed is not None and claimed[0].item_id == item_id
        target = "pending" if mode == "Distributed" else "waiting"
        assert queue.transition_queue_item_if_status(item_id, target, ("in_progress",)) is not None
        retried = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
        assert retried is not None and retried[0].item_id == item_id

    def test_root_candidates_are_user_and_status_scoped(self, database: Database, queue: SessionQueue) -> None:
        first = _item(database, user_id="alice", priority=3)
        second = _item(database, user_id="alice", status="waiting")
        _item(database, user_id="bob", priority=9)
        _item(database, user_id="alice", status="completed")
        _item(database, user_id="alice", parent_item_id=first, root_item_id=first)
        roots = queue.get_root_queue_item_priorities("default", "alice", ("pending", "waiting"))
        assert list(roots.items()) == [(first, 3), (second, 0)]
        assert queue.get_root_queue_item_priorities("default", "alice", ()) == {}

    @pytest.fixture
    def remote_turn_claims(self, queue: SessionQueue, approved_remote_worker):
        from invokeai.app.invocations.remote_worker import worker_pool

        worker = worker_pool.WorkerSpec("http://remote-worker.test:9090", "R1", 1)
        services = SimpleNamespace(session_queue=queue)
        turns: dict[int, int] = {}

        def claim(excluded=None):
            result = worker_pool._claim_for_worker(
                services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=excluded or set(), turns=turns
            )
            assert result is not None
            return result[0]

        def retry(item_id, excluded=None):
            claimed = claim(excluded)
            assert claimed.item_id == item_id
            parked = queue.transition_queue_item_if_status(
                item_id,
                "waiting",
                ("in_progress",),
                queue_item=claimed,
                expected_status_sequence=claimed.status_sequence,
            )
            assert parked is not None

        def ordered():
            priorities = queue.get_root_queue_item_priorities(QUEUE, "alice", ("pending", "waiting"))
            return worker_pool._ordered_root_ids(priorities, turns)

        return SimpleNamespace(claim=claim, retry=retry, ordered=ordered)

    @pytest.mark.parametrize(
        "attempt_time",
        [
            "2026-01-01 11:00:00.000",
            "2026-01-01 12:00:00.000",
        ],
        ids=["clock-rollback", "identical-timestamps"],
    )
    def test_remote_retry_turn_is_independent_of_wall_clock(
        self, database: Database, queue: SessionQueue, monkeypatch, attempt_time, remote_turn_claims
    ) -> None:
        first, second, third = [
            _item(
                database,
                status="waiting",
                created_at="2026-01-01 12:00:00.000",
                remote_only=True,
            )
            for _ in range(3)
        ]

        monkeypatch.setattr(queue_queries, "now_text", lambda: attempt_time)

        # Exercise actual claims and committed requeues.
        # The first item receives another attempt while the
        # other roots remain waiting.
        remote_turn_claims.retry(first)
        remote_turn_claims.retry(second)
        remote_turn_claims.retry(first, excluded={third})

        # The descriptive execution timestamps must remain accurate.
        assert queue.get_queue_item(first).started_at == queue.get_queue_item(second).started_at

        # Fresh work receives its turn, followed by the least
        # recently attempted retry, regardless of wall-clock order.
        assert remote_turn_claims.ordered() == [third, second, first]
        for expected in (third, second, first):
            claimed = remote_turn_claims.claim()
            assert claimed.item_id == expected
            assert (
                queue.transition_queue_item_if_status(
                    expected,
                    "completed",
                    ("in_progress",),
                    queue_item=claimed,
                    expected_status_sequence=claimed.status_sequence,
                )
                is not None
            )

    def test_remote_retry_turn_preserves_later_arrival_order(
        self, database: Database, queue: SessionQueue, monkeypatch, remote_turn_claims
    ) -> None:
        stamp = "2026-01-01 12:00:00.000"
        monkeypatch.setattr(queue_queries, "now_text", lambda: stamp)

        first = _item(database, status="waiting", created_at=stamp, remote_only=True)
        second = _item(database, status="waiting", created_at=stamp, remote_only=True)

        remote_turn_claims.retry(first)

        # This job was submitted after the first retry was parked.
        third = _item(database, status="waiting", created_at=stamp, remote_only=True)

        assert remote_turn_claims.ordered() == [second, first, third]

        remote_turn_claims.retry(second)
        assert remote_turn_claims.ordered() == [first, third, second]

        remote_turn_claims.retry(first)
        assert remote_turn_claims.ordered() == [third, second, first]

    def test_remote_fresh_root_order_survives_clock_rollback(self, database: Database, queue: SessionQueue) -> None:
        first = _item(
            database,
            status="waiting",
            created_at="2026-01-01 12:00:00.000",
        )
        second = _item(
            database,
            status="waiting",
            created_at="2026-01-01 11:00:00.000",
        )
        high_priority = _item(
            database,
            status="waiting",
            priority=3,
            created_at="2026-01-01 13:00:00.000",
        )

        # Explicit priority wins; equal-priority fresh work
        # retains durable insertion order.
        roots = queue.get_root_queue_item_priorities(QUEUE, "alice", ("pending", "waiting"))
        assert list(roots.items()) == [(high_priority, 3), (first, 0), (second, 0)]

    def test_remote_root_discovery_preserves_priority_and_insertion_order(
        self, database: Database, queue: SessionQueue
    ) -> None:
        retry = _item(
            database,
            status="waiting",
            created_at="2026-01-01 00:00:00.000",
            started_at="2026-01-01 00:00:02.000",
        )
        second_retry = _item(
            database,
            status="waiting",
            created_at="2026-01-01 00:00:00.000",
            started_at="2026-01-01 00:00:02.000",
        )
        distributed = _item(
            database,
            status="pending",
            created_at="2026-01-01 00:00:00.000",
            started_at="2026-01-01 00:00:05.000",
        )
        fresh = _item(
            database,
            status="waiting",
            created_at="2026-01-01 00:00:01.000",
        )
        tied = _item(
            database,
            status="waiting",
            created_at="2026-01-01 00:00:02.000",
        )
        later = _item(
            database,
            created_at="2026-01-01 00:00:03.000",
        )
        high_priority = _item(
            database,
            priority=3,
            created_at="2026-01-01 00:00:04.000",
        )

        with database.begin(write=True) as conn:
            conn.execute(
                update(session_queue)
                .where(session_queue.c.item_id.in_([retry, second_retry, distributed]))
                .values(device="remote:R1")
            )

        # Discovery is deliberately independent of descriptive timestamps.
        # The guarded claim tests above protect the logical retry order.
        roots = queue.get_root_queue_item_priorities(QUEUE, "alice", ("pending", "waiting"))
        assert list(roots.items()) == [
            (high_priority, 3),
            (retry, 0),
            (second_retry, 0),
            (distributed, 0),
            (fresh, 0),
            (tied, 0),
            (later, 0),
        ]

    @pytest.mark.usefixtures("approved_remote_worker")
    @pytest.mark.parametrize("wall_clock", ["normal", "rollback", "identical-with-arrivals"])
    def test_remote_scheduler_preserves_ready_turn_with_persisted_retries(
        self, database: Database, events: TestEventService, accounts: None, monkeypatch, wall_clock: str
    ) -> None:
        from datetime import datetime, timezone
        from unittest.mock import Mock

        from invokeai.app.invocations.remote_worker import worker_pool
        from invokeai.app.invocations.remote_worker.remote_client import RemoteInvokeError
        from invokeai.app.services.shared.database.types import timestamp_text

        clock = [100.0]
        rollback = [False]

        def wall_time():
            if wall_clock == "identical-with-arrivals":
                return 100.0
            if rollback[0]:
                return 190.0 - clock[0]
            return clock[0]

        def advance(seconds):
            clock[0] += seconds

        monkeypatch.setattr(
            queue_queries,
            "now_text",
            lambda: timestamp_text(datetime.fromtimestamp(wall_time(), timezone.utc)),
        )
        monkeypatch.setattr(
            worker_pool,
            "time",
            SimpleNamespace(monotonic=lambda: clock[0], sleep=advance),
        )

        queue = _service(database, events, remote_workers_enabled=True)
        services = SimpleNamespace(
            session_queue=queue,
            configuration=InvokeAIAppConfig(use_memory_db=True, remote_workers_enabled=True),
            logger=logging.getLogger("remote-scheduler-test"),
        )

        # Control when dispatch starts, without substituting queue admission.
        with monkeypatch.context() as patch:
            patch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
            result = asyncio.run(
                queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", runs=3), False, "alice")
            )

        first, second, third = result.item_ids
        rollback[0] = wall_clock == "rollback"
        later_ids: list[int] = []

        monkeypatch.setattr(worker_pool, "_POOLS", {})
        monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
        monkeypatch.setattr(worker_pool, "_LANE_THREAD_BUDGET", worker_pool._LaneThreadBudget())
        monkeypatch.setattr(worker_pool, "_EXECUTION_SLOTS", worker_pool._RemoteExecutionSlots())
        monkeypatch.setattr(worker_pool, "_SLOT_LOCKS", {})
        monkeypatch.setattr(worker_pool, "_configured_global_capacity", lambda: 1)
        monkeypatch.setattr(
            worker_pool,
            "_authorized_remote_client",
            lambda *_: SimpleNamespace(get_current_item=lambda: None),
        )

        # Run the actual scheduler and lane loops synchronously so the
        # virtual clock does not depend on operating-system thread timing.
        monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", Mock(return_value=True))
        monkeypatch.setattr(
            worker_pool._RemoteWorkerPool,
            "ensure_workers",
            lambda pool, workers: pool._run_lane(workers[0]),
        )

        attempts = []

        def run_job(_services, item, _settings, _worker):
            attempts.append(item.item_id)

            if wall_clock == "rollback":
                assert item.started_at < item.created_at
            elif wall_clock == "identical-with-arrivals":
                assert item.started_at == item.created_at

            if wall_clock == "identical-with-arrivals" and item.item_id == third:
                # Both earlier jobs have safely requeued. Submit fresh work
                # after their existing turns, then expire both retry fences.
                assert queue.get_queue_item(first).status == "waiting"
                assert queue.get_queue_item(second).status == "waiting"
                with monkeypatch.context() as patch:
                    patch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
                    later = asyncio.run(
                        queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", runs=3), False, "alice")
                    )
                later_ids.extend(later.item_ids)
                assert worker_pool.schedule_remote_worker_pools(later.item_ids, services)
                advance(2.1)

            if item.item_id in (first, second) and attempts.count(item.item_id) <= 2:
                advance(2.1)
                raise RemoteInvokeError("Temporary transfer polling failure") from TimeoutError("Polling timed out")

            completed = queue.transition_queue_item_if_status(
                item.item_id,
                "completed",
                ("in_progress",),
                queue_item=item,
                expected_status_sequence=item.status_sequence,
            )
            assert completed is not None
            return "completed"

        monkeypatch.setattr(worker_pool, "_run_remote_job", run_job)

        try:
            assert worker_pool.schedule_remote_worker_pools(result.item_ids, services)
            scheduler = worker_pool._SCHEDULERS[id(queue)]
            monkeypatch.setattr(scheduler.wakeup, "wait", lambda timeout: advance(timeout))

            worker_pool._run_pool_scheduler(services, scheduler)

            assert attempts[:3] == [first, second, third], attempts
            assert attempts.count(first) == 3
            assert attempts.count(second) == 3
            assert attempts.count(third) == 1
            if wall_clock == "identical-with-arrivals":
                # A retry that is now eligible must not be overtaken by
                # arrivals made after its turn was established.
                assert attempts[3:5] == [first, second], attempts
                assert len(later_ids) == 3
                assert all(attempts.count(item_id) == 1 for item_id in later_ids)
                assert all(queue.get_queue_item(item_id).status == "completed" for item_id in later_ids)
            assert all(queue.get_queue_item(item_id).status == "completed" for item_id in result.item_ids)
            assert not worker_pool._SCHEDULERS
        finally:
            worker_pool.stop_remote_worker_pools(services)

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
    def test_parked_remote_only_items_are_restored_without_interrupted_work(
        self, queue: SessionQueue, monkeypatch
    ) -> None:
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

        queue._restore_parked_remote_only_items()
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
    config = config_default.DefaultInvokeAIAppConfig(remote_workers_enabled=True)
    monkeypatch.setattr(config_default, "get_config", lambda: config)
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
def test_revoked_job_failure_preserves_active_canceled_or_primary_started_item(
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
        # A suspended primary execution is not a remote admission retry.
        device = "cuda:0" if status == "waiting" else "remote:Worker"
        assert queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",), device=device) is not None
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


@pytest.mark.usefixtures("approved_remote_worker")
def test_revoked_requeued_remote_job_releases_capacity_after_restart(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    queue = _service(database, events, max_queue_size=1, remote_workers_enabled=True)
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice")).item_ids
    assert queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",), device="remote:Worker")
    assert queue.transition_queue_item_if_status(item_id, "waiting", ("in_progress",))
    assert queue.get_queue_item(item_id).started_at is not None
    assert queue.get_admission_backlog_count(QUEUE) == 1
    assert asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).enqueued == 0

    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: WorkerDestinationPolicy([], {}))
    queue = _service(database, events, max_queue_size=1, remote_workers_enabled=True)
    assert queue.get_queue_item(item_id).status == "pending"
    assert queue.get_admission_backlog_count(QUEUE) == 1
    assert asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).enqueued == 0

    assert not worker_pool.ensure_remote_worker_pool(SimpleNamespace(session_queue=queue), item_id)
    item = queue.get_queue_item(item_id)
    assert item.status == "failed"
    assert item.error_type == "RemoteWorkerConfigurationError"
    assert "no longer authorized" in item.error_message
    assert queue.get_admission_backlog_count(QUEUE) == 0
    [local_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    assert queue.dequeue(device="cuda:0").item_id == local_id


@pytest.mark.usefixtures("approved_remote_worker")
def test_revoked_remote_job_failure_does_not_overwrite_newer_waiting_sequence(
    queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice")).item_ids
    assert queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",), device="remote:Worker")
    assert queue.transition_queue_item_if_status(item_id, "waiting", ("in_progress",))
    observed_sequence = queue.get_queue_item(item_id).status_sequence
    monkeypatch.setattr(worker_pool, "_destination_policy", lambda: WorkerDestinationPolicy([], {}))
    original_settings = worker_pool._settings_for_queue_item

    def claim_and_requeue(snapshot):
        settings = original_settings(snapshot)
        assert snapshot.status_sequence == observed_sequence
        assert queue.transition_queue_item_if_status(item_id, "in_progress", ("waiting",), device="remote:Worker")
        assert queue.transition_queue_item_if_status(item_id, "waiting", ("in_progress",))
        return settings

    services = SimpleNamespace(session_queue=queue, logger=Mock())
    monkeypatch.setattr(worker_pool, "_POOLS", {})
    monkeypatch.setattr(worker_pool, "_SCHEDULERS", {})
    monkeypatch.setattr(worker_pool, "_DEFERRED_LANE_RETRY_SECONDS", 0)
    # Keep the real scheduler queue, but control when its work is processed.
    start_scheduler = Mock(side_effect=[True])
    monkeypatch.setattr(worker_pool, "_start_pool_scheduler_locked", start_scheduler)
    with monkeypatch.context() as patch:
        patch.setattr(worker_pool, "_settings_for_queue_item", claim_and_requeue)
        assert not worker_pool.ensure_remote_worker_pool(services, item_id)

    item = queue.get_queue_item(item_id)
    assert item.status == "waiting"
    assert item.status_sequence > observed_sequence
    assert item.error_type is None
    scheduler = worker_pool._SCHEDULERS[id(queue)]
    assert list(scheduler.pending) == [item_id]
    start_scheduler.assert_called_once_with(services, scheduler)

    # The race injection has been removed; consume the actual recovery hint.
    worker_pool._run_pool_scheduler(services, scheduler)

    failed = queue.get_queue_item(item_id)
    assert failed.status == "failed"
    assert failed.status_sequence == item.status_sequence + 1
    assert failed.error_type == "RemoteWorkerConfigurationError"
    assert "no longer authorized" in failed.error_message
    assert not scheduler.pending
    assert not worker_pool._SCHEDULERS
    assert not worker_pool._POOLS
    start_scheduler.assert_called_once_with(services, scheduler)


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
    monkeypatch.setattr(queue._SessionQueue__invoker.services, "configuration", config)  # type: ignore[attr-defined]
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


def test_disabled_native_queue_lifecycle_does_not_enter_remote_runtime(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    def unexpected(*_args, **_kwargs):
        pytest.fail("Native queue operation entered the disabled Remote Workers runtime")

    for name in (
        "validate_remote_worker_batch",
        "validate_remote_worker_graph",
        "schedule_remote_worker_pools",
        "retry_remote_worker_scheduler",
        "stop_remote_worker_pools",
        "_settings_for_queue_item",
        "_settings_for_remote_claim",
    ):
        monkeypatch.setattr(worker_pool, name, Mock(side_effect=unexpected))
    monkeypatch.setattr(SessionQueueQueries, "parked_remote_root_ids", unexpected)
    monkeypatch.setattr(SessionQueueQueries, "recoverable_root_ids", unexpected)

    queue = _service(database, events, remote_workers_enabled=False)
    queue.recover_remote_worker_pools()
    assert queue.dequeue(device="cuda:0") is None
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == item_id and claimed.device == "cuda:0"
    queue.cancel_queue_item(item_id)
    [retry] = queue.retry_items_by_id(QUEUE, [item_id]).retried_items
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == retry.item_id
    assert claimed.retried_from_item_id == item_id
    queue.complete_queue_item(claimed.item_id, queue_item=claimed)
    assert queue.dequeue(device="cuda:0") is None
    queue.stop_remote_worker_pools()


@pytest.mark.usefixtures("approved_remote_worker")
def test_disabling_before_restart_never_runs_persisted_remote_only_work_locally(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    schedule = Mock()
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    queue = _service(database, events, remote_workers_enabled=True)
    pending, parked = asyncio.run(
        queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only", runs=2), False, "alice")
    ).item_ids
    assert queue.transition_queue_item_if_status(parked, "waiting", ("pending",)) is not None
    [local_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    schedule.reset_mock()
    queue = _service(database, events, remote_workers_enabled=False)
    queue.recover_remote_worker_pools()
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == local_id
    failed = queue.get_queue_item(pending)
    assert failed.status == "failed" and failed.device is None
    assert "disabled by the administrator" in failed.error_message
    assert queue.get_queue_item(parked).status == "canceled"
    assert queue.dequeue(device="cuda:1") is None
    schedule.assert_not_called()


@pytest.mark.usefixtures("approved_remote_worker")
def test_mixed_retry_schedules_only_the_remote_clone(queue: SessionQueue, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    schedule = Mock()
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    [remote_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice")).item_ids
    [local_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    queue.cancel_queue_item(remote_id)
    queue.cancel_queue_item(local_id)
    schedule.reset_mock()
    retry = queue.retry_items_by_id(QUEUE, [local_id, remote_id])
    clones = {item.source_item_id: item.item_id for item in retry.retried_items}
    assert set(clones) == {local_id, remote_id}
    schedule.assert_called_once()
    assert schedule.call_args.args[0] == [clones[remote_id]]
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == clones[local_id]


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_committed_remote_retry_schedules_once_when_notification_fails(
    queue: SessionQueue,
    events: TestEventService,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["Distributed", "Remote Only"],
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    schedule = Mock()
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    [remote_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode), False, "alice")).item_ids
    [local_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    queue.cancel_queue_item(remote_id)
    queue.cancel_queue_item(local_id)
    schedule.reset_mock()
    notification = Mock(side_effect=RuntimeError("notification unavailable"))
    monkeypatch.setattr(events, "emit_queue_items_retried", notification)

    with pytest.raises(RuntimeError, match="notification unavailable"):
        queue.retry_items_by_id(QUEUE, [local_id, remote_id])

    notification.assert_called_once()
    pending = queue.get_root_queue_item_priorities(QUEUE, "alice", ("pending",))
    assert len(pending) == 2
    clones = {queue.get_queue_item(item_id).retried_from_item_id: item_id for item_id in pending}
    assert set(clones) == {local_id, remote_id}
    schedule.assert_called_once()
    assert schedule.call_args.args[0] == [clones[remote_id]]


def test_disabled_native_retry_keeps_notification_failure_contract(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    queue = _service(database, events, remote_workers_enabled=False)
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    queue.cancel_queue_item(item_id)
    schedule = Mock(side_effect=AssertionError("Disabled queue entered remote scheduler"))
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    monkeypatch.setattr(events, "emit_queue_items_retried", Mock(side_effect=RuntimeError("notification unavailable")))

    with pytest.raises(RuntimeError, match="notification unavailable"):
        queue.retry_items_by_id(QUEUE, [item_id])

    [clone_id] = queue.get_root_queue_item_priorities(QUEUE, "alice", ("pending",))
    assert queue.get_queue_item(clone_id).retried_from_item_id == item_id
    schedule.assert_not_called()


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("requeued", [False, True])
def test_remote_prepend_overtakes_parked_remote_work(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch, requeued: bool
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    queue = _service(database, events, remote_workers_enabled=True)
    # A native parent already executing does not compete for the next prepend priority.
    _item(database, status="waiting", priority=100, started_at="2026-01-01 00:00:00.000")
    worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
    services = SimpleNamespace(session_queue=queue)
    first = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), True, "alice"))
    [first_id] = first.item_ids
    assert first.priority == 1
    assert queue.dequeue(device="cuda:0") is None
    if requeued:
        claimed = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
        assert claimed is not None and claimed[0].item_id == first_id
        assert queue.transition_queue_item_if_status(first_id, "waiting", ("in_progress",)) is not None
    assert queue.get_queue_item(first_id).status == "waiting"

    second = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), True, "alice"))
    [second_id] = second.item_ids
    assert second.priority == 2
    assert queue.dequeue(device="cuda:0") is None
    claimed = _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())
    assert claimed is not None and claimed[0].item_id == second_id
    assert queue.get_queue_item(first_id).status == "waiting"


def test_disabled_native_prepend_keeps_pending_only_priority(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("Native prepend entered the remote backlog priority query")

    monkeypatch.setattr(SessionQueueQueries, "top_admission_backlog_priority", unexpected)
    queue = _service(database, events, remote_workers_enabled=False, session_queue_mode="FIFO")
    _item(database, status="waiting", priority=100)
    first = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), True, "alice"))
    second = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), True, "alice"))
    assert (first.priority, second.priority) == (1, 2)
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == second.item_ids[0]


def test_previously_enabled_runtime_is_stopped_even_if_disabled_before_shutdown(
    database: Database, events: TestEventService, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    queue = _service(database, events, remote_workers_enabled=True)
    services = queue._SessionQueue__invoker.services  # type: ignore[attr-defined]
    stop = Mock()
    monkeypatch.setattr(worker_pool, "stop_remote_worker_pools", stop)
    services.configuration.remote_workers_enabled = False
    queue.stop_remote_worker_pools()
    stop.assert_called_once_with(services)


@pytest.mark.parametrize("fault", ["batch_read", "queue_read", "emit_before", "emit_after"])
def test_disabled_native_claim_preserves_upstream_notification_failure(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    queue = _service(database, events, remote_workers_enabled=False)
    item_id = _item(database)
    calls = 0
    original_emit = events.emit_queue_item_status_changed

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if fault == "emit_after":
            original_emit(*args, **kwargs)
        raise RuntimeError("notification unavailable after commit")

    target, method = {
        "batch_read": (queue, "get_batch_status"),
        "queue_read": (queue, "get_queue_status"),
        "emit_before": (events, "emit_queue_item_status_changed"),
        "emit_after": (events, "emit_queue_item_status_changed"),
    }[fault]
    with monkeypatch.context() as patch:
        patch.setattr(target, method, fail)
        with pytest.raises(RuntimeError, match="notification unavailable after commit"):
            queue.dequeue(device="cuda:0")

    assert calls == 1
    assert queue.get_queue_item(item_id).status == "in_progress"
    assert _status_events(events) == ([(item_id, "in_progress")] if fault == "emit_after" else [])


def test_disabled_native_admission_uses_pending_count_only(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("Native queue admission entered the remote backlog query")

    monkeypatch.setattr(SessionQueueQueries, "admission_backlog_count", unexpected)
    queue = _service(database, events, max_queue_size=1, remote_workers_enabled=False)
    _item(database, status="completed")
    assert queue.is_full(QUEUE).is_full
    assert queue.get_admission_backlog_count(QUEUE) == 0
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    assert queue.get_admission_backlog_count(QUEUE) == 1
    assert asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "bob")).enqueued == 0
    queue.cancel_queue_item(item_id)
    assert len(queue.retry_items_by_id(QUEUE, [item_id]).retried_items) == 1
    assert queue.get_admission_backlog_count(QUEUE) == 1


@pytest.mark.usefixtures("approved_remote_worker")
def test_guarded_remote_claim_preserves_ownership_after_feature_disabled(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _service(database, events, remote_workers_enabled=True)
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice")).item_ids
    config = queue._SessionQueue__invoker.services.configuration  # type: ignore[attr-defined]

    original_transition = SessionQueueQueries.guarded_transition

    def transition(*args, **kwargs):
        changed = original_transition(*args, **kwargs)
        # The lane already committed its claim when the server feature is switched off.
        config.remote_workers_enabled = False
        return changed

    def fail(*_args, **_kwargs):
        raise RuntimeError("notification unavailable after commit")

    monkeypatch.setattr(SessionQueueQueries, "guarded_transition", transition)
    monkeypatch.setattr(events, "emit_queue_item_status_changed", fail)
    claimed = queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",), device="remote:R1")
    assert claimed is not None and claimed.item_id == item_id and claimed.status == "in_progress"
    assert queue.get_queue_item(item_id).status == "in_progress"


@pytest.mark.parametrize("batched", [False, True])
def test_disabled_native_child_admission_uses_pending_count_only(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch, batched: bool
) -> None:
    from invokeai.app.services.session_queue.session_queue_common import TooManySessionsError

    def unexpected(*_args, **_kwargs):
        pytest.fail("Native child admission entered the remote backlog query")

    monkeypatch.setattr(SessionQueueQueries, "admission_backlog_count", unexpected)
    queue = _service(database, events, max_queue_size=1, remote_workers_enabled=False)
    parent_id, child_sessions = _waiting_parent(database, children=1)
    parent = queue.get_queue_item(parent_id)
    blocker = _item(database)

    def admit_child():
        if batched:
            return queue.enqueue_workflow_call_children(parent, [(child_sessions[0], None)])[0]
        return queue.enqueue_workflow_call_child(parent, child_sessions[0])

    with pytest.raises(TooManySessionsError, match="remaining queue capacity"):
        admit_child()
    queue.cancel_queue_item(blocker)
    child = admit_child()
    assert child.status == "pending"
    assert queue.get_admission_backlog_count(QUEUE) == 1


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("committed", [False, True])
def test_remote_claim_recovery_respects_persisted_status(
    queue: SessionQueue, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice")).item_ids
    assert queue.transition_queue_item_if_status(item_id, "waiting", ("pending",)) is not None
    sequence = queue.get_queue_item(item_id).status_sequence
    worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
    services = SimpleNamespace(session_queue=queue)
    original_transition = SessionQueueQueries.guarded_transition

    settlement_failures = 2

    def lose_claim(self, item_id, status, expected_statuses, **kwargs):
        nonlocal settlement_failures
        if status == "failed":
            if settlement_failures:
                settlement_failures -= 1
                raise RuntimeError("settlement temporarily unavailable")
            return original_transition(self, item_id, status, expected_statuses, **kwargs)
        if committed:
            # The real write commits, but its result is lost before reaching the lane.
            assert original_transition(self, item_id, status, expected_statuses, **kwargs) is not None
        raise RuntimeError("claim write unavailable")

    def claim():
        return _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set())

    with monkeypatch.context() as patch:
        patch.setattr(SessionQueueQueries, "guarded_transition", lose_claim)
        with pytest.raises(worker_pool._RemoteQueueRecoveryError, match=f"Could not claim remote queue item {item_id}"):
            claim()

    persisted = queue.get_queue_item(item_id)
    recoverable_ids = queue.get_recoverable_remote_worker_item_ids()
    if committed:
        assert persisted.status == "failed"
        assert persisted.status_sequence == sequence + 2
        assert persisted.error_type == "RemoteWorkerClaimError"
        assert "No remote execution was started" in persisted.error_message
        assert settlement_failures == 0
        assert item_id not in recoverable_ids
        assert claim() is None
    else:
        assert persisted.status == "waiting"
        assert persisted.status_sequence == sequence
        assert item_id in recoverable_ids
        recovered = claim()
        assert recovered is not None and recovered[0].item_id == item_id

    # Never acquire the same committed ownership transition again.
    assert claim() is None
    assert queue.get_queue_item(item_id).status_sequence == sequence + (2 if committed else 1)
    if not committed:
        queue.cancel_queue_item(item_id)


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("target", ["waiting", "pending", "failed"])
@pytest.mark.parametrize("committed", [False, True])
def test_remote_error_settlement_recovers_exact_persisted_claim(
    queue: SessionQueue, monkeypatch: pytest.MonkeyPatch, target: str, committed: bool
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    mode = "Distributed" if target == "pending" else "Remote Only"
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch(mode), False, "alice")).item_ids
    item = queue.get_queue_item(item_id)
    claimed = queue.transition_queue_item_if_status(item_id, "in_progress", (item.status,), device="remote:Worker")
    assert claimed is not None
    sequence = claimed.status_sequence or 0
    original_transition = SessionQueueQueries.guarded_transition
    attempts = []

    def lose_settlement(self, item_id, status, expected_statuses, **kwargs):
        assert status == target
        attempts.append(kwargs["expected_status_sequence"])
        if len(attempts) == 1:
            if committed:
                assert original_transition(self, item_id, status, expected_statuses, **kwargs) is not None
            raise RuntimeError("Settlement acknowledgement unavailable")
        return original_transition(self, item_id, status, expected_statuses, **kwargs)

    services = SimpleNamespace(session_queue=queue, logger=Mock())
    with monkeypatch.context() as patch:
        patch.setattr(SessionQueueQueries, "guarded_transition", lose_settlement)
        patch.setattr(worker_pool.time, "sleep", Mock(side_effect=[None]))
        if target == "failed":
            assert worker_pool._settle_remote_claim(
                services, claimed, target, error_type="RemoteModelUnavailableError", error_message="Missing model"
            )
        else:
            settings = worker_pool._settings_for_queue_item(claimed)
            assert settings is not None
            assert worker_pool._requeue(services, claimed, settings, "Definitive pre-admission rejection")

    persisted = queue.get_queue_item(item_id)
    assert persisted.status == target
    assert persisted.status_sequence == sequence + 1
    assert attempts == ([sequence] if committed else [sequence, sequence])
    if target == "failed":
        assert persisted.error_type == "RemoteModelUnavailableError"
        assert persisted.error_message == "Missing model"
        assert item_id not in queue.get_recoverable_remote_worker_item_ids()
    else:
        assert item_id in queue.get_recoverable_remote_worker_item_ids()
        queue.cancel_queue_item(item_id)


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("target", ["waiting", "failed"])
@pytest.mark.parametrize("winner", ["canceled", "new_claim"])
def test_remote_error_settlement_does_not_overwrite_concurrent_transition(
    queue: SessionQueue, monkeypatch: pytest.MonkeyPatch, target: str, winner: str
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, _remote_worker_batch("Remote Only"), False, "alice")).item_ids
    item = queue.get_queue_item(item_id)
    claimed = queue.transition_queue_item_if_status(item_id, "in_progress", (item.status,), device="remote:Worker")
    assert claimed is not None
    sequence = claimed.status_sequence or 0
    original_transition = SessionQueueQueries.guarded_transition
    attempts = []

    def lose_settlement(self, item_id, status, expected_statuses, **kwargs):
        assert status == target
        attempts.append(kwargs["expected_status_sequence"])
        if winner == "canceled":
            assert original_transition(self, item_id, "canceled", ("in_progress",)) is not None
        else:
            assert original_transition(self, item_id, "waiting", ("in_progress",)) is not None
            assert original_transition(self, item_id, "in_progress", ("waiting",), device="remote:Other") is not None
        raise RuntimeError("Settlement lost ownership before commit")

    services = SimpleNamespace(session_queue=queue, logger=Mock())
    with monkeypatch.context() as patch:
        patch.setattr(SessionQueueQueries, "guarded_transition", lose_settlement)
        patch.setattr(worker_pool.time, "sleep", Mock(side_effect=[None]))
        assert not worker_pool._settle_remote_claim(services, claimed, target)

    persisted = queue.get_queue_item(item_id)
    assert attempts == [sequence]
    if winner == "canceled":
        assert persisted.status == "canceled"
        assert persisted.status_sequence == sequence + 1
    else:
        assert persisted.status == "in_progress"
        assert persisted.device == "remote:Other"
        assert persisted.status_sequence == sequence + 2
        queue.cancel_queue_item(item_id)
    assert persisted.error_type is None


@pytest.mark.usefixtures("approved_remote_worker")
def test_distributed_saved_workflow_call_uses_native_local_claim(
    queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    batch = _remote_worker_batch("Distributed")
    batch.graph.add_node(CallSavedWorkflowInvocation(id="call", workflow_id="primary-saved-workflow"))
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice")).item_ids
    services = SimpleNamespace(session_queue=queue)
    worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)

    assert not worker_pool.ensure_remote_worker_pool(services, item_id)
    assert not worker_pool._has_eligible_item(services, queue_id=QUEUE, user_id="alice", worker=worker)
    assert _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set()) is None
    item = queue.get_queue_item(item_id)
    settings = worker_pool._settings_from_helper(worker_pool._helper_for_queue_item(item))
    assert settings is not None and settings.workers
    # Even a stale dispatch snapshot must not send this graph to another library.
    with pytest.raises(
        worker_pool.RemoteWorkerConfigurationError, match="Call Saved Workflow requires local execution"
    ):
        worker_pool._build_remote_graph(item, settings, services)

    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == item_id and claimed.device == "cuda:0"
    assert claimed.session.graph.get_node("call").workflow_id == "primary-saved-workflow"


@pytest.mark.usefixtures("approved_remote_worker")
def test_remote_only_saved_workflow_call_rejected_before_admission(
    queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    schedule = Mock()
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    batch = _remote_worker_batch("Remote Only")
    batch.graph.add_node(CallSavedWorkflowInvocation(id="call", workflow_id="primary-saved-workflow"))
    with pytest.raises(
        worker_pool.RemoteWorkerConfigurationError, match="Call Saved Workflow requires local execution"
    ):
        asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice"))
    assert queue.get_admission_backlog_count(QUEUE) == 0
    assert queue.dequeue(device="cuda:0") is None
    schedule.assert_not_called()


@pytest.mark.usefixtures("approved_remote_worker")
@pytest.mark.parametrize("status", ["pending", "waiting", "requeued"])
def test_persisted_remote_only_saved_workflow_call_releases_capacity(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", Mock())
    queue = _service(database, events, max_queue_size=1, remote_workers_enabled=True)
    batch = _remote_worker_batch("Remote Only")
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, batch, False, "alice")).item_ids
    if status == "requeued":
        assert queue.transition_queue_item_if_status(item_id, "in_progress", ("pending",), device="remote:Remote 1")
        assert queue.transition_queue_item_if_status(item_id, "waiting", ("in_progress",))
    elif status == "waiting":
        assert queue.transition_queue_item_if_status(item_id, "waiting", ("pending",))
    # Model an older persisted submission without bypassing the current admission check.
    batch.graph.add_node(CallSavedWorkflowInvocation(id="call", workflow_id="primary-saved-workflow"))
    session = GraphExecutionState(graph=batch.graph)
    with database.begin(write=True) as conn:
        conn.execute(
            update(session_queue)
            .where(session_queue.c.item_id == item_id)
            .values(
                session_id=session.id, session=json.dumps(dump_execution_state(session), default=to_jsonable_python)
            )
        )
    assert queue.get_admission_backlog_count(QUEUE) == 1
    services = SimpleNamespace(session_queue=queue)
    worker = WorkerSpec(url="http://remote-worker.test:9090", name="Remote 1", slot=1)
    assert _claim_for_worker(services, queue_id=QUEUE, user_id="alice", worker=worker, excluded=set()) is None
    assert not worker_pool.ensure_remote_worker_pool(services, item_id)
    item = queue.get_queue_item(item_id)
    assert item.status == "failed"
    assert item.error_type == "RemoteWorkerConfigurationError"
    assert "Call Saved Workflow requires local execution" in item.error_message
    assert queue.get_admission_backlog_count(QUEUE) == 0
    assert not queue.retry_items_by_id(QUEUE, [item_id]).retried_items
    [local_id] = asyncio.run(queue.enqueue_batch(QUEUE, _batch(), False, "alice")).item_ids
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == local_id


def test_saved_workflow_call_admission_unchanged_with_remote_workers_disabled(
    database: Database, events: TestEventService, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool

    schedule = Mock(side_effect=AssertionError("Disabled native submission entered remote runtime"))
    monkeypatch.setattr(worker_pool, "schedule_remote_worker_pools", schedule)
    queue = _service(database, events, remote_workers_enabled=False)
    graph = Graph()
    graph.add_node(CallSavedWorkflowInvocation(id="call", workflow_id="primary-saved-workflow"))
    [item_id] = asyncio.run(queue.enqueue_batch(QUEUE, Batch(graph=graph), False, "alice")).item_ids
    claimed = queue.dequeue(device="cuda:0")
    assert claimed is not None and claimed.item_id == item_id
    assert claimed.session.graph.get_node("call").workflow_id == "primary-saved-workflow"
    schedule.assert_not_called()
