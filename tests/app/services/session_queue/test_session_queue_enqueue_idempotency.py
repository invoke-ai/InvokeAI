import asyncio
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import insert, select, update

from invokeai.app.services.invoker import Invoker
from invokeai.app.services.project_records.project_records_default import ProjectRecordsStorage
from invokeai.app.services.session_queue import session_queue_default
from invokeai.app.services.session_queue.session_queue_common import (
    Batch,
    EnqueueIdempotencyConflictError,
    EnqueueProjectNotFoundError,
    EnqueueReceiptLimitError,
)
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.session_queue import session_queue_enqueue_receipts
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.shared.database.types import timestamp_text
from invokeai.app.services.shared.graph import Graph
from tests.test_nodes import PromptTestInvocation


@pytest.fixture
def session_queue(mock_invoker: Invoker, database: Database) -> SessionQueue:
    with database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [
                {"user_id": user_id, "email": f"{user_id}@example.com", "password_hash": "test"}
                for user_id in ("user-1", "user-2")
            ],
        )
    mock_invoker.services.project_records = ProjectRecordsStorage(database)
    queue = SessionQueue(database)
    queue.start(mock_invoker)
    return queue


def _batch(
    *,
    batch_id: str | None = None,
    idempotency_key: str | None = "webv2:item-1",
    origin: str = "webv2:project-1:item-1",
    prompt: str = "test",
    project_id: str | None = None,
    runs: int = 2,
) -> Batch:
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt=prompt))
    return Batch(
        **({"batch_id": batch_id} if batch_id is not None else {}),
        idempotency_key=idempotency_key,
        graph=graph,
        origin=origin,
        project_id=project_id,
        runs=runs,
    )


def test_enqueue_batch_retries_return_the_original_items(session_queue: SessionQueue) -> None:
    batch = _batch()
    first = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))
    retry = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))

    assert retry.item_ids == first.item_ids
    assert retry.batch.batch_id == first.batch.batch_id
    assert retry.enqueued == first.enqueued == 2
    assert len(session_queue.list_all_queue_items("default")) == 2


def test_distinct_idempotent_enqueues_cannot_share_a_caller_batch_id(session_queue: SessionQueue) -> None:
    caller_batch_id = "caller-reused-batch"
    first = asyncio.run(
        session_queue.enqueue_batch(
            "default", _batch(batch_id=caller_batch_id, idempotency_key="first"), False, "user-1"
        )
    )
    second = asyncio.run(
        session_queue.enqueue_batch(
            "default", _batch(batch_id=caller_batch_id, idempotency_key="second"), False, "user-1"
        )
    )

    assert first.batch.batch_id == caller_batch_id
    assert second.batch.batch_id != caller_batch_id
    assert second.batch.batch_id != first.batch.batch_id
    assert set(first.item_ids).isdisjoint(second.item_ids)
    assert len(first.item_ids) == first.enqueued == 2
    assert len(second.item_ids) == second.enqueued == 2

    session_queue.cancel_by_batch_ids("default", [second.batch.batch_id], user_id="user-1")

    assert all(session_queue.get_queue_item(item_id).status == "pending" for item_id in first.item_ids)
    assert all(session_queue.get_queue_item(item_id).status == "canceled" for item_id in second.item_ids)


def test_concurrent_enqueue_retries_commit_once(session_queue: SessionQueue) -> None:
    batch = _batch()

    async def enqueue_twice():
        return await asyncio.gather(
            session_queue.enqueue_batch("default", batch, False, "user-1"),
            session_queue.enqueue_batch("default", batch, False, "user-1"),
        )

    first, second = asyncio.run(enqueue_twice())

    assert second.item_ids == first.item_ids
    assert len(session_queue.list_all_queue_items("default")) == 2


def test_acknowledgement_does_not_erase_identity_for_an_inflight_retry(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = _batch()
    first_prepared = threading.Event()
    second_prepared = threading.Event()
    release_second = threading.Event()
    prepare_call_count = 0
    original = session_queue_default.prepare_values_to_insert

    def interleave_prepare(*args: Any, **kwargs: Any):
        nonlocal prepare_call_count
        values = original(*args, **kwargs)
        prepare_call_count += 1
        if prepare_call_count == 1:
            first_prepared.set()
            assert second_prepared.wait(timeout=5)
        else:
            second_prepared.set()
            assert release_second.wait(timeout=5)
        return values

    monkeypatch.setattr(session_queue_default, "prepare_values_to_insert", interleave_prepare)

    async def exercise_interleaving():
        first_task = asyncio.create_task(session_queue.enqueue_batch("default", batch, False, "user-1"))
        assert await asyncio.to_thread(first_prepared.wait, 5)
        second_task = asyncio.create_task(session_queue.enqueue_batch("default", batch, False, "user-1"))
        assert await asyncio.to_thread(second_prepared.wait, 5)
        first = await first_task
        session_queue.acknowledge_enqueue("default", batch.idempotency_key or "", "user-1")
        release_second.set()
        return first, await second_task

    first, delayed_retry = asyncio.run(exercise_interleaving())

    assert delayed_retry.item_ids == first.item_ids
    assert len(session_queue.list_all_queue_items("default")) == 2


def test_enqueue_batch_id_is_scoped_by_user(session_queue: SessionQueue) -> None:
    first = asyncio.run(session_queue.enqueue_batch("default", _batch(), False, "user-1"))
    second = asyncio.run(session_queue.enqueue_batch("default", _batch(), False, "user-2"))

    assert len(first.item_ids) == len(second.item_ids) == 2
    assert set(first.item_ids).isdisjoint(second.item_ids)
    assert first.batch.batch_id != second.batch.batch_id
    assert len(session_queue.list_all_queue_items("default")) == 4


def test_enqueue_batch_id_is_scoped_by_queue(session_queue: SessionQueue) -> None:
    first = asyncio.run(session_queue.enqueue_batch("queue-1", _batch(), False, "user-1"))
    second = asyncio.run(session_queue.enqueue_batch("queue-2", _batch(), False, "user-1"))

    assert len(first.item_ids) == len(second.item_ids) == 2
    assert set(first.item_ids).isdisjoint(second.item_ids)
    assert first.batch.batch_id != second.batch.batch_id


def test_enqueue_batch_rejects_identity_reuse_for_changed_payload(session_queue: SessionQueue) -> None:
    asyncio.run(session_queue.enqueue_batch("default", _batch(), False, "user-1"))

    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(prompt="changed"), False, "user-1"))

    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(runs=3), False, "user-1"))

    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(), True, "user-1"))


def test_request_fingerprint_replays_the_winning_result_across_compiled_payloads(session_queue: SessionQueue) -> None:
    first = asyncio.run(
        session_queue.enqueue_batch(
            "default", _batch(batch_id="winner"), False, "user-1", request_fingerprint="request-fingerprint"
        )
    )

    replay = asyncio.run(
        session_queue.enqueue_batch(
            "default",
            _batch(batch_id="loser", prompt="compiled differently"),
            False,
            "user-1",
            request_fingerprint="request-fingerprint",
        )
    )

    assert (replay.item_ids, replay.batch.batch_id, replay.enqueued) == (
        first.item_ids,
        first.batch.batch_id,
        first.enqueued,
    )
    assert len(session_queue.list_all_queue_items("default")) == 2


def test_mixed_fingerprint_and_legacy_receipts_keep_protocol_replay_rules(session_queue: SessionQueue) -> None:
    mcp_batch = _batch(idempotency_key="mcp-first")
    mcp_result = asyncio.run(
        session_queue.enqueue_batch("default", mcp_batch, False, "user-1", request_fingerprint="mcp-request")
    )

    # A legacy caller can replay an MCP receipt only when its compiled batch matches the stored payload.
    web_replay = asyncio.run(session_queue.enqueue_batch("default", mcp_batch, False, "user-1"))
    assert (web_replay.item_ids, web_replay.batch.batch_id) == (mcp_result.item_ids, mcp_result.batch.batch_id)
    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(
            session_queue.enqueue_batch(
                "default", _batch(idempotency_key="mcp-first", prompt="changed"), False, "user-1"
            )
        )

    # A fingerprinted retry cannot validate a legacy receipt, so the same key conflicts in this direction.
    web_batch = _batch(idempotency_key="web-first")
    web_result = asyncio.run(session_queue.enqueue_batch("default", web_batch, False, "user-1"))
    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(
            session_queue.enqueue_batch("default", web_batch, False, "user-1", request_fingerprint="mcp-request")
        )

    assert len(session_queue.list_all_queue_items("default")) == mcp_result.enqueued + web_result.enqueued


def test_request_fingerprint_is_scoped_by_queue_and_user(session_queue: SessionQueue) -> None:
    batch = _batch(idempotency_key="shared-key")
    first = asyncio.run(
        session_queue.enqueue_batch("queue-1", batch, False, "user-1", request_fingerprint="fingerprint-1")
    )

    assert (
        session_queue.get_enqueue_receipt("queue-1", "shared-key", "user-1", request_fingerprint="fingerprint-1")
        is not None
    )
    assert (
        session_queue.get_enqueue_receipt("queue-2", "shared-key", "user-1", request_fingerprint="fingerprint-1")
        is None
    )
    assert (
        session_queue.get_enqueue_receipt("queue-1", "shared-key", "user-2", request_fingerprint="fingerprint-1")
        is None
    )

    other_queue = asyncio.run(
        session_queue.enqueue_batch("queue-2", batch, False, "user-1", request_fingerprint="fingerprint-2")
    )
    other_user = asyncio.run(
        session_queue.enqueue_batch("queue-1", batch, False, "user-2", request_fingerprint="fingerprint-2")
    )
    assert set(first.item_ids).isdisjoint(other_queue.item_ids)
    assert set(first.item_ids).isdisjoint(other_user.item_ids)


def test_request_fingerprint_mismatch_conflicts_in_lookup_and_admission(session_queue: SessionQueue) -> None:
    batch = _batch()
    asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1", request_fingerprint="original"))

    with pytest.raises(EnqueueIdempotencyConflictError):
        session_queue.get_enqueue_receipt(
            "default", batch.idempotency_key or "", "user-1", request_fingerprint="different"
        )
    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1", request_fingerprint="different"))


def test_request_fingerprint_lookup_conflicts_with_a_legacy_receipt(session_queue: SessionQueue) -> None:
    batch = _batch()
    asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))

    with pytest.raises(EnqueueIdempotencyConflictError):
        session_queue.get_enqueue_receipt(
            "default", batch.idempotency_key or "", "user-1", request_fingerprint="mcp-request"
        )


def test_concurrent_request_fingerprints_share_the_winner_result(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = threading.Barrier(2)
    original = session_queue_default.prepare_values_to_insert

    def interleave_prepare(*args: Any, **kwargs: Any):
        values = original(*args, **kwargs)
        prepared.wait(timeout=5)
        return values

    monkeypatch.setattr(session_queue_default, "prepare_values_to_insert", interleave_prepare)

    async def enqueue_variants():
        return await asyncio.gather(
            session_queue.enqueue_batch(
                "default", _batch(batch_id="first", prompt="first"), False, "user-1", request_fingerprint="same"
            ),
            session_queue.enqueue_batch(
                "default", _batch(batch_id="second", prompt="second"), False, "user-1", request_fingerprint="same"
            ),
        )

    first, second = asyncio.run(enqueue_variants())
    receipt = session_queue.get_enqueue_receipt("default", "webv2:item-1", "user-1", request_fingerprint="same")
    items = session_queue.list_all_queue_items("default")

    assert receipt is not None
    assert (first.item_ids, first.batch.batch_id) == (second.item_ids, second.batch.batch_id)
    assert (receipt.item_ids, receipt.batch_id) == (first.item_ids, first.batch.batch_id)
    assert len(items) == 2
    assert {item.batch_id for item in items} == {receipt.batch_id}


def test_concurrent_fingerprint_conflicts_admit_only_the_winner(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = threading.Barrier(2)
    original = session_queue_default.prepare_values_to_insert

    def interleave_prepare(*args: Any, **kwargs: Any):
        values = original(*args, **kwargs)
        prepared.wait(timeout=5)
        return values

    monkeypatch.setattr(session_queue_default, "prepare_values_to_insert", interleave_prepare)

    async def enqueue_variants():
        return await asyncio.gather(
            session_queue.enqueue_batch(
                "default", _batch(batch_id="first", prompt="first"), False, "user-1", request_fingerprint="first"
            ),
            session_queue.enqueue_batch(
                "default", _batch(batch_id="second", prompt="second"), False, "user-1", request_fingerprint="second"
            ),
            return_exceptions=True,
        )

    first, second = asyncio.run(enqueue_variants())
    assert isinstance(first, EnqueueIdempotencyConflictError) != isinstance(second, EnqueueIdempotencyConflictError)
    winner_index = 1 if isinstance(first, EnqueueIdempotencyConflictError) else 0
    winner = (first, second)[winner_index]
    winner_fingerprint = ("first", "second")[winner_index]
    assert not isinstance(winner, BaseException)
    receipt = session_queue.get_enqueue_receipt(
        "default", "webv2:item-1", "user-1", request_fingerprint=winner_fingerprint
    )
    items = session_queue.list_all_queue_items("default")

    assert receipt is not None
    assert (receipt.item_ids, receipt.batch_id) == (winner.item_ids, winner.batch.batch_id)
    assert len(items) == winner.enqueued == 2
    assert {item.batch_id for item in items} == {winner.batch.batch_id}


def test_request_fingerprint_requires_an_idempotency_key(session_queue: SessionQueue) -> None:
    with pytest.raises(ValueError, match="idempotency key"):
        asyncio.run(
            session_queue.enqueue_batch(
                "default", _batch(idempotency_key=None), False, "user-1", request_fingerprint="fp"
            )
        )


def test_enqueue_receipt_survives_queue_item_deletion(session_queue: SessionQueue) -> None:
    batch = _batch()
    first = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))
    session_queue.delete_queue_items_by_id(first.item_ids)

    retry = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))

    assert retry.item_ids == first.item_ids
    assert retry.enqueued == first.enqueued == 2
    assert session_queue.list_all_queue_items("default") == []


def test_a_replay_answers_as_a_retry_does_and_never_admits_the_batch(session_queue: SessionQueue) -> None:
    batch = _batch()
    assert session_queue.replay_enqueue("default", batch, False, "user-1") is None
    assert session_queue.list_all_queue_items("default") == []

    first = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))
    replayed = session_queue.replay_enqueue("default", batch, False, "user-1")

    assert replayed is not None
    assert (replayed.item_ids, replayed.batch.batch_id) == (first.item_ids, first.batch.batch_id)
    with pytest.raises(EnqueueIdempotencyConflictError):
        session_queue.replay_enqueue("default", _batch(prompt="another"), False, "user-1")
    with pytest.raises(EnqueueIdempotencyConflictError):
        session_queue.replay_enqueue("default", batch, True, "user-1")
    assert len(session_queue.list_all_queue_items("default")) == 2


def test_enqueue_receipt_does_not_expire_while_unacknowledged(
    session_queue: SessionQueue, mock_invoker: Invoker, database: Database
) -> None:
    batch = _batch()
    first = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))
    session_queue.delete_queue_items_by_id(first.item_ids)
    with database.begin(write=True) as conn:
        conn.execute(update(session_queue_enqueue_receipts).values(created_at="2000-01-01 00:00:00.000"))

    retry = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))

    assert retry.item_ids == first.item_ids
    assert session_queue.list_all_queue_items("default") == []


def test_acknowledged_enqueue_receipt_still_settles_delayed_retries(session_queue: SessionQueue) -> None:
    batch = _batch()
    first = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))
    session_queue.delete_queue_items_by_id(first.item_ids)

    session_queue.acknowledge_enqueue("default", batch.idempotency_key or "", "user-1")
    second = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))

    assert second.item_ids == first.item_ids
    assert session_queue.list_all_queue_items("default") == []


def test_enqueue_receipt_lookup_is_scoped_by_user_and_queue(session_queue: SessionQueue) -> None:
    batch = _batch()
    accepted = asyncio.run(session_queue.enqueue_batch("queue-1", batch, False, "user-1"))

    receipt = session_queue.get_enqueue_receipt("queue-1", batch.idempotency_key or "", "user-1")

    assert receipt is not None
    assert receipt.batch_id == accepted.batch.batch_id
    assert receipt.item_ids == accepted.item_ids
    assert receipt.requested == accepted.requested
    assert receipt.enqueued == accepted.enqueued
    assert session_queue.get_enqueue_receipt("queue-2", batch.idempotency_key or "", "user-1") is None
    assert session_queue.get_enqueue_receipt("queue-1", batch.idempotency_key or "", "user-2") is None


def test_acknowledge_enqueue_is_scoped_by_user_and_queue(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_UNACKNOWLEDGED_ENQUEUE_RECEIPTS_PER_OWNER", 1
    )
    batch = _batch()
    asyncio.run(session_queue.enqueue_batch("queue-1", batch, False, "user-1"))

    session_queue.acknowledge_enqueue("queue-2", batch.idempotency_key or "", "user-1")
    session_queue.acknowledge_enqueue("queue-1", batch.idempotency_key or "", "user-2")

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(session_queue.enqueue_batch("queue-2", _batch(idempotency_key="second"), False, "user-1"))

    session_queue.acknowledge_enqueue("queue-1", batch.idempotency_key or "", "user-1")
    accepted = asyncio.run(session_queue.enqueue_batch("queue-2", _batch(idempotency_key="second"), False, "user-1"))
    assert accepted.enqueued == 2


def test_expired_acknowledged_receipts_are_collected_on_admission(
    session_queue: SessionQueue, mock_invoker: Invoker, database: Database
) -> None:
    first = _batch(idempotency_key="first")
    asyncio.run(session_queue.enqueue_batch("default", first, False, "user-1"))
    session_queue.acknowledge_enqueue("default", "first", "user-1")
    with database.begin(write=True) as conn:
        conn.execute(
            update(session_queue_enqueue_receipts)
            .where(session_queue_enqueue_receipts.c.idempotency_key == "first")
            .values(acknowledged_at="2000-01-01 00:00:00.000")
        )

    asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="second"), False, "user-1"))

    assert session_queue.get_enqueue_receipt("default", "first", "user-1") is None


def test_acknowledged_receipts_are_retained_for_seven_days(
    session_queue: SessionQueue, mock_invoker: Invoker, database: Database
) -> None:
    first = _batch(idempotency_key="first")
    asyncio.run(session_queue.enqueue_batch("default", first, False, "user-1"))
    session_queue.acknowledge_enqueue("default", "first", "user-1")
    with database.begin(write=True) as conn:
        conn.execute(
            update(session_queue_enqueue_receipts)
            .where(session_queue_enqueue_receipts.c.idempotency_key == "first")
            .values(acknowledged_at=timestamp_text(datetime.now(timezone.utc) - timedelta(days=6)))
        )

    asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="second"), False, "user-1"))

    assert session_queue.get_enqueue_receipt("default", "first", "user-1") is not None


def test_unacknowledged_receipts_are_bounded_without_eviction(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_UNACKNOWLEDGED_ENQUEUE_RECEIPTS_PER_OWNER", 1
    )
    asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="first"), False, "user-1"))

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="second"), False, "user-1"))

    session_queue.acknowledge_enqueue("default", "first", "user-1")
    result = asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="second"), False, "user-1"))
    assert result.enqueued == 2


def test_unacknowledged_receipt_count_limit_is_per_user_across_queues(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_UNACKNOWLEDGED_ENQUEUE_RECEIPTS_PER_OWNER", 1
    )
    first_batch = _batch(idempotency_key="first")
    asyncio.run(session_queue.enqueue_batch("queue-1", first_batch, False, "user-1"))

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(session_queue.enqueue_batch("queue-2", _batch(idempotency_key="second"), False, "user-1"))

    retry = asyncio.run(session_queue.enqueue_batch("queue-1", first_batch, False, "user-1"))
    assert retry.enqueued == 2
    other_user = asyncio.run(session_queue.enqueue_batch("queue-2", _batch(idempotency_key="second"), False, "user-2"))
    assert other_user.enqueued == 2


def test_unacknowledged_receipt_bytes_are_bounded_atomically(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_UNACKNOWLEDGED_ENQUEUE_RECEIPT_BYTES_PER_OWNER",
        1,
    )

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(), False, "user-1"))

    assert session_queue.list_all_queue_items("default") == []
    assert session_queue.get_enqueue_receipt("default", "webv2:item-1", "user-1") is None


def test_fingerprint_bytes_count_toward_receipt_quota(
    session_queue: SessionQueue, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = _batch(batch_id="shared-batch", idempotency_key="shared-key", runs=1)
    asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-2"))
    with database.begin(write=False) as conn:
        legacy_receipt_size = conn.execute(
            select(session_queue_enqueue_receipts.c.byte_size).where(
                session_queue_enqueue_receipts.c.user_id == "user-2"
            )
        ).scalar_one()

    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_ENQUEUE_RECEIPT_BYTES_PER_OWNER",
        legacy_receipt_size,
    )
    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_UNACKNOWLEDGED_ENQUEUE_RECEIPT_BYTES_PER_OWNER",
        legacy_receipt_size,
    )

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1", request_fingerprint="mcp"))

    assert session_queue.get_enqueue_receipt("default", "shared-key", "user-1") is None
    assert [item.user_id for item in session_queue.list_all_queue_items("default")] == ["user-2"]


def test_total_receipt_count_includes_acknowledged_tombstones(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("invokeai.app.services.session_queue.session_queue_default.MAX_ENQUEUE_RECEIPTS_PER_OWNER", 1)
    first_batch = _batch(idempotency_key="first")
    asyncio.run(session_queue.enqueue_batch("default", first_batch, False, "user-1"))
    session_queue.acknowledge_enqueue("default", "first", "user-1")
    retry = asyncio.run(session_queue.enqueue_batch("default", first_batch, False, "user-1"))
    assert retry.enqueued == 2

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="second"), False, "user-1"))


def test_total_receipt_bytes_are_bounded_atomically(
    session_queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "invokeai.app.services.session_queue.session_queue_default.MAX_ENQUEUE_RECEIPT_BYTES_PER_OWNER", 1
    )

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(), False, "user-1"))

    assert session_queue.list_all_queue_items("default") == []


def test_project_scoped_enqueue_requires_an_owned_project(session_queue: SessionQueue, mock_invoker: Invoker) -> None:
    mock_invoker.services.project_records.create("system", "Owned", {}, project_id="project-1")

    with pytest.raises(EnqueueProjectNotFoundError):
        asyncio.run(
            session_queue.enqueue_batch(
                "default", _batch(idempotency_key="missing", project_id="missing"), False, "system"
            )
        )
    with pytest.raises(EnqueueProjectNotFoundError):
        asyncio.run(
            session_queue.enqueue_batch(
                "default", _batch(idempotency_key="wrong-owner", project_id="project-1"), False, "user-1"
            )
        )

    assert session_queue.list_all_queue_items("default") == []


def test_project_deletion_wins_before_new_queue_admission(session_queue: SessionQueue, mock_invoker: Invoker) -> None:
    mock_invoker.services.project_records.create("system", "Doomed", {}, project_id="project-1")
    mock_invoker.services.project_records.delete("system", "project-1")

    with pytest.raises(EnqueueProjectNotFoundError):
        asyncio.run(
            session_queue.enqueue_batch(
                "default", _batch(idempotency_key="after-delete", project_id="project-1"), False, "system"
            )
        )

    assert session_queue.list_all_queue_items("default") == []


def test_existing_enqueue_receipt_settles_after_project_deletion(
    session_queue: SessionQueue, mock_invoker: Invoker
) -> None:
    mock_invoker.services.project_records.create("system", "Doomed", {}, project_id="project-1")
    batch = _batch(project_id="project-1")
    first = asyncio.run(session_queue.enqueue_batch("default", batch, False, "system"))
    mock_invoker.services.project_records.delete("system", "project-1")

    retry = asyncio.run(session_queue.enqueue_batch("default", batch, False, "system"))

    assert retry.item_ids == first.item_ids


def test_full_queue_does_not_consume_the_idempotency_key(
    session_queue: SessionQueue, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 0)
    batch = _batch()

    rejected = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 10)
    accepted = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))

    assert rejected.enqueued == 0
    assert accepted.enqueued == 2


def test_partial_acceptance_is_settled_idempotently_after_capacity_changes(
    session_queue: SessionQueue, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 1)
    batch = _batch(runs=2)
    first = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))
    session_queue.delete_queue_items_by_id(first.item_ids)
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 10)

    retry = asyncio.run(session_queue.enqueue_batch("default", batch, False, "user-1"))

    assert first.enqueued == retry.enqueued == 1
    assert retry.item_ids == first.item_ids
    assert session_queue.list_all_queue_items("default") == []


def test_fingerprinted_partial_acceptance_replays_exact_ids_after_capacity_changes(
    session_queue: SessionQueue, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 1)
    first = asyncio.run(
        session_queue.enqueue_batch("default", _batch(runs=2), False, "user-1", request_fingerprint="stable-request")
    )
    session_queue.delete_queue_items_by_id(first.item_ids)
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 10)

    retry = asyncio.run(
        session_queue.enqueue_batch(
            "default",
            _batch(runs=3, prompt="workflow compiled differently"),
            False,
            "user-1",
            request_fingerprint="stable-request",
        )
    )

    assert first.enqueued == 1
    assert (retry.enqueued, retry.item_ids, retry.batch.batch_id) == (
        first.enqueued,
        first.item_ids,
        first.batch.batch_id,
    )
    assert session_queue.list_all_queue_items("default") == []


def test_zero_item_fingerprinted_admission_leaves_key_unsettled_for_retry(
    session_queue: SessionQueue, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 0)
    batch = _batch(runs=2)

    rejected = asyncio.run(
        session_queue.enqueue_batch("default", batch, False, "user-1", request_fingerprint="stable-request")
    )

    assert rejected.enqueued == 0
    assert (
        session_queue.get_enqueue_receipt(
            "default", batch.idempotency_key or "", "user-1", request_fingerprint="stable-request"
        )
        is None
    )

    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 1)
    accepted = asyncio.run(
        session_queue.enqueue_batch("default", batch, False, "user-1", request_fingerprint="stable-request")
    )

    assert accepted.enqueued == 1
    assert (
        session_queue.get_enqueue_receipt(
            "default", batch.idempotency_key or "", "user-1", request_fingerprint="stable-request"
        )
        is not None
    )


def test_full_queue_does_not_prepare_session_payloads(
    session_queue: SessionQueue, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mock_invoker.services.configuration, "max_queue_size", 1)
    asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="first", runs=1), False, "user-1"))
    requested_prepare_limits: list[int] = []
    original = session_queue_default.prepare_values_to_insert

    def observe_prepare_limit(*args: Any, **kwargs: Any):
        requested_prepare_limits.append(kwargs["max_new_queue_items"])
        return original(*args, **kwargs)

    monkeypatch.setattr(session_queue_default, "prepare_values_to_insert", observe_prepare_limit)

    result = asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="second"), False, "user-1"))

    assert result.enqueued == 0
    assert requested_prepare_limits == [0]


def test_enqueue_batch_rejects_identity_reuse_for_another_origin(session_queue: SessionQueue) -> None:
    asyncio.run(session_queue.enqueue_batch("default", _batch(), False, "user-1"))

    with pytest.raises(EnqueueIdempotencyConflictError):
        asyncio.run(session_queue.enqueue_batch("default", _batch(origin="webv2:project-2:item-2"), False, "user-1"))


def test_enqueued_items_carry_their_project(session_queue: SessionQueue, mock_invoker: Invoker) -> None:
    mock_invoker.services.project_records.create("system", "Owned", {}, project_id="project-1")

    asyncio.run(
        session_queue.enqueue_batch(
            "default", _batch(idempotency_key="scoped", project_id="project-1"), False, "system"
        )
    )
    asyncio.run(session_queue.enqueue_batch("default", _batch(idempotency_key="unscoped"), False, "system"))

    items = session_queue.list_all_queue_items("default")
    assert sorted(item.project_id for item in items if item.project_id is not None) == ["project-1", "project-1"]
    assert [item.project_id for item in items].count(None) == 2


@pytest.mark.parametrize("accepted_before_loss", [True, False])
def test_remote_enqueue_recovers_lost_response(
    session_queue: SessionQueue,
    monkeypatch: pytest.MonkeyPatch,
    accepted_before_loss: bool,
) -> None:
    import json
    from io import BytesIO
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, urlsplit

    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteConfig,
        RemoteInvokeClient,
        RemoteInvokeError,
    )

    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test", user_id="user-1"))

    enqueue_payloads: list[dict[str, Any]] = []
    queue_id = "default"
    user_id = "user-1"

    def request_raw(
        method: str,
        path: str,
        body: Any = None,
        **kwargs: Any,
    ) -> bytes:
        url = urlsplit(path)

        if method == "GET" and url.path == "/api/v1/auth/status":
            return b'{"multiuser_enabled": false}'

        if method == "GET" and url.path.endswith("/enqueue_batch/receipt"):
            key = parse_qs(url.query)["idempotency_key"][0]
            receipt = session_queue.get_enqueue_receipt(queue_id, key, user_id)
            if receipt is None:
                raise HTTPError(
                    path,
                    404,
                    "Not Found",
                    {},
                    BytesIO(b'{"detail":"Enqueue receipt not found"}'),
                )
            return receipt.model_dump_json().encode("utf-8")

        if method == "POST" and url.path.endswith("/enqueue_batch"):
            payload = json.loads(body)
            enqueue_payloads.append(payload)
            first_request = len(enqueue_payloads) == 1

            if first_request and not accepted_before_loss:
                raise RemoteInvokeError("Simulated lost HTTP request")

            batch = Batch.model_validate(payload["batch"])
            result = asyncio.run(
                session_queue.enqueue_batch(
                    queue_id,
                    batch,
                    payload.get("prepend", False),
                    user_id,
                )
            )

            if first_request:
                raise RemoteInvokeError("Simulated lost HTTP response")

            return result.model_dump_json().encode("utf-8")

        if method == "POST" and url.path.endswith("/enqueue_batch/acknowledge"):
            payload = json.loads(body)
            session_queue.acknowledge_enqueue(queue_id, payload["idempotency_key"], user_id)
            return b""

        raise AssertionError(f"Unexpected HTTP request: {method} {path}")

    monkeypatch.setattr(client, "_request_raw", request_raw)

    graph = _batch(runs=1).graph.model_dump(mode="json")

    item_id = client.enqueue_graph(graph, queue_id=queue_id)

    items = session_queue.list_all_queue_items(queue_id)

    assert len(items) == 1
    assert items[0].item_id == item_id

    key = enqueue_payloads[0]["batch"]["idempotency_key"]
    assert key

    receipt = session_queue.get_enqueue_receipt(queue_id, key, user_id)
    assert receipt is not None
    assert receipt.item_ids == [item_id]

    assert all(payload == enqueue_payloads[0] for payload in enqueue_payloads)


def test_remote_client_acknowledgement_releases_receipt_allowance(
    session_queue: SessionQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool
    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteConfig,
        RemoteInvokeClient,
        RemoteInvokeError,
    )

    monkeypatch.setattr(
        session_queue_default,
        "MAX_UNACKNOWLEDGED_ENQUEUE_RECEIPTS_PER_OWNER",
        1,
    )

    key = "remote-worker:test-attempt"
    queue_id = "default"
    user_id = "user-1"

    first = asyncio.run(
        session_queue.enqueue_batch(
            queue_id,
            _batch(idempotency_key=key, runs=1),
            False,
            user_id,
        )
    )

    with pytest.raises(EnqueueReceiptLimitError):
        asyncio.run(
            session_queue.enqueue_batch(
                queue_id,
                _batch(idempotency_key="second", runs=1),
                False,
                user_id,
            )
        )

    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test", user_id=user_id))

    attempts = 0

    def request_raw(method, path, body=None, **kwargs):
        nonlocal attempts
        if method == "GET" and path == "/api/v1/auth/status":
            return b'{"multiuser_enabled": false}'

        assert method == "POST"
        assert path == "/api/v1/queue/default/enqueue_batch/acknowledge"

        payload = json.loads(body)
        assert payload == {"idempotency_key": key}

        attempts += 1

        if attempts <= 2:
            raise RemoteInvokeError("Temporary acknowledgement failure")

        session_queue.acknowledge_enqueue(
            queue_id,
            payload["idempotency_key"],
            user_id,
        )
        return b""

    monkeypatch.setattr(client, "_request_raw", request_raw)

    monkeypatch.setattr(worker_pool.time, "sleep", lambda *_: None)

    worker_pool._acknowledge_remote_enqueue(
        SimpleNamespace(logger=Mock()),
        client,
        worker_pool.WorkerSpec("http://worker.test", "Worker", 1),
        first.item_ids[0],
        key,
    )

    assert attempts == 3

    second = asyncio.run(
        session_queue.enqueue_batch(
            queue_id,
            _batch(idempotency_key="second", runs=1),
            False,
            user_id,
        )
    )

    assert second.enqueued == 1
    assert second.item_ids != first.item_ids

    receipt = session_queue.get_enqueue_receipt(queue_id, key, user_id)
    assert receipt is not None
    assert receipt.item_ids == first.item_ids


@pytest.mark.parametrize("accepted_during_reconciliation", [True, False])
def test_remote_enqueue_delayed_admission_after_cancellation(
    session_queue: SessionQueue,
    monkeypatch: pytest.MonkeyPatch,
    accepted_during_reconciliation: bool,
) -> None:
    import json
    from io import BytesIO
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, urlsplit

    from invokeai.app.invocations.remote_worker.remote_client import (
        RemoteConfig,
        RemoteEnqueueUncertainError,
        RemoteInvokeClient,
        RemoteInvokeError,
    )

    queue_id = "default"
    user_id = "user-1"
    key = "remote-worker:delayed-admission"

    client = RemoteInvokeClient(RemoteConfig(base_url="http://worker.test", user_id=user_id))

    submissions = []
    receipt_lookups = 0
    canceled = False

    def accept_original_submission():
        assert len(submissions) == 1
        payload = submissions[0]

        return asyncio.run(
            session_queue.enqueue_batch(
                queue_id,
                Batch.model_validate(payload["batch"]),
                payload.get("prepend", False),
                user_id,
            )
        )

    def request_raw(method, path, body=None, **kwargs):
        nonlocal receipt_lookups, canceled

        url = urlsplit(path)

        if method == "GET" and url.path == "/api/v1/auth/status":
            return b'{"multiuser_enabled": false}'

        if method == "POST" and url.path.endswith("/enqueue_batch"):
            submissions.append(json.loads(body))
            assert len(submissions) == 1, "Unexpected submission replay"
            canceled = True
            raise RemoteInvokeError("Original submission response lost")

        if method == "GET" and url.path.endswith("/enqueue_batch/receipt"):
            receipt_lookups += 1

            assert parse_qs(url.query)["idempotency_key"] == [key]

            if accepted_during_reconciliation and receipt_lookups == 3:
                accept_original_submission()

            receipt = session_queue.get_enqueue_receipt(queue_id, key, user_id)

            if receipt is None:
                raise HTTPError(
                    path,
                    404,
                    "Not Found",
                    {},
                    BytesIO(b'{"detail":"Enqueue receipt not found"}'),
                )

            return receipt.model_dump_json().encode("utf-8")

        raise AssertionError(f"Unexpected request: {method} {path}")

    monkeypatch.setattr(client, "_request_raw", request_raw)

    graph = _batch(runs=1).graph.model_dump(mode="json")

    if accepted_during_reconciliation:
        item_id = client.enqueue_graph(
            graph,
            queue_id=queue_id,
            idempotency_key=key,
            is_canceled=lambda: canceled,
        )
    else:
        with pytest.raises(RemoteEnqueueUncertainError) as error:
            client.enqueue_graph(
                graph,
                queue_id=queue_id,
                idempotency_key=key,
                is_canceled=lambda: canceled,
            )

        assert key in str(error.value)
        assert not session_queue.list_all_queue_items(queue_id)

        # The original transaction may still commit after the
        # primary has exhausted its reconciliation attempts.
        result = accept_original_submission()
        item_id = result.item_ids[0]

    assert canceled
    assert len(submissions) == 1
    assert receipt_lookups == 3

    items = session_queue.list_all_queue_items(queue_id)
    assert len(items) == 1
    assert items[0].item_id == item_id

    receipt = session_queue.get_enqueue_receipt(queue_id, key, user_id)
    assert receipt is not None
    assert receipt.item_ids == [item_id]
