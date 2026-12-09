"""Batch controls: moving a batch between bands, retries joining Normal, canceling queued items, retry by selector."""

import pytest

from invokeai.app.services.events.events_common import BatchOrderChangedEvent
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_queue.session_queue_common import Batch
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Graph
from invokeai.app.services.working_memory_calibration.working_memory_calibration_common import CALIBRATION_ORIGIN_PREFIX
from tests.fixtures.sqlite_database import sqlite_cursor_of
from tests.test_nodes import PromptTestInvocation


@pytest.fixture
def queue(mock_invoker: Invoker, mock_sqlite_database: Database) -> SessionQueue:
    queue = SessionQueue(mock_sqlite_database)
    queue.start(mock_invoker)
    mock_invoker.services.session_queue = queue
    return queue


def _enqueue(
    queue: SessionQueue, batch_id: str, *, runs: int = 1, user_id: str = "user-1", origin: str | None = None
) -> list[int]:
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt="test"))
    batch = Batch(graph=graph, runs=runs, batch_id=batch_id, origin=origin)
    return queue._enqueue_batch("default", batch, False, user_id).item_ids


def _set(queue: SessionQueue, status: str, *item_ids: int) -> None:
    with sqlite_cursor_of(queue) as cursor:
        cursor.executemany(
            "UPDATE session_queue SET status = ?, completed_at = '2026-01-01 00:00:00.000' WHERE item_id = ?",
            [(status, item_id) for item_id in item_ids],
        )


def _add_child(queue: SessionQueue, parent: int, status: str) -> int:
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute(
            """INSERT INTO session_queue (queue_id, session, session_id, batch_id, user_id, parent_item_id, status)
            SELECT queue_id, session, ?, batch_id, user_id, item_id, ?
            FROM session_queue WHERE item_id = ?""",
            (f"child-{parent}-{status}", status, parent),
        )
        return int(cursor.lastrowid or 0)


def _up_next(queue: SessionQueue, owner_id: str = "user-1") -> list[str]:
    page = queue.list_batches("default", "next", caller_id=owner_id, owner_id=owner_id)
    return [batch.batch_id for batch in page.items]


def _priorities(queue: SessionQueue, *item_ids: int) -> list[int]:
    return [queue.get_queue_item(item_id).priority for item_id in item_ids]


def test_promote_puts_a_batch_atop_its_owners_first_band_and_a_later_promote_above_it(
    queue: SessionQueue, mock_invoker: Invoker
) -> None:
    for batch_id in ("a", "b", "c"):
        _enqueue(queue, batch_id)
    # Another account's priorities do not lift this one's First band.
    (theirs,) = _enqueue(queue, "theirs", user_id="user-2")
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("UPDATE session_queue SET priority = 5 WHERE item_id = ?", (theirs,))

    first = queue.set_batch_band("default", "b", "first", owner_id="user-1")
    assert first is not None and (first.priority, first.updated) == (1, 1)
    assert _up_next(queue) == ["b", "a", "c"]

    queue.set_batch_band("default", "c", "first", owner_id="user-1")
    assert _up_next(queue) == ["c", "b", "a"]
    # Promoting the top batch again keeps it where it is.
    again = queue.set_batch_band("default", "c", "first", owner_id="user-1")
    assert again is not None and again.priority == 2

    events = [e for e in mock_invoker.services.events.events if isinstance(e, BatchOrderChangedEvent)]
    assert [(e.batch_id, e.user_id, e.priority) for e in events][-2:] == [("c", "user-1", 2), ("c", "user-1", 2)]


def test_demote_steps_a_batch_down_to_last_and_normal_puts_it_back(queue: SessionQueue) -> None:
    for batch_id in ("a", "b", "c"):
        _enqueue(queue, batch_id)
    queue.set_batch_band("default", "c", "first", owner_id="user-1")

    queue.set_batch_band("default", "c", "normal", owner_id="user-1")
    assert _up_next(queue) == ["a", "b", "c"]
    queue.set_batch_band("default", "a", "last", owner_id="user-1")
    assert _up_next(queue) == ["b", "c", "a"]
    queue.set_batch_band("default", "a", "normal", owner_id="user-1")
    assert _up_next(queue) == ["a", "b", "c"]
    assert queue.set_batch_band("default", "a", "last", owner_id="user-2") is None


def test_a_band_change_moves_only_pending_items_and_their_workflow_call_children(queue: SessionQueue) -> None:
    running, done, waiting = _enqueue(queue, "batch", runs=3)
    claimed = queue.dequeue()
    assert claimed is not None and claimed.item_id == running
    _set(queue, "completed", done)
    child = _add_child(queue, running, "pending")

    moved = queue.set_batch_band("default", "batch", "last", owner_id="user-1")

    assert moved is not None and moved.updated == 2
    assert _priorities(queue, running, done, waiting, child) == [0, 0, -1, -1]
    assert queue.get_queue_item(running).status == "in_progress"


def test_retry_clones_join_the_normal_band(queue: SessionQueue) -> None:
    (item_id,) = _enqueue(queue, "batch")
    queue.set_batch_band("default", "batch", "first", owner_id="user-1")
    _set(queue, "failed", item_id)

    (retried,) = queue.retry_items_by_id("default", [item_id]).retried_items

    assert _priorities(queue, item_id, retried.item_id) == [1, 0]


def test_cancel_queued_leaves_the_running_item_and_its_workflow_call_chain_alone(queue: SessionQueue) -> None:
    parent, running, queued = _enqueue(queue, "batch", runs=3)
    child = _add_child(queue, parent, "in_progress")
    sibling = _add_child(queue, parent, "pending")
    _set(queue, "waiting", parent)
    claimed = queue.dequeue()
    assert claimed is not None and claimed.item_id == running

    result = queue.cancel_by_batch_ids("default", ["batch"], include_in_progress=False)

    statuses = [queue.get_queue_item(item_id).status for item_id in (parent, child, sibling, running, queued)]
    assert statuses == ["waiting", "in_progress", "pending", "in_progress", "canceled"]
    assert result.canceled == 1


def test_retry_by_selector_retries_only_counted_items_of_its_owner_and_statuses(queue: SessionQueue) -> None:
    failed, retried_failure, canceled, completed = _enqueue(queue, "batch", runs=4)
    (theirs,) = _enqueue(queue, "theirs", user_id="user-2")
    _set(queue, "failed", failed, retried_failure, theirs)
    _set(queue, "canceled", canceled)
    _set(queue, "completed", completed)
    _add_child(queue, completed, "failed")
    (earlier_retry,) = queue.retry_items_by_id("default", [retried_failure]).retried_items
    _set(queue, "completed", earlier_retry.item_id)

    only_failed = queue.retry_by_selector("default", owner_id="user-1")
    assert only_failed is not None and only_failed.retried_item_ids == [failed]

    both = queue.retry_by_selector("default", owner_id="user-1", batch_id="batch", statuses=["failed", "canceled"])
    assert both is not None and both.retried_item_ids == [canceled]
    assert queue.retry_by_selector("default", owner_id="user-2", batch_id="batch") is None


def test_retry_by_selector_leaves_calibration_items_to_a_retry_of_their_own_batch(queue: SessionQueue) -> None:
    (mine,) = _enqueue(queue, "mine")
    (calibration,) = _enqueue(queue, "calibration", origin=CALIBRATION_ORIGIN_PREFIX + "run")
    (shouted,) = _enqueue(queue, "shouted", origin=CALIBRATION_ORIGIN_PREFIX.upper() + "run")
    _set(queue, "failed", mine, calibration, shouted)

    unscoped = queue.retry_by_selector("default", owner_id="user-1")
    assert unscoped is not None and unscoped.retried_item_ids == [mine]
    scoped = queue.retry_by_selector("default", owner_id="user-1", batch_id="calibration")
    assert scoped is not None and scoped.retried_item_ids == [calibration]


def test_a_band_change_on_a_batch_id_two_accounts_share_moves_the_members_rows_or_for_an_admin_each_owners(
    queue: SessionQueue, mock_invoker: Invoker
) -> None:
    _enqueue(queue, "theirs", user_id="user-2")
    queue.set_batch_band("default", "theirs", "first", owner_id="user-2")
    (mine,) = _enqueue(queue, "shared")
    (theirs,) = _enqueue(queue, "shared-too", user_id="user-2")
    # Enqueue now gives another account's batch id a fresh one; older queues still hold shared ids.
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("UPDATE session_queue SET batch_id = 'shared' WHERE item_id = ?", (theirs,))
    events = mock_invoker.services.events.events

    member = queue.set_batch_band("default", "shared", "first", owner_id="user-1")
    assert member is not None and (member.priority, member.updated) == (1, 1)
    assert _priorities(queue, mine, theirs) == [1, 0]

    seen = len(events)
    admin = queue.set_batch_band("default", "shared", "first", owner_id=None)
    # Each owner's First band is their own: user-2's other batch already sits at 1.
    assert admin is not None and (admin.priority, admin.updated) == (2, 2)
    assert _priorities(queue, mine, theirs) == [1, 2]
    moved = [(e.user_id, e.priority) for e in events[seen:] if isinstance(e, BatchOrderChangedEvent)]
    assert sorted(moved) == [("user-1", 1), ("user-2", 2)]
