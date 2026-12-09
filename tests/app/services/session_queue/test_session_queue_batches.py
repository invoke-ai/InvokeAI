"""The queue's batch read model: sections, counted items, paging, results and the batch record's lifecycle."""

import pytest

from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.primitives import ImageCollectionOutput, ImageOutput
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_queue.result_refs import ResultRef
from invokeai.app.services.session_queue.session_queue_common import (
    Batch,
    BatchDatum,
    BatchListTotals,
    BatchSection,
    BatchSummary,
    BatchVariation,
    NodeFieldValue,
)
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Graph
from tests.fixtures.sqlite_database import sqlite_cursor_of
from tests.test_nodes import PromptTestInvocation


@pytest.fixture
def queue(mock_invoker: Invoker, mock_sqlite_database: Database) -> SessionQueue:
    queue = SessionQueue(mock_sqlite_database)
    queue.start(mock_invoker)
    return queue


def _enqueue(
    queue: SessionQueue,
    *,
    runs: int = 1,
    user_id: str = "user-1",
    batch_id: str | None = None,
    origin: str | None = None,
    data: list[list[BatchDatum]] | None = None,
):
    graph = Graph()
    graph.add_node(PromptTestInvocation(id="prompt", prompt="test"))
    batch = Batch(
        graph=graph, runs=runs, origin=origin, data=data, **({"batch_id": batch_id} if batch_id is not None else {})
    )
    result = queue._enqueue_batch("default", batch, False, user_id)
    return result.batch.batch_id, result.item_ids


def _set(queue: SessionQueue, status: str, *item_ids: int, at: str = "2026-01-01 00:00:00.000") -> None:
    column = "started_at" if status == "in_progress" else "completed_at"
    with sqlite_cursor_of(queue) as cursor:
        cursor.executemany(
            f"UPDATE session_queue SET status = ?, {column} = ? WHERE item_id = ?",
            [(status, at, item_id) for item_id in item_ids],
        )


def _sections(queue: SessionQueue) -> dict[str, list[str]]:
    sections: list[BatchSection] = ["now", "next", "history"]
    return {
        section: [b.batch_id for b in queue.list_batches("default", section, caller_id="user-1", owner_id=None).items]
        for section in sections
    }


def _batch(queue: SessionQueue, section: BatchSection, batch_id: str) -> BatchSummary:
    items = queue.list_batches("default", section, caller_id="user-1", owner_id=None).items
    return next(b for b in items if b.batch_id == batch_id)


def _batch_rows(queue: SessionQueue) -> list[str]:
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("SELECT batch_id FROM session_queue_batches ORDER BY batch_id")
        return [row[0] for row in cursor.fetchall()]


def test_a_batch_is_now_while_running_next_while_pending_and_history_once_finished(queue: SessionQueue) -> None:
    running, (started, _) = _enqueue(queue, runs=2, batch_id="running")
    pending, _ = _enqueue(queue, runs=2, batch_id="pending")
    finished, (done, broken) = _enqueue(queue, runs=2, batch_id="finished")
    _set(queue, "in_progress", started)
    _set(queue, "completed", done)
    _set(queue, "failed", broken)

    assert _sections(queue) == {"now": [running], "next": [pending], "history": [finished]}
    now = _batch(queue, "now", running)
    assert (now.counts.in_progress, now.counts.pending, now.counts.total) == (1, 1, 2)
    assert [item.item_id for item in now.running] == [started]
    history = _batch(queue, "history", finished)
    assert (history.counts.completed, history.counts.failed, history.pause_after) == (1, 1, False)
    assert history.first_error is not None and history.first_error.item_id == broken


def test_only_the_newest_retry_of_an_item_is_counted(queue: SessionQueue) -> None:
    batch_id, (done, broken) = _enqueue(queue, runs=2)
    _set(queue, "completed", done)
    _set(queue, "failed", broken)

    (retry,) = [item.item_id for item in queue.retry_items_by_id("default", [broken]).retried_items]
    counts = _batch(queue, "next", batch_id).counts
    assert (counts.pending, counts.completed, counts.failed, counts.total) == (1, 1, 0, 2)

    _set(queue, "canceled", retry)
    counts = _batch(queue, "history", batch_id).counts
    assert (counts.canceled, counts.completed, counts.failed, counts.total) == (1, 1, 0, 2)
    finished = queue.list_batch_items("default", batch_id, "finished", owner_id=None)
    assert finished is not None and [item.item_id for item in finished.items] == [done, retry]


def test_workflow_call_children_are_not_counted(queue: SessionQueue) -> None:
    batch_id, (parent,) = _enqueue(queue)
    _set(queue, "completed", parent)
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute(
            """INSERT INTO session_queue (queue_id, session, session_id, batch_id, user_id, parent_item_id, status)
            SELECT queue_id, session, 'child-session', batch_id, user_id, item_id, 'pending'
            FROM session_queue WHERE item_id = ?""",
            (parent,),
        )

    assert _sections(queue)["history"] == [batch_id]
    assert _batch(queue, "history", batch_id).counts.total == 1
    open_items = queue.list_batch_items("default", batch_id, "open", owner_id=None)
    assert open_items is not None and (open_items.items, open_items.total) == ([], 0)


@pytest.mark.parametrize("page_size", [1, 3])
def test_cursor_paging_returns_every_batch_once_in_section_order(queue: SessionQueue, page_size: int) -> None:
    finished_at = {"a": "05", "b": "09", "c": "05", "d": "01", "e": "07"}
    for batch_id, second in finished_at.items():
        _, (item_id,) = _enqueue(queue, batch_id=batch_id)
        _set(queue, "completed", item_id, at=f"2026-01-01 00:00:{second}.000")
    # Two accounts' pending batches; the caller's come first, then by owner, priority and enqueue order.
    pending = [("user-2", "p1", 0), ("user-1", "p2", 0), ("user-2", "p3", 5), ("user-1", "p4", 5), ("user-2", "p5", 0)]
    for user_id, batch_id, priority in pending:
        _, (item_id,) = _enqueue(queue, user_id=user_id, batch_id=batch_id)
        with sqlite_cursor_of(queue) as cursor:
            cursor.execute("UPDATE session_queue SET priority = ? WHERE item_id = ?", (priority, item_id))
    # Another account's batch under a legacy id it shares with "c", finished at the same time: ordered by owner.
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute(
            """INSERT INTO session_queue (queue_id, session, session_id, batch_id, user_id, status, completed_at)
            SELECT queue_id, session, 'legacy', batch_id, 'user-2', status, completed_at FROM session_queue
            WHERE batch_id = 'c'"""
        )

    def walk(section: BatchSection) -> list[str]:
        seen: list[str] = []
        cursor = None
        while True:
            page = queue.list_batches(
                "default", section, caller_id="user-2", owner_id=None, cursor=cursor, limit=page_size
            )
            seen += [batch.batch_id for batch in page.items]
            assert page.totals.all == (len(finished_at) + 1 if section == "history" else len(pending))
            if (cursor := page.next_cursor) is None:
                return seen

    assert walk("history") == ["b", "e", "a", "c", "c", "d"]
    assert walk("next") == ["p3", "p1", "p5", "p4", "p2"]


def test_an_item_delivers_its_final_media_once_and_readers_drop_deleted_ones(queue: SessionQueue) -> None:
    batch_id, (item_id,) = _enqueue(queue)
    item = queue.dequeue()
    assert item is not None and item.item_id == item_id
    results = item.session.results
    results["prompt"] = ImageOutput(image=ImageField(image_name="final.png"), width=1, height=1)
    results["all"] = ImageCollectionOutput(collection=[ImageField(image_name=n) for n in ("final.png", "gone.png")])
    results["mask"] = ImageOutput(image=ImageField(image_name="mask.png"), width=1, height=1)
    results["resized"] = ImageOutput(image=ImageField(image_name="resized.png"), width=1, height=1)
    queue.save_queue_item_session(item_id, item.session)
    with sqlite_cursor_of(queue) as cursor:
        cursor.executemany(
            "INSERT INTO images (image_name, image_origin, image_category, width, height, is_intermediate) "
            "VALUES (?, 'internal', ?, 1, 1, ?)",
            [
                ("final.png", "general", 0),
                ("gone.png", "general", 0),
                ("mask.png", "mask", 0),
                ("resized.png", "general", 1),
            ],
        )

    running = queue.list_batch_items("default", batch_id, "open", owner_id=None)
    assert running is not None and running.items[0].result_refs is None
    queue.complete_queue_item(item_id)
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("DELETE FROM images WHERE image_name = 'gone.png'")

    final = [ResultRef(kind="image", name="final.png")]
    finished = queue.list_batch_items("default", batch_id, "finished", owner_id=None)
    assert finished is not None and finished.items[0].result_refs == final
    # The total counts what the item delivered, media deleted since included.
    preview = _batch(queue, "history", batch_id).result_preview
    assert (preview.refs, preview.total) == (final, 2)


def test_history_filters_by_status_and_origin_while_totals_count_every_status(queue: SessionQueue) -> None:
    for batch_id, status, project in [("ok", "completed", 1), ("broken", "failed", 1), ("stopped", "canceled", 1)]:
        _, (item_id,) = _enqueue(queue, batch_id=batch_id, origin=f"webv2:p:{project}:q:")
        _set(queue, status, item_id)
    _, (other,) = _enqueue(queue, batch_id="other", origin="webv2:p:2:q:")
    _set(queue, "failed", other)

    def history(**status: str) -> tuple[list[str], BatchListTotals]:
        page = queue.list_batches(
            "default", "history", caller_id="user-1", owner_id="user-1", origin_prefix="webv2:p:1:q:", **status
        )
        return sorted(batch.batch_id for batch in page.items), page.totals

    totals = BatchListTotals(all=3, failed=1, canceled=1)
    assert history() == (["broken", "ok", "stopped"], totals)
    assert history(status="failed") == (["broken"], totals)


def test_a_batch_records_its_first_values_and_what_its_data_varies(queue: SessionQueue) -> None:
    datum = BatchDatum(node_path="prompt", field_name="prompt", items=["a", "b", "a"])
    batch_id, _ = _enqueue(queue, runs=2, data=[[datum]])

    batch = _batch(queue, "next", batch_id)
    assert batch.variations == [BatchVariation(node_path="prompt", field_name="prompt", distinct=2)]
    assert batch.sample_field_values == [NodeFieldValue(node_path="prompt", field_name="prompt", value="a")]
    assert (batch.runs, batch.counts.pending) == (2, 6)


def test_a_retry_restores_the_record_of_a_batch_emptied_meanwhile(
    queue: SessionQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch_id, (broken,) = _enqueue(queue)
    _set(queue, "failed", broken)
    run = queue._queries.run

    def delete_after_the_survey(work, **options):
        result = run(work, **options)
        if options.get("read_only"):
            monkeypatch.setattr(queue._queries, "run", run)
            queue.delete_queue_items_by_id([broken])
        return result

    monkeypatch.setattr(queue._queries, "run", delete_after_the_survey)
    queue.retry_items_by_id("default", [broken])

    assert _batch_rows(queue) == [batch_id]
    assert _batch(queue, "next", batch_id).variations == []


def test_a_batch_record_lives_until_its_last_item_is_deleted(queue: SessionQueue) -> None:
    two, (first, second) = _enqueue(queue, runs=2, batch_id="two")
    _, (done,) = _enqueue(queue, batch_id="done")
    _enqueue(queue, batch_id="waiting")
    _set(queue, "completed", done)

    queue.delete_queue_items_by_id([first])
    assert _batch_rows(queue) == ["done", "two", "waiting"]
    queue.delete_queue_items_by_id([second])
    assert _batch_rows(queue) == ["done", "waiting"]
    queue.prune("default")
    assert _batch_rows(queue) == ["waiting"]
    assert queue.list_batch_items("default", two, "finished", owner_id=None) is None


def test_a_batch_id_another_account_holds_is_replaced(queue: SessionQueue) -> None:
    taken, _ = _enqueue(queue, user_id="user-1", batch_id="shared")
    replaced, (item_id,) = _enqueue(queue, user_id="user-2", batch_id="shared")

    assert taken == "shared" and replaced != "shared"
    assert queue.get_queue_item(item_id).batch_id == replaced
    assert _batch_rows(queue) == sorted(["shared", replaced])


def test_a_member_sees_only_their_own_rows_of_a_batch_id_two_accounts_share(queue: SessionQueue) -> None:
    datum = BatchDatum(node_path="prompt", field_name="prompt", items=["SECRET-A"])
    _, (running, waiting) = _enqueue(
        queue, runs=2, user_id="user-a", batch_id="shared", origin="secret:", data=[[datum]]
    )
    _, (done,) = _enqueue(queue, user_id="user-a", batch_id="a-done")
    _, (theirs_running,) = _enqueue(queue, user_id="user-b", batch_id="b-run")
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute("UPDATE session_queue_batches SET workflow_name = 'SECRET-WORKFLOW' WHERE batch_id = 'shared'")
        # User-b's legacy batch under the same id, from before batch ids were unique per queue.
        cursor.execute(
            """INSERT INTO session_queue (queue_id, session, session_id, batch_id, user_id, status, origin)
            SELECT queue_id, session, 'b-' || item_id, batch_id, 'user-b', 'pending', 'b:'
            FROM session_queue WHERE batch_id = 'shared'"""
        )
        cursor.execute("SELECT item_id FROM session_queue WHERE user_id = 'user-b' AND batch_id = 'shared'")
        legacy = [row[0] for row in cursor.fetchall()]
    _set(queue, "in_progress", running, theirs_running)
    _set(queue, "completed", done)
    _set(queue, "failed", *legacy)

    def page(section: BatchSection, owner_id: str | None) -> list[BatchSummary]:
        listed = queue.list_batches("default", section, caller_id="user-b", owner_id=owner_id)
        if owner_id is not None:
            assert "SECRET" not in listed.model_dump_json() and "secret:" not in listed.model_dump_json()
            assert listed.totals.all == len(listed.items)
        return listed.items

    assert [(b.user_id, b.batch_id) for b in page("now", "user-b")] == [("user-b", "b-run")]
    ((mine),) = page("history", "user-b")
    assert (mine.batch_id, mine.counts.failed, mine.counts.total, mine.origin) == ("shared", 2, 2, "b:")
    assert page("next", "user-b") == []
    # An admin sees both accounts' rows of the id, each with its own owner's facts only.
    (other,) = [b for b in page("history", None) if b.batch_id == "shared"]
    assert (other.user_id, other.workflow_name, other.origin, other.sample_field_values) == ("user-b", None, "b:", None)
    items = queue.list_batch_items("default", "shared", "finished", owner_id="user-b")
    assert items is not None and sorted(item.item_id for item in items.items) == sorted(legacy)
    assert "SECRET" not in items.model_dump_json()
    assert waiting not in [item.item_id for item in items.items]


def test_media_records_find_more_names_than_sqlite_binds_in_one_statement(queue: SessionQueue) -> None:
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute(
            "INSERT INTO images (image_name, image_origin, image_category, width, height, is_intermediate) "
            "VALUES ('last.png', 'internal', 'general', 1, 1, 0)"
        )
    refs = {ResultRef(kind="image", name=f"{n}.png") for n in range(33_000)} | {
        ResultRef(kind="image", name="last.png")
    }

    records = queue._queries.session_queue_batches.media_records(refs)

    assert list(records) == [ResultRef(kind="image", name="last.png")]
