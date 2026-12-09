"""Make the queue's batch a record of its own, and record the results each finished queue item delivers.

`session_queue_batches` holds what a batch was enqueued as, one row per batch of a queue; its counts and state are
read from its items. Existing batches get a row from their first root item, owned by its account, without the
variations an enqueue records. `session_queue.result_refs` and `result_count` list and count the images and videos an
item delivers (see `result_refs`); finished items get theirs from their sessions, in chunks. Two indexes serve the batch
reads: one that answers a queue's per-batch counts without reading rows, and one that finds the retries of an item.

The DDL runs first and checks what exists, and the data changes skip what is done, so a run that failed halfway on a
server, where every DDL statement commits on its own, completes when run again. The framework runs the migration in
one transaction, so the backfill cannot commit per chunk.
"""

from collections.abc import Iterator
from typing import Any

from sqlalchemy import Column, bindparam, case, column, exists, func, inspect, literal, null, select, table

from invokeai.app.services.session_queue.result_refs import (
    MediaRecord,
    ResultRef,
    deliverable_refs,
    name_chunks,
    produced_refs,
    result_refs_json,
    session_state,
)
from invokeai.app.services.shared.database.dialect import JsonString
from invokeai.app.services.shared.database.schema.metadata import inserted_at
from invokeai.app.services.shared.database.types import BigInt, Key, LongText
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)

_ROLLUP = "idx_session_queue_batch_rollup"
_RETRIED_FROM = "idx_session_queue_retried_from"
_ROLLUP_COLUMNS = [
    "parent_item_id",
    "user_id",
    "batch_id",
    "status",
    "retried_from_item_id",
    "priority",
    "started_at",
    "completed_at",
    "updated_at",
    "result_count",
]
_CHUNK = 500
# The characters of stored sessions the results backfill holds at once.
_SESSION_BUDGET = 32 * 1024 * 1024

_queue = table(
    "session_queue",
    column("item_id"),
    column("queue_id"),
    column("batch_id"),
    column("user_id"),
    column("project_id"),
    column("origin"),
    column("destination"),
    column("created_at"),
    column("workflow"),
    column("field_values"),
    column("parent_item_id"),
    column("retried_from_item_id"),
    column("status"),
    column("session"),
    column("result_refs"),
    column("result_count"),
)
_batches = table(
    "session_queue_batches",
    *(
        column(name)
        for name in (
            "queue_id",
            "batch_id",
            "user_id",
            "project_id",
            "origin",
            "destination",
            "created_at",
            "runs",
            "workflow_name",
            "sample_field_values",
            "variations",
        )
    ),
)
_images = table("images", column("image_name"), column("is_intermediate"), column("image_category"))
_videos = table("videos", column("video_name"), column("is_intermediate"), column("video_category"))


def _create_schema(context: PortableMigrationContext) -> None:
    inspector = inspect(context.conn)
    if not inspector.has_table("session_queue_batches"):
        context.create_table(
            "session_queue_batches",
            Column("queue_id", Key(), primary_key=True),
            Column("batch_id", Key(), primary_key=True),
            Column("user_id", LongText(), nullable=False),
            Column("project_id", LongText()),
            Column("origin", LongText()),
            Column("destination", LongText()),
            inserted_at(),
            Column("runs", BigInt(), nullable=False),
            Column("workflow_name", LongText()),
            Column("sample_field_values", LongText()),
            Column("variations", LongText()),
        )
    columns = {item["name"] for item in inspector.get_columns("session_queue")}
    if "result_refs" not in columns:
        context.op.add_column("session_queue", Column("result_refs", LongText()))
    if "result_count" not in columns:
        context.op.add_column("session_queue", Column("result_count", BigInt()))
    indexes = {index["name"] for index in inspector.get_indexes("session_queue")}
    if _ROLLUP not in indexes:
        on_sqlite = context.conn.dialect.name == "sqlite"
        context.op.create_index(_ROLLUP, "session_queue", _ROLLUP_COLUMNS + (["queue_id"] if on_sqlite else []))
    if _RETRIED_FROM not in indexes:
        context.op.create_index(_RETRIED_FROM, "session_queue", ["retried_from_item_id"])


def _backfill_batches(context: PortableMigrationContext) -> None:
    q = _queue.c
    # Per account: a batch id was unique per account only, so two accounts' batches may share one.
    per_batch = (
        select(
            q.queue_id,
            q.batch_id,
            func.coalesce(func.min(case((q.parent_item_id.is_(None), q.item_id))), func.min(q.item_id)).label(
                "first_item_id"
            ),
            func.min(q.created_at).label("created_at"),
        )
        .group_by(q.queue_id, q.batch_id, q.user_id)
        .subquery("per_batch")
    )
    # The batch's oldest account keeps the record; another account's batch of the same id shows without its facts.
    oldest = (
        select(func.min(per_batch.c.first_item_id).label("item_id"))
        .group_by(per_batch.c.queue_id, per_batch.c.batch_id)
        .subquery("oldest")
    )
    first = _queue.alias("first_item")
    missing = ~exists().where(_batches.c.queue_id == per_batch.c.queue_id, _batches.c.batch_id == per_batch.c.batch_id)
    rows = (
        select(
            per_batch.c.queue_id,
            per_batch.c.batch_id,
            func.coalesce(first.c.user_id, literal("system")),
            first.c.project_id,
            first.c.origin,
            first.c.destination,
            per_batch.c.created_at,
            literal(1),
            JsonString(first.c.workflow, "$.name"),
            first.c.field_values,
            null(),
        )
        .select_from(
            per_batch.join(oldest, oldest.c.item_id == per_batch.c.first_item_id).join(
                first, first.c.item_id == per_batch.c.first_item_id
            )
        )
        .where(missing)
    )
    context.conn.execute(_batches.insert().from_select(list(_batches.c), rows))


def _records(context: PortableMigrationContext, produced: set[ResultRef]) -> dict[ResultRef, MediaRecord]:
    records: dict[ResultRef, MediaRecord] = {}
    for kind, names in name_chunks(produced, _CHUNK):
        if kind == "image":
            found = select(_images.c.image_name, _images.c.is_intermediate, _images.c.image_category)
            found = found.where(_images.c.image_name.in_(names))
        else:
            found = select(_videos.c.video_name, _videos.c.is_intermediate, _videos.c.video_category)
            found = found.where(_videos.c.video_name.in_(names))
        for name, is_intermediate, category in context.conn.execute(found).all():
            records[ResultRef(kind=kind, name=name)] = MediaRecord(bool(is_intermediate), category)
    return records


def _by_size(rows: list[Any]) -> Iterator[list[int]]:
    """Item ids, in groups whose sessions together stay within `_SESSION_BUDGET` characters but for one larger
    session."""
    group: list[int] = []
    size = 0
    for item_id, length in rows:
        if group and size + (length or 0) > _SESSION_BUDGET:
            yield group
            group, size = [], 0
        group.append(item_id)
        size += length or 0
    if group:
        yield group


def _backfill_results(context: PortableMigrationContext) -> None:
    q = _queue.c
    chunk = (
        select(q.item_id, func.length(q.session))
        .where(
            q.status.in_([literal(status) for status in ("completed", "failed", "canceled")]),
            q.result_count.is_(None),
            q.item_id > bindparam("after"),
        )
        .order_by(q.item_id)
        .limit(_CHUNK)
    )
    sessions = select(q.item_id, q.session).where(q.item_id.in_(bindparam("item_ids", expanding=True)))
    write = (
        _queue.update()
        .where(q.item_id == bindparam("target_item_id"))
        .values(result_refs=bindparam("refs"), result_count=bindparam("count"))
    )
    after = 0
    while rows := context.conn.execute(chunk, {"after": after}).all():
        # Sessions can run to megabytes each: only a group of them is held at a time.
        for item_ids in _by_size(rows):
            produced = {
                item_id: produced_refs(session_state(session))
                for item_id, session in context.conn.execute(sessions, {"item_ids": item_ids}).all()
            }
            records = _records(context, {ref for refs in produced.values() for ref in refs})
            values: list[dict[str, Any]] = []
            for item_id, refs in produced.items():
                delivered = deliverable_refs(refs, records)
                values.append({"target_item_id": item_id, "refs": result_refs_json(delivered), "count": len(delivered)})
            context.conn.execute(write, values)
        after = rows[-1][0]


def _migrate(context: PortableMigrationContext) -> None:
    _create_schema(context)
    _backfill_batches(context)
    _backfill_results(context)


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2026_12_08_add_session_queue_batches",
        depends_on="2026_11_09_add_flux3_prompt_upsampler_system_prompt",
        callback=_migrate,
    )
