"""Widen the session queue's batch index so that it answers a batch's status counts alone.

Every status change of a queue item counts its batch's items by status, with the batch's origin and destination.
`idx_session_queue_batch_id` held only the batch id, so the count read every row of the batch, and `status`, `origin`
and `destination` are stored after the large `session` blob: each row's overflow pages were walked to reach them.

The index keeps its name and its leading column, so the other lookups by batch still find their rows through it.
`queue_id` is there because the counts filter on it. Two choices keep the bulk cancels of a batch on their plans:
`status` comes last, since right after the batch id it would draw their lookups by status to this index; and `user_id`
is left out, since with it the index would cover their lookup of an account's items in progress. The counts of one
account's part of a batch, which the API reads and no status change does, therefore still read the batch's rows.

SQLite only. On MySQL and MariaDB `queue_id`, `origin` and `destination` are long texts, which no index holds whole.
"""

from sqlalchemy import inspect

from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)

_NAME = "idx_session_queue_batch_id"
_COLUMNS = ["batch_id", "queue_id", "origin", "destination", "status"]


def _cover_session_queue_batch_counts(context: PortableMigrationContext) -> None:
    if context.conn.dialect.name != "sqlite":
        return
    existing = {index["name"]: index["column_names"] for index in inspect(context.conn).get_indexes("session_queue")}
    if existing.get(_NAME) == _COLUMNS:
        return
    if _NAME in existing:
        context.op.drop_index(_NAME, table_name="session_queue")
    context.op.create_index(_NAME, "session_queue", _COLUMNS)


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2027_01_02_cover_session_queue_batch_counts",
        depends_on="2026_12_15_index_media_upload_expiry",
        callback=_cover_session_queue_batch_counts,
    )
