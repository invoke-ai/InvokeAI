"""An existing queue's batch index is widened on SQLite, and left alone on a server, without changing a batch's counts."""

from logging import Logger
from pathlib import Path

from sqlalchemy import insert, inspect

from invokeai.app.services.session_queue.session_queue_common import BatchStatus
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.session_queue import session_queue as session_queue_table
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import PortableMigrationContext
from tests.fixtures.migration_state import (
    alembic_operations,
    build_application_migrations,
    migrate_to_before,
    run_migrations,
)

MIGRATION_ID = "2027_01_02_cover_session_queue_batch_counts"
INDEX = "idx_session_queue_batch_id"
COVERING = ["batch_id", "queue_id", "origin", "destination", "status"]

# (queue_id, batch_id, user_id, status)
ROWS = [
    ("default", "batch", "alice", "completed"),
    ("default", "batch", "alice", "pending"),
    ("default", "batch", "bob", "pending"),
    ("default", "other-batch", "alice", "failed"),
    ("other-queue", "batch", "alice", "canceled"),
]


def _index_columns(database: Database) -> list[str | None] | None:
    with database.begin(write=False) as conn:
        indexes = {index["name"]: index["column_names"] for index in inspect(conn).get_indexes("session_queue")}
    return indexes.get(INDEX)


def _counts(queue: SessionQueue) -> list[BatchStatus]:
    return [
        queue.get_batch_status("default", "batch"),
        queue.get_batch_status("default", "batch", user_id="alice"),
        queue.get_batch_status("default", "missing"),
    ]


def test_the_batch_index_covers_the_counts_without_changing_them(empty_database: Database, tmp_path: Path) -> None:
    migrations = build_application_migrations(tmp_path)
    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    assert migration.depends_on == "2026_12_15_index_media_upload_expiry"
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    assert _index_columns(empty_database) == ["batch_id"]

    with empty_database.begin(write=True) as conn:
        conn.execute(
            insert(session_queue_table),
            [
                {
                    "queue_id": queue_id,
                    "session": "{}",
                    "session_id": f"session-{number}",
                    "batch_id": batch_id,
                    "user_id": user_id,
                    "status": status,
                    "origin": "origin",
                    "destination": "canvas",
                    "created_at": "2027-01-01 10:00:00.000",
                    "updated_at": "2027-01-01 10:00:00.000",
                }
                for number, (queue_id, batch_id, user_id, status) in enumerate(ROWS)
            ],
        )
    queue = SessionQueue(empty_database)
    before = _counts(queue)
    everyone, alice, missing = before
    assert (everyone.completed, everyone.pending, everyone.canceled, everyone.total) == (1, 2, 0, 3)
    assert (everyone.origin, everyone.destination) == ("origin", "canvas")
    assert (alice.completed, alice.pending, alice.total) == (1, 1, 2)
    assert missing.total == 0

    expected = COVERING if empty_database.dialect_name == "sqlite" else ["batch_id"]
    assert run_migrations(empty_database, migrations)
    assert _index_columns(empty_database) == expected
    assert _counts(queue) == before

    assert not run_migrations(empty_database, migrations)
    with empty_database.begin(write=True) as conn:
        context = PortableMigrationContext(conn, alembic_operations(conn), Logger("test"))
        # Run again on its own result, it changes nothing.
        migration.callback(context)
        if empty_database.dialect_name == "sqlite":
            # Without the index, it creates it.
            context.op.drop_index(INDEX, table_name="session_queue")
            migration.callback(context)
    assert _index_columns(empty_database) == expected
    assert _counts(queue) == before
