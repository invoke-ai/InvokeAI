"""Enqueue receipts gain a nullable request fingerprint while existing receipts retain their values."""

from logging import Logger
from pathlib import Path

from sqlalchemy import inspect, select

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.migrator import applied_migrations
from invokeai.app.services.shared.database.schema.session_queue import session_queue_enqueue_receipts
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import PortableMigrationContext
from tests.fixtures.migration_state import (
    alembic_operations,
    build_application_migrations,
    migrate_to_before,
    run_migrations,
)

MIGRATION_ID = "2026_10_29_add_session_queue_request_fingerprint"


def test_migration_preserves_existing_receipt_values_as_legacy_receipt(
    empty_database: Database, tmp_path: Path
) -> None:
    migrations = build_application_migrations(tmp_path)
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    with empty_database.begin(write=False) as conn:
        applied = set(conn.execute(select(applied_migrations.c.migration_id)).scalars())
    assert "2026_10_13_add_session_queue_delivery" in applied

    with empty_database.begin(write=True) as conn:
        conn.exec_driver_sql(
            "INSERT INTO users (user_id, email, password_hash, created_at, updated_at) "
            "VALUES ('alice', 'alice@example.com', 'test-hash', '2026-01-02 03:04:05.000', "
            "'2026-01-02 03:04:05.000')"
        )
        conn.exec_driver_sql(
            "INSERT INTO session_queue_enqueue_receipts "
            "(queue_id, user_id, idempotency_key, payload_hash, batch_id, requested, enqueued, priority, "
            "item_ids, byte_size, created_at, acknowledged_at) "
            "VALUES ('default', 'alice', 'legacy-key', 'payload', 'batch', 2, 1, 0, '[41]', 10, "
            "'2026-01-02 03:04:05.000', NULL)"
        )

    legacy_columns = (
        session_queue_enqueue_receipts.c.queue_id,
        session_queue_enqueue_receipts.c.user_id,
        session_queue_enqueue_receipts.c.idempotency_key,
        session_queue_enqueue_receipts.c.payload_hash,
        session_queue_enqueue_receipts.c.batch_id,
        session_queue_enqueue_receipts.c.requested,
        session_queue_enqueue_receipts.c.enqueued,
        session_queue_enqueue_receipts.c.priority,
        session_queue_enqueue_receipts.c.item_ids,
        session_queue_enqueue_receipts.c.byte_size,
        session_queue_enqueue_receipts.c.created_at,
        session_queue_enqueue_receipts.c.acknowledged_at,
    )
    with empty_database.begin(write=False) as conn:
        original_receipt = conn.execute(select(*legacy_columns)).one()

    assert run_migrations(empty_database, migrations)
    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    with empty_database.begin(write=True) as conn:
        context = PortableMigrationContext(conn, alembic_operations(conn), Logger("test"))
        migration.callback(context)
        migration.callback(context)
        row = conn.execute(select(*legacy_columns, session_queue_enqueue_receipts.c.request_fingerprint)).one()
        columns = {column["name"]: column for column in inspect(conn).get_columns("session_queue_enqueue_receipts")}

    assert row.request_fingerprint is None
    assert tuple(row[:-1]) == tuple(original_receipt)
    assert columns["request_fingerprint"]["nullable"] is True


def test_new_database_schema_includes_nullable_request_fingerprint(database: Database) -> None:
    with database.begin(write=False) as conn:
        columns = {column["name"]: column for column in inspect(conn).get_columns("session_queue_enqueue_receipts")}
    assert columns["request_fingerprint"]["nullable"] is True
