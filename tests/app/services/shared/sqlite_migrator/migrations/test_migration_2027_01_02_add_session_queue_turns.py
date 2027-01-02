"""Accounts keep their place in the rotation across the upgrade, and a partially applied migration can resume."""

from logging import Logger
from pathlib import Path

from sqlalchemy import Connection

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import PortableMigrationContext
from tests.fixtures.migration_state import (
    alembic_operations,
    build_application_migrations,
    migrate_to_before,
    run_migrations,
)

MIGRATION_ID = "2027_01_02_add_session_queue_turns"


def _turns(conn: Connection) -> dict[str, str]:
    rows = conn.exec_driver_sql("SELECT user_id, last_turn_at FROM session_queue_turns").all()
    return {str(user_id): str(last_turn_at) for user_id, last_turn_at in rows}


def test_upgrade_takes_each_accounts_latest_start_and_can_resume(empty_database: Database, tmp_path: Path) -> None:
    migrations = build_application_migrations(tmp_path)
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    items = [
        ("a1", "'alice'", "'2026-01-01 00:00:00.000'"),
        ("a2", "'alice'", "'2026-01-03 00:00:00.000'"),
        ("b1", "'bob'", "'2026-01-02 00:00:00.000'"),
        ("waiting-for-a-first-turn", "'carol'", "NULL"),
        ("without-an-owner", "NULL", "'2026-01-04 00:00:00.000'"),
    ]
    with empty_database.begin(write=True) as conn:
        for session_id, user_id, started_at in items:
            conn.exec_driver_sql(
                "INSERT INTO session_queue (queue_id, batch_id, session_id, session, user_id, started_at, created_at, "
                f"updated_at) VALUES ('default', 'batch', '{session_id}', '{{}}', {user_id}, {started_at}, "
                "'2026-01-01 00:00:00.000', '2026-01-01 00:00:00.000')"
            )
    expected = {"alice": "2026-01-03 00:00:00.000", "bob": "2026-01-02 00:00:00.000"}

    assert run_migrations(empty_database, migrations)

    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    with empty_database.begin(write=True) as conn:
        assert _turns(conn) == expected
        context = PortableMigrationContext(conn, alembic_operations(conn), Logger("test"))
        conn.exec_driver_sql("DELETE FROM session_queue_turns")
        migration.callback(context)
        assert _turns(conn) == expected
        migration.callback(context)
        assert _turns(conn) == expected
