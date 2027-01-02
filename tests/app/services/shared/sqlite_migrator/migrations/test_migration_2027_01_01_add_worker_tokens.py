"""The worker token table is additive, and a partially applied migration can resume."""

from logging import Logger
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import inspect

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import PortableMigrationContext
from tests.fixtures.migration_state import (
    alembic_operations,
    build_application_migrations,
    migrate_to_before,
    run_migrations,
)

MIGRATION_ID = "2027_01_01_add_worker_tokens"
INDEX = "idx_worker_tokens_user_id"


def test_upgrade_resumes_after_creating_the_table(
    empty_database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    migrations = build_application_migrations(tmp_path)
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)

    with empty_database.begin(write=True) as conn:
        context = PortableMigrationContext(conn, alembic_operations(conn), Logger("test"))
        with monkeypatch.context() as patched:
            # A server has committed the table by now, so the next startup finds it without its index.
            patched.setattr(context.op, "create_index", MagicMock(side_effect=InterruptedError))
            with pytest.raises(InterruptedError):
                migration.callback(context)
        assert inspect(conn).has_table("worker_tokens")
        assert INDEX not in {index["name"] for index in inspect(conn).get_indexes("worker_tokens")}

    assert run_migrations(empty_database, migrations)

    with empty_database.begin(write=False) as conn:
        assert INDEX in {index["name"] for index in inspect(conn).get_indexes("worker_tokens")}
