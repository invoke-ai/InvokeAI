"""Display names become usernames, and an email becomes optional."""

import logging
from pathlib import Path

import pytest
from sqlalchemy import column, select, table

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import UniqueViolation
from invokeai.app.services.shared.database.schema.client_state import client_state
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.shared.sqlite_migrator.migrations.migration_2026_12_14_add_usernames import _change_columns
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    MigrationBase,
    PortableMigration,
    PortableMigrationContext,
)
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.migration_state import (
    alembic_operations,
    build_application_migrations,
    migrate_to_before,
    run_migrations,
)

MIGRATION_ID = "2026_12_14_add_usernames"
# The accounts table as it was before this migration. A server gives `created_at` and `updated_at` no default.
_ACCOUNTS = table(
    "users",
    column("user_id"),
    column("email"),
    column("display_name"),
    column("password_hash"),
    column("created_at"),
    column("updated_at"),
)


@pytest.fixture
def migrations(tmp_path: Path) -> list[MigrationBase]:
    return build_application_migrations(tmp_path)


def _insert_accounts(database: Database, accounts: list[tuple[str, str | None, str]]) -> None:
    """`(user_id, display_name, created_at)`: accounts from before the migration, each with an email."""
    with database.begin(write=True) as conn:
        for user_id, display_name, created_at in accounts:
            conn.execute(
                _ACCOUNTS.insert().values(
                    user_id=user_id,
                    email=f"{user_id}@example.com",
                    display_name=display_name,
                    password_hash="x",
                    created_at=created_at,
                    updated_at=created_at,
                )
            )


def _usernames(database: Database) -> dict[str, tuple[str | None, str | None]]:
    with database.begin(write=False) as conn:
        rows = conn.execute(select(users.c.user_id, users.c.username, users.c.username_key)).all()
    return {user_id: (username, key) for user_id, username, key in rows}


def test_a_display_name_becomes_the_username_of_the_oldest_account_that_has_it(
    empty_database: Database, migrations: list[MigrationBase]
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_accounts(
        empty_database,
        [
            ("alice", "Alice", "2026-01-01 00:00:00.000"),
            # The same name in another case, created earlier than the first below: it keeps the name.
            ("zed-9", "zed", "2026-01-01 00:00:00.000"),
            ("zed-1", "ZED", "2026-01-02 00:00:00.000"),
            ("zed-2", "Zed", "2026-01-03 00:00:00.000"),
            # Created at the same time: the smaller user id keeps it.
            ("b-tie", "Tie", "2026-02-01 00:00:00.000"),
            ("a-tie", "tie", "2026-02-01 00:00:00.000"),
            ("blank", "", "2026-03-01 00:00:00.000"),
            ("spaces", "   ", "2026-03-01 00:00:00.000"),
            ("unset", None, "2026-03-01 00:00:00.000"),
            ("mail", "bob@example.com", "2026-03-01 00:00:00.000"),
            ("long", "x" * 65, "2026-03-01 00:00:00.000"),
            ("control", "Bad\x07Name", "2026-03-01 00:00:00.000"),
            # Trimmed.
            ("padded", "  Pat  ", "2026-03-01 00:00:00.000"),
            ("longest", "y" * 64, "2026-03-01 00:00:00.000"),
            # Folded the way every backend keys a name.
            ("accent", "ÅSA", "2026-03-01 00:00:00.000"),
        ],
    )

    assert run_migrations(empty_database, migrations)

    found = _usernames(empty_database)
    assert found["alice"] == ("Alice", "alice")
    # The oldest keeps it, though its user id is the largest: created_at orders before the id does.
    assert found["zed-9"] == ("zed", "zed")
    assert found["zed-1"] == (None, None)
    assert found["zed-2"] == (None, None)
    assert found["a-tie"] == ("tie", "tie")
    assert found["b-tie"] == (None, None)
    for rejected in ("blank", "spaces", "unset", "mail", "long", "control"):
        assert found[rejected] == (None, None), rejected
    assert found["padded"] == ("Pat", "pat")
    assert found["longest"] == ("y" * 64, "y" * 64)
    assert found["accent"] == ("ÅSA", "åsa")


def test_every_account_keeps_its_email_and_the_system_account_keeps_its_name(
    empty_database: Database, migrations: list[MigrationBase]
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_accounts(
        empty_database, [("one", "Same", "2026-01-01 00:00:00.000"), ("two", "same", "2026-01-02 00:00:00.000")]
    )

    run_migrations(empty_database, migrations)

    with empty_database.begin(write=False) as conn:
        emails = dict(conn.execute(select(users.c.user_id, users.c.email)).all())
    assert emails["one"] == "one@example.com"
    assert emails["two"] == "two@example.com"
    if empty_database.dialect_name == "sqlite":
        # A server's schema has no account the migrations seeded.
        assert _usernames(empty_database)["system"] == ("System", "system")


def test_the_migrated_table_takes_accounts_without_an_email_and_refuses_a_taken_username(
    empty_database: Database, migrations: list[MigrationBase]
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    run_migrations(empty_database, migrations)

    with empty_database.begin(write=True) as conn:
        for user_id in ("a", "b"):
            conn.execute(
                users.insert().values(
                    user_id=user_id, email=None, username=user_id, username_key=user_id, password_hash="x"
                )
            )
    with pytest.raises(UniqueViolation):
        with empty_database.begin(write=True) as conn:
            conn.execute(users.insert().values(user_id="c", username="A", username_key="a", password_hash="x"))


def test_running_the_migration_again_changes_nothing(
    empty_database: Database, migrations: list[MigrationBase], tmp_path: Path
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_accounts(
        empty_database,
        [("alice", "Alice", "2026-01-01 00:00:00.000"), ("dup", "alice", "2026-01-02 00:00:00.000")],
    )
    run_migrations(empty_database, migrations)
    before = _usernames(empty_database)

    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    assert isinstance(migration, PortableMigration)
    with empty_database.begin(write=True) as conn:
        migration.callback(
            PortableMigrationContext(conn=conn, op=alembic_operations(conn), logger=InvokeAILogger.get_logger("test"))
        )

    assert _usernames(empty_database) == before


def test_a_run_that_stopped_after_the_columns_changed_finishes_the_names(
    empty_database: Database, migrations: list[MigrationBase]
) -> None:
    """On MySQL and MariaDB the DDL commits as it runs, so a failed run leaves the columns changed and the names not."""
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_accounts(
        empty_database,
        [("alice", "Alice", "2026-01-01 00:00:00.000"), ("dup", "alice", "2026-01-02 00:00:00.000")],
    )
    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    assert isinstance(migration, PortableMigration)
    with empty_database.begin(write=True) as conn:
        if empty_database.dialect_name == "sqlite":
            conn.exec_driver_sql("PRAGMA foreign_keys = OFF")
        context = PortableMigrationContext(
            conn=conn, op=alembic_operations(conn), logger=InvokeAILogger.get_logger("test")
        )
        _change_columns(context)
    assert _usernames(empty_database)["dup"] == ("alice", None)

    assert run_migrations(empty_database, migrations)

    assert _usernames(empty_database)["alice"] == ("Alice", "alice")
    assert _usernames(empty_database)["dup"] == (None, None)


def test_each_display_name_that_is_not_kept_is_logged_with_its_reason(
    empty_database: Database, migrations: list[MigrationBase], caplog: pytest.LogCaptureFixture
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_accounts(
        empty_database,
        [
            ("alice", "Alice", "2026-01-01 00:00:00.000"),
            ("twin", "ＡＬＩＣＥ", "2026-01-02 00:00:00.000"),
            ("mail", "bob@example.com", "2026-01-03 00:00:00.000"),
            ("hidden", "Zed​", "2026-01-04 00:00:00.000"),
            ("unset", None, "2026-01-05 00:00:00.000"),
            ("blank", "  ", "2026-01-06 00:00:00.000"),
        ],
    )

    with caplog.at_level(logging.WARNING):
        assert run_migrations(empty_database, migrations)

    # The fullwidth name is the same name as Alice's once normalized, and Alice is older.
    assert _usernames(empty_database)["alice"] == ("Alice", "alice")
    warned = [record.getMessage() for record in caplog.records if "keeps no username" in record.getMessage()]
    assert len(warned) == 3
    assert "twin" in warned[0] and "twin@example.com" in warned[0] and "ＡＬＩＣＥ" in warned[0]
    assert "taken by account alice" in warned[0]
    assert "mail" in warned[1] and "cannot contain @" in warned[1]
    assert "hidden" in warned[2] and "invisible" in warned[2]


def test_the_rows_that_reference_an_account_survive_the_rebuild_of_the_table(
    empty_database: Database, migrations: list[MigrationBase]
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_accounts(empty_database, [("alice", "Alice", "2026-01-01 00:00:00.000")])
    with empty_database.begin(write=True) as conn:
        conn.execute(client_state.insert(), {"user_id": "alice", "key": "panel", "value": "{}"})

    run_migrations(empty_database, migrations)

    with empty_database.begin(write=False) as conn:
        kept = conn.execute(select(client_state.c.user_id, client_state.c.key).order_by(client_state.c.user_id)).all()
        if empty_database.dialect_name == "sqlite":
            assert conn.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    assert [tuple(row) for row in kept] == [("alice", "panel")]
