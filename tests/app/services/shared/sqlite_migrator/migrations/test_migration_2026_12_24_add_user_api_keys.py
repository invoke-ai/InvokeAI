"""Existing accounts remain unchanged and API-key storage follows account ownership."""

from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import Boolean, Column, delete, inspect, select, update

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import ForeignKeyViolation, UniqueViolation
from invokeai.app.services.shared.database.schema.metadata import default
from invokeai.app.services.shared.database.schema.users import user_api_keys, users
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

MIGRATION_ID = "2026_12_24_add_user_api_keys"


@pytest.fixture
def migrations(tmp_path: Path) -> list[MigrationBase]:
    return build_application_migrations(tmp_path)


def _insert_account(
    database: Database, user_id: str, *, is_admin: bool = False, is_active: bool = True, token_epoch: int = 0
) -> None:
    with database.begin(write=True) as conn:
        conn.execute(
            users.insert().values(
                user_id=user_id,
                username=user_id,
                username_key=user_id,
                password_hash=f"{user_id}-hash",
                is_admin=is_admin,
                is_active=is_active,
                token_epoch=token_epoch,
            )
        )


def _key_values(key_id: str, user_id: str, key_hash: str) -> dict[str, object]:
    return {
        "key_id": key_id,
        "user_id": user_id,
        "name": "Automation",
        "key_hash": key_hash,
        "key_prefix": "invk_test",
        "expires_at": "2099-01-01 00:00:00.000",
        "token_epoch": 0,
        "last_used_at": None,
        "revoked_at": None,
        "history_removed_at": None,
    }


def test_migration_builder_contract(migrations: list[MigrationBase]) -> None:
    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    assert isinstance(migration, PortableMigration)
    assert migration.depends_on == "2026_12_14_add_usernames"


def test_existing_and_new_accounts_do_not_gain_api_key_permission(
    empty_database: Database, migrations: list[MigrationBase]
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_account(empty_database, "alice", is_active=False, token_epoch=3)
    _insert_account(empty_database, "admin", is_admin=True, token_epoch=7)

    assert run_migrations(empty_database, migrations)
    _insert_account(empty_database, "bob")

    with empty_database.begin(write=False) as conn:
        rows = conn.execute(
            select(
                users.c.user_id,
                users.c.password_hash,
                users.c.is_admin,
                users.c.is_active,
                users.c.token_epoch,
                users.c.api_keys_allowed,
            ).where(users.c.user_id.in_(["alice", "admin", "bob"]))
        ).all()
        assert {tuple(row) for row in rows} == {
            ("alice", "alice-hash", False, False, 3, False),
            ("admin", "admin-hash", True, True, 7, False),
            ("bob", "bob-hash", False, True, 0, False),
        }
        assert conn.execute(select(user_api_keys.c.key_id)).all() == []


def test_key_hashes_are_unique_and_keys_are_deleted_with_their_account(
    empty_database: Database, migrations: list[MigrationBase]
) -> None:
    assert run_migrations(empty_database, migrations)
    _insert_account(empty_database, "alice")
    _insert_account(empty_database, "bob")
    with empty_database.begin(write=True) as conn:
        new_key = _key_values("a", "alice", "a" * 64)
        del new_key["history_removed_at"]
        conn.execute(user_api_keys.insert().values(**new_key))
        assert (
            conn.execute(select(user_api_keys.c.history_removed_at).where(user_api_keys.c.key_id == "a")).scalar_one()
            is None
        )
        conn.execute(user_api_keys.insert().values(**_key_values("b", "alice", "b" * 64)))
        conn.execute(user_api_keys.insert().values(**_key_values("c", "bob", "c" * 64)))

    with pytest.raises(UniqueViolation):
        with empty_database.begin(write=True) as conn:
            conn.execute(user_api_keys.insert().values(**_key_values("duplicate", "bob", "a" * 64)))
    with pytest.raises(ForeignKeyViolation):
        with empty_database.begin(write=True) as conn:
            conn.execute(user_api_keys.insert().values(**_key_values("orphan", "missing", "d" * 64)))
    with empty_database.begin(write=True) as conn:
        conn.execute(delete(users).where(users.c.user_id == "alice"))
        assert conn.execute(select(user_api_keys.c.key_id)).scalars().all() == ["c"]


@pytest.mark.parametrize("stage", ["column", "table", "index"])
def test_migration_recovers_from_each_partial_schema_state(
    empty_database: Database, migrations: list[MigrationBase], stage: str
) -> None:
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    _insert_account(empty_database, "alice", token_epoch=3)
    _insert_account(empty_database, "bob", is_active=False, token_epoch=7)
    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    assert isinstance(migration, PortableMigration)
    account_rows = select(users).where(users.c.user_id.in_(["alice", "bob"])).order_by(users.c.user_id)
    key_rows = select(user_api_keys).order_by(user_api_keys.c.key_id)

    with empty_database.begin(write=True) as conn:
        operations = alembic_operations(conn)
        operations.add_column(
            "users", Column("api_keys_allowed", Boolean(), nullable=False, server_default=default(False))
        )
        context = PortableMigrationContext(conn=conn, op=operations, logger=InvokeAILogger.get_logger("test"))
        if stage == "table":
            # Leave the table in place, as an interruption between DDL statements can on MySQL and MariaDB.
            with patch.object(operations, "create_index", side_effect=RuntimeError("interrupted")):
                with pytest.raises(RuntimeError, match="interrupted"):
                    migration.callback(context)
        elif stage == "index":
            # All DDL succeeded, but the migrator has not recorded the migration.
            migration.callback(context)

        assert inspect(conn).has_table("user_api_keys") is (stage != "column")
        if stage != "column":
            indexes = {index["name"]: index["column_names"] for index in inspect(conn).get_indexes("user_api_keys")}
            columns = {column["name"]: column for column in inspect(conn).get_columns("user_api_keys")}
            assert columns["history_removed_at"]["nullable"]
            assert indexes.get("idx_user_api_keys_user_id") == (["user_id"] if stage == "index" else None)

        conn.execute(update(users).where(users.c.user_id == "alice").values(api_keys_allowed=True))
        expected_accounts = conn.execute(account_rows).all()
        expected_keys = []
        if stage != "column":
            conn.execute(
                user_api_keys.insert(),
                [
                    {
                        **_key_values("a", "alice", "a" * 64),
                        "name": "Active integration",
                        "token_epoch": 3,
                        "last_used_at": "2026-12-01 00:00:00.000",
                    },
                    {
                        **_key_values("b", "alice", "b" * 64),
                        "name": "Revoked integration",
                        "token_epoch": 2,
                        "revoked_at": "2026-12-02 00:00:00.000",
                    },
                    {
                        **_key_values("c", "bob", "c" * 64),
                        "name": "Expired integration",
                        "token_epoch": 7,
                        "expires_at": "2020-01-01 00:00:00.000",
                    },
                    {
                        **_key_values("d", "bob", "d" * 64),
                        "name": "Invalidated integration",
                        "token_epoch": 6,
                    },
                    {
                        **_key_values("e", "alice", "e" * 64),
                        "name": "Removed integration",
                        "token_epoch": 3,
                        "revoked_at": "2026-12-02 00:00:00.000",
                        "history_removed_at": "2026-12-03 00:00:00.000",
                    },
                ],
            )
            expected_keys = conn.execute(key_rows).all()

    assert run_migrations(empty_database, migrations)
    assert not run_migrations(empty_database, migrations)
    with empty_database.begin(write=True) as conn:
        assert conn.execute(account_rows).all() == expected_accounts
        assert conn.execute(key_rows).all() == expected_keys

        migration.callback(
            PortableMigrationContext(conn=conn, op=alembic_operations(conn), logger=InvokeAILogger.get_logger("test"))
        )
        indexes = {index["name"]: index["column_names"] for index in inspect(conn).get_indexes("user_api_keys")}
        assert indexes["idx_user_api_keys_user_id"] == ["user_id"]
        assert conn.execute(account_rows).all() == expected_accounts
        assert conn.execute(key_rows).all() == expected_keys
