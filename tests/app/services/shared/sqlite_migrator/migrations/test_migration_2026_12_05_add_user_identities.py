"""An account's external identities: one provider subject belongs to one account, and goes with it."""

from pathlib import Path

import pytest
from sqlalchemy import delete, func, insert, inspect, select, text

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import ForeignKeyViolation, UniqueViolation
from invokeai.app.services.shared.database.schema.users import user_identities, users
from tests.fixtures.migration_state import (
    build_application_migrations,
    migrate_to_before,
    migrations_before,
    run_migrations,
)

MIGRATION_ID = "2026_12_05_add_user_identities"


@pytest.fixture
def migrated(empty_database: Database, tmp_path: Path) -> Database:
    """An account from before this migration, then the migration."""
    migrations = build_application_migrations(tmp_path)
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    with empty_database.begin(write=True) as conn:
        conn.execute(insert(users).values(user_id="alice", email="alice@example.com", password_hash="x"))
    assert run_migrations(empty_database, migrations)
    assert not run_migrations(empty_database, migrations)
    return empty_database


def _identity(identity_id: str, user_id: str = "alice", subject: str = "u-1", provider: str = "proxy") -> object:
    return insert(user_identities).values(identity_id=identity_id, user_id=user_id, provider=provider, subject=subject)


def _identities(db: Database) -> int:
    with db.begin(write=False) as conn:
        return conn.execute(select(func.count()).select_from(user_identities)).scalar_one()


def test_a_database_that_ran_the_identity_migration_first_keeps_its_identities_through_the_username_migration(
    empty_database: Database, tmp_path: Path
) -> None:
    """An installation from before accounts had usernames: the identity table exists, `users` still has `display_name`."""
    if empty_database.dialect_name != "sqlite":
        pytest.skip("The old `display_name` rows are written with SQLite SQL")
    migrations = build_application_migrations(tmp_path)
    assert run_migrations(empty_database, migrations_before(migrations, "2026_12_14_add_usernames"))
    with empty_database.begin(write=True) as conn:
        conn.execute(
            text(
                "INSERT INTO users (user_id, email, display_name, password_hash) "
                "VALUES ('alice', 'alice@example.org', 'Alice', ''), ('bob', 'bob@example.org', 'alice', 'x')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO user_identities (identity_id, user_id, provider, subject) "
                "VALUES ('i1', 'alice', 'proxy', 'u1'), ('i2', 'bob', 'proxy', 'u2')"
            )
        )

    assert run_migrations(empty_database, migrations)

    with empty_database.begin(write=False) as conn:
        names = dict(
            conn.execute(select(users.c.user_id, users.c.username).where(users.c.user_id.in_(["alice", "bob"]))).all()
        )
        owners = dict(conn.execute(select(user_identities.c.identity_id, user_identities.c.user_id)).all())
        foreign_keys = inspect(conn).get_foreign_keys("user_identities")
    # The oldest account keeps a name two accounts had; the other has none and signs in by email.
    assert names == {"alice": "Alice", "bob": None}
    assert owners == {"i1": "alice", "i2": "bob"}
    assert [(key["referred_table"], key["options"].get("ondelete")) for key in foreign_keys] == [("users", "CASCADE")]


def test_a_provider_subject_belongs_to_one_account_and_an_account_may_have_several(migrated: Database) -> None:
    with migrated.begin(write=True) as conn:
        conn.execute(_identity("i1"))
        conn.execute(_identity("i2", subject="u-2"))
        conn.execute(_identity("i3", provider="https://issuer.example"))
    assert _identities(migrated) == 3

    with pytest.raises(UniqueViolation):
        with migrated.begin(write=True) as conn:
            conn.execute(_identity("i4", user_id="alice"))


def test_an_identity_needs_its_account_and_goes_with_it(migrated: Database) -> None:
    with pytest.raises(ForeignKeyViolation):
        with migrated.begin(write=True) as conn:
            conn.execute(_identity("i1", user_id="nobody"))
    with migrated.begin(write=True) as conn:
        conn.execute(_identity("i1"))

    with migrated.begin(write=True) as conn:
        conn.execute(delete(users).where(users.c.user_id == "alice"))

    assert _identities(migrated) == 0


def test_the_migration_completes_a_run_that_stopped_after_the_table(migrated: Database, tmp_path: Path) -> None:
    server = migrated.dialect_name != "sqlite"
    with migrated.begin(write=True) as conn:
        if server:
            # The foreign key needs an index on MySQL/MariaDB: a run that stopped after CREATE TABLE has InnoDB's own.
            conn.execute(text("CREATE INDEX user_id ON user_identities (user_id)"))
        conn.execute(text("DROP INDEX idx_user_identities_user_id" + (" ON user_identities" if server else "")))
        conn.execute(text("DELETE FROM applied_migrations WHERE migration_id = :id"), {"id": MIGRATION_ID})
    migrations = build_application_migrations(tmp_path)

    assert run_migrations(migrated, migrations)

    with migrated.begin(write=False) as conn:
        assert "idx_user_identities_user_id" in {i["name"] for i in inspect(conn).get_indexes("user_identities")}
