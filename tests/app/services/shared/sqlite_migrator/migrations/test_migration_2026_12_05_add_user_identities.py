"""An account's external identities: one provider subject belongs to one account, and goes with it."""

from pathlib import Path

import pytest
from sqlalchemy import delete, func, insert, inspect, select, text

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import ForeignKeyViolation, UniqueViolation
from invokeai.app.services.shared.database.schema.users import user_identities, users
from invokeai.app.services.shared.sqlite_migrator.migrations.migration_2026_12_05_add_user_identities import (
    build_migration,
)
from tests.fixtures.migration_state import build_application_migrations, migrate_to_before, run_migrations

MIGRATION_ID = "2026_12_05_add_user_identities"


@pytest.fixture
def migrated(empty_database: Database, tmp_path: Path) -> Database:
    """An account from before this migration, then the migration."""
    migrations = build_application_migrations(tmp_path)
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    with empty_database.begin(write=True) as conn:
        conn.execute(
            insert(users).values(user_id="alice", email="alice@example.com", display_name="Alice", password_hash="x")
        )
    assert run_migrations(empty_database, migrations)
    assert not run_migrations(empty_database, migrations)
    return empty_database


def _identity(identity_id: str, user_id: str = "alice", subject: str = "u-1", provider: str = "proxy") -> object:
    return insert(user_identities).values(identity_id=identity_id, user_id=user_id, provider=provider, subject=subject)


def _identities(db: Database) -> int:
    with db.begin(write=False) as conn:
        return conn.execute(select(func.count()).select_from(user_identities)).scalar_one()


def test_the_migration_depends_on_an_existing_migration_under_its_module_name() -> None:
    migration = build_migration()

    assert migration.id == MIGRATION_ID
    assert migration.depends_on == "2026_11_09_add_flux3_prompt_upsampler_system_prompt"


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
