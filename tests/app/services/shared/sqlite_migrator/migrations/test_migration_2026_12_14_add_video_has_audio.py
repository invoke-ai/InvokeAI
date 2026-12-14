"""Videos gain an unknown `has_audio`; existing videos keep everything else and are not probed."""

from logging import Logger
from pathlib import Path
from unittest.mock import MagicMock

from sqlalchemy import delete, inspect

from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.migrator import applied_migrations
from invokeai.app.services.shared.sqlite_migrator.migration_loader import MigrationBuildContext, build_migrations
from invokeai.app.services.shared.sqlite_migrator.migrations.migration_2026_12_14_add_video_has_audio import (
    build_migration,
)
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    MigrationBase,
    PortableMigrationContext,
)
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_impl import Migrator
from tests.fixtures.database import migrate_to_newest
from tests.fixtures.migration_state import alembic_operations

MIGRATION_ID = "2026_12_14_add_video_has_audio"


def _run(db: Database, migrations: list[MigrationBase]) -> bool:
    migrator = Migrator(db)
    for migration in migrations:
        migrator.register_migration(migration)
    return migrator.run_migrations()


def _columns(db: Database) -> set[str]:
    with db.begin(write=False) as conn:
        return {column["name"] for column in inspect(conn).get_columns("videos")}


def _migrations(tmp_path: Path) -> list[MigrationBase]:
    config = DefaultInvokeAIAppConfig(use_memory_db=True, node_cache_size=0)
    config._root = tmp_path
    return build_migrations(MigrationBuildContext(app_config=config, logger=Logger("test"), image_files=MagicMock()))


def test_existing_videos_gain_an_unknown_has_audio(tmp_path: Path) -> None:
    migrations = _migrations(tmp_path)
    db = Database.open_sqlite(None, Logger("test"))
    assert _run(db, [migration for migration in migrations if migration.id != MIGRATION_ID])
    assert "has_audio" not in _columns(db)
    with db.begin(write=True) as conn:
        conn.exec_driver_sql(
            "INSERT INTO videos (video_name, video_origin, video_category, width, height, duration, fps) "
            "VALUES ('old.mp4', 'internal', 'general', 64, 48, 2.0, 8.0);"
        )

    assert _run(db, migrations)

    with db.begin(write=False) as conn:
        rows = conn.exec_driver_sql("SELECT video_name, width, duration, has_audio FROM videos;").all()
    assert rows == [("old.mp4", 64, 2.0, None)]
    db.dispose()


def test_running_again_after_an_interrupted_run_changes_nothing(database: Database, tmp_path: Path) -> None:
    """On MySQL and MariaDB a migration that failed after its DDL runs again on the column it already added."""
    with database.begin(write=True) as conn:
        conn.execute(delete(applied_migrations).where(applied_migrations.c.migration_id == MIGRATION_ID))

    migrate_to_newest(database, tmp_path)

    assert "has_audio" in _columns(database)


def test_a_database_without_videos_is_left_alone(empty_database: Database) -> None:
    with empty_database.begin(write=True) as conn:
        build_migration().callback(
            PortableMigrationContext(conn=conn, op=alembic_operations(conn), logger=Logger("test"))
        )
        assert not inspect(conn).has_table("videos")


def test_the_migration_follows_the_last_change_to_the_videos_table(tmp_path: Path) -> None:
    migration = build_migration()
    assert migration.id == MIGRATION_ID
    assert migration.depends_on == "2026_10_07_drop_sqlite_triggers"
    assert {m.id for m in _migrations(tmp_path)} >= {MIGRATION_ID, migration.depends_on}
