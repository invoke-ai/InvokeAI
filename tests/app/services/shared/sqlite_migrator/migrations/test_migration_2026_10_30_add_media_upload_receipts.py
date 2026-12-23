"""Upload receipts are additive and a partially applied migration can resume."""

from logging import Logger
from pathlib import Path

from sqlalchemy import inspect

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import PortableMigrationContext
from tests.fixtures.migration_state import (
    alembic_operations,
    build_application_migrations,
    migrate_to_before,
    run_migrations,
)

MIGRATION_ID = "2026_10_30_add_media_upload_receipts"


def test_upgrade_preserves_media_and_resumes_after_table_creation(empty_database: Database, tmp_path: Path) -> None:
    migrations = build_application_migrations(tmp_path)
    migrate_to_before(empty_database, migrations, MIGRATION_ID)
    with empty_database.begin(write=True) as conn:
        conn.exec_driver_sql(
            "INSERT INTO images (image_name, image_origin, image_category, width, height, created_at, updated_at) "
            "VALUES ('original.png', 'external', 'user', 8, 8, '2026-01-02 03:04:05.000', '2026-01-02 03:04:05.000')"
        )
    assert run_migrations(empty_database, migrations)
    migration = next(migration for migration in migrations if migration.id == MIGRATION_ID)
    with empty_database.begin(write=True) as conn:
        context = PortableMigrationContext(conn, alembic_operations(conn), Logger("test"))
        context.op.drop_index("idx_media_upload_receipts_expiry", table_name="media_upload_receipts")
        migration.callback(context)
        migration.callback(context)
        assert "idx_media_upload_receipts_expiry" in {
            index["name"] for index in inspect(conn).get_indexes("media_upload_receipts")
        }
        assert conn.exec_driver_sql("SELECT image_name FROM images").scalar_one() == "original.png"
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM media_upload_receipts").scalar_one() == 0


def test_expiry_index_upgrade_keeps_existing_receipts_and_can_resume(empty_database: Database, tmp_path: Path) -> None:
    migration_id = "2026_12_15_index_media_upload_expiry"
    migrations = build_application_migrations(tmp_path)
    migrate_to_before(empty_database, migrations, migration_id)
    with empty_database.begin(write=True) as conn:
        conn.exec_driver_sql(
            "INSERT INTO users (user_id, email, password_hash, created_at, updated_at) "
            "VALUES ('uploader', 'uploader@example.test', 'hash', '2026-01-01 00:00:00.000', '2026-01-01 00:00:00.000')"
        )
        conn.exec_driver_sql(
            "INSERT INTO media_upload_receipts (user_id, upload_key, fingerprint, media_kind, media_name, complete, expires_at) "
            "VALUES ('uploader', 'key', 'digest', 'image', 'original.png', FALSE, '2026-01-02 03:04:05.000')"
        )
    assert run_migrations(empty_database, migrations)
    migration = next(migration for migration in migrations if migration.id == migration_id)
    with empty_database.begin(write=True) as conn:
        context = PortableMigrationContext(conn, alembic_operations(conn), Logger("test"))
        migration.callback(context)
        index = next(
            index
            for index in inspect(conn).get_indexes("media_upload_receipts")
            if index["name"] == "idx_media_upload_receipts_global_expiry"
        )
        assert index["column_names"] == ["expires_at"]
        assert tuple(conn.exec_driver_sql("SELECT media_name, complete FROM media_upload_receipts").one()) == (
            "original.png",
            False,
        )
