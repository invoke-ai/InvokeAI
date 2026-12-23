"""Bound expiry scans even when accounts stop uploading."""

from sqlalchemy import inspect

from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)


def _index_media_upload_expiry(context: PortableMigrationContext) -> None:
    name = "idx_media_upload_receipts_global_expiry"
    if name not in {index["name"] for index in inspect(context.conn).get_indexes("media_upload_receipts")}:
        context.op.create_index(name, "media_upload_receipts", ["expires_at"])


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2026_12_15_index_media_upload_expiry",
        depends_on="2026_10_30_add_media_upload_receipts",
        callback=_index_media_upload_expiry,
    )
