"""Reserve a caller's upload key in the same transaction that creates the media record."""

from sqlalchemy import Boolean, Column, ForeignKey, Table, column, insert, inspect, select, table

from invokeai.app.services.shared.database.schema.metadata import USER_ID_LENGTH
from invokeai.app.services.shared.database.types import Key, LongText, Timestamp
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)


def _add_media_upload_receipts(context: PortableMigrationContext) -> None:
    if not inspect(context.conn).has_table("media_upload_receipts"):
        Table("users", context.metadata, Column("user_id", Key(USER_ID_LENGTH), primary_key=True))
        context.create_table(
            "media_upload_receipts",
            Column("user_id", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True),
            Column("upload_key", Key(), primary_key=True),
            Column("fingerprint", LongText(), nullable=False),
            Column("media_kind", LongText(), nullable=False),
            Column("media_name", LongText(), nullable=False),
            Column("complete", Boolean(), nullable=False),
            Column("expires_at", Timestamp(), nullable=False),
        )
    if "idx_media_upload_receipts_expiry" not in {
        index["name"] for index in inspect(context.conn).get_indexes("media_upload_receipts")
    }:
        context.op.create_index("idx_media_upload_receipts_expiry", "media_upload_receipts", ["user_id", "expires_at"])
    locks = table("db_locks", column("name"))
    if context.conn.execute(select(locks.c.name).where(locks.c.name == "media_upload_admission")).first() is None:
        context.conn.execute(insert(locks).values(name="media_upload_admission"))


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2026_10_30_add_media_upload_receipts",
        depends_on="2026_10_29_add_session_queue_request_fingerprint",
        callback=_add_media_upload_receipts,
    )
