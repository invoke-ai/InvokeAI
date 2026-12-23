"""A retry still resolves to its original name after the media itself has been deleted."""

from sqlalchemy import Boolean, Column, ForeignKey, Index

from invokeai.app.services.shared.database.schema.metadata import USER_ID_LENGTH, table
from invokeai.app.services.shared.database.types import Key, LongText, Timestamp

media_upload_receipts = table(
    "media_upload_receipts",
    Column("user_id", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True),
    Column("upload_key", Key(), primary_key=True),
    Column("fingerprint", LongText(), nullable=False),
    Column("media_kind", LongText(), nullable=False),
    Column("media_name", LongText(), nullable=False),
    Column("complete", Boolean(), nullable=False),
    Column("expires_at", Timestamp(), nullable=False),
)

Index("idx_media_upload_receipts_expiry", media_upload_receipts.c.user_id, media_upload_receipts.c.expires_at)
Index("idx_media_upload_receipts_global_expiry", media_upload_receipts.c.expires_at)
