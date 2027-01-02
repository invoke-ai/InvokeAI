"""Worker tokens, stored as a hash of their secret."""

from sqlalchemy import CheckConstraint, Column, ForeignKey, Index

from invokeai.app.services.shared.database.schema.metadata import USER_ID_LENGTH, inserted_at, table
from invokeai.app.services.shared.database.types import Key, LongText, Timestamp

worker_tokens = table(
    "worker_tokens",
    Column("id", Key(), primary_key=True),
    Column("name", LongText(), nullable=False),
    Column("purpose", LongText(), nullable=False),
    Column("user_id", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE")),
    # SHA-256, hex.
    Column("token_hash", Key(64), nullable=False, unique=True),
    inserted_at(),
    Column("last_used_at", Timestamp()),
    CheckConstraint("purpose IN ('remote_invoke', 'lean_worker')", name="purpose"),
    CheckConstraint("(user_id IS NOT NULL) = (purpose = 'remote_invoke')", name="user_id_matches_purpose"),
)

Index("idx_worker_tokens_user_id", worker_tokens.c.user_id)
