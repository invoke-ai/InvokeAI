"""Add the table of worker tokens."""

from sqlalchemy import CheckConstraint, Column, ForeignKey, Table, inspect

from invokeai.app.services.shared.database.schema.metadata import USER_ID_LENGTH, inserted_at
from invokeai.app.services.shared.database.types import Key, LongText, Timestamp
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)


def _add_worker_tokens(context: PortableMigrationContext) -> None:
    if not inspect(context.conn).has_table("worker_tokens"):
        Table("users", context.metadata, Column("user_id", Key(USER_ID_LENGTH), primary_key=True))
        context.create_table(
            "worker_tokens",
            Column("id", Key(), primary_key=True),
            Column("name", LongText(), nullable=False),
            Column("purpose", LongText(), nullable=False),
            Column("user_id", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE")),
            Column("token_hash", Key(64), nullable=False, unique=True),
            inserted_at(),
            Column("last_used_at", Timestamp()),
            CheckConstraint("purpose IN ('remote_invoke', 'lean_worker')", name="purpose"),
            CheckConstraint("(user_id IS NOT NULL) = (purpose = 'remote_invoke')", name="user_id_matches_purpose"),
        )
    # Apart from the table, because a server commits each statement: the run that created it may have stopped here.
    if "idx_worker_tokens_user_id" not in {
        index["name"] for index in inspect(context.conn).get_indexes("worker_tokens")
    }:
        context.op.create_index("idx_worker_tokens_user_id", "worker_tokens", ["user_id"])


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2027_01_01_add_worker_tokens",
        depends_on="2026_12_15_index_media_upload_expiry",
        callback=_add_worker_tokens,
    )
