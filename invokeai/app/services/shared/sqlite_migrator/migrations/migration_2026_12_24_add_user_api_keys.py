"""Add opt-in account permissions and storage for individually revocable API keys."""

from sqlalchemy import Boolean, Column, ForeignKey, Table, inspect

from invokeai.app.services.shared.database.schema.metadata import USER_ID_LENGTH, default, inserted_at
from invokeai.app.services.shared.database.types import BigInt, Key, LongText, Timestamp
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)


def _add_user_api_keys(context: PortableMigrationContext) -> None:
    if "api_keys_allowed" not in {column["name"] for column in inspect(context.conn).get_columns("users")}:
        context.op.add_column(
            "users", Column("api_keys_allowed", Boolean(), nullable=False, server_default=default(False))
        )

    if not inspect(context.conn).has_table("user_api_keys"):
        Table("users", context.metadata, Column("user_id", Key(USER_ID_LENGTH), primary_key=True))
        context.create_table(
            "user_api_keys",
            Column("key_id", Key(64), primary_key=True),
            Column("user_id", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
            Column("name", LongText(), nullable=False),
            Column("key_hash", Key(64), nullable=False, unique=True),
            Column("key_prefix", LongText(), nullable=False),
            inserted_at(),
            Column("expires_at", Timestamp(), nullable=False),
            Column("last_used_at", Timestamp()),
            Column("revoked_at", Timestamp()),
            Column("token_epoch", BigInt(), nullable=False),
            Column("history_removed_at", Timestamp()),
        )
    if "idx_user_api_keys_user_id" not in {
        index["name"] for index in inspect(context.conn).get_indexes("user_api_keys")
    }:
        context.op.create_index("idx_user_api_keys_user_id", "user_api_keys", ["user_id"])


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2026_12_24_add_user_api_keys",
        depends_on="2026_12_14_add_usernames",
        callback=_add_user_api_keys,
    )
