"""Accounts, API keys, and unused legacy session and invitation tables."""

from sqlalchemy import Boolean, Column, ForeignKey, Index

from invokeai.app.services.shared.database.schema.metadata import (
    USER_ID_LENGTH,
    default,
    inserted_at,
    table,
    updated_at,
)
from invokeai.app.services.shared.database.types import BigInt, Key, LongText, Timestamp

users = table(
    "users",
    Column("user_id", Key(USER_ID_LENGTH), primary_key=True),
    # An account has a username or an email, or both (the service keeps to it). Several accounts have no email.
    Column("email", Key(), unique=True),
    Column("username", LongText()),
    Column("password_hash", LongText(), nullable=False),
    Column("is_admin", Boolean(), nullable=False, server_default=default(False)),
    Column("is_active", Boolean(), nullable=False, server_default=default(True)),
    inserted_at(),
    updated_at(),
    Column("last_login_at", Timestamp()),
    # Raised to revoke every token issued to the account so far.
    Column("token_epoch", BigInt(), nullable=False, server_default=default(0)),
    # `fold_case(username)`, which the writer of a username sets with it: usernames are unique ignoring case on every
    # backend.
    Column("username_key", Key(), unique=True),
    Column("api_keys_allowed", Boolean(), nullable=False, server_default=default(False)),
)

# The unique constraint covers it. Only SQLite has it, where a migration created it.
Index("idx_users_email", users.c.email).ddl_if(dialect="sqlite")
Index("idx_users_is_active", users.c.is_active)
Index("idx_users_is_admin", users.c.is_admin)

user_api_keys = table(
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
    # Visibility only: hidden records still count toward issuance and retention limits.
    Column("history_removed_at", Timestamp()),
)

Index("idx_user_api_keys_user_id", user_api_keys.c.user_id)

user_sessions = table(
    "user_sessions",
    Column("session_id", Key(), primary_key=True),
    Column("user_id", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
    Column("token_hash", Key(), nullable=False),
    Column("expires_at", Timestamp(), nullable=False),
    inserted_at(),
    inserted_at("last_activity_at"),
)

Index("idx_user_sessions_expires_at", user_sessions.c.expires_at)
Index("idx_user_sessions_token_hash", user_sessions.c.token_hash)
Index("idx_user_sessions_user_id", user_sessions.c.user_id)

user_invitations = table(
    "user_invitations",
    Column("invitation_id", Key(), primary_key=True),
    Column("email", Key(), nullable=False),
    Column("invited_by", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
    Column("invitation_code", Key(), nullable=False, unique=True),
    Column("is_admin", Boolean(), nullable=False, server_default=default(False)),
    Column("expires_at", Timestamp(), nullable=False),
    Column("used_at", Timestamp()),
    inserted_at(),
)

Index("idx_user_invitations_email", user_invitations.c.email)
Index("idx_user_invitations_expires_at", user_invitations.c.expires_at)
# The unique constraint covers it. Only SQLite has it, where a migration created it.
Index("idx_user_invitations_invitation_code", user_invitations.c.invitation_code).ddl_if(dialect="sqlite")
