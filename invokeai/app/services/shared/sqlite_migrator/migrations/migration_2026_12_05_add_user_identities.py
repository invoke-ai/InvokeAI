"""Add `user_identities`: who an account is at an external sign-in provider (a trusted auth proxy, later OIDC).

A provider's subject belongs to one account, and an account may have several identities. They go with the account.
"""

from sqlalchemy import Column, ForeignKey, Table, UniqueConstraint, inspect

from invokeai.app.services.shared.database.schema.metadata import USER_ID_LENGTH, inserted_at
from invokeai.app.services.shared.database.types import Key, LongText, Timestamp
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)

_INDEX = "idx_user_identities_user_id"


def _add_user_identities(context: PortableMigrationContext) -> None:
    if not inspect(context.conn).has_table("user_identities"):
        # The table its foreign key names, as far as the CREATE TABLE needs it.
        Table("users", context.metadata, Column("user_id", Key(USER_ID_LENGTH), primary_key=True))
        context.create_table(
            "user_identities",
            Column("identity_id", Key(USER_ID_LENGTH), primary_key=True),
            Column("user_id", Key(USER_ID_LENGTH), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
            Column("provider", Key(), nullable=False),
            Column("subject", Key(), nullable=False),
            Column("email", LongText()),
            inserted_at(),
            Column("last_login_at", Timestamp()),
            UniqueConstraint("provider", "subject"),
        )
    if _INDEX not in {index["name"] for index in inspect(context.conn).get_indexes("user_identities")}:
        context.op.create_index(_INDEX, "user_identities", ["user_id"])


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2026_12_05_add_user_identities",
        depends_on="2026_11_09_add_flux3_prompt_upsampler_system_prompt",
        callback=_add_user_identities,
    )
