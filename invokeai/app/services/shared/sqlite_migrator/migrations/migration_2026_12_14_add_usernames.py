"""Sign in by username: the display name becomes the username, and an email becomes optional.

`users.display_name` is renamed `username`, and `username_key` holds `fold_case(username)` under a unique constraint,
so that usernames are unique ignoring case on every backend. `users.email` may be NULL (several accounts without one
are fine on every backend).

A display name becomes a username when it is one (`normalize_username_v1`, the rule frozen with this migration) and
no older account has it, ignoring case: the account created first (then the smaller user id) keeps it. Every other
account gets no username and signs in by its email, which every account so far has; each is logged as a warning.
Running again finds the same usernames, valid and unique, and changes nothing.
"""

from logging import Logger

from sqlalchemy import Column, Connection, bindparam, column, inspect, select, table, update

from invokeai.app.services.shared.database.dialect import fold_case
from invokeai.app.services.shared.database.types import Key, LongText
from invokeai.app.services.shared.sqlite_migrator.migrations._usernames_v1 import normalize_username_v1
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)

_USERS = table(
    "users", column("user_id"), column("email"), column("username"), column("username_key"), column("created_at")
)
_UNIQUE_KEY_NAME = "uq_users_username_key"


def _change_columns(context: PortableMigrationContext) -> None:
    inspector = inspect(context.conn)
    columns = {entry["name"]: entry for entry in inspector.get_columns("users")}
    rename = "display_name" in columns and "username" not in columns
    nullable_email = columns["email"]["nullable"]
    add_key = "username_key" not in columns
    has_unique_key = any(
        constraint["column_names"] == ["username_key"] for constraint in inspector.get_unique_constraints("users")
    )
    if nullable_email and not rename and not add_key and has_unique_key:
        return
    # One rebuild of the table on SQLite for every change; plain ALTERs on a server.
    with context.op.batch_alter_table("users") as batch:
        if not nullable_email:
            batch.alter_column("email", existing_type=Key(), nullable=True)
        if rename:
            # The type itself, not the decorator: Alembic reads its constraint name on a rename.
            existing_type = LongText().load_dialect_impl(context.conn.dialect)
            batch.alter_column("display_name", new_column_name="username", existing_type=existing_type)
        if add_key:
            batch.add_column(Column("username_key", Key()))
        if not has_unique_key:
            batch.create_unique_constraint(_UNIQUE_KEY_NAME, ["username_key"])


def _fill_usernames(conn: Connection, logger: Logger) -> None:
    """Keeps a display name as the username of the oldest account that has it, ignoring case; clears the others, and
    logs each account whose name is not kept, with the reason."""
    rows = conn.execute(
        select(_USERS.c.user_id, _USERS.c.email, _USERS.c.username, _USERS.c.username_key).order_by(
            _USERS.c.created_at, _USERS.c.user_id
        )
    ).all()
    holders: dict[str, str] = {}
    changes = []
    for user_id, email, name, key in rows:
        username = None
        reason = None
        if name is not None:
            try:
                username = normalize_username_v1(name)
            except ValueError as e:
                reason = str(e)
        wanted_key = fold_case(username) if username is not None else None
        if wanted_key is not None and wanted_key in holders:
            reason = f"the username is taken by account {holders[wanted_key]} (the oldest with it)"
            username = wanted_key = None
        elif wanted_key is not None:
            holders[wanted_key] = user_id
        if reason is not None and name is not None and name.strip():
            logger.warning(
                f"Account {user_id} ({email}) keeps no username: its display name {name!r} is not kept, because "
                f"{reason}. It signs in with its email."
            )
        if (username, wanted_key) != (name, key):
            changes.append({"target_id": user_id, "new_username": username, "new_key": wanted_key})
    if changes:
        statement = (
            update(_USERS)
            .where(_USERS.c.user_id == bindparam("target_id"))
            .values(username=bindparam("new_username"), username_key=bindparam("new_key"))
        )
        conn.execute(statement, changes)


def _add_usernames(context: PortableMigrationContext) -> None:
    _change_columns(context)
    _fill_usernames(context.conn, context.logger)


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2026_12_14_add_usernames",
        depends_on="2026_11_23_add_case_folded_name_keys",
        callback=_add_usernames,
    )
