"""Record when each account last had a turn in the session queue apart from its items, which can be deleted.

Round robin serves the account served longest ago. Read from the items, an account whose started items were deleted
looked as if it had never had a turn, and went first.
"""

from sqlalchemy import Column, column, func, insert, inspect, select, table

from invokeai.app.services.shared.database.schema.metadata import USER_ID_LENGTH
from invokeai.app.services.shared.database.types import Key, Timestamp
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)

_queue = table("session_queue", column("user_id"), column("started_at"))
_turns = table("session_queue_turns", column("user_id"), column("last_turn_at"))


def _add_session_queue_turns(context: PortableMigrationContext) -> None:
    if not inspect(context.conn).has_table("session_queue_turns"):
        context.create_table(
            "session_queue_turns",
            Column("user_id", Key(USER_ID_LENGTH), primary_key=True),
            Column("last_turn_at", Timestamp(), nullable=False),
        )
    # Empty after a run that failed between the two: MySQL and MariaDB commit the table as they create it.
    if context.conn.execute(select(_turns.c.user_id).limit(1)).first() is None:
        latest_starts = (
            select(_queue.c.user_id, func.max(_queue.c.started_at))
            .where(_queue.c.user_id.is_not(None), _queue.c.started_at.is_not(None))
            .group_by(_queue.c.user_id)
        )
        context.conn.execute(insert(_turns).from_select(["user_id", "last_turn_at"], latest_starts))


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2027_01_02_add_session_queue_turns",
        depends_on="2026_12_15_index_media_upload_expiry",
        callback=_add_session_queue_turns,
    )
