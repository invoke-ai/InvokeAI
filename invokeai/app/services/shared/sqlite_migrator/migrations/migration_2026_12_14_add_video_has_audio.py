"""Record whether each video has a sound track.

`has_audio` is NULL for videos saved before this migration: nothing probed them, and probing a whole gallery here
would make the upgrade as slow as the gallery is large. Clients treat NULL as unknown.
"""

from sqlalchemy import Boolean, Column, inspect

from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)


def _add_video_has_audio(context: PortableMigrationContext) -> None:
    inspector = inspect(context.conn)
    if not inspector.has_table("videos"):
        return
    if "has_audio" not in {column["name"] for column in inspector.get_columns("videos")}:
        context.op.add_column("videos", Column("has_audio", Boolean()))


def build_migration() -> PortableMigration:
    return PortableMigration(
        id="2026_12_14_add_video_has_audio",
        depends_on="2026_10_07_drop_sqlite_triggers",
        callback=_add_video_has_audio,
    )
