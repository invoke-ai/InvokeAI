"""Server-wide settings kept in the database."""

import functools
from typing import Optional

from sqlalchemy import Connection, Insert, bindparam, select

from invokeai.app.services.shared.database.dialect import upsert
from invokeai.app.services.shared.database.queries.base import QueryModule, read, write
from invokeai.app.services.shared.database.schema.app_settings import app_settings
from invokeai.app.services.shared.database.types import now_text

_GET = select(app_settings.c.value).where(app_settings.c.key == bindparam("key"))


@functools.cache
def _set(dialect_name: str) -> Insert:
    return upsert(dialect_name, app_settings, update=("value", "updated_at"))


class AppSettingQueries(QueryModule):
    @read
    def get(self, conn: Connection, key: str) -> Optional[str]:
        return conn.execute(_GET, {"key": key}).scalar_one_or_none()

    @write
    def set(self, conn: Connection, key: str, value: str) -> None:
        conn.execute(_set(conn.dialect.name), {"key": key, "value": value, "updated_at": now_text()})
