"""Worker tokens, looked up by the hash of their secret."""

from collections.abc import Sequence
from typing import Any, Optional

from sqlalchemy import Connection, Row, bindparam, delete, insert, or_, select, update

from invokeai.app.services.shared.database.queries.base import QueryModule, mapped, read, write
from invokeai.app.services.shared.database.schema.worker_tokens import worker_tokens
from invokeai.app.services.shared.database.types import now_text
from invokeai.app.services.worker_tokens.worker_tokens_common import WorkerTokenDTO

_W = worker_tokens.c
_COLUMNS = (_W.id, _W.name, _W.purpose, _W.user_id, _W.created_at, _W.last_used_at)
_NAMES = tuple(column.name for column in _COLUMNS)

_INSERT = insert(worker_tokens)
_ALL = select(*_COLUMNS).order_by(_W.created_at, _W.id)
_GET = select(*_COLUMNS).where(_W.id == bindparam("token_id"))
_GET_BY_HASH = select(*_COLUMNS).where(_W.token_hash == bindparam("token_hash"))
# Conditional, so that of several requests that read the same stale value only one writes.
_SET_LAST_USED = (
    update(worker_tokens)
    .where(_W.id == bindparam("token_id"), or_(_W.last_used_at.is_(None), _W.last_used_at < bindparam("stale_before")))
    .values(last_used_at=bindparam("used_at"))
)
_DELETE = delete(worker_tokens).where(_W.id == bindparam("token_id"))


def _worker_token(row: Sequence[Any]) -> WorkerTokenDTO:
    return WorkerTokenDTO.model_validate(dict(zip(_NAMES, row, strict=True)))


def _worker_token_or_none(row: Optional[Sequence[Any]]) -> Optional[WorkerTokenDTO]:
    return _worker_token(row) if row is not None else None


def _worker_tokens(rows: Sequence[Sequence[Any]]) -> list[WorkerTokenDTO]:
    return [_worker_token(row) for row in rows]


class WorkerTokenQueries(QueryModule):
    @write
    def insert(
        self, conn: Connection, token_id: str, name: str, purpose: str, user_id: Optional[str], token_hash: str
    ) -> str:
        """Adds the token; the time it was created at."""
        now = now_text()
        conn.execute(
            _INSERT,
            {
                "id": token_id,
                "name": name,
                "purpose": purpose,
                "user_id": user_id,
                "token_hash": token_hash,
                "created_at": now,
            },
        )
        return now

    @mapped(_worker_tokens)
    @read
    def all(self, conn: Connection) -> Sequence[Row[Any]]:
        """Every token, oldest first."""
        return conn.execute(_ALL).all()

    @mapped(_worker_token_or_none)
    @read
    def get(self, conn: Connection, token_id: str) -> Optional[Row[Any]]:
        return conn.execute(_GET, {"token_id": token_id}).first()

    @mapped(_worker_token_or_none)
    @read
    def get_by_hash(self, conn: Connection, token_hash: str) -> Optional[Row[Any]]:
        return conn.execute(_GET_BY_HASH, {"token_hash": token_hash}).first()

    @write
    def set_last_used(self, conn: Connection, token_id: str, used_at: str, stale_before: str) -> None:
        """Records the use, unless one since `stale_before` is already recorded."""
        conn.execute(_SET_LAST_USED, {"token_id": token_id, "used_at": used_at, "stale_before": stale_before})

    @write
    def delete(self, conn: Connection, token_id: str) -> bool:
        """Deletes the token; whether there was one."""
        return conn.execute(_DELETE, {"token_id": token_id}).rowcount > 0
