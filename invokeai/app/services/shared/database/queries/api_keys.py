"""Persistence for account API keys. Authorization policy belongs to the service."""

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Connection, Row, and_, bindparam, delete, func, insert, not_, or_, select, true, update

from invokeai.app.services.auth.api_key_common import MAX_RETAINED_API_KEYS, ApiKeyMetadata
from invokeai.app.services.shared.database.dialect import fixed_limit
from invokeai.app.services.shared.database.queries.base import QueryModule, mapped, read, write
from invokeai.app.services.shared.database.queries.users import _USER_COLUMNS, _user
from invokeai.app.services.shared.database.schema.users import user_api_keys, users
from invokeai.app.services.shared.database.types import timestamp_text
from invokeai.app.services.users.users_common import SYSTEM_USER_ID, UserDTO

_K = user_api_keys.c
# Management queries never return the credential digest or the internal revocation epoch.
_COLUMNS = (_K.key_id, _K.user_id, _K.name, _K.key_prefix, _K.created_at, _K.expires_at, _K.last_used_at, _K.revoked_at)
_OWNED = (_K.user_id == bindparam("owner_id"), _K.key_id == bindparam("target_key_id"))
# Share eligibility between authentication and metadata; metadata evaluates expiry at response time.
_UNREVOKED_KEY = _K.revoked_at.is_(None)
_ACCOUNT_KEY_STATE = (
    users.c.user_id != SYSTEM_USER_ID,
    users.c.is_active == true(),
    users.c.api_keys_allowed == true(),
    _K.token_epoch == users.c.token_epoch,
)
_METADATA_CURRENT = and_(_UNREVOKED_KEY, *_ACCOUNT_KEY_STATE).label("is_current")
_METADATA_ROWS = select(*_COLUMNS, _METADATA_CURRENT).select_from(
    user_api_keys.join(users, _K.user_id == users.c.user_id)
)
# History removal affects management visibility, not authentication or issuance accounting.
_VISIBLE = _K.history_removed_at.is_(None)
_GET = _METADATA_ROWS.where(*_OWNED, _VISIBLE)
_PAGE = (
    _METADATA_ROWS.where(_K.user_id == bindparam("owner_id"), _VISIBLE)
    .order_by(_K.created_at.desc(), _K.key_id)
    .limit(bindparam("limit"))
    .offset(bindparam("offset"))
)
_INSERT = insert(user_api_keys)
_REVOKE = update(user_api_keys).where(*_OWNED, _K.revoked_at.is_(None)).values(revoked_at=bindparam("revoked_at"))
_REMOVE_HISTORY = (
    update(user_api_keys)
    .where(*_OWNED, _VISIBLE, _K.revoked_at.is_not(None))
    .values(history_removed_at=bindparam("at"))
)
_REVOKE_ALL = (
    update(user_api_keys)
    .where(_K.user_id == bindparam("owner_id"), _K.revoked_at.is_(None))
    .values(revoked_at=bindparam("revoked_at"))
)
_PERMISSION = select(users.c.api_keys_allowed).where(users.c.user_id == bindparam("owner_id"))
_SET_PERMISSION = (
    update(users).where(users.c.user_id == bindparam("owner_id")).values(api_keys_allowed=bindparam("allowed"))
)


_LIVE_KEY_STATE = (_UNREVOKED_KEY, _K.expires_at > bindparam("at"))
_CURRENT_STATE = (_K.token_epoch == bindparam("epoch"), *_LIVE_KEY_STATE)
_CURRENT = (_K.user_id == bindparam("owner_id"), *_CURRENT_STATE)
# Reuse the account projection and mapper so authentication cannot drift from UserQueries.get().
_AUTHENTICATION_SNAPSHOT = (
    select(*_USER_COLUMNS, _K.key_id, _K.last_used_at, _K.expires_at)
    .select_from(user_api_keys.join(users, _K.user_id == users.c.user_id))
    .where(
        _K.key_hash == bindparam("digest"),
        *_ACCOUNT_KEY_STATE,
        *_LIVE_KEY_STATE,
    )
)
_COUNT_CURRENT = select(func.count()).select_from(user_api_keys).where(*_CURRENT)
_COUNT_ALL = select(func.count()).select_from(user_api_keys).where(_K.user_id == bindparam("owner_id"))
_COUNT_RECENT = (
    select(func.count())
    .select_from(user_api_keys)
    .where(_K.user_id == bindparam("owner_id"), _K.created_at > bindparam("cutoff"))
)
_INACTIVE = (_K.user_id == bindparam("owner_id"), not_(and_(*_CURRENT_STATE)))
_OLDEST_INACTIVE = select(_K.key_id).where(*_INACTIVE).order_by(_K.created_at, _K.key_id).limit(fixed_limit(1))
_PRUNE_INACTIVE = delete(user_api_keys).where(*_OWNED, *_INACTIVE)
_RECORD_USE = (
    update(user_api_keys)
    .where(
        _K.key_id == bindparam("target_key_id"),
        *_CURRENT,
        or_(_K.last_used_at.is_(None), _K.last_used_at <= bindparam("cutoff")),
    )
    .values(last_used_at=bindparam("at"))
)


def _timestamp(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("API key timestamps must include a timezone")
    return timestamp_text(value.astimezone(timezone.utc))


def _utc(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def _metadata(row: Sequence[Any]) -> ApiKeyMetadata:
    key_id, user_id, name, key_prefix, created_at, expires_at, last_used_at, revoked_at, is_current = row
    return ApiKeyMetadata(
        key_id=key_id,
        user_id=user_id,
        name=name,
        key_prefix=key_prefix,
        created_at=_utc(created_at),
        expires_at=_utc(expires_at),
        last_used_at=_utc(last_used_at) if last_used_at is not None else None,
        revoked_at=_utc(revoked_at) if revoked_at is not None else None,
        is_current=bool(is_current),
    )


def _metadata_or_none(row: Sequence[Any] | None) -> ApiKeyMetadata | None:
    return _metadata(row) if row is not None else None


def _metadata_list(rows: Sequence[Sequence[Any]]) -> list[ApiKeyMetadata]:
    return [_metadata(row) for row in rows]


def _authentication_snapshot(row: Sequence[Any] | None) -> tuple[UserDTO, str, datetime | None, datetime] | None:
    if row is None:
        return None
    return _user(row[:-3]), row[-3], _utc(row[-2]) if row[-2] is not None else None, _utc(row[-1])


class ApiKeyQueries(QueryModule):
    @write
    def insert(
        self,
        conn: Connection,
        *,
        key_id: str,
        user_id: str,
        name: str,
        key_hash: str,
        key_prefix: str,
        created_at: datetime,
        expires_at: datetime,
        token_epoch: int,
    ) -> None:
        """Store a digest, not a plaintext key. The service holds the owner's row lock when issuing a key."""
        conn.execute(
            _INSERT,
            {
                "key_id": key_id,
                "user_id": user_id,
                "name": name,
                "key_hash": key_hash,
                "key_prefix": key_prefix,
                "created_at": _timestamp(created_at),
                "expires_at": _timestamp(expires_at),
                "token_epoch": token_epoch,
            },
        )

    @mapped(_metadata_or_none)
    @read
    def get(self, conn: Connection, user_id: str, key_id: str) -> Row[Any] | None:
        return conn.execute(_GET, {"owner_id": user_id, "target_key_id": key_id}).first()

    @mapped(_metadata_list)
    @read
    def page(self, conn: Connection, user_id: str, limit: int, offset: int = 0) -> Sequence[Row[Any]]:
        """An owner's visible keys, newest first, with a stable order even when timestamps match."""
        if (
            type(limit) is not int
            or type(offset) is not int
            or not 1 <= limit <= MAX_RETAINED_API_KEYS
            or not 0 <= offset <= MAX_RETAINED_API_KEYS
        ):
            raise ValueError("Invalid API key page")
        return conn.execute(_PAGE, {"owner_id": user_id, "limit": limit, "offset": offset}).all()

    @write
    def revoke(self, conn: Connection, user_id: str, key_id: str, revoked_at: datetime) -> bool:
        """Revoke only the owner's unrevoked key; never replace an existing revocation timestamp."""
        result = conn.execute(
            _REVOKE,
            {
                "owner_id": user_id,
                "target_key_id": key_id,
                "revoked_at": _timestamp(revoked_at),
            },
        )
        return result.rowcount == 1

    @write
    def remove_history(self, conn: Connection, user_id: str, key_id: str, at: datetime) -> bool:
        """Hide a permanently revoked key without removing its retained issuance record."""
        result = conn.execute(_REMOVE_HISTORY, {"owner_id": user_id, "target_key_id": key_id, "at": _timestamp(at)})
        return result.rowcount == 1

    @read
    def permission(self, conn: Connection, user_id: str) -> bool | None:
        """The account's explicit permission, or None if the account does not exist."""
        return conn.execute(_PERMISSION, {"owner_id": user_id}).scalar_one_or_none()

    @write
    def set_permission(self, conn: Connection, user_id: str, allowed: bool, at: datetime) -> None:
        """Change the account permission and permanently revoke its keys when withdrawing access.

        The account row is written before its keys, matching the lock order of issuance and deactivation.
        The service authorizes the change before calling this method.
        """
        timestamp = _timestamp(at)
        conn.execute(_SET_PERMISSION, {"owner_id": user_id, "allowed": allowed})
        if not allowed:
            conn.execute(_REVOKE_ALL, {"owner_id": user_id, "revoked_at": timestamp})

    @write
    def revoke_all(self, conn: Connection, user_id: str, at: datetime) -> None:
        """Revoke the owner's remaining keys. The caller holds the account row lock."""
        conn.execute(_REVOKE_ALL, {"owner_id": user_id, "revoked_at": _timestamp(at)})

    @read
    def count_current(self, conn: Connection, user_id: str, epoch: int, at: datetime) -> int:
        """Count unexpired, unrevoked keys issued under the current account epoch."""
        return conn.execute(_COUNT_CURRENT, {"owner_id": user_id, "epoch": epoch, "at": _timestamp(at)}).scalar_one()

    @read
    def count_all(self, conn: Connection, user_id: str) -> int:
        """Count all retained credentials, including inactive history."""
        return conn.execute(_COUNT_ALL, {"owner_id": user_id}).scalar_one()

    @read
    def count_recent(self, conn: Connection, user_id: str, cutoff: datetime) -> int:
        """Count recent successful issuances, regardless of revocation, expiry or credential epoch."""
        return conn.execute(_COUNT_RECENT, {"owner_id": user_id, "cutoff": _timestamp(cutoff)}).scalar_one()

    @write
    def prune_oldest_inactive(self, conn: Connection, user_id: str, epoch: int, at: datetime) -> bool:
        """Remove the oldest inactive credential only; caller holds the owner lock until issuance commits."""
        params = {"owner_id": user_id, "epoch": epoch, "at": _timestamp(at)}
        key_id = conn.execute(_OLDEST_INACTIVE, params).scalar_one_or_none()
        if key_id is None:
            return False
        result = conn.execute(_PRUNE_INACTIVE, {**params, "target_key_id": key_id})
        return result.rowcount == 1

    @mapped(_authentication_snapshot)
    @read
    def authentication_snapshot(self, conn: Connection, digest: str, at: datetime) -> Row[Any] | None:
        """Read all credential eligibility conditions and the current account in one statement."""
        return conn.execute(_AUTHENTICATION_SNAPSHOT, {"digest": digest, "at": _timestamp(at)}).first()

    @write
    def record_use(
        self, conn: Connection, user_id: str, key_id: str, epoch: int, at: datetime, cutoff: datetime
    ) -> None:
        """Advance the last-used timestamp only on an eligible key and only when the previous use is old enough."""
        conn.execute(
            _RECORD_USE,
            {
                "owner_id": user_id,
                "target_key_id": key_id,
                "epoch": epoch,
                "at": _timestamp(at),
                "cutoff": _timestamp(cutoff),
            },
        )
