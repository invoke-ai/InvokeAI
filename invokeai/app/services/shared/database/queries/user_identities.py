"""Accounts' identities at external sign-in providers."""

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import Connection, Row, bindparam, delete, func, insert, select, update

from invokeai.app.services.shared.database.queries.base import QueryModule, mapped, read, write
from invokeai.app.services.shared.database.schema.users import user_identities
from invokeai.app.services.shared.database.types import timestamp_text
from invokeai.app.services.users.users_common import UserIdentityDTO

_COLUMNS = (
    user_identities.c.identity_id,
    user_identities.c.user_id,
    user_identities.c.provider,
    user_identities.c.subject,
    user_identities.c.email,
    user_identities.c.created_at,
    user_identities.c.last_login_at,
)
_BY_SUBJECT = select(*_COLUMNS).where(
    user_identities.c.provider == bindparam("provider"), user_identities.c.subject == bindparam("subject")
)
_OWNER = select(user_identities.c.user_id).where(
    user_identities.c.provider == bindparam("provider"), user_identities.c.subject == bindparam("subject")
)
_LIST = (
    select(*_COLUMNS)
    .where(user_identities.c.user_id == bindparam("user_id"))
    .order_by(user_identities.c.created_at, user_identities.c.identity_id)
)
_INSERT = insert(user_identities)
_DELETE = delete(user_identities).where(
    user_identities.c.identity_id == bindparam("identity_id"), user_identities.c.user_id == bindparam("owner_id")
)
# An UPDATE reserves bind names that equal column names for its SET clause.
_RECORD_LOGIN = update(user_identities).where(user_identities.c.identity_id == bindparam("target_identity_id"))
# A provider that reports no email leaves the last one in place.
_RECORD_LOGIN_KEEPING_EMAIL = _RECORD_LOGIN.values(
    email=func.coalesce(bindparam("reported_email"), user_identities.c.email)
)


def _utc(text: str) -> datetime:
    """Canonical timestamp text names UTC without a zone."""
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def _identity(row: Sequence[Any]) -> UserIdentityDTO:
    identity_id, user_id, provider, subject, email, created_at, last_login_at = row
    return UserIdentityDTO(
        identity_id=identity_id,
        user_id=user_id,
        provider=provider,
        subject=subject,
        email=email,
        created_at=_utc(created_at),
        last_login_at=_utc(last_login_at) if last_login_at else None,
    )


def _identity_or_none(row: Optional[Sequence[Any]]) -> Optional[UserIdentityDTO]:
    return _identity(row) if row is not None else None


def _identities(rows: Sequence[Sequence[Any]]) -> list[UserIdentityDTO]:
    return [_identity(row) for row in rows]


class UserIdentityQueries(QueryModule):
    @mapped(_identity_or_none)
    @read
    def get_by_subject(self, conn: Connection, provider: str, subject: str) -> Optional[Row[Any]]:
        return conn.execute(_BY_SUBJECT, {"provider": provider, "subject": subject}).first()

    @read
    def owner(self, conn: Connection, provider: str, subject: str) -> Optional[str]:
        """The account the provider's subject is linked to."""
        return conn.execute(_OWNER, {"provider": provider, "subject": subject}).scalar_one_or_none()

    @mapped(_identities)
    @read
    def list_for_user(self, conn: Connection, user_id: str) -> Sequence[Row[Any]]:
        """The account's identities, oldest first."""
        return conn.execute(_LIST, {"user_id": user_id}).all()

    @write
    def insert(
        self,
        conn: Connection,
        *,
        identity_id: str,
        user_id: str,
        provider: str,
        subject: str,
        email: Optional[str],
    ) -> None:
        conn.execute(
            _INSERT,
            {
                "identity_id": identity_id,
                "user_id": user_id,
                "provider": provider,
                "subject": subject,
                "email": email,
            },
        )

    @write
    def record_login(self, conn: Connection, identity_id: str, at: datetime, email: Optional[str]) -> None:
        conn.execute(
            _RECORD_LOGIN_KEEPING_EMAIL,
            {"target_identity_id": identity_id, "last_login_at": timestamp_text(at), "reported_email": email},
        )

    @write
    def delete(self, conn: Connection, identity_id: str, user_id: str) -> bool:
        """Deletes the identity if it belongs to this account; whether it did."""
        return conn.execute(_DELETE, {"identity_id": identity_id, "owner_id": user_id}).rowcount > 0
