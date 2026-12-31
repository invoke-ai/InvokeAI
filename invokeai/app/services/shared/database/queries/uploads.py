"""Upload retries share a caller's key space across images and videos, including after media deletion."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import Connection, bindparam, delete, false, func, insert, select, true, tuple_, update

from invokeai.app.services.shared.database.dialect import fixed_limit
from invokeai.app.services.shared.database.queries.base import QueryModule, locking, read, write
from invokeai.app.services.shared.database.schema.boards import board_images, board_videos
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.uploads import media_upload_receipts
from invokeai.app.services.shared.database.schema.videos import videos
from invokeai.app.services.shared.database.types import now_text, timestamp_text
from invokeai.app.services.shared.media_references import MediaKind

_RECEIPT_RETENTION = timedelta(days=7)
_MAX_RECEIPTS_PER_USER = 10_000


@dataclass(frozen=True)
class UploadRequest:
    upload_key: str
    fingerprint: str
    board_id: str | None
    is_admin: bool
    token_epoch: int = 0
    interrupted_name: str | None = None


class UploadConflict(Exception):
    """The key belongs to a different request."""


class UploadPending(Exception):
    """The caller has no free receipt slots."""


class UploadUnavailable(Exception):
    """The original media no longer belongs to this upload."""


class UploadInterrupted(Exception):
    """Only older databases can contain pending receipts; new admissions never publish one."""

    def __init__(self, media_name: str) -> None:
        self.media_name = media_name


class UploadReplay(Exception):
    """A concurrent upload completed before this one reached admission."""

    def __init__(self, media_name: str) -> None:
        self.media_name = media_name


_R = media_upload_receipts.c
_OWNER = _R.user_id == bindparam("owner")
_KEY = (_OWNER, _R.upload_key == bindparam("key"))
_LOOKUP = select(_R.fingerprint, _R.media_name, _R.complete).where(*_KEY, _R.expires_at > bindparam("now"))
_EXPIRED = _R.expires_at <= bindparam("now")
_OLDEST = select(_R.user_id, _R.upload_key).where(_EXPIRED).order_by(_R.expires_at).limit(fixed_limit(64))
_EXPIRE = delete(media_upload_receipts).where(
    _EXPIRED, tuple_(_R.user_id, _R.upload_key).in_(bindparam("expired_keys", expanding=True))
)
_COUNT = select(func.count()).select_from(media_upload_receipts).where(_OWNER, _R.expires_at > bindparam("now"))
_INSERT = insert(media_upload_receipts)
_PENDING = (*_KEY, _R.fingerprint == bindparam("digest"), _R.media_name == bindparam("name"), _R.complete == false())
_COMPLETE = (
    update(media_upload_receipts)
    .where(*_PENDING, _R.media_kind == bindparam("kind"), _R.expires_at > bindparam("now"))
    .values(complete=true(), expires_at=bindparam("expiry"))
)
_LOCK_MEDIA = {
    kind: (
        select(media.c[f"{kind}_subfolder"], links.c.board_id)
        .select_from(media.outerjoin(links, media.c[f"{kind}_name"] == links.c[f"{kind}_name"]))
        .where(
            media.c[f"{kind}_name"] == bindparam("name"),
            media.c.user_id == bindparam("owner"),
            media.c.is_intermediate == false(),
            media.c[f"{kind}_category"] == "user",
            media.c[f"{kind}_origin"] == "external",
        )
        .with_for_update()
    )
    for kind, media, links in (("image", images, board_images), ("video", videos, board_videos))
}


def _expiry() -> str:
    return timestamp_text(datetime.now(timezone.utc) + _RECEIPT_RETENTION)


class UploadQueries(QueryModule):
    @read
    def lookup(self, conn: Connection, user_id: str, upload: UploadRequest) -> str | None:
        row = conn.execute(_LOOKUP, {"owner": user_id, "key": upload.upload_key, "now": now_text()}).first()
        if row is None:
            return None
        if row[0] != upload.fingerprint:
            raise UploadConflict
        if not row[2]:
            raise UploadInterrupted(row[1])
        return row[1]

    @write
    def reserve(self, conn: Connection, user_id: str, upload: UploadRequest, kind: MediaKind, name: str) -> None:
        """The admission lock spans the receipt lookup, quota check and both inserts."""
        now = now_text()
        if conn.execute(_COUNT, {"owner": user_id, "now": now}).scalar_one() >= _MAX_RECEIPTS_PER_USER:
            raise UploadPending
        # Sweep across accounts. The caller's expired key may fall outside this batch.
        expired = [tuple(row) for row in conn.execute(_OLDEST, {"now": now})]
        if expired:
            expired.append((user_id, upload.upload_key))
            conn.execute(_EXPIRE, {"now": now, "expired_keys": expired})
        conn.execute(
            _INSERT,
            {
                "user_id": user_id,
                "upload_key": upload.upload_key,
                "fingerprint": upload.fingerprint,
                "media_kind": kind,
                "media_name": name,
                "complete": True,
                "expires_at": _expiry(),
            },
        )

    @locking
    def settle_interrupted(self, conn: Connection, user_id: str, upload: UploadRequest, kind: MediaKind) -> str:
        """Hold the original receipt and its media through repair. A failed publish rolls back completion."""
        params = {
            "owner": user_id,
            "key": upload.upload_key,
            "digest": upload.fingerprint,
            "name": upload.interrupted_name,
            "kind": kind,
            "now": now_text(),
        }
        if conn.execute(_COMPLETE, {**params, "expiry": _expiry()}).rowcount != 1:
            raise UploadUnavailable
        row = conn.execute(_LOCK_MEDIA[kind], params).first()
        if row is None or row[1] != upload.board_id:
            raise UploadUnavailable
        return row[0]
