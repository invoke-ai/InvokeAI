"""Upload retries share a caller's key space across images and videos, including after media deletion."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import Connection, bindparam, delete, exists, false, func, insert, select, true, update

from invokeai.app.services.shared.database.queries.base import QueryModule, read, write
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


class UploadConflict(Exception):
    """The key belongs to a different request."""


class UploadPending(Exception):
    """The file is still pending or the caller has no free receipt slots."""


class UploadReplay(Exception):
    """A concurrent upload completed before this one reached admission."""

    def __init__(self, media_name: str) -> None:
        self.media_name = media_name


_R = media_upload_receipts.c
_OWNER = _R.user_id == bindparam("owner")
_KEY = (_OWNER, _R.upload_key == bindparam("key"))
_LOOKUP = select(_R.fingerprint, _R.media_name, _R.complete).where(*_KEY, _R.expires_at > bindparam("now"))
_EXPIRE = delete(media_upload_receipts).where(_OWNER, _R.expires_at <= bindparam("now"))
_COUNT = select(func.count()).select_from(media_upload_receipts).where(_OWNER)
_INSERT = insert(media_upload_receipts)
_PENDING = (*_KEY, _R.fingerprint == bindparam("digest"), _R.media_name == bindparam("name"), _R.complete == false())
_COMPLETE = update(media_upload_receipts).where(*_PENDING).values(complete=true(), expires_at=bindparam("expiry"))
_LOCK_PENDING = select(_R.media_kind).where(*_PENDING).with_for_update()
_ROLLBACK = {
    "image": delete(images).where(images.c.image_name == bindparam("name"), images.c.user_id == bindparam("owner")),
    "video": delete(videos).where(videos.c.video_name == bindparam("name"), videos.c.user_id == bindparam("owner")),
}
_RELEASE = delete(media_upload_receipts).where(*_PENDING)
_STILL_RECORDED = select(
    exists().where(images.c.image_name == bindparam("name")) | exists().where(videos.c.video_name == bindparam("name"))
)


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
            raise UploadPending
        return row[1]

    @write
    def reserve(self, conn: Connection, user_id: str, upload: UploadRequest, kind: MediaKind, name: str) -> None:
        """The admission lock spans the receipt lookup, quota check and both inserts."""
        conn.execute(_EXPIRE, {"owner": user_id, "now": now_text()})
        if conn.execute(_COUNT, {"owner": user_id}).scalar_one() >= _MAX_RECEIPTS_PER_USER:
            raise UploadPending
        conn.execute(
            _INSERT,
            {
                "user_id": user_id,
                "upload_key": upload.upload_key,
                "fingerprint": upload.fingerprint,
                "media_kind": kind,
                "media_name": name,
                "complete": False,
                "expires_at": _expiry(),
            },
        )

    @write
    def complete(self, conn: Connection, user_id: str, upload: UploadRequest, name: str) -> None:
        """Start the replay window when the file has reached disk."""
        params = {"owner": user_id, "key": upload.upload_key, "digest": upload.fingerprint, "name": name}
        if conn.execute(_COMPLETE, {**params, "expiry": _expiry()}).rowcount != 1:
            raise UploadConflict

    @write
    def rollback(self, conn: Connection, user_id: str, upload: UploadRequest, name: str) -> None:
        """Free the key only if this rollback deletes the row. A competing delete must survive a retry."""
        params = {"owner": user_id, "key": upload.upload_key, "digest": upload.fingerprint, "name": name}
        kind = conn.execute(_LOCK_PENDING, params).scalar_one_or_none()
        if kind is not None and conn.execute(_ROLLBACK[kind], params).rowcount == 1:
            conn.execute(_RELEASE, params)
        elif conn.execute(_STILL_RECORDED, params).scalar_one():
            # A transfer or a settled receipt leaves a live record. Its files must stay too.
            raise UploadConflict
