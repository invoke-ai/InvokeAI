"""Direct media upload admission shared by the image and video record transactions."""

from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError, BoardAction
from invokeai.app.services.board_access.board_access_default import BoardAccessService
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.queries.locks import DatabaseLock
from invokeai.app.services.shared.database.queries.uploads import UploadReplay, UploadRequest
from invokeai.app.services.shared.media_references import MediaKind
from invokeai.app.services.users.users_common import SYSTEM_USER_ID


def admit_upload(q: Queries, user_id: str | None, upload: UploadRequest, kind: MediaKind, name: str) -> None:
    """Recheck permissions after decoding, holding them through the record and board writes."""
    if not user_id:
        raise PermissionError
    q.locks.acquire(DatabaseLock.MEDIA_UPLOAD_ADMISSION)
    current = q.uploads.lookup(user_id, upload)
    if current is not None:
        raise UploadReplay(current)

    is_admin = upload.is_admin
    if user_id != SYSTEM_USER_ID:
        q.users.lock(user_id)
        user = q.users.get(user_id)
        if user is None or not user.is_active or user.token_epoch != upload.token_epoch:
            raise PermissionError
        is_admin = is_admin and user.is_admin

    if upload.board_id is not None:
        if q.boards.lock(upload.board_id) is None:
            raise BoardRecordNotFoundException
        access = BoardAccessService.get_in(q, upload.board_id, user_id, is_admin)
        if not access.allows(BoardAction.AddMedia):
            raise BoardAccessDeniedError(upload.board_id, BoardAction.AddMedia)
    q.uploads.reserve(user_id, upload, kind, name)
