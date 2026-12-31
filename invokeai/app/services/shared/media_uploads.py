"""Direct media upload admission shared by the image and video record transactions."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from pathlib import Path

from filelock import FileLock, Timeout

from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError, BoardAction
from invokeai.app.services.board_access.board_access_default import BoardAccessService
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.queries.locks import DatabaseLock
from invokeai.app.services.shared.database.queries.uploads import (
    UploadInterrupted,
    UploadReplay,
    UploadRequest,
    UploadUnavailable,
)
from invokeai.app.services.shared.media_references import MediaKind
from invokeai.app.services.users.users_common import SYSTEM_USER_ID
from invokeai.app.util.no_replace import FileSignature, file_signature, rename_noreplace


def _lock_upload(q: Queries, user_id: str, upload: UploadRequest) -> None:
    """Recheck permissions after decoding, holding them through the record and board writes."""
    q.locks.acquire(DatabaseLock.MEDIA_UPLOAD_ADMISSION)
    try:
        current = q.uploads.lookup(user_id, upload)
    except UploadInterrupted as pending:
        if pending.media_name != upload.interrupted_name:
            raise UploadUnavailable
    else:
        if current is not None:
            raise UploadReplay(current)
        if upload.interrupted_name is not None:
            raise UploadUnavailable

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


def admit_upload(q: Queries, user_id: str | None, upload: UploadRequest, kind: MediaKind, name: str) -> None:
    if not user_id:
        raise PermissionError
    _lock_upload(q, user_id, upload)
    q.uploads.reserve(user_id, upload, kind, name)


def upload_journal_lock(directory: Path) -> FileLock:
    """Acquire before the manifest appears. Process exit releases the lock, including on a crash."""
    return FileLock(directory / "upload.lock", timeout=0)


def upload_ready_for_recovery(directory: Path, services: InvocationServices) -> bool:
    """An upload journal has exactly one writer, and nobody takes over a crashed writer's journal."""
    try:
        with upload_journal_lock(directory):
            # A lost COMMIT reply can precede the database server finishing that commit.
            with services.database.queries.transaction() as q:
                q.locks.acquire(DatabaseLock.MEDIA_UPLOAD_ADMISSION)
    except Timeout:
        return False
    return True


def _matches_prefix(existing: Path, prepared: Path) -> bool:
    """An interrupted write may have left a prefix. Never overwrite unrelated bytes."""
    with existing.open("rb") as old, prepared.open("rb") as new:
        while chunk := old.read(256 * 1024):
            if new.read(len(chunk)) != chunk:
                return False
    return True


def _repair_interrupted(
    services: InvocationServices,
    kind: MediaKind,
    user_id: str,
    upload: UploadRequest,
    prepared: list[Path],
    video_source: Path | None,
) -> None:
    """Repair a receipt from before file-first admission, preserving its name and any references."""
    name = upload.interrupted_name
    assert name is not None
    files = services.image_files if kind == "image" else services.video_files
    records = services.image_records if kind == "image" else services.video_records
    if records.get_user_id(name) != user_id:
        raise UploadUnavailable
    subfolder = records.get_subfolders([name]).get(name)
    if subfolder is None:
        raise UploadUnavailable
    targets = files.get_storage_paths(name, subfolder)
    repairs: list[tuple[Path, Path, FileSignature | None, bool]] = []
    for index, (source, target) in enumerate(zip(prepared, targets, strict=True)):
        if index == 2 and not source.exists():  # Optional MP4 sidecar.
            if target.exists():
                raise UploadUnavailable
            continue
        try:
            signature = file_signature(target.stat())
        except FileNotFoundError:
            signature = None
            target.parent.mkdir(parents=True, exist_ok=True)
        replace = False
        if signature is not None:
            if _matches_prefix(target, source):
                replace = source.stat().st_size != signature[2]
            elif index == 0 and video_source is not None and _matches_prefix(target, video_source):
                # The old writer moved the normalized MP4 before stripping or embedding its metadata.
                replace = True
            else:
                raise UploadUnavailable
        repairs.append((source, target, signature, replace))

    # Only renames and metadata checks need the row locks. A crash rolls back completion and permits another retry.
    with services.database.queries.transaction() as q:
        _lock_upload(q, user_id, upload)
        if q.uploads.settle_interrupted(user_id, upload, kind) != subfolder:
            raise UploadUnavailable
        for source, target, signature, replace in repairs:
            if signature is None:
                rename_noreplace(source, target)
            elif file_signature(target.stat()) != signature:
                raise UploadUnavailable
            elif replace:
                source.replace(target)
        if kind == "image":
            services.image_files.evict_cache_paths(targets)
    raise UploadReplay(name)


@contextmanager
def save_media_files(
    services: InvocationServices,
    kind: MediaKind,
    name: str,
    subfolder: str,
    user_id: str | None,
    upload: UploadRequest | None,
    save: Callable[[object | None], None],
    *,
    video_source: Path | None = None,
    repair_lock: AbstractContextManager[object] = nullcontext(),
) -> Iterator[None]:
    """Direct uploads publish the record and receipt together, only once the files are ready."""
    if upload is None:
        yield
        save(None)
        return
    if not user_id:
        raise PermissionError
    files = services.image_files if kind == "image" else services.video_files
    records = services.image_records if kind == "image" else services.video_records
    paths = files.get_storage_paths(name, subfolder)
    if records.exists(name) or any(path.exists() for path in paths):
        raise FileExistsError(name)
    # Startup purges journalled files only when their record is absent, including after a lost commit reply.
    token = None
    claimed = False
    try:
        # Close the guard before removing the journal directory, including on Windows.
        with ExitStack() as writer:
            token = files.begin_delete([(name, subfolder)], upload_guard=writer)
            paths[0].parent.mkdir(parents=True, exist_ok=True)
            paths[0].touch(exist_ok=False)
            claimed = True
            save(token)
            if upload.interrupted_name is not None:
                with repair_lock:
                    _repair_interrupted(services, kind, user_id, upload, paths, video_source)
            yield
    except Exception:
        if token is None:
            raise
        if not claimed:
            files.abandon_delete(token)
            raise
        # Wait for any in-flight commit. An unavailable database leaves the journal for startup.
        with services.database.queries.transaction() as q:
            q.locks.acquire(DatabaseLock.MEDIA_UPLOAD_ADMISSION)
            recorded = q.images.exists(name) if kind == "image" else q.videos.exists(name)
        if recorded:
            files.abandon_delete(token)
        else:
            files.commit_delete(token)
        raise
    files.abandon_delete(token)
