"""Durable admission across both media stores, on the configured database backend."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest
from PIL import Image
from sqlalchemy import update

from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
from invokeai.app.services.image_files.image_files_common import ImageFileSaveException
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.image_records.image_records_default import ImageRecordStorage
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.names.names_default import SimpleNameService
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import UniqueViolation
from invokeai.app.services.shared.database.queries import uploads
from invokeai.app.services.shared.database.queries.uploads import (
    UploadConflict,
    UploadPending,
    UploadReplay,
    UploadRequest,
)
from invokeai.app.services.shared.database.schema.uploads import media_upload_receipts
from invokeai.app.services.video_files.video_files_common import VideoFileSaveException
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException
from invokeai.app.services.video_records.video_records_default import VideoRecordStorage
from invokeai.app.services.videos.videos_default import VideoService


def test_concurrent_uploads_claim_one_record_and_keep_completed_receipt_after_deletion(database: Database) -> None:
    receipts = database.queries.uploads
    request = UploadRequest("key", "a" * 64, "board", False)
    database.queries.boards.insert(board_id="board", board_name="Board", user_id="system")
    images = ImageRecordStorage(database)
    barrier = Barrier(2)

    def save(name: str) -> str | None:
        barrier.wait(timeout=10)
        try:
            images.save(
                name, ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, False, user_id="system", upload=request
            )
        except UploadPending:
            return None
        return name

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, ["one.png", "two.png"]))
    assert results.count(None) == 1
    name = next(result for result in results if result is not None)
    assert images.get_subfolders(["one.png", "two.png"]) == {name: ""}
    assert database.queries.board_images.board_of(name) == "board"
    with pytest.raises(UploadPending):
        receipts.lookup("system", request)
    with pytest.raises(UploadConflict):
        receipts.lookup("system", replace(request, fingerprint="b" * 64))
    with pytest.raises(UploadConflict):
        receipts.complete("system", request, "other.png")
    receipts.complete("system", request, name)
    images.delete(name)
    receipts.rollback("system", request, name)
    assert receipts.lookup("system", request) == name
    with pytest.raises(UploadReplay) as replay:
        images.save(
            "new.png", ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, False, user_id="system", upload=request
        )
    assert replay.value.media_name == name
    assert not images.exists("new.png")


def test_failed_video_record_cannot_claim_another_users_name_or_keep_its_receipt(database: Database) -> None:
    q = database.queries
    q.users.insert(user_id="alice", email=None, username="alice", password_hash="hash", is_admin=False)
    q.boards.insert(board_id="board", board_name="Board", user_id="alice")
    videos = VideoRecordStorage(database)
    request = UploadRequest("key", "a" * 64, "board", False)

    def upload(name: str) -> None:
        videos.save(
            name, ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, 1, 8, False, user_id="alice", upload=request
        )

    videos.save("taken.mp4", ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, 1, 8, False)
    with pytest.raises(UniqueViolation):
        upload("taken.mp4")
    assert videos.get_user_id("taken.mp4") == "system"
    assert q.board_videos.board_of("taken.mp4") is None
    assert q.uploads.lookup("alice", request) is None

    upload("failed.mp4")
    assert q.board_videos.board_of("failed.mp4") == "board"
    with pytest.raises(UploadConflict):
        q.uploads.rollback("alice", replace(request, fingerprint="b" * 64), "failed.mp4")
    with pytest.raises(UploadPending):
        q.uploads.lookup("alice", request)
    assert videos.exists("failed.mp4")
    q.uploads.rollback("alice", request, "failed.mp4")
    assert not videos.exists("failed.mp4")
    upload("retry.mp4")
    q.uploads.rollback("alice", request, "failed.mp4")
    q.uploads.complete("alice", request, "retry.mp4")
    assert q.uploads.lookup("alice", request) == "retry.mp4"
    assert q.uploads.lookup("system", request) is None
    q.users.delete("alice")
    assert q.uploads.lookup("alice", request) is None


def test_upload_rechecks_board_and_caller_before_committing(database: Database) -> None:
    q = database.queries
    q.boards.insert(board_id="board", board_name="Private", user_id="system")
    q.users.insert(user_id="alice", email=None, username="alice", password_hash="hash", is_admin=True)
    request = UploadRequest("key", "a" * 64, "board", True)
    images = ImageRecordStorage(database)

    def upload() -> None:
        images.save(
            "new.png", ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, False, user_id="alice", upload=request
        )

    q.users.update("alice", is_admin=False)
    with pytest.raises(BoardAccessDeniedError):
        upload()
    q.users.update("alice", is_admin=True)
    q.boards.delete_if_unclaimed("board")
    with pytest.raises(BoardRecordNotFoundException):
        upload()
    q.users.update("alice", password_hash="changed")
    with pytest.raises(PermissionError):
        upload()
    assert not images.exists("new.png")
    assert q.uploads.lookup("alice", request) is None


@pytest.mark.parametrize("completed", [True, False])
def test_live_receipts_limit_new_uploads_until_expiry(
    database: Database, monkeypatch: pytest.MonkeyPatch, completed: bool
) -> None:
    monkeypatch.setattr(uploads, "_MAX_RECEIPTS_PER_USER", 1)
    images = ImageRecordStorage(database)
    receipts = database.queries.uploads
    request = UploadRequest("key", "a" * 64, None, False)

    def upload(name: str, upload: UploadRequest) -> None:
        images.save(name, ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, False, user_id="system", upload=upload)

    upload("first.png", request)
    if completed:
        receipts.complete("system", request, "first.png")
    with pytest.raises(UploadPending):
        upload("second.png", replace(request, upload_key="second"))
    with pytest.raises(UploadReplay if completed else UploadPending):
        upload("duplicate.png", request)
    with database.begin(write=True) as conn:
        conn.execute(update(media_upload_receipts).values(expires_at="2000-01-01 00:00:00.000"))
    assert receipts.lookup("system", request) is None
    upload("reused.png", request)
    receipts.complete("system", request, "reused.png")
    assert receipts.lookup("system", request) == "reused.png"
    assert images.get_subfolders(["first.png", "second.png", "duplicate.png", "reused.png"]) == {
        "first.png": "",
        "reused.png": "",
    }


@pytest.mark.parametrize("outcome", ["deleted", "disk_failure", "transferred"])
def test_failed_video_upload_only_releases_its_key_if_rollback_deleted_the_record(
    mock_invoker: Invoker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    services = mock_invoker.services
    services.names = SimpleNameService()
    services.configuration.image_subfolder_strategy = "flat"
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.video_files = DiskVideoFileStorage(tmp_path)
    request = UploadRequest("key", "a" * 64, None, False)

    def save(video_name: str, **kwargs: object) -> None:
        if outcome == "deleted":
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(services.videos.delete, video_name).result(timeout=10)
        services.video_files.get_path(video_name).write_bytes(b"partial")
        if outcome == "transferred":
            services.database.queries.users.insert(
                user_id="admin", username="admin", email=None, password_hash="test", is_admin=True
            )
            services.users.transfer_single_user_work("admin")
        if outcome != "deleted":
            raise VideoFileSaveException

    monkeypatch.setattr(services.video_files, "save", save)
    with pytest.raises(VideoRecordNotFoundException if outcome == "deleted" else VideoFileSaveException):
        services.videos.create(
            tmp_path / "source.mp4",
            8,
            8,
            1,
            8,
            ResourceOrigin.EXTERNAL,
            ImageCategory.USER,
            user_id="system",
            upload=request,
        )
    if outcome == "transferred":
        [surviving] = tmp_path.glob("*.mp4")
        assert services.video_records.get_user_id(surviving.name) == "admin"
    else:
        assert not list(tmp_path.glob("*.mp4"))
    if outcome != "disk_failure":
        with pytest.raises(UploadPending):
            services.database.queries.uploads.lookup("system", request)
    else:
        assert services.database.queries.uploads.lookup("system", request) is None


@pytest.mark.parametrize("outcome", ["deleted", "completed"])
def test_image_rollback_preserves_surviving_files_and_does_not_release_the_key(
    mock_invoker: Invoker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    services = mock_invoker.services
    services.names = SimpleNameService()
    services.configuration.image_subfolder_strategy = "flat"
    services.image_files = DiskImageFileStorage(tmp_path)
    request = UploadRequest("key", "a" * 64, None, False)
    begin = services.image_files.begin_delete

    def save(image_name: str, **kwargs: object) -> None:
        services.image_files.get_path(image_name).write_bytes(b"partial")
        raise ImageFileSaveException

    def begin_after_race(images: list[tuple[str, str]]) -> object:
        name = images[0][0]
        if outcome == "deleted":
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(services.image_records.delete, name).result(timeout=10)
        else:
            services.database.queries.uploads.complete("system", request, name)
        return begin(images)

    monkeypatch.setattr(services.image_files, "save", save)
    monkeypatch.setattr(services.image_files, "begin_delete", begin_after_race)
    with Image.new("RGB", (8, 8)) as image, pytest.raises(ImageFileSaveException):
        services.images.create(image, ResourceOrigin.EXTERNAL, ImageCategory.USER, user_id="system", upload=request)
    assert not list(tmp_path.glob(".delete_*"))
    if outcome == "completed":
        name = services.database.queries.uploads.lookup("system", request)
        assert name and services.image_records.exists(name)
        assert services.image_files.get_path(name).is_file()
    else:
        assert not list(tmp_path.glob("*.png"))
        with pytest.raises(UploadPending):
            services.database.queries.uploads.lookup("system", request)
