"""Durable admission across both media stores, on the configured database backend."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from typing import Any

import pytest
from PIL import Image
from sqlalchemy import delete, func, insert, select, update

from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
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
from invokeai.app.services.shared.database.schema.locks import db_locks
from invokeai.app.services.shared.database.schema.uploads import media_upload_receipts
from invokeai.app.services.video_files.video_files_common import VideoFileSaveException
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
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
        except UploadReplay:
            return None
        return name

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, ["one.png", "two.png"]))
    assert results.count(None) == 1
    name = next(result for result in results if result is not None)
    assert images.get_subfolders(["one.png", "two.png"]) == {name: ""}
    assert database.queries.board_images.board_of(name) == "board"
    assert receipts.lookup("system", request) == name
    with pytest.raises(UploadConflict):
        receipts.lookup("system", replace(request, fingerprint="b" * 64))
    images.delete(name)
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

    upload("retry.mp4")
    assert q.board_videos.board_of("retry.mp4") == "board"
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
    if not completed:
        with database.begin(write=True) as conn:
            conn.execute(update(media_upload_receipts).values(complete=False))
    with pytest.raises(UploadPending):
        upload("second.png", replace(request, upload_key="second"))
    with pytest.raises(UploadReplay if completed else uploads.UploadUnavailable):
        upload("duplicate.png", request)
    with database.begin(write=True) as conn:
        conn.execute(update(media_upload_receipts).values(expires_at="2000-01-01 00:00:00.000"))
    assert receipts.lookup("system", request) is None
    upload("reused.png", request)
    assert receipts.lookup("system", request) == "reused.png"
    assert images.get_subfolders(["first.png", "second.png", "duplicate.png", "reused.png"]) == {
        "first.png": "",
        "reused.png": "",
    }


@pytest.mark.parametrize("kind", ["image", "video"])
@pytest.mark.parametrize("outcome", ["uncommitted", "committed", "deleted", "transferred"])
def test_startup_only_purges_files_with_no_surviving_record(
    mock_invoker: Invoker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, outcome: str
) -> None:
    class Crash(BaseException):
        pass

    services = mock_invoker.services
    services.names = SimpleNameService()
    services.configuration.image_subfolder_strategy = "flat"
    services.image_files = DiskImageFileStorage(tmp_path / "images")
    services.video_files = DiskVideoFileStorage(tmp_path / "videos")
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.image_files.start(mock_invoker)
    services.video_files.start(mock_invoker)
    request = UploadRequest("key", "a" * 64, None, False)
    records = services.image_records if kind == "image" else services.video_records
    files = services.image_files if kind == "image" else services.video_files
    original_save = records.save
    name = ""

    def interrupt(**kwargs: Any) -> None:
        nonlocal name
        name = kwargs[f"{kind}_name"]
        before = files.get_path(name).read_bytes()
        assert before
        other_store = (
            DiskImageFileStorage(tmp_path / "images") if kind == "image" else DiskVideoFileStorage(tmp_path / "videos")
        )
        other_store.start(mock_invoker)
        assert files.get_path(name).read_bytes() == before
        if outcome != "uncommitted":
            original_save(**kwargs)
            if outcome == "deleted":
                records.delete(name)
            if outcome == "transferred":
                services.database.queries.users.insert(
                    user_id="admin", username="admin", email=None, password_hash="test", is_admin=True
                )
                services.users.transfer_single_user_work("admin")
        raise Crash

    def write_video(video_name: str, **kwargs: object) -> None:
        files.get_path(video_name).write_bytes(b"video")

    monkeypatch.setattr(records, "save", interrupt)
    monkeypatch.setattr(services.video_files, "save", write_video)
    with pytest.raises(Crash):
        if kind == "image":
            with Image.new("RGB", (8, 8)) as image:
                services.images.create(
                    image, ResourceOrigin.EXTERNAL, ImageCategory.USER, user_id="system", upload=request
                )
        else:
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
    assert list(tmp_path.glob("*/.delete_*"))
    files.start(mock_invoker)
    assert not list(tmp_path.glob("*/.delete_*"))
    survives = outcome in ("committed", "transferred")
    assert records.exists(name) is survives
    assert files.get_path(name).exists() is survives
    if survives:
        assert records.get_user_id(name) == ("admin" if outcome == "transferred" else "system")
    assert services.database.queries.uploads.lookup("system", request) == (None if outcome == "uncommitted" else name)


def test_failed_video_upload_purges_partial_files_without_a_record_or_receipt(
    mock_invoker: Invoker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = mock_invoker.services
    services.names = SimpleNameService()
    services.configuration.image_subfolder_strategy = "flat"
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.video_files = DiskVideoFileStorage(tmp_path)
    request = UploadRequest("key", "a" * 64, None, False)

    def fail(video_name: str, **kwargs: object) -> None:
        services.video_files.get_path(video_name).write_bytes(b"partial")
        assert not services.video_records.exists(video_name)
        raise VideoFileSaveException

    monkeypatch.setattr(services.video_files, "save", fail)
    with pytest.raises(VideoFileSaveException):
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
    assert not list(tmp_path.glob("*.mp4"))
    assert not list(tmp_path.glob(".delete_*"))
    assert services.database.queries.uploads.lookup("system", request) is None


def test_new_upload_reaps_expired_receipts_of_dormant_accounts_in_batches(database: Database) -> None:
    q = database.queries
    q.users.insert(user_id="alice", email=None, username="alice", password_hash="hash", is_admin=False)
    with database.begin(write=True) as conn:
        conn.execute(
            insert(media_upload_receipts),
            [
                {
                    "user_id": "alice",
                    "upload_key": str(index),
                    "fingerprint": "a" * 64,
                    "media_kind": "image",
                    "media_name": f"{index}.png",
                    "complete": True,
                    "expires_at": "2000-01-01 00:00:00.000" if index else "2999-01-01 00:00:00.000",
                }
                for index in range(1001)
            ],
        )
    images = ImageRecordStorage(database)
    previous = 1001
    for key in ("one", "two"):
        request = UploadRequest(key, "a" * 64, None, False)
        images.save(
            f"{key}.png", ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, False, user_id="system", upload=request
        )
        with database.begin(write=False) as conn:
            remaining = conn.execute(
                select(func.count())
                .select_from(media_upload_receipts)
                .where(media_upload_receipts.c.user_id == "alice")
            ).scalar_one()
        assert 1 < remaining < previous
        previous = remaining
    assert q.uploads.lookup("alice", UploadRequest("0", "a" * 64, None, False)) == "0.png"


def test_uncertain_commit_keeps_files_and_journal_until_admission_can_be_locked(
    mock_invoker: Invoker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = mock_invoker.services
    services.names = SimpleNameService()
    services.configuration.image_subfolder_strategy = "flat"
    services.image_files = DiskImageFileStorage(tmp_path)
    services.image_files.start(mock_invoker)
    request = UploadRequest("key", "a" * 64, None, False)

    def lost_connection(**kwargs: Any) -> None:
        with services.database.begin(write=True) as conn:
            conn.execute(delete(db_locks).where(db_locks.c.name == "media_upload_admission"))
        raise RuntimeError("lost connection at commit")

    monkeypatch.setattr(services.image_records, "save", lost_connection)
    with Image.new("RGB", (8, 8)) as image, pytest.raises(RuntimeError):
        services.images.create(image, ResourceOrigin.EXTERNAL, ImageCategory.USER, user_id="system", upload=request)

    services.image_files.start(mock_invoker)
    assert list(tmp_path.glob("*.png"))
    assert list(tmp_path.glob(".delete_*"))
    with services.database.begin(write=True) as conn:
        conn.execute(insert(db_locks).values(name="media_upload_admission"))
    services.image_files.start(mock_invoker)
    assert not list(tmp_path.glob("*.png"))
    assert not list(tmp_path.glob(".delete_*"))


@pytest.mark.parametrize(("second_store", "rollback"), [(False, False), (True, False), (True, True)])
def test_interrupted_video_repair_cannot_republish_a_staged_delete(
    mock_invoker: Invoker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_store: bool, rollback: bool
) -> None:
    services = mock_invoker.services
    services.names = SimpleNameService()
    services.configuration.image_subfolder_strategy = "flat"
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.video_files = DiskVideoFileStorage(tmp_path)
    name = "original.mp4"
    request = UploadRequest("key", "a" * 64, None, False)
    services.video_records.save(
        name, ResourceOrigin.EXTERNAL, ImageCategory.USER, 8, 8, 1, 8, False, user_id="system", upload=request
    )
    with services.database.begin(write=True) as conn:
        conn.execute(update(media_upload_receipts).values(complete=False))
    original = services.video_files.get_path(name)
    original.write_bytes(b"vi")
    deleting = services.videos
    if second_store:
        other = copy(mock_invoker)
        other.services = copy(services)
        other.services.video_files = DiskVideoFileStorage(tmp_path)
        deleting = VideoService()
        deleting.start(other)

    staged, finish_delete, prepared, finished = Event(), Event(), Event(), Event()
    remove = services.video_records.delete

    def pause_delete(video_name: str) -> None:
        staged.set()
        assert finish_delete.wait(10)
        if rollback:
            raise RuntimeError("delete failed")
        remove(video_name)

    def save(video_name: str, **kwargs: object) -> None:
        services.video_files.get_path(video_name).write_bytes(b"video")
        services.video_files.get_path(video_name, thumbnail=True).write_bytes(b"thumbnail")
        prepared.set()

    def retry() -> None:
        try:
            services.videos.create(
                tmp_path / "source.mp4",
                8,
                8,
                1,
                8,
                ResourceOrigin.EXTERNAL,
                ImageCategory.USER,
                user_id="system",
                upload=replace(request, interrupted_name=name),
            )
        finally:
            finished.set()

    monkeypatch.setattr(services.video_records, "delete", pause_delete)
    monkeypatch.setattr(services.video_files, "save", save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        delete_video = pool.submit(deleting.delete, name)
        try:
            assert staged.wait(10)
            DiskVideoFileStorage(tmp_path).start(mock_invoker)
            assert not original.exists()
            repair = pool.submit(retry)
            assert prepared.wait(10)
            assert not finished.wait(0.1)
        finally:
            finish_delete.set()
        if rollback:
            with pytest.raises(RuntimeError, match="delete failed"):
                delete_video.result(timeout=10)
            with pytest.raises(UploadReplay):
                repair.result(timeout=10)
            assert services.video_records.exists(name)
            assert services.database.queries.uploads.lookup("system", request) == name
            assert original.read_bytes() == b"video"
            assert services.video_files.get_path(name, thumbnail=True).read_bytes() == b"thumbnail"
        else:
            delete_video.result(timeout=10)
            with pytest.raises(uploads.UploadUnavailable):
                repair.result(timeout=10)
            assert not services.video_records.exists(name)
            assert not list(tmp_path.glob("*.mp4"))
            assert not list(tmp_path.rglob("*.webp"))
    assert not list(tmp_path.glob(".delete_*"))
