"""Batch media operations through the image and video services, against real SQLite and real files.

Each test runs for both media kinds: the outcome rules are one contract (`media_batch`), whichever store is behind it.
"""

import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pytest
from PIL import Image
from sqlalchemy import event
from sqlalchemy.engine import Connection, ExecutionContext

from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_moves.image_moves_default import ImageMoveService
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.images.images_default import ImageService
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared import media_batch
from invokeai.app.services.shared.database.errors import LockTimeoutError
from invokeai.app.services.shared.media_batch import MediaBatchOutcome
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.videos.videos_default import VideoService


@dataclass
class Media:
    """One media kind's service, stores and test helpers, so each test reads the same for both kinds."""

    service: Union[ImageService, VideoService]
    records: object
    files: Union[DiskImageFileStorage, DiskVideoFileStorage]
    seed: Callable[[str, Optional[str]], None]
    seed_record: Callable[[str], None]
    starred: Callable[[str], bool]
    exists: Callable[[str], bool]
    paths: Callable[[str], list[Path]]
    journals: Callable[[], list[Path]]


def _image_media(invoker: Invoker, tmp_path: Path) -> Media:
    services = invoker.services
    files = DiskImageFileStorage(tmp_path / "outputs")
    services.image_files = files
    files.start(invoker)
    services.images.start(invoker)
    records = services.image_records

    def seed_record(name: str) -> None:
        records.save(
            image_name=name,
            image_origin=ResourceOrigin.INTERNAL,
            image_category=ImageCategory.GENERAL,
            width=8,
            height=8,
            has_workflow=False,
        )

    def seed(name: str, board_id: Optional[str]) -> None:
        seed_record(name)
        files.save(image=Image.new("RGB", (8, 8)), image_name=name)
        if board_id is not None:
            services.board_image_records.add_image_to_board(board_id=board_id, image_name=name)

    return Media(
        service=services.images,
        records=records,
        files=files,
        seed=seed,
        seed_record=seed_record,
        starred=lambda name: records.get(name).starred,
        exists=records.exists,
        paths=lambda name: [files.get_path(name), files.get_path(name, thumbnail=True)],
        journals=lambda: list(files.image_root.glob(".delete_*")),
    )


def _video_media(invoker: Invoker, tmp_path: Path) -> Media:
    services = invoker.services
    root = tmp_path / "outputs" / "videos"
    files = DiskVideoFileStorage(root)
    services.video_files = files
    files.start(invoker)
    services.videos = VideoService()
    services.videos.start(invoker)
    records = services.video_records

    def seed_record(name: str) -> None:
        records.save(
            video_name=name,
            video_origin=ResourceOrigin.INTERNAL,
            video_category=ImageCategory.GENERAL,
            width=8,
            height=8,
            duration=1.0,
            fps=8.0,
            has_workflow=False,
        )

    def seed(name: str, board_id: Optional[str]) -> None:
        seed_record(name)
        for path in (files.get_path(name), files.get_path(name, thumbnail=True)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\x00" * 16)
        if board_id is not None:
            services.board_video_records.add_video_to_board(board_id=board_id, video_name=name)

    return Media(
        service=services.videos,
        records=records,
        files=files,
        seed=seed,
        seed_record=seed_record,
        starred=lambda name: records.get(name).starred,
        exists=records.exists,
        paths=lambda name: [files.get_path(name), files.get_path(name, thumbnail=True)],
        journals=lambda: list(root.glob(".delete_*")),
    )


@pytest.fixture(params=["image", "video"])
def media(request: pytest.FixtureRequest, mock_invoker: Invoker, tmp_path: Path) -> Media:
    mock_invoker.services.urls = LocalUrlService()
    mock_invoker.services.image_moves = None
    build = _image_media if request.param == "image" else _video_media
    return build(mock_invoker, tmp_path)


@pytest.fixture
def board_id(mock_invoker: Invoker) -> str:
    return mock_invoker.services.board_records.save(board_name="Board", user_id="system").board_id


class TestSetStarred:
    @pytest.mark.parametrize("starred", [True, False])
    def test_done_names_hold_the_flag_and_report_their_boards(self, media: Media, board_id: str, starred: bool):
        media.seed("on-board", board_id)
        media.seed("loose", None)
        media.service.set_starred(["on-board", "loose"], not starred)

        outcome = media.service.set_starred(["on-board", "loose"], starred)

        assert outcome == MediaBatchOutcome(
            done=["on-board", "loose"], vanished=[], failed=[], affected_boards=[board_id, "none"]
        )
        assert (media.starred("on-board"), media.starred("loose")) == (starred, starred)

    @pytest.mark.parametrize("starred", [True, False])
    def test_a_name_without_a_record_is_vanished(self, media: Media, starred: bool):
        media.seed("kept", None)

        outcome = media.service.set_starred(["gone", "kept"], starred)

        assert outcome == MediaBatchOutcome(done=["kept"], vanished=["gone"], failed=[], affected_boards=["none"])
        assert not media.exists("gone")
        assert media.starred("kept") == starred

    @pytest.mark.parametrize("starred", [True, False])
    def test_a_storage_failure_fails_that_name_and_the_rest_apply(
        self, media: Media, monkeypatch: pytest.MonkeyPatch, starred: bool
    ):
        for name in ("first", "broken", "last"):
            media.seed(name, None)
        media.service.set_starred(["first", "broken", "last"], not starred)
        real_update = media.records.update  # type: ignore[attr-defined]

        def update(name: str, changes: object) -> None:
            if name == "broken":
                raise RuntimeError("disk I/O error")
            real_update(name, changes)

        monkeypatch.setattr(media.records, "update", update)

        outcome = media.service.set_starred(["first", "broken", "last"], starred)

        assert outcome == MediaBatchOutcome(
            done=["first", "last"], vanished=[], failed=["broken"], affected_boards=["none"]
        )
        assert [media.starred(name) for name in ("first", "broken", "last")] == [starred, not starred, starred]

    def test_repeated_names_are_processed_once(self, media: Media):
        media.seed("a", None)
        media.seed("b", None)
        changed: list[str] = []
        media.service.on_changed(lambda dto: changed.append(getattr(dto, "image_name", None) or dto.video_name))

        outcome = media.service.set_starred(["a", "b", "a", "a"], True)

        assert outcome.done == ["a", "b"]
        assert changed == ["a", "b"]


def _intact(media: Media, name: str) -> bool:
    return media.exists(name) and all(path.exists() for path in media.paths(name))


def _gone(media: Media, name: str) -> bool:
    return not media.exists(name) and not any(path.exists() for path in media.paths(name))


def _record_deletions(media: Media) -> list[str]:
    deleted: list[str] = []
    media.service.on_deleted(deleted.append)
    return deleted


class TestDeleteMany:
    def test_done_names_lose_record_and_files_and_report_their_boards(self, media: Media, board_id: str):
        media.seed("on-board", board_id)
        media.seed("loose", None)
        deleted = _record_deletions(media)

        outcome = media.service.delete_many(["on-board", "loose"])

        assert outcome == MediaBatchOutcome(
            done=["on-board", "loose"], vanished=[], failed=[], affected_boards=[board_id, "none"]
        )
        assert _gone(media, "on-board") and _gone(media, "loose")
        assert deleted == ["on-board", "loose"]
        assert media.journals() == []

    def test_a_name_without_a_record_is_vanished(self, media: Media):
        media.seed("kept", None)

        outcome = media.service.delete_many(["gone", "kept"])

        assert outcome == MediaBatchOutcome(done=["kept"], vanished=["gone"], failed=[], affected_boards=["none"])

    def test_repeated_names_are_processed_once(self, media: Media):
        media.seed("a", None)
        media.seed("b", None)
        deleted = _record_deletions(media)

        outcome = media.service.delete_many(["a", "b", "a"])

        assert outcome == MediaBatchOutcome(done=["a", "b"], vanished=[], failed=[], affected_boards=["none"])
        assert deleted == ["a", "b"]

    def test_an_invalid_file_path_keeps_its_record_and_the_rest_are_deleted(self, media: Media):
        invalid = "invalid/name"
        media.seed_record(invalid)
        media.seed("ok", None)

        outcome = media.service.delete_many([invalid, "ok"])

        assert outcome == MediaBatchOutcome(done=["ok"], vanished=[], failed=[invalid], affected_boards=["none"])
        assert media.exists(invalid)
        assert _gone(media, "ok")

    def test_an_unreadable_record_is_failed_and_left_alone(self, media: Media, monkeypatch: pytest.MonkeyPatch):
        media.seed("unreadable", None)
        media.seed("ok", None)
        real_get = media.records.get  # type: ignore[attr-defined]

        def get(name: str):
            if name == "unreadable":
                raise RuntimeError("database disk image is malformed")
            return real_get(name)

        monkeypatch.setattr(media.records, "get", get)

        outcome = media.service.delete_many(["unreadable", "ok"])

        assert outcome == MediaBatchOutcome(done=["ok"], vanished=[], failed=["unreadable"], affected_boards=["none"])
        assert _intact(media, "unreadable")

    def test_a_failed_record_transaction_leaves_live_files_in_place_and_later_units_still_run(
        self, media: Media, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(media_batch, "DELETE_UNIT_SIZE", 2)
        for name in ("a", "b", "c"):
            media.seed(name, None)
        deleted = _record_deletions(media)
        files_at_delete: list[bool] = []

        def fail_first_delete(
            conn: Connection,
            cursor: object,
            statement: str,
            parameters: object,
            context: ExecutionContext,
            executemany: bool,
        ) -> None:
            if context.isdelete and not files_at_delete:
                # Raise after the SQL DELETE so the real transaction rolls back its changes.
                files_at_delete.append(all(path.is_file() for name in ("a", "b") for path in media.paths(name)))
                raise LockTimeoutError("failed before commit")

        engine = mock_invoker.services.database.engine
        event.listen(engine, "after_cursor_execute", fail_first_delete)
        try:
            outcome = media.service.delete_many(["a", "b", "c"])
        finally:
            event.remove(engine, "after_cursor_execute", fail_first_delete)

        assert outcome == MediaBatchOutcome(done=["c"], vanished=[], failed=["a", "b"], affected_boards=["none"])
        assert files_at_delete == [True]
        assert _intact(media, "a") and _intact(media, "b")
        assert _gone(media, "c")
        assert deleted == ["c"]
        assert media.journals() == []

    def test_an_unacknowledged_record_commit_keeps_the_journal_for_recovery(
        self, media: Media, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
    ):
        media.seed("a", None)
        records = media.records
        real_delete_many = records.delete_many  # type: ignore[attr-defined]

        def delete_then_disconnect(names: list[str]) -> None:
            real_delete_many(names)
            raise ConnectionError("connection lost during commit")

        monkeypatch.setattr(records, "delete_many", delete_then_disconnect)

        outcome = media.service.delete_many(["a"])

        assert outcome == MediaBatchOutcome(done=[], vanished=[], failed=["a"], affected_boards=[])
        assert not media.exists("a") and all(path.is_file() for path in media.paths("a"))
        assert len(media.journals()) == 1

        media.files.start(mock_invoker)

        assert _gone(media, "a")
        assert media.journals() == []

    def test_a_failed_journal_write_preserves_the_unit_and_later_units_still_run(
        self, media: Media, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(media_batch, "DELETE_UNIT_SIZE", 2)
        for name in ("a", "b", "c"):
            media.seed(name, None)
        real_fsync = os.fsync
        failed = False

        def fail_first_fsync(fd: int) -> None:
            nonlocal failed
            if not failed:
                failed = True
                raise OSError("journal I/O error")
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", fail_first_fsync)

        outcome = media.service.delete_many(["a", "b", "c"])

        assert outcome == MediaBatchOutcome(done=["c"], vanished=[], failed=["a", "b"], affected_boards=["none"])
        assert _intact(media, "a") and _intact(media, "b")
        assert _gone(media, "c")
        assert media.journals() == []

    def test_a_record_another_process_deleted_after_the_read_is_done_with_its_board(
        self, media: Media, board_id: str, monkeypatch: pytest.MonkeyPatch
    ):
        media.seed("raced", board_id)
        records = media.records
        real_get = records.get  # type: ignore[attr-defined]

        def get_then_lose_the_race(name: str):
            record = real_get(name)
            records.delete(name)  # type: ignore[attr-defined]
            return record

        monkeypatch.setattr(records, "get", get_then_lose_the_race)

        outcome = media.service.delete_many(["raced"])

        assert outcome == MediaBatchOutcome(done=["raced"], vanished=[], failed=[], affected_boards=[board_id])
        assert _gone(media, "raced")
        assert media.journals() == []

    def test_a_purge_failure_reports_done_and_leaves_a_journal_for_recovery(
        self, media: Media, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
    ):
        media.seed("stuck", None)
        media.seed("ok", None)
        stuck = set(media.paths("stuck"))
        real_unlink = Path.unlink

        def unlink(path: Path, missing_ok: bool = False) -> None:
            if path in stuck:
                raise PermissionError("file in use")
            real_unlink(path, missing_ok=missing_ok)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", unlink)
            outcome = media.service.delete_many(["stuck", "ok"])

        assert outcome == MediaBatchOutcome(done=["stuck", "ok"], vanished=[], failed=[], affected_boards=["none"])
        assert not media.exists("stuck") and all(path.is_file() for path in stuck)
        assert _gone(media, "ok")
        assert len(media.journals()) == 1

        media.files.start(mock_invoker)

        assert _gone(media, "stuck")
        assert media.journals() == []

    def test_a_raising_deletion_listener_changes_nothing_else(self, media: Media, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(media_batch, "DELETE_UNIT_SIZE", 2)
        for name in ("a", "b", "c"):
            media.seed(name, None)
        notified: list[str] = []

        def listener(name: str) -> None:
            notified.append(name)
            if name == "a":
                raise RuntimeError("listener failed")

        media.service.on_deleted(listener)

        outcome = media.service.delete_many(["a", "b", "c"])

        assert outcome == MediaBatchOutcome(done=["a", "b", "c"], vanished=[], failed=[], affected_boards=["none"])
        assert notified == ["a", "b", "c"]
        assert all(_gone(media, name) for name in ("a", "b", "c"))

    def test_each_unit_holds_the_deletion_lock_and_releases_it_before_the_next(
        self, media: Media, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
    ):
        names = [f"item-{index}" for index in range(17)]
        for name in names:
            media.seed(name, None)
        lock = _install_probed_lock(media, mock_invoker)
        journal_sizes: list[int] = []
        lock_free_checks: list[bool] = []
        real_begin = media.files.begin_delete
        real_commit = media.files.commit_delete

        def begin_delete(entries: list[tuple[str, str]]) -> object:
            journal_sizes.append(len(entries))
            lock_free_checks.append(lock.free_for_another_thread())
            return real_begin(entries)

        def commit_delete(token: object) -> None:
            lock_free_checks.append(lock.free_for_another_thread())
            real_commit(token)

        monkeypatch.setattr(media.files, "begin_delete", begin_delete)
        monkeypatch.setattr(media.files, "commit_delete", commit_delete)

        outcome = media.service.delete_many(names)

        assert outcome.done == names
        assert journal_sizes == [16, 1]
        assert lock_free_checks == [False, False, False, False]
        # One full release per unit, each leaving the lock free for another thread.
        assert lock.free_after_each_release == [True, True]


def _star_before(media: Media, monkeypatch: pytest.MonkeyPatch, method: str, name: str) -> None:
    """Stars ``name`` when ``method`` of the file store runs: after the service read the record, before the delete."""
    real = getattr(media.files, method)

    def starring(*args: object, **kwargs: object) -> object:
        media.service.set_starred([name], True)
        return real(*args, **kwargs)

    monkeypatch.setattr(media.files, method, starring)


class TestDeleteKeepingStarred:
    def test_starred_names_keep_record_and_files_and_the_rest_are_deleted(self, media: Media, board_id: str):
        media.seed("starred", board_id)
        media.seed("plain", None)
        media.service.set_starred(["starred"], True)
        deleted = _record_deletions(media)

        outcome = media.service.delete_many(["starred", "plain"], delete_starred=False)

        assert outcome == MediaBatchOutcome(
            done=["plain"], vanished=[], failed=[], affected_boards=["none"], starred_skipped=["starred"]
        )
        assert _intact(media, "starred") and _gone(media, "plain")
        assert deleted == ["plain"]
        assert media.journals() == []

    def test_a_star_that_lands_after_the_read_still_keeps_the_name(self, media: Media, monkeypatch: pytest.MonkeyPatch):
        media.seed("late", None)
        media.seed("plain", None)
        _star_before(media, monkeypatch, "begin_delete", "late")
        deleted = _record_deletions(media)

        outcome = media.service.delete_many(["late", "plain"], delete_starred=False)

        assert (outcome.done, outcome.starred_skipped) == (["plain"], ["late"])
        assert _intact(media, "late") and _gone(media, "plain")
        assert deleted == ["plain"]
        assert media.journals() == []

    def test_starred_names_are_deleted_by_default(self, media: Media):
        media.seed("starred", None)
        media.service.set_starred(["starred"], True)

        outcome = media.service.delete_many(["starred"])

        assert (outcome.done, outcome.starred_skipped) == (["starred"], [])
        assert _gone(media, "starred")

    def test_a_single_delete_keeps_a_starred_name(self, media: Media):
        media.seed("starred", None)
        media.service.set_starred(["starred"], True)

        assert media.service.delete("starred", delete_starred=False) is False
        assert _intact(media, "starred")

    def test_a_single_delete_keeps_a_name_starred_after_the_read(self, media: Media, monkeypatch: pytest.MonkeyPatch):
        media.seed("late", None)
        # Images journal before the record delete; videos stage their files aside and must put them back.
        _star_before(
            media, monkeypatch, "begin_delete" if isinstance(media.service, ImageService) else "stage_delete", "late"
        )
        deleted = _record_deletions(media)

        assert media.service.delete("late", delete_starred=False) is False
        assert _intact(media, "late")
        assert deleted == []
        assert media.journals() == []


class _ProbedLock:
    """A real reentrant lock that, whenever its owner fully releases it, records whether another thread can take it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._depth = 0
        self.free_after_each_release: list[bool] = []

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        acquired = self._lock.acquire(blocking, timeout)
        self._depth += int(acquired)
        return acquired

    def release(self) -> None:
        self._depth -= 1
        self._lock.release()
        if self._depth == 0:
            self.free_after_each_release.append(self.free_for_another_thread())

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def free_for_another_thread(self) -> bool:
        result: list[bool] = []

        def probe() -> None:
            acquired = self._lock.acquire(blocking=False)
            if acquired:
                self._lock.release()
            result.append(acquired)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(timeout=10)
        return result == [True]


def _install_probed_lock(media: Media, invoker: Invoker) -> _ProbedLock:
    """Put a probed lock where the kind's deletion lock lives: the image move service's mutation lock, or the video
    service's delete lock."""
    lock = _ProbedLock()
    services = invoker.services
    if isinstance(media.service, ImageService):
        moves = ImageMoveService(
            services.database, image_files=services.image_files, config=services.configuration, logger=services.logger
        )
        moves._image_mutation_lock = lock  # type: ignore[assignment]
        services.image_moves = moves
    else:
        media.service._delete_lock = lock  # type: ignore[assignment]
    return lock
