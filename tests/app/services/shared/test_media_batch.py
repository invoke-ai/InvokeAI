"""Batch media operations through the image and video services, against real SQLite and real files.

Each test runs for both media kinds: the outcome rules are one contract (`media_batch`), whichever store is behind it.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pytest
from PIL import Image

from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_moves.image_moves_default import ImageMoveService
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.images.images_default import ImageService
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared import media_batch
from invokeai.app.services.shared.media_batch import MediaBatchOutcome
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.videos.videos_default import VideoService


@dataclass
class Media:
    """One media kind's service, stores and test helpers, so each test reads the same for both kinds."""

    service: Union[ImageService, VideoService]
    records: object
    files: object
    seed: Callable[[str, Optional[str]], None]
    starred: Callable[[str], bool]
    exists: Callable[[str], bool]
    paths: Callable[[str], list[Path]]
    staging_dirs: Callable[[], list[Path]]


def _image_media(invoker: Invoker, tmp_path: Path) -> Media:
    services = invoker.services
    files = DiskImageFileStorage(tmp_path / "outputs")
    services.image_files = files
    files.start(invoker)
    services.images.start(invoker)
    records = services.image_records

    def seed(name: str, board_id: Optional[str]) -> None:
        records.save(
            image_name=name,
            image_origin=ResourceOrigin.INTERNAL,
            image_category=ImageCategory.GENERAL,
            width=8,
            height=8,
            has_workflow=False,
        )
        files.save(image=Image.new("RGB", (8, 8)), image_name=name)
        if board_id is not None:
            services.board_image_records.add_image_to_board(board_id=board_id, image_name=name)

    return Media(
        service=services.images,
        records=records,
        files=files,
        seed=seed,
        starred=lambda name: records.get(name).starred,
        exists=records.exists,
        paths=lambda name: [files.get_path(name), files.get_path(name, thumbnail=True)],
        staging_dirs=lambda: list(files.image_root.glob(".delete_*")),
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

    def seed(name: str, board_id: Optional[str]) -> None:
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
        starred=lambda name: records.get(name).starred,
        exists=records.exists,
        paths=lambda name: [files.get_path(name), files.get_path(name, thumbnail=True)],
        staging_dirs=lambda: list(root.glob(".delete_*")),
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
        assert media.staging_dirs() == []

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

    def test_files_that_cannot_be_staged_keep_their_record_and_the_rest_are_deleted(
        self, media: Media, monkeypatch: pytest.MonkeyPatch
    ):
        for name in ("first", "stuck", "last"):
            media.seed(name, None)
        deleted = _record_deletions(media)
        real_replace = Path.replace

        def replace(path: Path, target: Path) -> Path:
            if path.name.startswith("stuck"):
                raise OSError("device busy")
            return real_replace(path, target)

        monkeypatch.setattr(Path, "replace", replace)

        outcome = media.service.delete_many(["first", "stuck", "last"])

        assert outcome == MediaBatchOutcome(
            done=["first", "last"], vanished=[], failed=["stuck"], affected_boards=["none"]
        )
        assert _intact(media, "stuck")
        assert _gone(media, "first") and _gone(media, "last")
        assert deleted == ["first", "last"]
        assert media.staging_dirs() == []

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

    def test_a_failed_record_transaction_restores_its_unit_and_later_units_still_run(
        self, media: Media, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(media_batch, "DELETE_UNIT_SIZE", 2)
        for name in ("a", "b", "c"):
            media.seed(name, None)
        deleted = _record_deletions(media)
        real_delete_many = media.records.delete_many  # type: ignore[attr-defined]

        def delete_many(names: list[str]) -> None:
            if "a" in names:
                raise RuntimeError("database is locked")
            real_delete_many(names)

        monkeypatch.setattr(media.records, "delete_many", delete_many)

        outcome = media.service.delete_many(["a", "b", "c"])

        assert outcome == MediaBatchOutcome(done=["c"], vanished=[], failed=["a", "b"], affected_boards=["none"])
        assert _intact(media, "a") and _intact(media, "b")
        assert _gone(media, "c")
        assert deleted == ["c"]
        assert media.staging_dirs() == []

    def test_a_failed_restore_does_not_stop_the_others(self, media: Media, monkeypatch: pytest.MonkeyPatch):
        media.seed("a", None)
        media.seed("b", None)

        def delete_many(names: list[str]) -> None:
            raise RuntimeError("database is locked")

        monkeypatch.setattr(media.records, "delete_many", delete_many)
        real_rollback = media.files.rollback_delete  # type: ignore[attr-defined]
        calls: list[object] = []

        def rollback(token: object) -> None:
            calls.append(token)
            if len(calls) == 1:
                raise OSError("device busy")
            real_rollback(token)

        monkeypatch.setattr(media.files, "rollback_delete", rollback)

        outcome = media.service.delete_many(["a", "b"])

        assert outcome == MediaBatchOutcome(done=[], vanished=[], failed=["a", "b"], affected_boards=[])
        assert _intact(media, "b")
        # "a" keeps its record, and its staged files stay in their staging directory for startup recovery.
        assert media.exists("a")
        assert len(media.staging_dirs()) == 1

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
        assert media.staging_dirs() == []

    def test_a_purge_failure_still_reports_the_deleted_record_done(self, media: Media, monkeypatch: pytest.MonkeyPatch):
        media.seed("a", None)

        def commit_delete(token: object) -> None:
            raise OSError("staging directory busy")

        monkeypatch.setattr(media.files, "commit_delete", commit_delete)

        outcome = media.service.delete_many(["a"])

        assert outcome == MediaBatchOutcome(done=["a"], vanished=[], failed=[], affected_boards=["none"])
        assert not media.exists("a")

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
        monkeypatch.setattr(media_batch, "DELETE_UNIT_SIZE", 2)
        for name in ("a", "b", "c"):
            media.seed(name, None)
        lock = _install_probed_lock(media, mock_invoker)
        free_while_staging: list[bool] = []
        real_stage = media.files.stage_delete  # type: ignore[attr-defined]

        def stage_delete(*args: object, **kwargs: object) -> object:
            free_while_staging.append(lock.free_for_another_thread())
            return real_stage(*args, **kwargs)

        monkeypatch.setattr(media.files, "stage_delete", stage_delete)

        outcome = media.service.delete_many(["a", "b", "c"])

        assert outcome.done == ["a", "b", "c"]
        assert free_while_staging == [False, False, False]
        # One full release per unit, each leaving the lock free for another thread.
        assert lock.free_after_each_release == [True, True]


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
