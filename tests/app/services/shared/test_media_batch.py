"""Batch media operations through the image and video services, against real SQLite and real files.

Each test runs for both media kinds: the outcome rules are one contract (`media_batch`), whichever store is behind it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pytest
from PIL import Image

from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_records.image_records_common import (
    ImageCategory,
    ImageRecordNotFoundException,
    ResourceOrigin,
)
from invokeai.app.services.images.images_default import ImageService
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.media_batch import MediaBatchOutcome
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException
from invokeai.app.services.videos.videos_default import VideoService


@dataclass
class Media:
    """One media kind's service, stores and test helpers, so each test reads the same for both kinds."""

    service: Union[ImageService, VideoService]
    records: object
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


def _not_found(media: Media) -> type[Exception]:
    return ImageRecordNotFoundException if isinstance(media.service, ImageService) else VideoRecordNotFoundException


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
