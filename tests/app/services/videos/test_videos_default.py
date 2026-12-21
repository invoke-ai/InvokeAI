"""Tests for VideoService (videos_default.py).

The batch delete and star outcomes shared with images are covered in tests/app/services/shared/test_media_batch.py.
"""

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.shared.created_at import InvalidCreatedAtError
from invokeai.app.services.video_records.video_records_common import VideoRecord
from invokeai.app.services.videos.videos_default import VideoService
from invokeai.app.util.misc import get_iso_timestamp


def _make_record(video_name: str = "abc.mp4", video_subfolder: str = "") -> VideoRecord:
    now = get_iso_timestamp()
    return VideoRecord(
        video_name=video_name,
        video_origin=ResourceOrigin.INTERNAL,
        video_category=ImageCategory.GENERAL,
        width=64,
        height=64,
        duration=1.0,
        fps=24.0,
        created_at=now,
        updated_at=now,
        is_intermediate=False,
        starred=False,
        has_workflow=False,
        video_subfolder=video_subfolder,
    )


@pytest.fixture
def video_service() -> VideoService:
    svc = VideoService()
    invoker = MagicMock()
    svc.start(invoker)
    return svc


def _make_mp4(path: Path, with_audio: bool) -> Path:
    import imageio_ffmpeg

    audio = ["-f", "lavfi", "-i", "sine=frequency=440:d=1", "-c:a", "aac"] if with_audio else []
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
        + ["-f", "lavfi", "-i", "testsrc2=s=64x48:r=8:d=1", *audio, "-c:v", "mpeg4", str(path)],
        check=True,
        capture_output=True,
    )
    return path


class TestCreate:
    def _create(self, video_service: VideoService, strategy: str, source_path: Path = Path("source.mp4"), **kwargs):
        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
        invoker.services.configuration.image_subfolder_strategy = strategy
        invoker.services.names.create_video_name.return_value = "new.mp4"
        video_service.get_dto = MagicMock()  # type: ignore[method-assign]
        video_service._on_changed = MagicMock()  # type: ignore[method-assign]
        video_service.create(
            source_path=source_path,
            width=64,
            height=64,
            duration=1.0,
            fps=24.0,
            video_origin=ResourceOrigin.EXTERNAL,
            video_category=ImageCategory.GENERAL,
            **kwargs,
        )
        return invoker.services.video_records.save.call_args.kwargs

    def test_a_stated_creation_time_is_recorded_in_utc_and_files_the_video_under_its_date(
        self, video_service: VideoService
    ):
        # 23:30 at UTC-5 is the next day in UTC, the day the move planner reads from the record.
        saved = self._create(video_service, "date", created_at=datetime.fromisoformat("2020-05-06T23:30:00-05:00"))

        assert saved["created_at"] == datetime(2020, 5, 7, 4, 30, tzinfo=timezone.utc)
        assert saved["video_subfolder"] == "2020/05/07"

    def test_an_intermediate_with_a_stated_time_is_refused_before_anything_is_written(
        self, video_service: VideoService
    ):
        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]

        with pytest.raises(InvalidCreatedAtError):
            self._create(video_service, "flat", is_intermediate=True, created_at=datetime(2020, 5, 6))

        invoker.services.video_records.save.assert_not_called()
        invoker.services.video_files.save.assert_not_called()

    @pytest.mark.ffmpeg
    def test_the_record_says_whether_the_file_has_sound(self, video_service: VideoService, tmp_path: Path):
        with_sound = _make_mp4(tmp_path / "with_sound.mp4", with_audio=True)
        silent = _make_mp4(tmp_path / "silent.mp4", with_audio=False)

        assert self._create(video_service, "flat", source_path=with_sound)["has_audio"] is True
        assert self._create(video_service, "flat", source_path=silent)["has_audio"] is False

    def test_a_file_that_cannot_be_probed_is_still_created_with_sound_unknown(
        self, video_service: VideoService, tmp_path: Path
    ):
        unreadable = tmp_path / "garbage.mp4"
        unreadable.write_bytes(b"not a video")
        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]

        assert self._create(video_service, "flat", source_path=unreadable)["has_audio"] is None
        invoker.services.video_files.save.assert_called_once()

    @pytest.mark.ffmpeg
    def test_a_caller_that_probed_the_file_is_believed(self, video_service: VideoService, tmp_path: Path):
        silent = _make_mp4(tmp_path / "silent.mp4", with_audio=False)

        assert self._create(video_service, "flat", source_path=silent, has_audio=True)["has_audio"] is True

    def test_no_creation_time_is_passed_on_when_none_is_stated(self, video_service: VideoService):
        assert self._create(video_service, "flat")["created_at"] is None

    def test_a_copy_keeps_the_creation_time_of_its_source(self, video_service: VideoService):
        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
        invoker.services.configuration.image_subfolder_strategy = "date"
        invoker.services.names.create_video_name.return_value = "copy.mp4"
        invoker.services.video_records.get.return_value = _make_record().model_copy(
            update={"created_at": "2020-05-06 23:30:00.000"}
        )
        video_service.get_dto = MagicMock()  # type: ignore[method-assign]
        video_service._on_changed = MagicMock()  # type: ignore[method-assign]

        video_service.copy("abc.mp4")

        saved = invoker.services.video_records.save.call_args.kwargs
        assert saved["created_at"] == datetime(2020, 5, 6, 23, 30, tzinfo=timezone.utc)
        assert saved["video_subfolder"] == "2020/05/06"


class TestDeleteAtomicity:
    def test_single_delete_rolls_files_back_when_record_delete_fails(self, video_service: VideoService):
        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
        invoker.services.video_records.get.return_value = _make_record()
        invoker.services.video_records.delete.side_effect = RuntimeError("database unavailable")

        with pytest.raises(RuntimeError, match="database unavailable"):
            video_service.delete("abc.mp4")

        invoker.services.video_files.stage_delete.assert_called_once_with("abc.mp4", video_subfolder="")
        invoker.services.video_files.rollback_delete.assert_called_once()
        invoker.services.video_files.commit_delete.assert_not_called()


class TestCopy:
    def test_copy_preserves_provenance_and_removes_an_identity_that_missed_its_board(
        self, video_service: VideoService
    ) -> None:
        """The service owns fidelity and compensation, so no caller can leak or consume an identity."""
        record = MagicMock(
            created_at="2020-05-06 08:00:00.000",
            duration=2.5,
            fps=24.0,
            has_audio=False,
            height=480,
            video_category=ImageCategory.GENERAL,
            video_origin=ResourceOrigin.INTERNAL,
            width=640,
        )
        created = MagicMock(board_id=None, video_name="copy-001.mp4")
        metadata = MagicMock()
        metadata.model_dump_json.return_value = '{"seed": 12345}'
        video_service.get_record = MagicMock(return_value=record)  # type: ignore[method-assign]
        video_service.get_metadata = MagicMock(return_value=metadata)  # type: ignore[method-assign]
        video_service.get_path = MagicMock(return_value="/missing/source.mp4")  # type: ignore[method-assign]
        video_service.get_workflow = MagicMock(return_value="{}")  # type: ignore[method-assign]
        video_service.get_graph = MagicMock(return_value=None)  # type: ignore[method-assign]
        video_service.create = MagicMock(return_value=created)  # type: ignore[method-assign]
        video_service.delete = MagicMock()  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="did not reach board"):
            video_service.copy("src.mp4", board_id="required", user_id="u1")

        video_service.delete.assert_called_once_with("copy-001.mp4")
        create_args = video_service.create.call_args.kwargs
        assert (create_args["width"], create_args["height"], create_args["duration"], create_args["fps"]) == (
            640,
            480,
            2.5,
            24.0,
        )
        assert create_args["video_category"] == ImageCategory.GENERAL
        assert create_args["video_origin"] == ResourceOrigin.INTERNAL
        assert create_args["metadata"] == '{"seed": 12345}'
        assert create_args["workflow"] == "{}"
        assert create_args["move_source"] is False
        assert create_args["has_audio"] is False


class TestCreateRollback:
    """Per JPPhoto's PR review (May 22 follow-up): if the video file save fails after the DB
    record has been written, the create path must roll back the record (and any board
    attachment) so the gallery never contains a DB-only ghost whose file endpoints 404.
    """

    def _wire_minimal_create_dependencies(self, invoker: MagicMock, video_name: str = "v.mp4") -> None:
        invoker.services.names.create_video_name.return_value = video_name
        invoker.services.configuration.image_subfolder_strategy = "flat"
        invoker.services.logger = MagicMock()

    def test_record_and_board_relation_rolled_back_when_file_save_fails(self, video_service: VideoService, tmp_path):
        from invokeai.app.services.video_files.video_files_common import VideoFileSaveException

        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
        self._wire_minimal_create_dependencies(invoker, video_name="ghost.mp4")

        # The DB record save succeeds; the board attach succeeds; the file save explodes.
        invoker.services.video_records.save.return_value = None
        invoker.services.board_video_records.add_video_to_board.return_value = None
        invoker.services.video_files.save.side_effect = VideoFileSaveException("disk full")

        with pytest.raises(VideoFileSaveException):
            video_service.create(
                source_path=tmp_path / "src.mp4",
                width=64,
                height=64,
                duration=1.0,
                fps=24.0,
                video_origin=ResourceOrigin.EXTERNAL,
                video_category=ImageCategory.GENERAL,
                board_id="some-board",
            )

        # Both the DB record AND the board association must be unwound — otherwise the
        # gallery would show a ghost video whose file endpoints 404.
        invoker.services.board_video_records.remove_video_from_board.assert_called_once_with(video_name="ghost.mp4")
        invoker.services.video_records.delete.assert_called_once_with("ghost.mp4")

    def test_record_rolled_back_when_no_board_and_file_save_fails(self, video_service: VideoService, tmp_path):
        from invokeai.app.services.video_files.video_files_common import VideoFileSaveException

        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
        self._wire_minimal_create_dependencies(invoker, video_name="solo.mp4")
        invoker.services.video_records.save.return_value = None
        invoker.services.video_files.save.side_effect = VideoFileSaveException("disk full")

        with pytest.raises(VideoFileSaveException):
            video_service.create(
                source_path=tmp_path / "src.mp4",
                width=64,
                height=64,
                duration=1.0,
                fps=24.0,
                video_origin=ResourceOrigin.EXTERNAL,
                video_category=ImageCategory.GENERAL,
                board_id=None,
            )

        # No board attachment was attempted, so no detach call should be made — but the
        # record must still be rolled back.
        invoker.services.board_video_records.remove_video_from_board.assert_not_called()
        invoker.services.video_records.delete.assert_called_once_with("solo.mp4")

    def test_files_rolled_back_when_failure_occurs_after_file_save(self, video_service: VideoService, tmp_path):
        """The disk layer cleans up after its own save failures, but a failure *after* a
        successful file save (e.g. building the DTO) must also unwind the files — otherwise
        they'd sit on disk with no record pointing at them (JPPhoto PR #9163 July-10
        follow-up)."""
        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
        self._wire_minimal_create_dependencies(invoker, video_name="late.mp4")
        invoker.services.video_records.save.return_value = None
        invoker.services.video_files.save.return_value = None
        # get_dto reads the record back — make that step explode.
        invoker.services.video_records.get.side_effect = RuntimeError("db went away")

        with pytest.raises(RuntimeError):
            video_service.create(
                source_path=tmp_path / "src.mp4",
                width=64,
                height=64,
                duration=1.0,
                fps=24.0,
                video_origin=ResourceOrigin.EXTERNAL,
                video_category=ImageCategory.GENERAL,
                board_id=None,
            )

        invoker.services.video_records.delete.assert_called_once_with("late.mp4")
        invoker.services.video_files.delete.assert_called_once()
        assert invoker.services.video_files.delete.call_args.args[0] == "late.mp4"


class TestCreateBoardAttachFallback:
    """Board attachment during create is best-effort, mirroring ImageService.create: a board
    deleted between the caller's access check and the insert must not destroy a just-generated
    video. The fallback must be explicit, not silent — the returned DTO reports the actual
    (missing) board association and a warning is logged (JPPhoto PR #9163 July-10 follow-up).
    """

    def test_create_succeeds_with_explicit_fallback_when_board_attach_fails(
        self, video_service: VideoService, tmp_path
    ):
        invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
        invoker.services.names.create_video_name.return_value = "orphan.mp4"
        invoker.services.configuration.image_subfolder_strategy = "flat"
        invoker.services.logger = MagicMock()

        invoker.services.video_records.save.return_value = None
        invoker.services.board_video_records.add_video_to_board.side_effect = Exception("board was deleted")
        invoker.services.video_files.save.return_value = None
        # get_dto reads the record and the *actual* board association back.
        invoker.services.video_records.get.return_value = _make_record(video_name="orphan.mp4")
        invoker.services.board_video_records.get_board_for_video.return_value = None
        invoker.services.urls.get_video_url.return_value = "http://localhost/videos/orphan.mp4"

        video_dto = video_service.create(
            source_path=tmp_path / "src.mp4",
            width=64,
            height=64,
            duration=1.0,
            fps=24.0,
            video_origin=ResourceOrigin.EXTERNAL,
            video_category=ImageCategory.GENERAL,
            board_id="deleted-board",
            # Known, so the unreadable stand-in file is not probed and the only warning is the board's.
            has_audio=False,
        )

        # The video survives, but the DTO must not claim the requested board attachment
        # succeeded, and the fallback must be logged.
        assert video_dto.board_id is None
        invoker.services.logger.warning.assert_called_once()
        assert "deleted-board" in invoker.services.logger.warning.call_args.args[0]
        # Nothing was attached, so nothing should be unwound.
        invoker.services.board_video_records.remove_video_from_board.assert_not_called()


def test_create_records_the_project_and_measured_size(video_service: VideoService, tmp_path) -> None:
    invoker = video_service._VideoService__invoker  # type: ignore[attr-defined]
    invoker.services.configuration.image_subfolder_strategy = "flat"
    invoker.services.names.create_video_name.return_value = "made.mp4"
    invoker.services.video_files.get_file_size_bytes.return_value = 4096
    invoker.services.video_records.get.return_value = _make_record(video_name="made.mp4")
    invoker.services.board_video_records.get_board_for_video.return_value = None
    invoker.services.urls.get_video_url.return_value = "http://localhost/videos/made.mp4"
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00" * 16)

    video_service.create(
        source_path=source,
        width=64,
        height=64,
        duration=1.0,
        fps=8.0,
        video_origin=ResourceOrigin.INTERNAL,
        video_category=ImageCategory.GENERAL,
        is_intermediate=True,
        project_id="project-1",
    )

    assert invoker.services.video_records.save.call_args.kwargs["project_id"] == "project-1"
    invoker.services.video_records.set_file_size_bytes.assert_called_once_with("made.mp4", 4096)
