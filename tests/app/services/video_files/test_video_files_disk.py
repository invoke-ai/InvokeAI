"""Tests for DiskVideoFileStorage (video_files_disk.py).

Covers the save-failure cleanup contract (JPPhoto PR #9163 follow-up): ``save()`` moves the
source MP4 into permanent storage *before* writing the thumbnail and sidecar, so a failure in
either of those later steps used to leave the moved MP4 (and any partial artifacts) on disk
with no DB record through which they could be managed — the caller rolls the record back on
``VideoFileSaveException`` but nothing removed the files.
"""

import threading
import time
from pathlib import Path
from unittest.mock import ANY, MagicMock

import pytest
from PIL import Image

from invokeai.app.services.video_files.video_files_common import VideoFileNotFoundException, VideoFileSaveException
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.util import video_audio_peaks
from invokeai.app.util.mp4_metadata import read_mp4_tags

VIDEO_NAME = "abc123.mp4"


@pytest.fixture
def storage(tmp_path: Path) -> DiskVideoFileStorage:
    return DiskVideoFileStorage(tmp_path / "videos")


def _make_source(tmp_path: Path) -> Path:
    # Not a decodable MP4 — thumbnail extraction fails gracefully (best-effort), which lets
    # these tests drive the sidecar path without a real video file.
    source = tmp_path / "source.mp4"
    source.write_bytes(b"\x00\x00\x00\x18ftypmp42 not a real mp4")
    return source


def _all_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


def test_save_writes_video_and_sidecar(storage: DiskVideoFileStorage, tmp_path: Path):
    source = _make_source(tmp_path)

    storage.save(source_path=source, video_name=VIDEO_NAME, metadata='{"seed": 1}')

    assert storage.get_path(VIDEO_NAME).exists()
    assert not source.exists()
    assert storage.get_workflow(VIDEO_NAME) is None  # sidecar readable, workflow not set


def test_save_uses_a_passed_first_frame_instead_of_running_the_ladder(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The upload path decodes a frame to prove decodability and hands it over; running the
    seek ladder again would cost up to four more decode-worker spawns inside the request."""
    source = _make_source(tmp_path)
    calls: list[Path] = []
    monkeypatch.setattr(
        "invokeai.app.services.video_files.video_files_disk.extract_representative_video_frame",
        lambda path, *args, **kwargs: calls.append(path),
    )

    storage.save(source_path=source, video_name=VIDEO_NAME, first_frame=Image.new("RGB", (48, 32), (200, 90, 40)))

    assert calls == []
    with Image.open(storage.get_path(VIDEO_NAME.replace(".mp4", ".webp"), thumbnail=True)) as thumbnail:
        assert thumbnail.size == (48, 32)


def test_save_with_move_source_false_leaves_the_source_intact(storage: DiskVideoFileStorage, tmp_path: Path):
    """Copying a video the server already owns must not consume it.

    ``save()`` moves by default because every generation and upload hands it a temp file. But
    ``POST /videos/copy`` passes the *source's own* managed path, so a move there deletes the
    original project's video and leaves its record pointing at nothing.
    """
    source = _make_source(tmp_path)
    original_bytes = source.read_bytes()

    storage.save(source_path=source, video_name=VIDEO_NAME, move_source=False)

    assert source.exists()
    assert source.read_bytes() == original_bytes
    assert storage.get_path(VIDEO_NAME).read_bytes() == original_bytes


@pytest.mark.parametrize("move_source", [False, True])
def test_a_copied_video_appears_whole_or_not_at_all(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move_source: bool
):
    """The record may exist before the copy ends; a reader (a peaks decode) must not find half a file."""
    from invokeai.app.services.video_files import video_files_disk

    source = _make_source(tmp_path)
    original_bytes = source.read_bytes()
    copied_to: list[Path] = []
    real_copy = video_files_disk.shutil.copy2

    def copy_recording_its_target(src, dst, *args, **kwargs):
        copied_to.append(Path(dst))
        return real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(video_files_disk.shutil, "copy2", copy_recording_its_target)
    if move_source:  # Another filesystem: the rename fails and the move falls back to a copy.
        monkeypatch.setattr(
            video_files_disk.os, "replace", _replace_across_devices(video_files_disk.os.replace, source)
        )

    storage.save(
        source_path=source, video_name=VIDEO_NAME, move_source=move_source, first_frame=Image.new("RGB", (8, 8))
    )

    assert len(copied_to) == 1 and copied_to[0].parent == storage.get_path(VIDEO_NAME).parent
    assert copied_to[0] != storage.get_path(VIDEO_NAME)
    assert storage.get_path(VIDEO_NAME).read_bytes() == original_bytes
    assert not [p for p in _all_files(tmp_path / "videos") if p.name.startswith(".copy_")]


def _replace_across_devices(real_replace, source: Path):
    def replace(src, dst):
        if Path(src) == source:
            raise OSError(18, "Invalid cross-device link")
        return real_replace(src, dst)

    return replace


def test_save_failure_after_move_removes_all_destination_files(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _make_source(tmp_path)

    def broken_dump(*args, **kwargs):
        raise OSError("disk full")

    # Force the sidecar write (the last step of save) to fail after the MP4 has been moved.
    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.json.dump", broken_dump)

    with pytest.raises(VideoFileSaveException):
        storage.save(source_path=source, video_name=VIDEO_NAME, metadata='{"seed": 1}')

    assert _all_files(tmp_path / "videos") == []


def test_save_failure_in_thumbnail_write_removes_moved_video(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _make_source(tmp_path)

    # Frame extraction itself is best-effort, but a failure while *writing* the extracted
    # thumbnail propagates. Simulate that: extraction succeeds, the write blows up.
    monkeypatch.setattr(
        "invokeai.app.services.video_files.video_files_disk.extract_representative_video_frame",
        lambda *args, **kwargs: MagicMock(),
    )
    broken_thumbnail = MagicMock()
    broken_thumbnail.save.side_effect = OSError("read-only filesystem")
    monkeypatch.setattr(
        "invokeai.app.services.video_files.video_files_disk.make_thumbnail",
        lambda *args, **kwargs: broken_thumbnail,
    )

    with pytest.raises(VideoFileSaveException):
        storage.save(source_path=source, video_name=VIDEO_NAME)

    assert _all_files(tmp_path / "videos") == []


def test_save_failure_cleanup_covers_subfolders(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _make_source(tmp_path)

    def broken_dump(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.json.dump", broken_dump)

    with pytest.raises(VideoFileSaveException):
        storage.save(
            source_path=source,
            video_name=VIDEO_NAME,
            video_subfolder="2026/07",
            metadata='{"seed": 1}',
        )

    assert _all_files(tmp_path / "videos") == []


def test_staged_delete_can_be_rolled_back(storage: DiskVideoFileStorage, tmp_path: Path):
    source = _make_source(tmp_path)
    storage.save(source_path=source, video_name=VIDEO_NAME, metadata='{"seed": 1}')
    video_path = storage.get_path(VIDEO_NAME)

    token = storage.stage_delete(VIDEO_NAME)
    assert not video_path.exists()

    storage.rollback_delete(token)
    assert video_path.exists()
    assert storage.get_workflow(VIDEO_NAME) is None


def test_staged_delete_can_be_committed(storage: DiskVideoFileStorage, tmp_path: Path):
    source = _make_source(tmp_path)
    storage.save(source_path=source, video_name=VIDEO_NAME, metadata='{"seed": 1}')

    token = storage.stage_delete(VIDEO_NAME)
    storage.commit_delete(token)

    assert _all_files(tmp_path / "videos") == []


@pytest.mark.parametrize(
    "video_name,video_subfolder",
    [
        ("../outside.mp4", ""),
        (VIDEO_NAME, "../outside"),
    ],
)
def test_invalid_staged_delete_does_not_create_staging_directory(
    storage: DiskVideoFileStorage, tmp_path: Path, video_name: str, video_subfolder: str
) -> None:
    video_path = storage.get_path(VIDEO_NAME)
    video_path.write_bytes(b"video")

    with pytest.raises(ValueError):
        storage.stage_delete(video_name, video_subfolder)

    assert video_path.exists()
    assert not list((tmp_path / "videos").glob(".delete_*"))


def test_start_restores_staged_delete_when_record_still_exists(storage: DiskVideoFileStorage, tmp_path: Path):
    source = _make_source(tmp_path)
    storage.save(source_path=source, video_name=VIDEO_NAME, metadata='{"seed": 1}')
    storage.stage_delete(VIDEO_NAME)
    assert not storage.get_path(VIDEO_NAME).exists()
    invoker = MagicMock()
    invoker.services.video_records.get.return_value = MagicMock()

    DiskVideoFileStorage(tmp_path / "videos").start(invoker)

    assert storage.get_path(VIDEO_NAME).exists()
    assert not list((tmp_path / "videos").glob(".delete_*"))


def test_start_keeps_staged_delete_when_the_record_cannot_be_read(storage: DiskVideoFileStorage, tmp_path: Path):
    """A database it merely could not read must not count as proof the delete committed.

    The recovery decides between purging the staged files and restoring them by asking whether
    the record is still there, so it needs that read to distinguish "gone" from "could not
    look". `VideoRecordStorage.get` used to translate every sqlite3.Error into
    VideoRecordNotFoundException, which made an unreadable database delete the user's video
    files outright. Now the staged copy survives for a later attempt.
    """
    import sqlite3

    source = _make_source(tmp_path)
    storage.save(source_path=source, video_name=VIDEO_NAME, metadata='{"seed": 1}')
    storage.stage_delete(VIDEO_NAME)
    invoker = MagicMock()
    invoker.services.video_records.get.side_effect = sqlite3.OperationalError("database is locked")

    DiskVideoFileStorage(tmp_path / "videos").start(invoker)

    assert list((tmp_path / "videos").glob(".delete_*")), "the staged files were destroyed"


def test_start_purges_staged_delete_when_record_is_gone(storage: DiskVideoFileStorage, tmp_path: Path):
    from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException

    source = _make_source(tmp_path)
    storage.save(source_path=source, video_name=VIDEO_NAME, metadata='{"seed": 1}')
    storage.stage_delete(VIDEO_NAME)
    invoker = MagicMock()
    invoker.services.video_records.get.side_effect = VideoRecordNotFoundException

    DiskVideoFileStorage(tmp_path / "videos").start(invoker)

    assert _all_files(tmp_path / "videos") == []
    assert not list((tmp_path / "videos").glob(".delete_*"))


# --- Embedded metadata -------------------------------------------------------------------------
#
# Metadata, workflow and graph live inside the MP4 as keyed metadata; the JSON sidecar is only
# the fallback when the remux fails, and the read path for videos stored before embedding.


@pytest.fixture
def real_source(tmp_path: Path) -> Path:
    import numpy as np

    from invokeai.app.util.video_encoding import make_mp4_writer

    source = tmp_path / "real.mp4"
    writer = make_mp4_writer(source, fps=8.0)
    try:
        for _ in range(2):
            writer.append_data(np.zeros((16, 16, 3), dtype=np.uint8))
    finally:
        writer.close()
    return source


def _sidecars(storage: DiskVideoFileStorage) -> list[Path]:
    return [p for p in _all_files(storage.get_path(VIDEO_NAME).parent) if p.suffix == ".json"]


@pytest.mark.ffmpeg
def test_save_embeds_metadata_workflow_and_graph_in_the_mp4_and_writes_no_sidecar(
    storage: DiskVideoFileStorage, real_source: Path
):
    from invokeai.app.util.mp4_metadata import read_mp4_tags

    storage.save(
        source_path=real_source,
        video_name=VIDEO_NAME,
        metadata='{"seed": 1}',
        workflow='{"name": "wf"}',
        graph='{"nodes": {}, "edges": []}',
    )

    embedded = read_mp4_tags(storage.get_path(VIDEO_NAME))
    assert {key: value for key, value in embedded.items() if key.startswith("invokeai_")} == {
        "invokeai_metadata": '{"seed": 1}',
        "invokeai_workflow": '{"name": "wf"}',
        "invokeai_graph": '{"nodes": {}, "edges": []}',
    }
    assert storage.get_workflow(VIDEO_NAME) == '{"name": "wf"}'
    assert storage.get_graph(VIDEO_NAME) == '{"nodes": {}, "edges": []}'
    assert _sidecars(storage) == []
    # The thumbnail was taken from the rewritten file, which still decodes.
    assert storage.get_path(VIDEO_NAME, thumbnail=True).exists()


@pytest.mark.ffmpeg
def test_save_without_any_metadata_leaves_the_file_byte_identical(storage: DiskVideoFileStorage, real_source: Path):
    original = real_source.read_bytes()

    storage.save(source_path=real_source, video_name=VIDEO_NAME)

    assert storage.get_path(VIDEO_NAME).read_bytes() == original
    assert _sidecars(storage) == []


@pytest.mark.ffmpeg
def test_save_falls_back_to_a_sidecar_when_embedding_fails(
    storage: DiskVideoFileStorage, real_source: Path, monkeypatch: pytest.MonkeyPatch
):
    from invokeai.app.util.mp4_metadata import Mp4MetadataError

    original = real_source.read_bytes()

    def broken_write(*args, **kwargs):
        raise Mp4MetadataError("ffmpeg exploded")

    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.write_mp4_tags", broken_write)

    storage.save(source_path=real_source, video_name=VIDEO_NAME, workflow='{"name": "wf"}')

    assert storage.get_path(VIDEO_NAME).read_bytes() == original
    assert len(_sidecars(storage)) == 1
    assert storage.get_workflow(VIDEO_NAME) == '{"name": "wf"}'
    assert storage.get_graph(VIDEO_NAME) is None
    # No stray remux temp file survives the failure.
    assert [p.name for p in _all_files(storage.get_path(VIDEO_NAME).parent) if p.name.startswith(".embed_")] == []


@pytest.mark.ffmpeg
def test_legacy_sidecar_is_still_read_for_an_untagged_video(storage: DiskVideoFileStorage, real_source: Path):
    storage.save(source_path=real_source, video_name=VIDEO_NAME)
    sidecar_dir = storage.get_path(VIDEO_NAME).parent / "sidecars"
    sidecar_dir.mkdir(exist_ok=True)
    (sidecar_dir / "abc123.json").write_text(
        '{"invokeai_metadata": null, "invokeai_workflow": "{\\"name\\": \\"old\\"}", "invokeai_graph": null}'
    )

    assert storage.get_workflow(VIDEO_NAME) == '{"name": "old"}'
    assert storage.get_graph(VIDEO_NAME) is None


@pytest.mark.ffmpeg
def test_embedded_tags_win_over_a_stale_sidecar(storage: DiskVideoFileStorage, real_source: Path):
    storage.save(source_path=real_source, video_name=VIDEO_NAME, workflow='{"name": "embedded"}')
    sidecar_dir = storage.get_path(VIDEO_NAME).parent / "sidecars"
    sidecar_dir.mkdir(exist_ok=True)
    (sidecar_dir / "abc123.json").write_text('{"invokeai_workflow": "{\\"name\\": \\"stale\\"}"}')

    assert storage.get_workflow(VIDEO_NAME) == '{"name": "embedded"}'


@pytest.mark.ffmpeg
def test_save_of_an_already_tagged_file_skips_the_rewrite(
    storage: DiskVideoFileStorage, real_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A re-uploaded InvokeAI download carries exactly the tags being saved; a 1 GB rewrite for
    an identical result is wasted I/O."""
    from invokeai.app.util.mp4_metadata import write_mp4_tags

    tags = {"invokeai_metadata": '{"seed": 9}', "invokeai_graph": '{"nodes": {}, "edges": []}'}
    tagged = tmp_path / "tagged.mp4"
    write_mp4_tags(real_source, tagged, tags)
    original = tagged.read_bytes()
    monkeypatch.setattr(
        "invokeai.app.services.video_files.video_files_disk.write_mp4_tags",
        lambda *args, **kwargs: pytest.fail("remux ran for identical tags"),
    )

    storage.save(
        source_path=tagged, video_name=VIDEO_NAME, metadata=tags["invokeai_metadata"], graph=tags["invokeai_graph"]
    )

    assert storage.get_path(VIDEO_NAME).read_bytes() == original
    assert _sidecars(storage) == []


@pytest.mark.ffmpeg
def test_crlf_metadata_is_embedded_not_rejected(storage: DiskVideoFileStorage, real_source: Path):
    """CRLF-formatted JSON from an API client must neither fail the save nor lose the record."""
    from invokeai.app.util.mp4_metadata import read_mp4_tags

    metadata = '{\r\n  "seed": 1\r\n}'

    storage.save(source_path=real_source, video_name=VIDEO_NAME, metadata=metadata)

    assert read_mp4_tags(storage.get_path(VIDEO_NAME), keys=["invokeai_metadata"]) == {"invokeai_metadata": metadata}
    assert _sidecars(storage) == []


@pytest.mark.ffmpeg
def test_a_tag_the_writer_refuses_falls_back_to_a_sidecar_without_leaking(
    storage: DiskVideoFileStorage, real_source: Path
):
    original = real_source.read_bytes()

    storage.save(source_path=real_source, video_name=VIDEO_NAME, metadata="ends in a backslash \\")

    assert storage.get_path(VIDEO_NAME).read_bytes() == original
    assert len(_sidecars(storage)) == 1
    assert [p.name for p in _all_files(storage.get_path(VIDEO_NAME).parent) if p.name.startswith(".embed_")] == []


def test_start_sweeps_remux_temp_files_left_by_a_crash(tmp_path: Path):
    storage = DiskVideoFileStorage(tmp_path / "videos")
    stale = tmp_path / "videos" / ".embed_abc.mp4"
    stale.write_bytes(b"partial")
    stale_peaks = tmp_path / "videos" / "peaks" / "v1" / ".peaks_abc"
    stale_peaks.write_bytes(b"partial")
    stale_copy = tmp_path / "videos" / ".copy_abc.mp4"
    stale_copy.write_bytes(b"partial")
    invoker = MagicMock()

    storage.start(invoker)

    assert not stale.exists()
    assert not stale_peaks.exists()
    assert not stale_copy.exists()


@pytest.mark.ffmpeg
def test_a_file_carrying_a_tag_the_caller_dropped_is_rewritten_without_it(
    storage: DiskVideoFileStorage, real_source: Path, tmp_path: Path
):
    """An upload whose embedded workflow failed validation arrives with metadata and graph only;
    the stored file must not keep serving the rejected workflow through get_workflow."""
    from invokeai.app.util.mp4_metadata import read_mp4_tags, write_mp4_tags

    tagged = tmp_path / "tagged.mp4"
    write_mp4_tags(
        real_source,
        tagged,
        {"invokeai_metadata": '{"seed": 1}', "invokeai_workflow": '{"not": "a workflow"}', "invokeai_graph": "{}"},
    )

    storage.save(source_path=tagged, video_name=VIDEO_NAME, metadata='{"seed": 1}', graph="{}")

    embedded = read_mp4_tags(storage.get_path(VIDEO_NAME))
    assert "invokeai_workflow" not in embedded
    assert embedded["invokeai_metadata"] == '{"seed": 1}'
    assert storage.get_workflow(VIDEO_NAME) is None
    assert storage.get_graph(VIDEO_NAME) == "{}"


@pytest.mark.ffmpeg
def test_a_file_whose_only_tag_was_rejected_is_stored_without_it(
    storage: DiskVideoFileStorage, real_source: Path, tmp_path: Path
):
    """No record to save, but the upload carried an invalid workflow: the stored file must not keep it,
    or get_workflow (and a later copy) would launder the rejected value back into a record."""
    from invokeai.app.util.mp4_metadata import read_mp4_tags, write_mp4_tags

    tagged = tmp_path / "tagged.mp4"
    write_mp4_tags(real_source, tagged, {"invokeai_workflow": '{"not": "a workflow"}'})

    storage.save(source_path=tagged, video_name=VIDEO_NAME)

    assert "invokeai_workflow" not in read_mp4_tags(storage.get_path(VIDEO_NAME))
    assert storage.get_workflow(VIDEO_NAME) is None
    assert _sidecars(storage) == []


def _store_untagged_video(storage: DiskVideoFileStorage) -> None:
    path = storage.get_path(VIDEO_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42 not a real mp4")


def test_unreadable_video_tags_are_not_reported_as_a_missing_file(
    storage: DiskVideoFileStorage, monkeypatch: pytest.MonkeyPatch
):
    """An I/O fault on a file that exists must not read as "file gone": the workflow route answers 404 for that."""
    _store_untagged_video(storage)

    def unreadable(*args, **kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.read_mp4_tags", unreadable)

    with pytest.raises(PermissionError):
        storage.get_workflow(VIDEO_NAME)


def test_video_deleted_before_its_tags_are_read_is_reported_missing(
    storage: DiskVideoFileStorage, monkeypatch: pytest.MonkeyPatch
):
    _store_untagged_video(storage)

    def deleted_after_exists_check(path, *args, **kwargs):
        path.unlink()
        return read_mp4_tags(path, *args, **kwargs)

    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.read_mp4_tags", deleted_after_exists_check)

    with pytest.raises(VideoFileNotFoundException):
        storage.get_graph(VIDEO_NAME)


# ---------------------------------------------------------------------------
# Audio peak tables: computed once from the file's sound, stored beside the video, deleted with it.
# ---------------------------------------------------------------------------


def _store_media(storage: DiskVideoFileStorage, tmp_path: Path, *ffmpeg_args: str) -> Path:
    import subprocess

    import imageio_ffmpeg

    source = tmp_path / "media"
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *ffmpeg_args, "-f", "matroska", str(source)],
        check=True,
        capture_output=True,
    )
    # Stored the way an upload is, without the thumbnail ladder these tests do not need.
    storage.save(source_path=source, video_name=VIDEO_NAME, first_frame=Image.new("RGB", (8, 8)))
    return storage.get_path(VIDEO_NAME)


def _peaks_files(tmp_path: Path) -> list[Path]:
    return [p for p in _all_files(tmp_path / "videos") if p.suffix == ".peaks"]


@pytest.mark.ffmpeg
def test_audio_peaks_follow_the_loudest_channel_from_sample_zero(storage: DiskVideoFileStorage, tmp_path: Path):
    # 44.1 kHz stereo, 1.005 s: silent for 0.5 s, then a 0.9 full-scale tone in the right channel only.
    _store_media(
        storage,
        tmp_path,
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=exprs=0|if(gte(t\\,0.5)\\,0.9*sin(2*PI*440*t)\\,0):s=44100:d=1.005",
        "-c:a",
        "pcm_s16le",
    )

    peaks = storage.get_audio_peaks(VIDEO_NAME)

    assert len(peaks) == 101  # ceil(1.005 s * 100), the last bucket partial
    assert max(peaks[:50]) <= 2
    assert min(peaks[50:]) >= 0.85 * 255
    assert max(peaks) <= 0.95 * 255


@pytest.mark.ffmpeg
def test_audio_peaks_pad_sound_that_starts_after_the_picture(storage: DiskVideoFileStorage, tmp_path: Path):
    # The render pads a late audio start with silence; the table must too, or the waveform sits early.
    _store_media(
        storage,
        tmp_path,
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=16x16:r=8:d=2",
        "-itsoffset",
        "1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:d=1",
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_s16le",
    )

    peaks = storage.get_audio_peaks(VIDEO_NAME)

    assert max(peaks[:95]) <= 2
    assert min(peaks[102:195]) >= 0.1 * 255


@pytest.fixture
def one_decode_slot(monkeypatch: pytest.MonkeyPatch) -> threading.BoundedSemaphore:
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(video_audio_peaks, "_DECODE_SLOTS", slots)
    return slots


def _save_undecodable(storage: DiskVideoFileStorage, tmp_path: Path) -> None:
    storage.save(source_path=_make_source(tmp_path), video_name=VIDEO_NAME, first_frame=Image.new("RGB", (8, 8)))


def test_audio_peaks_turn_a_request_away_at_once_when_every_decoder_is_busy(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_decode_slot
):
    _save_undecodable(storage, tmp_path)
    compute = MagicMock(return_value=b"\x01")
    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", compute)
    one_decode_slot.acquire()

    with pytest.raises(video_audio_peaks.AudioPeaksBusyError):
        storage.get_audio_peaks(VIDEO_NAME)
    compute.assert_not_called()


def test_a_second_request_for_peaks_being_computed_is_turned_away(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _save_undecodable(storage, tmp_path)
    second: list[BaseException] = []

    def compute(video_path: Path, job) -> bytes:
        with pytest.raises(video_audio_peaks.AudioPeaksBusyError) as raised:
            storage.get_audio_peaks(VIDEO_NAME)
        second.append(raised.value)
        return b"\x01"

    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", compute)

    assert storage.get_audio_peaks(VIDEO_NAME) == b"\x01"
    assert len(second) == 1


def test_audio_peaks_written_while_a_request_was_admitted_are_read_not_recomputed(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from contextlib import contextmanager

    from invokeai.app.services.video_files import video_files_disk

    _save_undecodable(storage, tmp_path)
    compute = MagicMock(return_value=b"\x02")
    monkeypatch.setattr(video_files_disk, "compute_audio_peaks", compute)
    real_job = video_files_disk.audio_peaks_job

    @contextmanager
    def job_after_another_request_wrote(video_path: Path):
        peaks_path = tmp_path / "videos" / "peaks" / "v1" / "abc123.peaks"
        peaks_path.parent.mkdir(parents=True, exist_ok=True)
        peaks_path.write_bytes(b"\x01")
        with real_job(video_path) as job:
            yield job

    monkeypatch.setattr(video_files_disk, "audio_peaks_job", job_after_another_request_wrote)

    assert storage.get_audio_peaks(VIDEO_NAME) == b"\x01"
    compute.assert_not_called()


def test_a_failed_read_reports_the_sound_and_frees_its_decoder(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_decode_slot
):
    from invokeai.app.util.video_audio import AudioExtractionError
    from invokeai.app.util.video_ingest import VideoIngestError

    _save_undecodable(storage, tmp_path)

    def unreadable(_path: Path):
        raise VideoIngestError("The uploaded file is not a readable video or audio file")

    monkeypatch.setattr(video_audio_peaks, "probe_media_streams", unreadable)

    for _ in range(2):  # The second is admitted: the first gave its decoder back.
        with pytest.raises(AudioExtractionError, match="could not read abc123.mp4"):
            storage.get_audio_peaks(VIDEO_NAME)


def _store_long_sound(storage: DiskVideoFileStorage, tmp_path: Path) -> Path:
    # Ten seconds of stereo PCM fill the pipe many times over, so an unread decode stays alive and holds the file.
    return _store_media(storage, tmp_path, "-f", "lavfi", "-i", "sine=f=440:r=48000:d=10", "-ac", "2", "-c:a", "flac")


@pytest.mark.ffmpeg
def test_a_decode_past_its_timeout_is_killed_and_frees_its_decoder(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_decode_slot
):
    from invokeai.app.util.video_audio import AudioExtractionError

    _store_long_sound(storage, tmp_path)
    monkeypatch.setattr(video_audio_peaks, "_TIMEOUT_BASE_SECONDS", 0.0)
    monkeypatch.setattr(video_audio_peaks, "_TIMEOUT_PER_AUDIO_SECOND", 0.0)
    procs = []
    real_decode = video_audio_peaks._decode_peaks

    def decode(command, timeout, video_path, job):
        try:
            return real_decode(command, timeout, video_path, job)
        finally:
            procs.append(job.proc)

    monkeypatch.setattr(video_audio_peaks, "_decode_peaks", decode)

    with pytest.raises(AudioExtractionError, match="timed out"):
        storage.get_audio_peaks(VIDEO_NAME)

    assert procs[0].returncode != 0
    assert one_decode_slot.acquire(blocking=False)
    assert _peaks_files(tmp_path) == []


@pytest.mark.ffmpeg
@pytest.mark.parametrize("delete_path", ["single", "batch"])
def test_a_video_deleted_while_its_sound_is_decoded_is_gone_and_leaves_no_peaks(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delete_path: str
):
    import wave

    _store_long_sound(storage, tmp_path)
    real_open = wave.open
    deleted: list[threading.Thread] = []
    jobs: list[video_audio_peaks.AudioPeaksJob] = []

    def open_after_a_delete_starts(file, mode):
        # ffmpeg is running and holds the video open; a delete arrives before anything is read.
        def delete() -> None:
            if delete_path == "single":
                storage.delete(VIDEO_NAME)
            else:
                storage.commit_delete(storage.begin_delete([(VIDEO_NAME, "")]))

        deleter = threading.Thread(target=delete)
        deleter.start()
        deleted.append(deleter)
        job = video_audio_peaks._JOBS[storage.get_path(VIDEO_NAME)]
        jobs.append(job)
        assert job.proc is not None and job.proc.poll() is None
        for _ in range(500):
            if job.cancelled:
                break
            time.sleep(0.01)
        return real_open(file, mode)

    monkeypatch.setattr(video_audio_peaks.wave, "open", open_after_a_delete_starts)

    with pytest.raises(video_audio_peaks.AudioPeaksBusyError):  # The delete could still roll back.
        storage.get_audio_peaks(VIDEO_NAME)
    deleted[0].join(timeout=30)

    assert not deleted[0].is_alive()
    assert jobs[0].proc.returncode != 0  # Killed by the delete, not read to its end.
    assert _all_files(tmp_path / "videos") == []
    assert not list((tmp_path / "videos").glob(".delete_*"))
    with pytest.raises(VideoFileNotFoundException):  # The client's retry.
        storage.get_audio_peaks(VIDEO_NAME)


def test_a_request_during_a_delete_that_rolls_back_is_busy_and_its_retry_gets_the_table(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _save_undecodable(storage, tmp_path)
    deleters: list[threading.Thread] = []

    def compute(video_path: Path, job) -> bytes:
        if deleters:
            return b"\x01"
        # As videos_default.delete when the record delete fails: stage, then roll back.
        deleter = threading.Thread(target=lambda: storage.rollback_delete(storage.stage_delete(VIDEO_NAME)))
        deleters.append(deleter)
        deleter.start()
        for _ in range(500):
            if job.cancelled:
                break
            time.sleep(0.01)
        raise video_audio_peaks.AudioPeaksCancelledError(video_path.name)

    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", compute)

    with pytest.raises(video_audio_peaks.AudioPeaksBusyError):
        storage.get_audio_peaks(VIDEO_NAME)
    deleters[0].join(timeout=30)

    assert storage.get_audio_peaks(VIDEO_NAME) == b"\x01"


@pytest.mark.parametrize("stuck_in", ["compute", "write"])
def test_a_delete_stops_waiting_for_a_stuck_computation_and_its_table_is_not_kept(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stuck_in: str
):
    _save_undecodable(storage, tmp_path)
    monkeypatch.setattr(video_audio_peaks, "_CANCEL_WAIT_SECONDS", 0.01)
    # Deleting from inside the job: the delete gives up waiting for it, as for one stuck in I/O.
    if stuck_in == "compute":

        def compute(video_path: Path, job) -> bytes:
            storage.delete(VIDEO_NAME)
            return b"\x01"

        monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", compute)
    else:
        monkeypatch.setattr(
            "invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", MagicMock(return_value=b"\x01")
        )
        real_write = DiskVideoFileStorage._DiskVideoFileStorage__write_peaks

        def write(peaks_path: Path, peaks: bytes) -> None:
            storage.delete(VIDEO_NAME)
            real_write(peaks_path, peaks)

        monkeypatch.setattr(DiskVideoFileStorage, "_DiskVideoFileStorage__write_peaks", staticmethod(write))

    with pytest.raises(video_audio_peaks.AudioPeaksBusyError):
        storage.get_audio_peaks(VIDEO_NAME)

    assert _all_files(tmp_path / "videos") == []
    assert video_audio_peaks._JOBS == {} and not video_audio_peaks._PAUSED


@pytest.mark.ffmpeg
def test_audio_peaks_of_a_silent_video_are_empty(storage: DiskVideoFileStorage, tmp_path: Path):
    _store_media(storage, tmp_path, "-f", "lavfi", "-i", "color=c=black:s=16x16:r=8:d=0.5", "-c:v", "ffv1")

    assert storage.get_audio_peaks(VIDEO_NAME) == b""
    # A soundless answer is stored too, so the probe is not repeated.
    assert [p.read_bytes() for p in _peaks_files(tmp_path)] == [b""]


def test_audio_peaks_are_computed_once_and_then_read_back(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _save_undecodable(storage, tmp_path)
    compute = MagicMock(return_value=b"\x00\x7f\xff")
    monkeypatch.setattr("invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", compute)

    assert storage.get_audio_peaks(VIDEO_NAME) == b"\x00\x7f\xff"
    assert storage.get_audio_peaks(VIDEO_NAME) == b"\x00\x7f\xff"

    compute.assert_called_once_with(storage.get_path(VIDEO_NAME), ANY)
    assert len(_peaks_files(tmp_path)) == 1
    assert not [p for p in _all_files(tmp_path / "videos") if p.name.startswith(".peaks_")]


def test_audio_peaks_another_writer_put_in_place_first_count_as_written(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from invokeai.app.services.video_files import video_files_disk

    _save_undecodable(storage, tmp_path)
    monkeypatch.setattr(video_files_disk, "compute_audio_peaks", MagicMock(return_value=b"\x01"))

    def replace_onto_an_open_table(source, target):
        # Windows: the target exists and a reader holds it open.
        Path(target).write_bytes(b"\x01")
        raise PermissionError(32, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(video_files_disk.os, "replace", replace_onto_an_open_table)

    assert storage.get_audio_peaks(VIDEO_NAME) == b"\x01"
    assert not [p for p in _all_files(tmp_path / "videos") if p.name.startswith(".peaks_")]
    assert "Could not store" not in caplog.text


def test_audio_peaks_are_returned_when_only_storing_them_fails(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from invokeai.app.services.video_files import video_files_disk

    _save_undecodable(storage, tmp_path)
    monkeypatch.setattr(video_files_disk, "compute_audio_peaks", MagicMock(return_value=b"\x01"))

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(video_files_disk.tempfile, "mkstemp", disk_full)

    assert storage.get_audio_peaks(VIDEO_NAME) == b"\x01"
    assert _peaks_files(tmp_path) == []


def test_audio_peaks_of_a_missing_video_file_read_as_not_found(storage: DiskVideoFileStorage):
    with pytest.raises(VideoFileNotFoundException):
        storage.get_audio_peaks(VIDEO_NAME)
    assert _all_files(storage.get_path(VIDEO_NAME).parent) == []


@pytest.mark.parametrize("delete_path", ["single", "batch"])
def test_deleting_a_video_removes_its_audio_peaks(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delete_path: str
):
    _save_undecodable(storage, tmp_path)
    monkeypatch.setattr(
        "invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", MagicMock(return_value=b"\x01")
    )
    storage.get_audio_peaks(VIDEO_NAME)
    assert _peaks_files(tmp_path)

    if delete_path == "single":
        storage.delete(VIDEO_NAME)
    else:  # Bulk deletes and board deletion journal then purge.
        storage.commit_delete(storage.begin_delete([(VIDEO_NAME, "")]))

    assert _all_files(tmp_path / "videos") == []


def test_a_staged_delete_restores_the_audio_peaks(
    storage: DiskVideoFileStorage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _save_undecodable(storage, tmp_path)
    monkeypatch.setattr(
        "invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", MagicMock(return_value=b"\x01")
    )
    storage.get_audio_peaks(VIDEO_NAME)

    storage.rollback_delete(storage.stage_delete(VIDEO_NAME))

    assert [p.read_bytes() for p in _peaks_files(tmp_path)] == [b"\x01"]


@pytest.mark.parametrize("journal", ["staged", "pending"])
@pytest.mark.parametrize("record_survives", [True, False])
def test_crash_recovery_treats_the_audio_peaks_like_the_video(
    storage: DiskVideoFileStorage,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal: str,
    record_survives: bool,
):
    from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException

    _save_undecodable(storage, tmp_path)
    monkeypatch.setattr(
        "invokeai.app.services.video_files.video_files_disk.compute_audio_peaks", MagicMock(return_value=b"\x01")
    )
    storage.get_audio_peaks(VIDEO_NAME)
    if journal == "staged":  # Single delete: files moved into the journal, then the crash.
        storage.stage_delete(VIDEO_NAME)
    else:  # Bulk delete: journal written, then the crash before the purge.
        storage.begin_delete([(VIDEO_NAME, "")])
    invoker = MagicMock()
    if not record_survives:
        invoker.services.video_records.get.side_effect = VideoRecordNotFoundException

    DiskVideoFileStorage(tmp_path / "videos").start(invoker)

    assert [p.read_bytes() for p in _peaks_files(tmp_path)] == ([b"\x01"] if record_survives else [])
    assert storage.get_path(VIDEO_NAME).exists() == record_survives
    assert not list((tmp_path / "videos").glob(".delete_*"))
