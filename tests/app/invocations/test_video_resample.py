"""VideoResampleInvocation: frame-rate conversion that keeps duration (repeats/drops frames)."""

import shutil
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock

import imageio.v2 as iio2
import numpy as np
import pytest
from pydantic import ValidationError

from invokeai.app.invocations.fields import VideoField
from invokeai.app.invocations.video_resample import VideoResampleInvocation
from invokeai.app.util.h264_splice import read_h264_layout
from invokeai.app.util.mp4_metadata import read_mp4_movie_duration, read_mp4_tags, write_mp4_tags
from invokeai.app.util.video_audio import extract_audio_pcm, mux_audio_into_video
from invokeai.app.util.video_encoding import make_mp4_writer, write_stereo_wav

NTSC_30 = 30000 / 1001
# Distinct flat grey per frame, far enough apart to survive lossy encoding.
STEP = 10


def _write_source(path: Path, n: int, fps: float) -> None:
    writer = make_mp4_writer(path, fps)
    for i in range(n):
        writer.append_data(np.full((32, 32, 3), i * STEP, dtype=np.uint8))
    writer.close()


def _frame_ids(path: Path) -> list[int]:
    reader = iio2.get_reader(str(path), format="FFMPEG")
    try:
        return [round(float(np.asarray(f).mean()) / STEP) for f in reader]
    finally:
        reader.close()


def _rate(path: Path) -> Fraction:
    """The stored frame rate: the track's clock over its (constant) frame duration."""
    layout = read_h264_layout(path)
    assert layout is not None and layout.frame_duration is not None
    return Fraction(layout.time_scale, layout.frame_duration)


def _resample(
    tmp_path: Path, source: Path, fps: float, is_intermediate: bool = False
) -> tuple[Path, MagicMock, object]:
    saved = tmp_path / "saved.mp4"
    context = MagicMock()
    context.videos.get_path.return_value = source
    context.util.is_canceled.return_value = False

    def _save(source_path: Path, duration: float, fps: float, **_: object) -> MagicMock:
        shutil.copyfile(source_path, saved)
        return MagicMock(video_name="saved.mp4", width=32, height=32, duration=duration, fps=fps)

    context.videos.save.side_effect = _save
    node = VideoResampleInvocation(video=VideoField(video_name="source.mp4"), fps=fps, is_intermediate=is_intermediate)
    output = node.invoke(context)
    return saved, context, output


@pytest.mark.ffmpeg
def test_wan_16fps_clip_resampled_to_ntsc_keeps_motion_speed(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _write_source(source, 17, 16.0)
    saved, context, output = _resample(tmp_path, source, NTSC_30)

    # 17 frames at 16 fps = 1.0625 s; at 30000/1001 that is 31.84 frames -> 32.
    # Output frame j shows input floor(j * 16 * 1001 / 30000 + 0.5) = nearest of j * 0.53387.
    expected = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14]
    expected += [15, 15, 16, 16]
    assert _frame_ids(saved) == expected
    assert output.num_frames == 32
    assert _rate(saved) == Fraction(30000, 1001)
    assert context.videos.save.call_args.kwargs["duration"] == pytest.approx(32 / NTSC_30)
    assert abs(32 / NTSC_30 - 17 / 16) <= 0.5 / NTSC_30


@pytest.mark.ffmpeg
def test_downsample_drops_frames_keeping_duration(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _write_source(source, 20, 30.0)
    saved, _, output = _resample(tmp_path, source, 12.0)

    # 20 frames at 30 fps = 2/3 s = 8 frames at 12 fps; frame j shows input round(j * 2.5) half up.
    assert _frame_ids(saved) == [0, 3, 5, 8, 10, 13, 15, 18]
    assert output.num_frames == 8
    assert _rate(saved) == 12


@pytest.mark.ffmpeg
def test_two_decimal_rate_resampled_to_its_exact_rate_keeps_every_frame(tmp_path: Path) -> None:
    """Probed rates come rounded (29.97); resampling to 30000/1001 must not shift frames by one."""
    source = tmp_path / "source.mp4"
    _write_source(source, 20, NTSC_30)
    saved, _, _ = _resample(tmp_path, source, 29.97 + 1e-6)

    assert _frame_ids(saved) == list(range(20))


@pytest.mark.ffmpeg
def test_video_already_at_the_rate_is_saved_as_a_copy(tmp_path: Path) -> None:
    """The node's board and metadata apply to what it saves, so an unchanged video is saved too."""
    source, tagged = tmp_path / "source.mp4", tmp_path / "tagged.mp4"
    _write_source(source, 8, 16.0)
    write_mp4_tags(source, tagged, {"invokeai_metadata": "the source's"})
    assert read_mp4_tags(tagged)
    saved, context, output = _resample(tmp_path, tagged, 16.0)

    context.videos.save.assert_called_once()
    assert output.video.video_name == "saved.mp4"
    assert output.num_frames == 8
    assert _frame_ids(saved) == list(range(8))
    assert _rate(saved) == 16
    assert "invokeai_metadata" not in read_mp4_tags(saved)


@pytest.mark.ffmpeg
def test_intermediate_video_already_at_the_rate_is_returned_as_is(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    _write_source(source, 8, 16.0)
    _, context, output = _resample(tmp_path, source, 16.0, is_intermediate=True)

    assert output.video.video_name == "source.mp4"
    assert output.num_frames == 8
    context.videos.save.assert_not_called()


@pytest.mark.ffmpeg
def test_sound_outlasting_a_video_already_at_the_rate_is_trimmed(tmp_path: Path) -> None:
    wav, picture, source = tmp_path / "tone.wav", tmp_path / "picture.mp4", tmp_path / "source.mp4"
    write_stereo_wav(wav, np.full((2, 96000), 0.25, dtype=np.float32), 48000)  # 2 s of sound
    _write_source(picture, 8, 16.0)  # 0.5 s of picture
    mux_audio_into_video(picture, wav, source)
    movie_duration = read_mp4_movie_duration(source)
    assert movie_duration is not None and movie_duration > 1.9
    saved, context, _ = _resample(tmp_path, source, 16.0)

    assert _frame_ids(saved) == list(range(8))
    assert context.videos.save.call_args.kwargs["duration"] == 0.5
    assert read_mp4_movie_duration(saved) == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("fps", [0, -16.0])
def test_non_positive_rate_is_refused(fps: float) -> None:
    with pytest.raises(ValidationError):
        VideoResampleInvocation(video=VideoField(video_name="source.mp4"), fps=fps)


@pytest.mark.ffmpeg
def test_soundtrack_is_carried_at_the_output_length(tmp_path: Path) -> None:
    rate = 48000
    wav = tmp_path / "tone.wav"
    write_stereo_wav(wav, np.full((2, rate), 0.25, dtype=np.float32), rate)  # 1 s, as long as the video
    source = tmp_path / "source.mp4"
    writer = make_mp4_writer(source, 16.0, audio_path=wav)
    for i in range(16):
        writer.append_data(np.full((32, 32, 3), i * STEP, dtype=np.uint8))
    writer.close()

    saved, _, output = _resample(tmp_path, source, 24.0)

    assert output.num_frames == 24
    extracted = extract_audio_pcm(saved)
    assert extracted is not None
    pcm, out_rate = extracted
    # AAC adds a frame or so of padding; a dropped or retimed track would be absent or off by far more.
    assert abs(pcm.shape[1] / out_rate - 1.0) < 0.05
