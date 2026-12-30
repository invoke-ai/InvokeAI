"""SequenceRenderInvocation end to end with the bundled ffmpeg: output shape, sound, cancellation, cleanup."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import psutil
import pytest
from pydantic import TypeAdapter

from invokeai.app.invocations import sequence_render
from invokeai.app.invocations.sequence_render import SequenceRenderInvocation
from invokeai.app.services.events.events_common import InvocationProgressEvent
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.util import sequence_render_graph
from invokeai.app.util.h264_splice import probes_as
from invokeai.app.util.mp4_metadata import MAX_TAG_BYTES
from invokeai.app.util.video_audio import _ffmpeg_exe, extract_audio_pcm, run_ffmpeg_process
from invokeai.app.util.video_ingest import MediaProbe, VideoIngestError, probe_media_streams
from invokeai.app.util.video_thumbnails import decoder_frame_count, probe_video

T = 720_000


def _make_clip(
    path: Path, size: str, rate: int, freq: int, seconds: float = 2, audio_offset: float = 0, picture: bool = True
) -> Path:
    """A ``testsrc`` picture with a sine tone; ``audio_offset`` starts the sound that late in the file."""
    video = [*("-f", "lavfi", "-i", f"testsrc=s={size}:r={rate}:d={seconds}")] if picture else []
    subprocess.run(
        [
            *(_ffmpeg_exe(), "-y", "-loglevel", "error", *video),
            *("-itsoffset", str(audio_offset), "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}"),
            *(("-c:v", "libx264", "-pix_fmt", "yuv420p") if picture else ()),
            *("-c:a", "aac", str(path)),
        ],
        check=True,
    )
    return path


class _Videos:
    def __init__(self, paths: dict[str, Path], keep: Path) -> None:
        self.paths, self.keep, self.saved = paths, keep, []
        self.opened: list[str] = []

    def get_path(self, name: str) -> Path:
        self.opened.append(name)
        return self.paths[name]

    def save(self, source_path: Path, **kwargs: Any) -> SimpleNamespace:
        shutil.copy(source_path, self.keep)
        self.saved.append(kwargs)
        return SimpleNamespace(video_name="rendered", **{k: kwargs[k] for k in ("width", "height", "duration", "fps")})


class _Util:
    def __init__(self, is_canceled: Callable[[], bool]) -> None:
        self.is_canceled = is_canceled
        self.progress: list[float] = []

    def signal_progress(self, message: str, percentage: float | None = None, **_: Any) -> None:
        if percentage is not None:
            self.progress.append(percentage)


def _context(paths: dict[str, Path], keep: Path, is_canceled: Callable[[], bool] = lambda: False) -> Any:
    return SimpleNamespace(videos=_Videos(paths, keep), util=_Util(is_canceled))


_TRACK = {"locked": False, "off": False, "solo": False}


def _clip(clip_id: str, track: str, start: int, video: str, stream: str, src_in: int, src_out: int) -> dict[str, Any]:
    return {
        "id": clip_id,
        "trackId": track,
        "start": start,
        "linkId": None,
        "source": {"videoName": video, "stream": stream, "in": src_in, "out": src_out},
    }


def _doc(clips: list[dict[str, Any]], v1_off: bool = False) -> dict[str, Any]:
    return {
        **_sequence(),
        "clips": clips,
        "transitions": [],
        "tracks": [
            {"id": "v1", "kind": "video", "name": "V1", **_TRACK, "off": v1_off},
            {"id": "a1", "kind": "audio", "name": "A1", **_TRACK},
        ],
    }


def _render(sources: dict[str, Path], doc: dict[str, Any], out: Path) -> tuple[np.ndarray, int]:
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="preview").invoke(_context(sources, out))
    return extract_audio_pcm(out) or (np.zeros((2, 0)), 1)


def _sequence(a_out: int = 3 * T // 2) -> dict[str, Any]:
    """A (0..1.5s) dissolves into B (1.0..2.5s) on V1; their sound is linked on A1."""
    track = _TRACK
    clips = [
        ("A", "v1", 0, "a", "video", a_out, "la"),
        ("B", "v1", T, "b", "video", 3 * T // 2, "lb"),
        ("Aa", "a1", 0, "a", "audio", a_out, "la"),
        ("Ba", "a1", T, "b", "audio", 3 * T // 2, "lb"),
    ]
    return {
        "schemaVersion": 1,
        "id": "seq-1",
        "format": {"fps": {"num": 24, "den": 1}, "width": 320, "height": 180, "setById": "A"},
        "tracks": [
            {"id": "v1", "kind": "video", "name": "V1", **track},
            {"id": "a1", "kind": "audio", "name": "A1", **track},
        ],
        "clips": [
            {
                "id": i,
                "trackId": tr,
                "start": s,
                "linkId": link,
                "source": {"videoName": v, "stream": st, "in": 0, "out": o},
            }
            for i, tr, s, v, st, o, link in clips
        ],
        "transitions": [
            {"id": "t", "type": "dissolve", "fromClipId": "A", "toClipId": "B", "duration": T // 2, "regionId": None}
        ],
        "regions": [],
        "inOut": None,
    }


def _dominant_freq(pcm: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(pcm[0]))
    return float(np.fft.rfftfreq(pcm.shape[1], 1 / rate)[int(np.argmax(spectrum))])


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("sources")
    return {
        "a": _make_clip(root / "a.mp4", "320x240", 24, 440),
        "b": _make_clip(root / "b.mp4", "256x256", 30, 880),
        "late": _make_clip(root / "late.mp4", "320x240", 24, 440, audio_offset=0.5),
        "sound": _make_clip(root / "sound.mp4", "", 0, 440, picture=False),
    }


@pytest.mark.ffmpeg
def test_renders_a_dissolve_with_its_sound(sources: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"
    context = _context(sources, out)
    result = SequenceRenderInvocation(id="r", sequence=json.dumps(_sequence()), mode="high_quality").invoke(context)

    assert (result.width, result.height, result.fps) == (320, 180, 24)
    width, height, duration, fps = probe_video(out)
    assert (width, height, fps) == (320, 180, 24)
    assert abs(duration - 2.5) < 0.05
    assert decoder_frame_count(out) == 60
    assert probe_media_streams(out).has_audio
    pcm, rate = extract_audio_pcm(out) or (np.zeros((2, 0)), 1)
    assert abs(pcm.shape[1] / rate - 2.5) < 0.05
    assert abs(_dominant_freq(pcm[:, : int(0.9 * rate)], rate) - 440) < 10
    assert abs(_dominant_freq(pcm[:, int(1.6 * rate) : int(2.4 * rate)], rate) - 880) < 10

    saved = context.videos.saved[0]
    record = saved["metadata"].root["sequence_render"]
    assert record["sequence_id"] == "seq-1" and record["range"] is None and record["mode"] == "high_quality"
    assert record["sequence"] == _sequence()
    assert context.util.progress[-1] > 0.95


@pytest.mark.ffmpeg
def test_preview_of_a_range_is_half_size_and_range_long(sources: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"
    invocation = SequenceRenderInvocation(
        id="r", sequence=json.dumps(_sequence()), range_start=T // 2, range_end=2 * T, mode="preview"
    )
    invocation.invoke(_context(sources, out))
    width, height, duration, _ = probe_video(out)
    assert (width, height) == (160, 90)
    assert abs(duration - 1.5) < 0.05


@pytest.mark.ffmpeg
def test_cancel_kills_ffmpeg_and_removes_temp_files(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "tmp"
    work.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(work))

    def ffmpeg_children() -> list[psutil.Process]:
        return [p for p in psutil.Process().children(recursive=True) if "ffmpeg" in p.name()]

    seen_running: list[bool] = []

    def is_canceled() -> bool:
        if ffmpeg_children():
            seen_running.append(True)
        return bool(seen_running)

    # A clip reaching far past its 2 s source holds its last frame: minutes of output, so ffmpeg is still busy.
    doc = _sequence(a_out=600 * T)
    doc["clips"] = [c for c in doc["clips"] if c["id"] in ("A", "Aa")]
    doc["transitions"] = []
    with pytest.raises(CanceledException):
        SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(
            _context(sources, tmp_path / "out.mp4", is_canceled)
        )
    assert seen_running
    assert ffmpeg_children() == []
    assert list(work.iterdir()) == []
    assert not (tmp_path / "out.mp4").exists()


def test_range_needs_both_ends(tmp_path: Path) -> None:
    invocation = SequenceRenderInvocation(id="r", sequence=json.dumps(_sequence()), range_start=0)
    with pytest.raises(ValueError, match="both"):
        invocation.invoke(_context({}, tmp_path / "out.mp4"))


def _loud(pcm: np.ndarray, rate: int) -> tuple[float, float]:
    """First and last second of the left channel above a quiet floor."""
    loud = np.flatnonzero(np.abs(pcm[0]) > 0.01)
    return loud[0] / rate, loud[-1] / rate


@pytest.mark.ffmpeg
def test_head_trimmed_clip_sounds_at_its_start_whatever_the_clip_order(
    sources: dict[str, Path], tmp_path: Path
) -> None:
    # B's source 0.5..1.5 s plays at 1..2 s and is listed before A (0..1 s); amix must not follow list order.
    doc = _doc([_clip("Ba", "a1", T, "b", "audio", T // 2, 3 * T // 2), _clip("Aa", "a1", 0, "a", "audio", 0, T)])
    doc["clips"].append(_clip("V", "v1", 0, "a", "video", 0, 2 * T))
    pcm, rate = _render(sources, doc, tmp_path / "out.mp4")
    assert abs(pcm.shape[1] / rate - 2.0) < 0.03
    assert abs(_dominant_freq(pcm[:, int(0.1 * rate) : int(0.9 * rate)], rate) - 440) < 10
    tail = pcm[:, int(1.0 * rate) :]
    assert abs(_dominant_freq(tail, rate) - 880) < 10
    start, end = _loud(tail, rate)
    assert start < 0.02 and end > 0.97  # the 880 Hz tone fills 1..2 s


@pytest.mark.ffmpeg
def test_source_whose_sound_starts_late_keeps_its_offset(sources: dict[str, Path], tmp_path: Path) -> None:
    doc = _doc([_clip("V", "v1", 0, "late", "video", 0, 2 * T), _clip("A", "a1", 0, "late", "audio", 0, 2 * T)])
    pcm, rate = _render(sources, doc, tmp_path / "out.mp4")
    assert abs(_loud(pcm, rate)[0] - 0.5) < 0.03


@pytest.mark.ffmpeg
def test_clip_starting_past_its_source_end_is_refused(sources: dict[str, Path], tmp_path: Path) -> None:
    doc = _doc([_clip("V", "v1", 0, "a", "video", 5 * T, 6 * T)])
    with pytest.raises(ValueError, match="past the end of a"):
        _render(sources, doc, tmp_path / "out.mp4")


@pytest.mark.ffmpeg
def test_hidden_track_clip_without_picture_does_not_stop_the_render(sources: dict[str, Path], tmp_path: Path) -> None:
    doc = _doc([_clip("V", "v1", 0, "sound", "video", 0, T), _clip("A", "a1", 0, "a", "audio", 0, T)], v1_off=True)
    context = _context(sources, tmp_path / "out.mp4")
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc)).invoke(context)
    assert context.videos.opened == ["a"]


@pytest.mark.ffmpeg
def test_ffmpeg_error_does_not_reveal_server_paths(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_ffmpeg(args: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args, 1, b"", " ".join(args).encode())

    monkeypatch.setattr(sequence_render, "run_ffmpeg_process", failing_ffmpeg)
    with pytest.raises(RuntimeError) as error:
        _render(sources, _sequence(), tmp_path / "out.mp4")
    message = str(error.value)
    assert "-i a " in message and "segment0.txt" in message and "segment0.mp4" in message
    assert str(sources["a"]) not in message and tempfile.gettempdir() not in message


def test_cancel_is_checked_before_each_source_is_opened(tmp_path: Path) -> None:
    context = _context({}, tmp_path / "out.mp4", lambda: True)
    with pytest.raises(CanceledException):
        SequenceRenderInvocation(id="r", sequence=json.dumps(_sequence())).invoke(context)
    assert context.videos.opened == []


def test_sequence_too_large_for_its_metadata_tag_is_refused(tmp_path: Path) -> None:
    # Under the input's character cap, but three UTF-8 bytes a character is past the tag's byte cap.
    doc = {**_sequence(), "notes": "\u20ac" * (MAX_TAG_BYTES // 3 + 1)}
    with pytest.raises(ValueError, match="too large"):
        SequenceRenderInvocation(id="r", sequence=json.dumps(doc, ensure_ascii=False)).invoke(
            _context({}, tmp_path / "out.mp4")
        )


def _frames(path: Path, size: tuple[int, int] = (320, 180)) -> np.ndarray:
    raw = subprocess.run(
        [_ffmpeg_exe(), "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3).astype(np.int16)


@pytest.mark.ffmpeg
def test_segmented_render_matches_a_single_pass(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dissolve on V2, a V1 overlay covering part of it and sound: cut where clips come into view, joined exactly."""
    doc = _doc(
        [
            _clip("A", "v2", 0, "a", "video", 0, 2 * T),
            _clip("B", "v2", 3 * T // 2, "b", "video", 0, 2 * T),
            _clip("C", "v2", 4 * T, "a", "video", 0, T),
            _clip("D", "v1", 7 * T // 4, "b", "video", 0, 3 * T // 2),
            _clip("Aa", "a1", 0, "a", "audio", 0, 2 * T),
        ]
    )
    doc["tracks"].insert(1, {"id": "v2", "kind": "video", "name": "V2", **_TRACK})
    doc["transitions"] = [
        {"id": "t", "type": "dissolve", "fromClipId": "A", "toClipId": "B", "duration": T // 2, "regionId": None}
    ]
    plans: list[sequence_render_graph.RenderPlan] = []
    build = sequence_render_graph.build_render_plan
    monkeypatch.setattr(sequence_render, "build_render_plan", lambda *a: plans.append(build(*a)) or plans[-1])

    def render(max_clips: int, out: Path) -> np.ndarray:
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", max_clips)
        SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(_context(sources, out))
        return _frames(out)

    single = render(100, tmp_path / "single.mp4")
    segmented = render(1, tmp_path / "segmented.mp4")
    assert len(plans[0].segments) == 1
    # Cuts at 1.5 (dissolve starts), 1.75 (D covers the dissolve: a cut inside it, as no other will do), 3.25 (D
    # ends) and 4.0 s (C starts); B alone runs on into the gap before C, so 3.5 s is no cut.
    assert [first for first, _ in plans[1].segments] == [0, 36, 42, 78, 96]

    out = tmp_path / "segmented.mp4"
    width, height, duration, fps = probe_video(out)
    assert (width, height, fps) == (320, 180, 24) and abs(duration - 5) < 0.05
    assert decoder_frame_count(out) == 120 and len(segmented) == len(single) == 120
    # Every frame, the ones either side of each cut included, matches the single pass up to encoding noise.
    difference = np.abs(segmented - single).mean(axis=(1, 2, 3))
    assert difference.max() < 3, difference.round(2).tolist()
    pcm, rate = extract_audio_pcm(out) or (np.zeros((2, 0)), 1)
    assert abs(pcm.shape[1] / rate - 5) < 0.05
    assert abs(_loud(pcm, rate)[1] - 2.0) < 0.03  # A's sound ends with A, across four video cuts


def _one_frame_clip_first() -> dict[str, Any]:
    """A one-frame clip, then a long one: with one clip a segment, frame 1 is a cut."""
    frame = T // 24
    return _doc([_clip("b", "v1", 0, "b", "video", 0, frame), _clip("c", "v1", frame, "b", "video", 0, 2 * T - frame)])


@pytest.mark.ffmpeg
def test_join_of_short_segments_keeps_one_even_timeline(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 1)
    out = tmp_path / "out.mp4"
    _render(sources, _one_frame_clip_first(), out)
    assert probes_as(out, 24, 48) and decoder_frame_count(out) == 48


@pytest.mark.ffmpeg
def test_a_squeezed_join_is_refused(sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Allowing a one-frame segment gives it a shorter reorder delay than the rest: the join squeezes it.
    monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 1)
    monkeypatch.setattr(sequence_render_graph, "MIN_ENCODED_FRAMES", 1)
    with pytest.raises(RuntimeError, match="even timeline"):
        _render(sources, _one_frame_clip_first(), tmp_path / "out.mp4")


def _render_range(sources: dict[str, Path], doc: dict[str, Any], out: Path, start: int, end: int) -> np.ndarray:
    SequenceRenderInvocation(
        id="r", sequence=json.dumps(doc), range_start=start, range_end=end, mode="high_quality"
    ).invoke(_context(sources, out))
    return _frames(out)


@pytest.mark.ffmpeg
def test_segment_after_the_source_end_holds_its_last_frame(sources: dict[str, Path], tmp_path: Path) -> None:
    # V's 2 s source runs out at 2 s; a render from 3 s starts there with nothing to seek to.
    doc = _doc([_clip("V", "v1", 0, "a", "video", 0, 4 * T)])
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(
        _context(sources, tmp_path / "single.mp4")
    )
    single = _frames(tmp_path / "single.mp4")
    late = _render_range(sources, doc, tmp_path / "late.mp4", 3 * T, 4 * T)
    assert np.abs(late - single[72:]).mean() < 3  # V's held last frame
    assert np.abs(late[-1] - single[47]).mean() < 3


@pytest.mark.ffmpeg
def test_segmented_sound_matches_a_single_pass(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gain, a fade across a cut, a head-trimmed clip, a dissolve's crossfade and late source sound."""
    doc = _doc(
        [
            _clip("A", "v1", 0, "a", "video", T // 4, 7 * T // 4),
            _clip("B", "v1", T, "b", "video", T // 2, 2 * T),
            {**_clip("Aa", "a1", 0, "a", "audio", T // 4, 7 * T // 4), "gainDb": -6, "fadeOut": 19 * T // 24},
            _clip("Ba", "a1", T, "b", "audio", T // 2, 2 * T),
            _clip("L", "a2", 5 * T // 2, "late", "audio", 0, 2 * T),
        ]
    )
    for a, b in (("A", "Aa"), ("B", "Ba")):
        for clip in doc["clips"]:
            if clip["id"] in (a, b):
                clip["linkId"] = a
    doc["tracks"].append({"id": "a2", "kind": "audio", "name": "A2", **_TRACK})
    doc["transitions"] = [
        {"id": "t", "type": "dissolve", "fromClipId": "A", "toClipId": "B", "duration": T // 2, "regionId": None}
    ]
    plans: list[sequence_render_graph.RenderPlan] = []
    build = sequence_render_graph.build_render_plan
    monkeypatch.setattr(sequence_render, "build_render_plan", lambda *a: plans.append(build(*a)) or plans[-1])
    sounds = []
    for bound in (100, 1):
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", bound)
        sounds.append(_render(sources, doc, tmp_path / f"out{bound}.mp4")[0])
    assert len(plans[0].sound_segments) == 1 and len(plans[1].sound_segments) >= 4
    single, segmented = sounds
    assert single.shape == segmented.shape
    # Equal up to AAC: a seek decodes the source's first frame without its predecessor (~2e-4 at a cut) and
    # the final encoder carries that a little way. A sound one sample out of place would differ by ~1.4e-2.
    assert np.abs(single - segmented).max() < 5e-3
    # L's source sound starts 0.5 s in, and L starts at 2.5 s.
    assert abs(_loud(segmented[:, int(2.5 * 48000) + 480 :], 48000)[0] + 0.01 - 0.5) < 0.03


def _ffmpeg(*args: str) -> None:
    subprocess.run([_ffmpeg_exe(), "-y", "-loglevel", "error", *args], check=True)


@pytest.mark.ffmpeg
def test_sound_segments_join_sample_for_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """At 30000/1001 a frame is 1601.6 samples: cuts off whole samples must still join exactly.

    The source is a mono PCM sine, so every rendered sample is known: it must be at full level in both
    channels, and each clip's sample k from its start is source sample ``in`` + k.
    """
    source = tmp_path / "sine.mov"
    _ffmpeg(
        *("-f", "lavfi", "-i", "testsrc=s=64x64:r=30:d=10"),
        *("-f", "lavfi", "-i", "sine=frequency=1000:duration=10:sample_rate=48000"),
        *("-c:v", "libx264", "-c:a", "pcm_f32le", str(source)),
    )
    frame = 24_024
    x = {**_clip("X", "a1", 7 * frame, "s", "audio", 37 * frame, 237 * frame), "gainDb": -6}
    x |= {"fadeIn": 20 * frame, "fadeOut": 60 * frame}
    # Short clips on a second track start and end off 5-frame multiples, where samples are fractional.
    others = [
        _clip(f"o{n}", "a2", at * frame, "s", "audio", 0, 4 * frame) for n, at in enumerate((11, 53, 122, 140, 191))
    ]
    doc = _doc([x, *others])
    doc["format"]["fps"] = {"num": 30000, "den": 1001}
    doc["tracks"].append({"id": "a2", "kind": "audio", "name": "A2", **_TRACK})
    # Three clips a segment: cuts fall at clip edges, and some clips start inside a segment.
    monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 3)
    parsed = sequence_render_graph.parse_sequence(json.dumps(doc))
    plan = sequence_render_graph.build_render_plan(
        parsed, {"s": str(source)}, {"s": probe_media_streams(source)}, {}, None, "preview", str(tmp_path), "o.mp4"
    )
    assert len(plan.sound_segments) >= 3, plan.sound_segments
    for name, text in plan.files.items():
        (tmp_path / name).write_text(text)
    for step in plan.steps[:-1]:
        assert run_ffmpeg_process(step.args, timeout=60).returncode == 0
    raw = subprocess.run(
        [_ffmpeg_exe(), "-loglevel", "error", "-f", "concat", "-i", str(tmp_path / "sound.txt"), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    rendered = np.frombuffer(raw, np.float32).reshape(-1, 2)

    def sample(ticks: int) -> int:
        return ticks * 48000 // T

    expected = np.zeros(sample(parsed.end))
    for clip, gain in ((x, 10 ** (-6 / 20)), *((o, 1.0) for o in others)):
        start, src_in = clip["start"], clip["source"]["in"]
        first, last = sample(start), sample(start + clip["source"]["out"] - src_in)
        k = np.arange(last - first)
        fade_in, fade_out = sample(clip.get("fadeIn") or T // 200), sample(clip.get("fadeOut") or T // 200)
        envelope = np.minimum(1, k / fade_in) * np.minimum(1, (len(k) - k) / fade_out)
        expected[first:last] += np.sin(2 * np.pi * 1000 * (sample(src_in) + k) / 48000) / 8 * gain * envelope
    assert rendered.shape == (len(expected), 2)
    assert np.abs(rendered[:, 0] - expected).max() < 1e-4 and np.array_equal(rendered[:, 0], rendered[:, 1])


@pytest.mark.ffmpeg
def test_picture_end_is_the_video_streams_not_the_longer_sound(sources: dict[str, Path], tmp_path: Path) -> None:
    short = tmp_path / "short.mp4"  # 2 s of picture, 5 s of sound
    _ffmpeg(
        *("-f", "lavfi", "-i", "testsrc=s=320x180:r=24:d=2", "-f", "lavfi", "-i", "sine=duration=5"),
        *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(short)),
    )
    sources = {**sources, "short": short}
    doc = _doc([_clip("V", "v1", 0, "short", "video", 0, 4 * T)])
    held = _render_range(sources, doc, tmp_path / "head.mp4", 0, 2 * T)
    late = _render_range(sources, doc, tmp_path / "late.mp4", 3 * T, 4 * T)
    assert np.abs(late - held[47]).mean() < 3  # V's last frame held, not the sound's length of black
    doc["clips"] = [_clip("V", "v1", 0, "short", "video", 3 * T, 4 * T)]  # sound there, picture not
    with pytest.raises(ValueError, match="past the end of short"):
        _render(sources, doc, tmp_path / "out.mp4")


@pytest.mark.ffmpeg
def test_failed_read_back_does_not_reveal_the_temp_path(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(path: Path, fps: float, frames: int) -> bool:
        raise FileNotFoundError(f"Unable to open video at {path}")

    monkeypatch.setattr(sequence_render, "probes_as", unreadable)
    with pytest.raises(RuntimeError) as error:
        _render(sources, _sequence(), tmp_path / "out.mp4")
    assert "render.mp4" not in str(error.value) and error.value.__cause__ is None
    assert error.value.__suppress_context__


def _accepted_region(start: int, duration: int, video: str) -> dict[str, Any]:
    return {
        "id": "R",
        "kind": "free",
        "attach": None,
        "prompt": "",
        "settings": None,
        "trackId": "v1",
        "start": start,
        "duration": duration,
        "keyframes": [],
        "segments": [
            {
                "id": "S",
                "acceptedCandidateId": "C",
                "candidates": [{"id": "C", "queueItemId": "q", "seed": 1, "videoName": video}],
            }
        ],
    }


@pytest.mark.ffmpeg
def test_accepted_region_shorter_than_its_video_ends_the_render(sources: dict[str, Path], tmp_path: Path) -> None:
    # A plays 0-1 s; the region covers 1-4 s, but its video "a" has a 2 s picture, so the sequence ends at 3 s.
    doc = {**_doc([_clip("A", "v1", 0, "a", "video", 0, T)]), "regions": [_accepted_region(T, 3 * T, "a")]}
    out = tmp_path / "out.mp4"
    context = _context(sources, out)
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(context)
    assert context.videos.saved[0]["duration"] == 3.0
    assert decoder_frame_count(out) == 72
    assert _frames(out)[60].mean() > 30  # 2.5 s: the region's video, not black
    saved = context.videos.saved[0]["metadata"].root["sequence_render"]["sequence"]
    assert [clip["id"] for clip in saved["clips"]] == ["A"] and saved["regions"][0]["id"] == "R"


@pytest.mark.parametrize("hidden", [False, True])
def test_accepted_region_video_goes_through_the_access_check(tmp_path: Path, hidden: bool) -> None:
    class Refusing(_Videos):
        def get_path(self, name: str) -> Path:
            if name == "theirs":
                raise PermissionError(name)
            return super().get_path(name)

    doc = {**_doc([], v1_off=hidden), "regions": [_accepted_region(0, T, "theirs")]}
    context = _context({}, tmp_path / "out.mp4")
    context.videos = Refusing(context.videos.paths, context.videos.keep)
    with pytest.raises(PermissionError):
        SequenceRenderInvocation(id="r", sequence=json.dumps(doc)).invoke(context)


@pytest.mark.ffmpeg
def test_accepted_region_on_a_hidden_track_ends_where_its_video_does(sources: dict[str, Path], tmp_path: Path) -> None:
    # V1 shows A for 0-1 s; hidden V2 holds a 3 s region whose take "b" has a 2 s picture: the render is 2 s long.
    doc = {
        **_doc([_clip("A", "v1", 0, "a", "video", 0, T)]),
        "regions": [{**_accepted_region(0, 3 * T, "b"), "trackId": "v2"}],
    }
    doc["tracks"] = [*doc["tracks"], {"id": "v2", "kind": "video", "name": "V2", **_TRACK, "off": True}]
    context = _context(sources, tmp_path / "out.mp4")
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc)).invoke(context)
    assert context.videos.saved[0]["duration"] == 2.0


@pytest.mark.ffmpeg
@pytest.mark.parametrize("take", ["missing", "junk"])
def test_unreadable_take_on_a_hidden_track_keeps_its_whole_segment(
    sources: dict[str, Path], tmp_path: Path, take: str
) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    doc = {
        **_doc([_clip("A", "v1", 0, "a", "video", 0, T)]),
        "regions": [{**_accepted_region(0, 3 * T, take), "trackId": "v2"}],
    }
    doc["tracks"] = [*doc["tracks"], {"id": "v2", "kind": "video", "name": "V2", **_TRACK, "off": True}]
    context = _context({**sources, "junk": junk}, tmp_path / "out.mp4")
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc)).invoke(context)
    assert context.videos.saved[0]["duration"] == 3.0


@pytest.mark.ffmpeg
def test_metadata_records_the_range_cut_at_the_sequence_end(sources: dict[str, Path], tmp_path: Path) -> None:
    doc = _doc([_clip("A", "v1", 0, "a", "video", 0, T)])
    context = _context(sources, tmp_path / "out.mp4")
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), range_start=T // 2, range_end=2 * T).invoke(context)
    assert context.videos.saved[0]["metadata"].root["sequence_render"]["range"] == [T // 2, T]


@pytest.fixture(scope="module")
def colours(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Solid red, green and blue pictures, 2 s each."""
    root = tmp_path_factory.mktemp("colours")
    for name in ("red", "green", "blue"):
        _ffmpeg(
            *("-f", "lavfi", "-i", f"color=c={name}:s=64x64:r=24:d=2"),
            *("-c:v", "libx264", "-pix_fmt", "yuv420p", str(root / f"{name}.mp4")),
        )
    return {name: root / f"{name}.mp4" for name in ("red", "green", "blue")}


def _colour_names(frames: np.ndarray) -> str:
    """One letter a frame: R, G or B for the strongest channel, K for black."""
    means = frames.mean(axis=(1, 2))
    return "".join("K" if m.max() < 60 else "RGB"[int(np.argmax(m))] for m in means)


def _colour_doc(clips: list[dict[str, Any]], fps: tuple[int, int], video_tracks: int = 1) -> dict[str, Any]:
    doc = _doc(clips)
    doc["format"] = {"fps": {"num": fps[0], "den": fps[1]}, "width": 64, "height": 64, "setById": "x"}
    doc["tracks"] = [{"id": f"v{n}", "kind": "video", "name": f"V{n}", **_TRACK} for n in range(1, video_tracks + 1)]
    return doc


def _render_colours(
    colours: dict[str, Path], doc: dict[str, Any], out: Path
) -> tuple[str, sequence_render_graph.RenderPlan]:
    out.parent.mkdir(exist_ok=True)
    parsed = sequence_render_graph.parse_sequence(json.dumps(doc))
    plan = sequence_render_graph.build_render_plan(
        parsed,
        {name: str(path) for name, path in colours.items()},
        {name: probe_media_streams(path) for name, path in colours.items()},
        {},
        None,
        "high_quality",
        str(out.parent),
        str(out),
    )
    for name, text in plan.files.items():
        (out.parent / name).write_text(text)
    for step in plan.steps:
        assert run_ffmpeg_process(step.args, timeout=60).returncode == 0
    return _colour_names(_frames(out, (64, 64))), plan


@pytest.mark.ffmpeg
@pytest.mark.parametrize("fps", [(24, 1), (30000, 1001)])
@pytest.mark.parametrize("max_clips", [100, 1])
def test_clips_land_on_their_exact_frames(
    colours: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fps: tuple[int, int], max_clips: int
) -> None:
    monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", max_clips)  # 1: a segment starts at frame 5
    frame = T * fps[1] // fps[0]
    clips = [
        _clip(name, "v1", at * frame, name, "video", 0, length * frame)
        for name, at, length in (("red", 2, 3), ("green", 5, 3), ("blue", 8, 2))
    ]
    names, _ = _render_colours(colours, _colour_doc(clips, fps), tmp_path / "out.mp4")
    assert names == "KKRRRGGGBB"


@pytest.mark.ffmpeg
def test_covered_track_is_not_decoded_and_shows_where_uncovered(colours: dict[str, Path], tmp_path: Path) -> None:
    frame = T // 24
    # V1's blue covers V2's red completely: the render is blue and never opens red.
    covered = [_clip("b", "v1", 0, "blue", "video", 0, 12 * frame), _clip("r", "v2", 0, "red", "video", 0, 12 * frame)]
    names, plan = _render_colours(colours, _colour_doc(covered, (24, 1), 2), tmp_path / "covered" / "out.mp4")
    assert names == "B" * 12
    assert not any(str(colours["red"]) in step.args for step in plan.steps)
    # V1's green covers the middle of V2's red, which shows either side of it.
    partial = [_clip("g", "v1", 4 * frame, "green", "video", 0, 4 * frame)]
    partial.append(_clip("r", "v2", 0, "red", "video", 0, 12 * frame))
    names, _ = _render_colours(colours, _colour_doc(partial, (24, 1), 2), tmp_path / "partial" / "out.mp4")
    assert names == "RRRRGGGGRRRR"


@pytest.mark.ffmpeg
@pytest.mark.parametrize("src_in", [0, T // 8])
def test_sound_before_the_first_picture_is_kept(sources: dict[str, Path], tmp_path: Path, src_in: int) -> None:
    early = tmp_path / "early.mp4"  # picture from 0.6 s (its first packet ~0.5 s), a 1 kHz burst at 0.3 s
    _ffmpeg(
        *("-f", "lavfi", "-i", "color=c=gray:s=64x64:r=24:d=2"),
        *("-f", "lavfi", "-i", "aevalsrc=if(between(t\\,0.3\\,0.35)\\,sin(2*PI*1000*t)\\,0):s=48000:d=2"),
        *("-vf", "setpts=PTS+0.6/TB", "-fps_mode", "passthrough"),  # -itsoffset on a picture is undone on mux
        *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(early)),
    )
    doc = _doc([_clip("V", "v1", 0, "a", "video", 0, T), _clip("A", "a1", 0, "early", "audio", src_in, src_in + T)])
    pcm, rate = _render({**sources, "early": early}, doc, tmp_path / "out.mp4")
    assert abs(_loud(pcm, rate)[0] - (0.3 - src_in / T)) < 0.02


def _ms_peaks(pcm: np.ndarray, rate: int, start: float, end: float) -> np.ndarray:
    part = np.abs(pcm[0, int(start * rate) : int(end * rate)])
    return part.reshape(-1, rate // 1000).max(axis=1)


@pytest.mark.ffmpeg
def test_plain_split_keeps_the_sound_unbroken_and_a_real_cut_fades(sources: dict[str, Path], tmp_path: Path) -> None:
    picture = _clip("V", "v1", 0, "a", "video", 0, 2 * T)
    whole, rate = _render(sources, _doc([picture, _clip("A", "a1", 0, "a", "audio", 0, 2 * T)]), tmp_path / "w.mp4")
    split = [_clip("A", "a1", 0, "a", "audio", 0, T), _clip("B", "a1", T, "a", "audio", T, 2 * T)]
    halves, _ = _render(sources, _doc([picture, *split]), tmp_path / "s.mp4")
    reference = _ms_peaks(whole, rate, 0.98, 1.02)
    assert (_ms_peaks(halves, rate, 0.98, 1.02) / reference).min() > 0.9
    cut = [split[0], _clip("B", "a1", T, "a", "audio", T // 2, 3 * T // 2)]  # B jumps back in its source
    jumped, _ = _render(sources, _doc([picture, *cut]), tmp_path / "c.mp4")
    assert (_ms_peaks(jumped, rate, 0.98, 1.02) / reference).min() < 0.3


@pytest.mark.ffmpeg
def test_a_split_off_the_sample_grid_matches_the_unsplit_clip(sources: dict[str, Path], tmp_path: Path) -> None:
    # At 30000/1001 a frame is 1601.6 samples: a clip starting one frame in, split 31 frames later.
    frame = T * 1001 // 30000
    picture = _clip("V", "v1", 0, "a", "video", 0, 61 * frame)

    def render(clips: list[dict[str, Any]], name: str) -> np.ndarray:
        doc = _doc([picture, *clips])
        doc["format"]["fps"] = {"num": 30000, "den": 1001}
        return _render(sources, doc, tmp_path / name)[0]

    whole = render([_clip("A", "a1", frame, "a", "audio", 0, 60 * frame)], "w.mp4")
    split = render(
        [
            _clip("A", "a1", frame, "a", "audio", 0, 31 * frame),
            _clip("B", "a1", 32 * frame, "a", "audio", 31 * frame, 60 * frame),
        ],
        "s.mp4",
    )
    assert whole.shape == split.shape
    assert np.abs(whole - split).max() < 1e-3


@pytest.mark.ffmpeg
def test_odd_sized_sequence_renders_one_line_smaller(sources: dict[str, Path], tmp_path: Path) -> None:
    doc = _doc([_clip("V", "v1", 0, "a", "video", 0, T)])
    doc["format"] |= {"width": 853, "height": 481}
    out = tmp_path / "out.mp4"
    result = SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(
        _context(sources, out)
    )
    assert (result.width, result.height) == (852, 480)
    assert probe_video(out)[:2] == (852, 480)


def test_events_carry_the_invocation_without_its_document() -> None:
    invocation = SequenceRenderInvocation(id="r", sequence=json.dumps(_sequence()), mode="high_quality")
    event = invocation.get_event_invocation()
    assert event.sequence == "" and event.mode == "high_quality" and event.id == "r"
    assert invocation.sequence == json.dumps(_sequence())
    # Every event re-validates its invocation (AnyInvocation), so the blanked copy must still be a valid one.
    annotation = InvocationProgressEvent.model_fields["invocation"].annotation
    assert TypeAdapter(annotation).validate_python(event.model_dump()).sequence == ""


@pytest.mark.ffmpeg
def test_progress_is_signalled_only_when_it_changes(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _context(sources, tmp_path / "out.mp4")
    while_running: list[float] = []

    def ffmpeg_reporting(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        # The same time thrice, then a time past the step's end, as the join's faststart rewrite reports.
        progress_file = Path(args[args.index("-progress") + 1])
        for out_time in (100_000, 100_000, 100_000, 10**12):
            progress_file.write_bytes(f"out_time_us={out_time}\n".encode())
            kwargs["on_poll"]()
        while_running.append(max(context.util.progress))
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(sequence_render, "run_ffmpeg_process", ffmpeg_reporting)
    with pytest.raises(RuntimeError, match="read back"):  # nothing was rendered
        SequenceRenderInvocation(id="r", sequence=json.dumps(_sequence())).invoke(context)
    progress = context.util.progress
    assert len(progress) > 3 and all(a < b for a, b in zip(progress, progress[1:], strict=False))
    assert max(while_running) < 1.0 and progress[-1] == 1.0


@pytest.mark.ffmpeg
def test_unreadable_source_names_the_clip_not_the_path(sources: dict[str, Path], tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    doc = _doc([_clip("V", "v1", 0, "broken", "video", 0, T)])
    with pytest.raises(ValueError, match="Clip V uses broken, which could not be read") as error:
        _render({**sources, "broken": broken}, doc, tmp_path / "out.mp4")
    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize(
    ("prompt", "video", "message"),
    [
        ("a  sunset\nover water", "sound", 'Take 1 of region "a sunset over water" uses sound, which has no picture'),
        ("", "junk", "Take 1 of region at 1.0 s on track V1 uses junk, which could not be read: bad"),
    ],
)
def test_bad_take_is_named_by_its_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt: str, video: str, message: str
) -> None:
    def probe(path: Path) -> MediaProbe:
        if path.name == "junk":
            raise VideoIngestError("bad")
        return MediaProbe(None, "aac", 2.0)

    monkeypatch.setattr(sequence_render, "probe_media_streams", probe)
    doc = {**_doc([]), "regions": [{**_accepted_region(T, T, video), "prompt": prompt}]}
    context = _context({video: tmp_path / video}, tmp_path / "out.mp4")
    with pytest.raises(ValueError) as error:
        SequenceRenderInvocation(id="r", sequence=json.dumps(doc)).invoke(context)
    assert str(error.value) == message


def _coded_source(path: Path, *options: str) -> Path:
    """A lossless 2 s 24 fps 64x64 video whose frame n has luma 16 + 5n."""
    _ffmpeg(
        *("-f", "lavfi", "-i", "nullsrc=s=64x64:r=24:d=2,format=yuv420p,geq=lum='16+N*5':cb=128:cr=128"),
        *("-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", *options, str(path)),
    )
    return path


def _shown_frames(doc: dict[str, Any], source: Path, out: Path) -> list[int]:
    """Renders ``doc`` with ``source`` as "coded" and reads back which coded frame each output frame shows."""
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(
        _context({"coded": source}, out)
    )
    raw = subprocess.run(
        [_ffmpeg_exe(), "-loglevel", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    luma = np.frombuffer(raw, np.uint8).reshape(-1, 180 * 320 * 3 // 2)[:, : 180 * 320].reshape(-1, 180, 320)
    return np.round((luma[:, 60:120, 130:190].mean(axis=(1, 2)) - 16) / 5).astype(int).tolist()


@pytest.mark.ffmpeg
def test_each_frame_shows_the_source_frame_on_screen_at_its_time(tmp_path: Path) -> None:
    """A 24 fps take in a 30000/1001 sequence, cut inside a source frame and running past the source's end."""
    source = _coded_source(tmp_path / "coded.mp4")
    ntsc_frame, take_frame, src_in, count = 24024, 30000, 96096, 60  # ticks; 0.13 s past the take's end
    doc = _doc([_clip("V", "v1", 0, "coded", "video", src_in, src_in + count * ntsc_frame)])
    doc["format"]["fps"] = {"num": 30000, "den": 1001}
    # The last source frame starting at or before each sequence frame's time; the take's last frame holds.
    expected = [min((src_in + k * ntsc_frame) // take_frame, 47) for k in range(count)]
    assert _shown_frames(doc, source, tmp_path / "out.mp4") == expected


def _stamped(timescale: int, pts: str) -> tuple[str, ...]:
    """Options that store frame N at exactly ``pts`` ticks of ``1/timescale`` s."""
    return (
        *("-vf", f"settb=1/{timescale},setpts='{pts}'", "-fps_mode", "passthrough"),
        *("-enc_time_base", f"1/{timescale}", "-video_track_timescale", str(timescale)),
    )


@pytest.mark.ffmpeg
@pytest.mark.parametrize(
    ("fps", "options"),
    [
        pytest.param(24, ("-video_track_timescale", "1000"), id="milliseconds"),
        pytest.param(24, ("-video_track_timescale", "24"), id="one tick per frame"),
        pytest.param(24, _stamped(90000, "N*3750+if(N,if(mod(N,2),180,-180))"), id="2 ms of jitter"),
        pytest.param(240, _stamped(600, "round(N*2.5)"), id="240 fps in 600ths"),
    ],
)
def test_every_frame_plays_once_at_the_same_rate(fps: int, options: tuple[str, ...], tmp_path: Path) -> None:
    """However the source stores its timestamps, none of its frames may slip, repeat or drop."""
    source = _coded_source(tmp_path / "coded.mp4", *options)
    frame = 720000 // fps
    doc = _doc([_clip("V", "v1", 0, "coded", "video", 24 * frame, 48 * frame)])
    doc["format"]["fps"] = {"num": fps, "den": 1}
    assert _shown_frames(doc, source, tmp_path / "out.mp4") == list(range(24, 48))


@pytest.mark.ffmpeg
def test_a_coarse_time_base_does_not_move_a_cut_inside_a_source_frame(tmp_path: Path) -> None:
    """A 24 fps source at one tick per frame, cut 43/30 s in: a seek 1 s before would round to a whole source frame."""
    # Its first coded frame holds for 1 s, so the source is long enough for the read to start past 0.
    source = _coded_source(
        tmp_path / "coded.mp4", "-vf", "tpad=start=24:start_mode=clone", "-video_track_timescale", "24"
    )
    frame, first, count = 24000, 43, 47  # ticks at 30 fps
    doc = _doc([_clip("V", "v1", 0, "coded", "video", first * frame, (first + count) * frame)])
    doc["format"]["fps"] = {"num": 30, "den": 1}
    expected = [(first + k) * 24 // 30 - 24 for k in range(count)]
    assert _shown_frames(doc, source, tmp_path / "out.mp4") == expected


@pytest.mark.ffmpeg
def test_a_coarse_time_base_does_not_cut_off_a_clips_last_frame(tmp_path: Path) -> None:
    """A 24 fps source at one tick per frame, ending 26.4 ticks in: a read of that length would stop at frame 25."""
    source = _coded_source(tmp_path / "coded.mp4", "-video_track_timescale", "24")
    frame, count = 12000, 66  # ticks at 60 fps
    doc = _doc([_clip("V", "v1", 0, "coded", "video", 0, count * frame)])
    doc["format"]["fps"] = {"num": 60, "den": 1}
    assert _shown_frames(doc, source, tmp_path / "out.mp4") == [k * 24 // 60 for k in range(count)]
