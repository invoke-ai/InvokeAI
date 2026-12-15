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

from invokeai.app.invocations import sequence_render
from invokeai.app.invocations.sequence_render import SequenceRenderInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.util import sequence_render_graph
from invokeai.app.util.h264_splice import probes_as
from invokeai.app.util.mp4_metadata import MAX_TAG_BYTES
from invokeai.app.util.video_audio import _ffmpeg_exe, extract_audio_pcm, run_ffmpeg_process
from invokeai.app.util.video_ingest import probe_media_streams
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


def _frames(path: Path) -> np.ndarray:
    raw = subprocess.run(
        [_ffmpeg_exe(), "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 180, 320, 3).astype(np.int16)


@pytest.mark.ffmpeg
def test_segmented_render_matches_a_single_pass(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dissolve on V2, a V1 overlay across segment cuts and sound: cut at every clip edge, joined exactly."""
    doc = _doc(
        [
            _clip("A", "v2", 0, "a", "video", 0, 2 * T),
            _clip("B", "v2", 3 * T // 2, "b", "video", 0, 2 * T),
            _clip("C", "v2", 4 * T, "a", "video", 0, T),
            _clip("D", "v1", T, "b", "video", 0, 3 * T // 2),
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
    # Cuts at 1.0 (D starts), 1.5 (dissolve starts), 2.0 (A ends), 2.5 (D ends) and 4.0 s (C starts); B alone
    # runs on into the gap before C, so 3.5 s is no cut.
    assert [first for first, _ in plans[1].segments] == [0, 24, 36, 48, 60, 96]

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


def _stacked_with_a_one_frame_clip() -> dict[str, Any]:
    """Nine stacked clips over the top one's first frame: more than a segment holds, so frame 1 is a cut."""
    frame = T // 24
    clips = [_clip(f"s{n}", f"v{n}", 0, "a", "video", 0, 2 * T) for n in range(2, 10)]
    clips += [_clip("b", "v1", 0, "b", "video", 0, frame), _clip("c", "v1", frame, "b", "video", 0, 2 * T - frame)]
    doc = _doc(clips)
    doc["tracks"] = [{"id": f"v{n}", "kind": "video", "name": f"V{n}", **_TRACK} for n in range(1, 10)]
    return doc


@pytest.mark.ffmpeg
def test_join_of_short_segments_keeps_one_even_timeline(sources: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"
    _render(sources, _stacked_with_a_one_frame_clip(), out)
    assert probes_as(out, 24, 48) and decoder_frame_count(out) == 48


@pytest.mark.ffmpeg
def test_a_squeezed_join_is_refused(sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Allowing a one-frame segment gives it a shorter reorder delay than the rest: the join squeezes it.
    monkeypatch.setattr(sequence_render_graph, "MIN_ENCODED_FRAMES", 1)
    with pytest.raises(RuntimeError, match="even timeline"):
        _render(sources, _stacked_with_a_one_frame_clip(), tmp_path / "out.mp4")


@pytest.mark.ffmpeg
def test_segment_after_the_source_end_holds_its_last_frame(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # V's 2 s source runs out at 2 s; a clip below it starting at 3 s makes a segment cut there.
    doc = _doc([_clip("V", "v1", 0, "a", "video", 0, 4 * T), _clip("W", "v2", 3 * T, "b", "video", 0, T)])
    doc["tracks"] = [{"id": v, "kind": "video", "name": v, **_TRACK} for v in ("v1", "v2")]
    monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 1)
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(
        _context(sources, tmp_path / "segmented.mp4")
    )
    monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 100)
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(
        _context(sources, tmp_path / "single.mp4")
    )
    segmented, single = _frames(tmp_path / "segmented.mp4"), _frames(tmp_path / "single.mp4")
    assert np.abs(segmented[72:] - single[72:]).mean() < 3  # from 3 s on: V's held last frame, not W
    assert np.abs(segmented[95] - segmented[47]).mean() < 3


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
def test_picture_end_is_the_video_streams_not_the_longer_sound(
    sources: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    short = tmp_path / "short.mp4"  # 2 s of picture, 5 s of sound
    _ffmpeg(
        *("-f", "lavfi", "-i", "testsrc=s=320x180:r=24:d=2", "-f", "lavfi", "-i", "sine=duration=5"),
        *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(short)),
    )
    sources = {**sources, "short": short}
    doc = _doc([_clip("V", "v1", 0, "short", "video", 0, 4 * T), _clip("W", "v2", 3 * T, "b", "video", 0, T)])
    doc["tracks"] = [{"id": v, "kind": "video", "name": v, **_TRACK} for v in ("v1", "v2")]
    monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 1)  # a segment starts at 3 s
    SequenceRenderInvocation(id="r", sequence=json.dumps(doc), mode="high_quality").invoke(
        _context(sources, tmp_path / "out.mp4")
    )
    rendered = _frames(tmp_path / "out.mp4")
    assert np.abs(rendered[72:] - rendered[47]).mean() < 3  # V's last frame held, not W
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
