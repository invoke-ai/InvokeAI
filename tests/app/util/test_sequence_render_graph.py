"""The sequence render command: validation of the untrusted document and the ffmpeg graph it becomes."""

import json
import os
import re
from typing import Any, Optional

import pytest

from invokeai.app.util import sequence_render_graph
from invokeai.app.util.sequence_render_graph import RenderPlan, build_render_plan, parse_sequence, place_regions
from invokeai.app.util.video_ingest import MediaProbe

T = 720_000  # ticks per second
NTSC_SECOND = 30 * 24_024  # 30 frames at 30000/1001


def _track(track_id: str, kind: str, off: bool = False, solo: bool = False) -> dict[str, Any]:
    return {"id": track_id, "kind": kind, "locked": False, "name": track_id, "off": off, "solo": solo}


def _clip(
    clip_id: str, track: str, start: int, video: str, src_in: int, src_out: int, stream: str = "video", **extra: Any
) -> dict[str, Any]:
    return {
        "id": clip_id,
        "trackId": track,
        "start": start,
        "linkId": extra.pop("linkId", None),
        "source": {"videoName": video, "stream": stream, "in": src_in, "out": src_out},
        **extra,
    }


def _doc(
    clips: list[dict[str, Any]],
    tracks: Optional[list[dict[str, Any]]] = None,
    transitions: Optional[list[dict[str, Any]]] = None,
    fps: tuple[int, int] = (24, 1),
    size: tuple[int, int] = (1920, 1080),
    **extra: Any,
) -> dict[str, Any]:
    return {
        "schemaVersion": 1,
        "id": "seq",
        "format": {"fps": {"num": fps[0], "den": fps[1]}, "width": size[0], "height": size[1], "setById": "x"},
        "tracks": tracks or [_track("v1", "video"), _track("a1", "audio")],
        "clips": clips,
        "transitions": transitions or [],
        "regions": [],
        "inOut": None,
        **extra,
    }


def _transition(kind: str, a: str, b: str, duration: int) -> dict[str, Any]:
    return {"id": f"t-{a}-{b}", "type": kind, "fromClipId": a, "toClipId": b, "duration": duration, "regionId": None}


def _plan(
    doc: dict[str, Any],
    render_range: Optional[tuple[int, int]] = None,
    mode: str = "high_quality",
    silent: frozenset[str] = frozenset(),
    picture_ends: Optional[dict[str, int]] = None,
) -> RenderPlan:
    parsed = place_regions(parse_sequence(json.dumps(doc)), picture_ends or {})
    names = {clip.source.videoName for clip in parsed.doc.clips}
    return build_render_plan(
        parsed,
        {name: f"/media/{name}.mp4" for name in names},
        {name: MediaProbe("h264", None if name in silent else "aac", 3600.0) for name in names},
        picture_ends or {},
        render_range,
        mode,  # type: ignore[arg-type]
        "/work",
        "/work/out.mp4",
    )


def _render(
    doc: dict[str, Any],
    render_range: Optional[tuple[int, int]] = None,
    mode: str = "high_quality",
    silent: frozenset[str] = frozenset(),
    picture_ends: Optional[dict[str, int]] = None,
) -> tuple[list[str], str]:
    """A one-segment render as one view: the segment's then the soundtrack's then the join's arguments, and the
    segment's then the soundtrack's graph."""
    plan = _plan(doc, render_range, mode, silent, picture_ends)
    assert len(plan.segments) == 1
    steps = {os.path.basename(step.args[-1]): step for step in plan.steps}
    args = [arg for name in ("segment0.mp4", "sound0.wav", "out.mp4") if name in steps for arg in steps[name].args]
    graph = ";\n".join(plan.files[name] for name in ("segment0.txt", "sound0.txt") if name in plan.files)
    return args, graph


def _inputs(args: list[str]) -> list[tuple[str, str, str]]:
    """``(ss, t, path)`` for every input, in input-index order; ``ss`` is ``""`` for a read from the start."""
    found = []
    for i, arg in enumerate(args):
        if arg == "-i" and args[i - 2] == "-t":
            seek = args[i - 3] if args[i - 4] == "-ss" else ""
            found.append((seek, args[i - 1], args[i + 1]))
    return found


def _work(name: str) -> str:
    return os.path.join("/work", name)


def _option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def _filter(graph: str, label: str) -> str:
    """The filter chain that produces ``[label]``."""
    return next(chain for chain in graph.split(";\n") if chain.endswith(f"[{label}]"))


class TestVideo:
    def test_clip_is_input_seeked_to_a_whole_second_at_least_one_before_its_source_span(self) -> None:
        # The early read decodes the frame on screen at the cut, which may start before it.
        args, _ = _render(_doc([_clip("A", "v1", T // 2, "a", 3 * T, 5 * T)]))
        assert _inputs(args) == [("2.000000", "4.000000", "/media/a.mp4")]
        args, graph = _render(_doc([_clip("A", "v1", T // 2, "a", 5 * T // 2, 4 * T)]))
        assert _inputs(args) == [("1.000000", "4.000000", "/media/a.mp4")]
        # 1.5 s of early read, and a sixth of a frame's allowance.
        assert "setpts=PTS-1.506944/TB,fps=24/1:start_time=0:round=up" in _filter(graph, "v0")

    def test_clip_is_conformed_to_the_sequence_rate_and_letterboxed(self) -> None:
        _, graph = _render(_doc([_clip("A", "v1", 0, "a", 0, NTSC_SECOND)], fps=(30000, 1001)))
        chain = _filter(graph, "v0")
        assert "fps=30000/1001" in chain
        assert "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2" in chain
        assert "setpts" not in chain.split("fps=")[1]  # the rate survives to the transition stage

    def test_clip_is_placed_at_its_timeline_start(self) -> None:
        _, graph = _render(_doc([_clip("A", "v1", 3 * T, "a", 0, T)]))
        assert "setpts=PTS-STARTPTS+72[cv0]" in graph  # whole frames at 24 fps

    def test_first_video_track_is_overlaid_last_so_it_is_on_top(self) -> None:
        tracks = [_track("top", "video"), _track("bottom", "video")]
        doc = _doc([_clip("A", "top", 0, "top", 0, T), _clip("B", "bottom", 0, "bottom", 0, 2 * T)], tracks=tracks)
        args, graph = _render(doc)
        top_input = [path for _, _, path in _inputs(args)].index("/media/top.mp4")
        overlays = re.findall(r"\[(\w+)\]overlay", graph)
        assert overlays[-1] == f"cv{top_input}"

    def test_off_video_track_is_not_rendered(self) -> None:
        tracks = [_track("v1", "video", off=True), _track("v2", "video")]
        doc = _doc([_clip("A", "v1", 0, "a", 0, T), _clip("B", "v2", 0, "b", 0, T)], tracks=tracks)
        args, _ = _render(doc)
        assert [path for _, _, path in _inputs(args)] == ["/media/b.mp4"]

    @pytest.mark.parametrize(("kind", "xfade"), [("dissolve", "fade"), ("dip", "fadeblack"), ("wipe", "wipeleft")])
    def test_blending_transition_crossfades_over_the_overlap(self, kind: str, xfade: str) -> None:
        # A covers 1s..4s, B starts 0.5s before A ends.
        clips = [_clip("A", "v1", T, "a", 0, 3 * T), _clip("B", "v1", 7 * T // 2, "b", 0, 2 * T)]
        _, graph = _render(_doc(clips, transitions=[_transition(kind, "A", "B", T // 2)]))
        assert f"[v0][v1]xfade=transition={xfade}:duration=0.500000:offset=2.500000[x1]" in graph
        assert "setpts=PTS-STARTPTS+24[cx1]" in graph
        assert graph.count("overlay") == 1

    def test_cut_transition_leaves_clips_separate(self) -> None:
        clips = [_clip("A", "v1", 0, "a", 0, T), _clip("B", "v1", T, "b", 0, T)]
        _, graph = _render(_doc(clips, transitions=[_transition("cut", "A", "B", 0)]))
        assert "xfade" not in graph
        assert graph.count("overlay") == 2

    def test_three_clip_chain_offsets_are_from_the_chain_start(self) -> None:
        clips = [
            _clip("A", "v1", 0, "a", 0, 2 * T),
            _clip("B", "v1", 3 * T // 2, "b", 0, 2 * T),
            _clip("C", "v1", 3 * T, "c", 0, T),
        ]
        transitions = [_transition("dissolve", "A", "B", T // 2), _transition("wipe", "B", "C", T // 2)]
        _, graph = _render(_doc(clips, transitions=transitions))
        assert "[v0][v1]xfade=transition=fade:duration=0.500000:offset=1.500000[x1]" in graph
        assert "[x1][v2]xfade=transition=wipeleft:duration=0.500000:offset=3.000000[x2]" in graph


class TestAudio:
    def test_clip_gain_fades_and_start_delay(self) -> None:
        clip = _clip("A", "a1", 2 * T, "a", 0, 4 * T, stream="audio", gainDb=-6, fadeIn=T, fadeOut=T // 2)
        args, graph = _render(_doc([clip]))
        chain = _filter(graph, "c0")
        assert "volume=-6.0dB" in chain
        assert "afade=t=in:ss=0:ns=48000," in chain  # in samples of the 4 s clip
        assert "afade=t=out:ss=168000:ns=24000," in chain
        # 2 s of silence at 48 kHz, then the clip.
        assert "anullsrc=r=48000:cl=stereo,aformat=sample_fmts=fltp,atrim=end_sample=96000[d0]" in graph
        assert "[d0][c0]concat=n=2:v=0:a=1[a0]" in graph
        assert "aresample=48000" in chain and "channel_layouts=stereo" in chain
        assert "amix=inputs=1:normalize=0" in graph
        assert "apad=whole_len=288000,atrim=end_sample=288000[aout]" in graph  # 6 s exactly
        assert args[args.index("[aout]") - 1] == "-map"

    def test_clip_edges_get_a_short_fade_without_user_fades(self) -> None:
        _, graph = _render(_doc([_clip("A", "a1", 0, "a", 0, T, stream="audio")]))
        chain = _filter(graph, "a0")
        assert "afade=t=in:ss=0:ns=240," in chain
        assert "afade=t=out:ss=47760:ns=240," in chain

    def _linked(self, kind: str) -> dict[str, Any]:
        clips = [
            _clip("A", "v1", 0, "a", 0, 2 * T, linkId="la"),
            _clip("B", "v1", 3 * T // 2, "b", 0, 2 * T, linkId="lb"),
            _clip("Aa", "a1", 0, "a", 0, 2 * T, stream="audio", linkId="la"),
            _clip("Ba", "a1", 3 * T // 2, "b", 0, 2 * T, stream="audio", linkId="lb"),
        ]
        return _doc(clips, transitions=[_transition(kind, "A", "B", T // 2)])

    @pytest.mark.parametrize(
        ("a_extra", "b_extra", "edge_fades"),
        [
            ({}, {}, 2),  # a plain split: only the outer edges fade
            ({"fadeOut": T // 2}, {}, 3),  # A fades out itself, so B must fade in from its silence
            ({}, {"fadeIn": T // 2}, 3),  # B fades in itself, so A must not stop at full level
            ({}, {"gainDb": -40.0}, 4),  # the level steps at the split, so both edges fade
        ],
    )
    def test_a_split_drops_its_edge_fades_only_when_the_sound_runs_on_unchanged(
        self, a_extra: dict[str, Any], b_extra: dict[str, Any], edge_fades: int
    ) -> None:
        clips = [
            _clip("V", "v1", 0, "a", 0, 2 * T),
            _clip("A", "a1", 0, "a", 0, T, stream="audio", **a_extra),
            _clip("B", "a1", T, "a", T, 2 * T, stream="audio", **b_extra),
        ]
        edge = sequence_render_graph._sample(sequence_render_graph.EDGE_FADE_TICKS)
        assert len(re.findall(rf":ns={edge}\b", _plan(_doc(clips)).files["sound0.txt"])) == edge_fades

    def test_both_halves_of_a_split_read_their_source_on_one_sample_grid(self) -> None:
        # At 30000/1001 a frame is 1601.6 samples: A starts one frame in, B continues it 31 frames later.
        frame = T * 1001 // 30000
        clips = [
            _clip("V", "v1", 0, "a", 0, 61 * frame),
            _clip("A", "a1", frame, "a", 0, 31 * frame, stream="audio"),
            _clip("B", "a1", 32 * frame, "a", 31 * frame, 60 * frame, stream="audio"),
        ]
        sample = sequence_render_graph._sample
        first_a, first_b = map(
            int, re.findall(r"atrim=start_sample=(\d+)", _plan(_doc(clips, fps=(30000, 1001))).files["sound0.txt"])
        )
        # The source sample under each timeline sample is the same for both halves.
        assert first_b - first_a == sample(32 * frame) - sample(frame)

    def test_dissolve_crossfades_linked_audio_with_equal_power(self) -> None:
        _, graph = _render(self._linked("dissolve"))
        assert "afade=t=out:ss=72000:ns=24000:curve=qsin" in _filter(graph, "a0")
        assert "afade=t=in:ss=0:ns=24000:curve=qsin" in _filter(graph, "c1")
        assert "amix=inputs=2:normalize=0" in graph

    def test_dip_fades_linked_audio_out_then_in(self) -> None:
        _, graph = _render(self._linked("dip"))
        assert "afade=t=out:ss=72000:ns=12000," in _filter(graph, "a0")
        assert "afade=t=in:ss=12000:ns=12000," in _filter(graph, "c1")

    def test_off_and_solo_choose_the_audible_tracks(self) -> None:
        tracks = [
            _track("v1", "video"),
            _track("a1", "audio"),
            _track("a2", "audio", solo=True),
            _track("a3", "audio", off=True),
        ]
        clips = [_clip(f"c{n}", f"a{n}", 0, f"m{n}", 0, T, stream="audio") for n in (1, 2, 3)]
        args, _ = _render(_doc(clips, tracks=tracks))
        assert [path for _, _, path in _inputs(args)] == ["/media/m2.mp4"]

    def test_clip_soundtrack_takes_are_ignored_and_its_accepted_sound_plays_from_the_take(self) -> None:
        take = {"id": "c", "queueItemId": "q", "seed": 1, "videoName": "take", "sourceIn": 0, "sourceOut": T}
        soundtrack = {"id": "s", "acceptedCandidateId": "c", "outOfDate": False, "prompt": None, "candidates": [take]}
        clips = [
            _clip("V", "v1", 0, "v", 0, T, linkId="l", soundtrack=soundtrack),
            _clip("Va", "a1", 0, "take", 0, T, stream="audio", linkId="l"),
        ]
        sound = next(step for step in _plan(_doc(clips)).steps if step.args[-1].endswith("sound0.wav"))
        assert [path for _, _, path in _inputs(sound.args)] == ["/media/take.mp4"]

    def test_empty_tracks_are_not_planned_but_an_empty_solo_still_silences(self) -> None:
        tracks = [_track("empty", "video"), _track("v1", "video"), _track("a1", "audio"), _track("a2", "audio")]
        clips = [_clip("V", "v1", 0, "v", 0, T), _clip("A", "a1", 0, "a", 0, T, "audio")]

        def rendered(tracks: list[dict[str, Any]]) -> list[list[str]]:
            doc = parse_sequence(json.dumps(_doc(clips, tracks=tracks))).doc
            return [[track.id for track in kind] for kind in sequence_render_graph.render_tracks(doc)]

        assert rendered(tracks) == [["v1"], ["a1"]]
        assert rendered([*tracks[:3], _track("a2", "audio", solo=True)]) == [["v1"], []]

    def test_source_without_sound_contributes_silence(self) -> None:
        clips = [_clip("V", "v1", 0, "a", 0, T), _clip("A", "a1", 0, "a", 0, T, stream="audio")]
        args, graph = _render(_doc(clips), silent=frozenset({"a"}))
        assert len(_inputs(args)) == 1
        assert "[aout]" not in args and "aac" not in args and "amix" not in graph

    def test_no_audio_clips_means_no_audio_stream(self) -> None:
        args, graph = _render(_doc([_clip("V", "v1", 0, "a", 0, T)]))
        assert "[aout]" not in args and "-c:a" not in args and "amix" not in graph


class TestRangeAndMode:
    def test_range_drops_outside_clips_and_trims_partial_ones(self) -> None:
        clips = [
            _clip("A", "v1", 0, "a", 0, T),  # entirely before the range
            _clip("B", "v1", T, "b", 10 * T, 13 * T),  # 1s..4s, partly inside
            _clip("Ba", "a1", T, "b", 10 * T, 13 * T, stream="audio"),
        ]
        args, graph = _render(_doc(clips), render_range=(2 * T, 3 * T))
        inputs = _inputs(args)
        assert inputs[0] == ("10.000000", "3.000000", "/media/b.mp4")  # from a second early to a second late
        assert "setpts=PTS-STARTPTS+0[cv0]" in graph
        assert "/media/a.mp4" not in {path for _, _, path in inputs}
        # Audio reads only the part in range (from 0.1 s early), numbered in clip samples so fades stay put.
        assert inputs[1] == ("10.900000", "1.200000", "/media/b.mp4")
        assert "atrim=start_sample=4800,asetpts=N+48000,apad=whole_len=48000" in _filter(graph, "a0")
        assert "d=1.000000" in graph.split(";")[0]

    def test_range_starting_inside_a_transition_keeps_the_whole_crossfade(self) -> None:
        clips = [_clip("A", "v1", 0, "a", 0, 2 * T), _clip("B", "v1", 3 * T // 2, "b", 0, 2 * T)]
        doc = _doc(clips, transitions=[_transition("dissolve", "A", "B", T // 2)])
        args, graph = _render(doc, render_range=(7 * T // 4, 3 * T))
        assert _inputs(args)[0] == ("", "3.000000", "/media/a.mp4")
        assert "xfade=transition=fade:duration=0.500000:offset=0.000000" in graph
        assert "trim=start=0.250000:end=1.500000,setpts=PTS-STARTPTS+0[" in graph

    def test_odd_size_renders_rounded_down_to_even(self) -> None:
        _, graph = _render(_doc([_clip("A", "v1", 0, "a", 0, T)], size=(853, 481)))
        assert "s=852x480" in graph

    def test_range_ending_past_the_sequence_end_stops_at_the_end(self) -> None:
        # The client may measure a take by its container and ask for a frame more than the picture gives.
        doc = _doc([_clip("A", "v1", 0, "a", 0, 2 * T)])
        plan = _plan(doc, render_range=(T, 2 * T + T // 24))
        assert plan.frames == 24

    def test_preview_renders_half_size_fast(self) -> None:
        args, graph = _render(_doc([_clip("A", "a1", 0, "a", 0, T, stream="audio"), _clip("V", "v1", 0, "a", 0, T)]))
        assert (_option(args, "-preset"), _option(args, "-crf"), _option(args, "-b:a")) == ("slow", "18", "192k")
        assert "s=1920x1080" in graph
        args, graph = _render(_doc([_clip("A", "a1", 0, "a", 0, T, stream="audio")], size=(1000, 562)), mode="preview")
        assert (_option(args, "-preset"), _option(args, "-crf"), _option(args, "-b:a")) == ("veryfast", "28", "128k")
        assert "s=500x280" in graph  # halves rounded down to even

    def test_output_is_h264_at_the_sequence_rate(self) -> None:
        args, _ = _render(_doc([_clip("A", "v1", 0, "a", 0, NTSC_SECOND)], fps=(30000, 1001)))
        assert _option(args, "-c:v") == "libx264" and _option(args, "-pix_fmt") == "yuv420p"
        assert _option(args, "-r") == "30000/1001" and _option(args, "-movflags") == "+faststart"
        assert _option(args, "-/filter_complex") == _work("segment0.txt") and args[-1] == "/work/out.mp4"


class TestSegments:
    """Video renders in segments of at most MAX_SEGMENT_CLIPS clips, cut only between transitions."""

    def test_back_to_back_clips_split_into_bounded_segments(self) -> None:
        clips = [_clip(f"c{n}", "v1", n * T, "a", 0, T) for n in range(20)]
        plan = _plan(_doc(clips))
        # 24 frames a clip, 8 clips a segment.
        assert plan.segments == [(0, 192), (192, 192), (384, 96)]
        steps = [step.args for step in plan.steps]
        assert [_option(args, "-frames:v") for args in steps[:3]] == ["192", "192", "96"]
        assert [len(_inputs(args)) for args in steps[:3]] == [8, 8, 4]
        assert all(_option(args, "-threads") == "1" for args in steps[:3])
        assert _inputs(steps[1])[0] == ("", "2.000000", "/media/a.mp4")
        assert "setpts=PTS-STARTPTS+0[" in plan.files["segment1.txt"]
        assert "d=8.000000" in plan.files["segment1.txt"].split(";")[0]
        assert plan.files["segments.txt"] == "file 'segment0.mp4'\nfile 'segment1.mp4'\nfile 'segment2.mp4'\n"
        assert steps[-1] == [
            *("-f", "concat", "-i", _work("segments.txt"), "-c", "copy", "-movflags", "+faststart", "/work/out.mp4")
        ]

    def test_sound_renders_in_exact_pcm_segments_encoded_by_the_join(self) -> None:
        second = NTSC_SECOND  # 48048 samples
        clips = [_clip(f"c{n}", "v1", n * second, "a", 0, second, linkId=f"l{n}") for n in range(10)]
        clips += [_clip(f"s{n}", "a1", n * second, "a", 0, second, stream="audio", linkId=f"l{n}") for n in range(10)]
        plan = _plan(_doc(clips, fps=(30000, 1001)))
        # 8 clips a segment; samples counted from absolute times, so the parts add up with no drift.
        assert plan.sound_segments == [(0, 8 * 48048), (8 * 48048, 2 * 48048)]
        sound = [step.args for step in plan.steps if step.args[-1].endswith(".wav")]
        assert [len(_inputs(args)) for args in sound] == [8, 2]
        assert all(_option(args, "-c:a") == "pcm_f32le" for args in sound)
        assert "atrim=end_sample=96096[aout]" in plan.files["sound1.txt"]
        assert plan.files["sound.txt"] == "file 'sound0.wav'\nfile 'sound1.wav'\n"
        join = plan.steps[-1].args
        assert join[:8] == ["-f", "concat", "-i", _work("segments.txt"), "-f", "concat", "-i", _work("sound.txt")]
        assert (_option(join, "-c:v"), _option(join, "-c:a")) == ("copy", "aac")

    def test_sound_segment_counts_do_not_drift_at_a_fractional_rate(self) -> None:
        # 7 frames at 30000/1001 is 11211.2 samples; each cut rounds from the render start.
        clips = [_clip(f"s{n}", "a1", n * 7 * 24_024, "a", 0, 7 * 24_024, stream="audio") for n in range(20)]
        plan = _plan(_doc(clips, fps=(30000, 1001)))
        written = [
            int(re.search(r"atrim=end_sample=(\d+)\[aout\]", plan.files[f"sound{n}.txt"])[1])  # type: ignore[index]
            for n in range(len(plan.sound_segments))
        ]
        assert len(written) == 3 and sum(written) == 20 * 7 * 24_024 * 48000 // T

    def test_every_video_segment_is_long_enough_for_a_full_reorder_delay(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A one-frame clip before a long one would make a one-frame segment.
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 1)
        clips = [_clip("b", "v1", 0, "a", 0, T // 24), _clip("c", "v1", T // 24, "a", 0, 10 * T - T // 24)]
        plan = _plan(_doc(clips))
        assert all(count >= 3 for _, count in plan.segments) and plan.frames == 240

    def test_cut_inside_a_transition_only_when_no_other_cut_will_do(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 2)
        spans = [(0, 10), (5, 20), (12, 30)]
        assert sequence_render_graph._split(spans, [5, 10, 12, 20], 0, 30, 1, set()) == [0, 12, 30]
        assert sequence_render_graph._split(spans, [5, 10, 12, 20], 0, 30, 1, {12}) == [0, 10, 30]

    def test_short_clips_inside_a_dissolve_split_the_render(self) -> None:
        # 25 one-frame clips on the top track play one after another during a dissolve below them.
        tracks = [_track("v2", "video"), _track("v1", "video")]
        clips = [_clip("A", "v1", 0, "a", 0, 2 * T), _clip("B", "v1", T, "b", 0, 2 * T)]
        clips += [_clip(f"c{n}", "v2", T + n * T // 30, "c", 0, T // 30) for n in range(25)]
        plan = _plan(_doc(clips, tracks=tracks, transitions=[_transition("dissolve", "A", "B", T)], fps=(30, 1)))
        assert len(plan.segments) > 3
        assert all(len(_inputs(step.args)) <= 8 + 2 for step in plan.steps[: len(plan.segments)])

    def test_staggered_dissolves_on_two_tracks_are_not_stacked(self) -> None:
        tracks = [_track("v1", "video"), _track("v2", "video")]
        clips, transitions = [], []
        for track, offset in (("v1", 0), ("v2", T // 2)):
            for n in range(13):
                clips.append(_clip(f"{track}c{n}", track, offset + n * T, "a", 0, 2 * T))
                if n:
                    transitions.append(_transition("dissolve", f"{track}c{n - 1}", f"{track}c{n}", T))
        assert len(_plan(_doc(clips, tracks=tracks, transitions=transitions)).segments) > 1

    def test_any_number_of_stacked_clips_decodes_only_the_top_one(self) -> None:
        tracks = [_track(f"v{n}", "video") for n in range(40)]
        clips = [_clip(f"c{n}", f"v{n}", 0, f"m{n}", 0, T) for n in range(40)]
        args, graph = _render(_doc(clips, tracks=tracks))
        assert [path for _, _, path in _inputs(args)] == ["/media/m0.mp4"]
        assert "overlay" in graph and graph.count("overlay") == 1

    def test_covered_clips_are_not_read_and_make_no_cuts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # V1 covers V2 entirely; V2's clips start and end every second beneath it.
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 1)
        tracks = [_track("v1", "video"), _track("v2", "video")]
        clips = [_clip("top", "v1", 0, "top", 0, 6 * T)]
        clips += [_clip(f"h{n}", "v2", n * T, f"h{n}", 0, T) for n in range(6)]
        plan = _plan(_doc(clips, tracks=tracks))
        assert plan.segments == [(0, 144)]
        assert [path for _, _, path in _inputs(plan.steps[0].args)] == ["/media/top.mp4"]

    def test_a_dissolve_chain_covered_in_the_middle_reads_only_its_visible_ends(self) -> None:
        # V2: 60 four-second clips joined by one-second dissolves; V1 covers all but V2's first and last clips.
        tracks = [_track("v1", "video"), _track("v2", "video")]
        chain = [_clip(f"c{k}", "v2", k * 3 * T, f"c{k}", 0, 4 * T) for k in range(60)]
        dissolves = [_transition("dissolve", f"c{k}", f"c{k + 1}", T) for k in range(59)]
        end = 59 * 3 * T + 4 * T
        cover = _clip("top", "v1", 4 * T, "top", 0, end - 8 * T)
        plan = _plan(_doc([cover, *chain], tracks=tracks, transitions=dissolves))
        reads = [path for step in plan.steps[: len(plan.segments)] for _, _, path in _inputs(step.args)]
        assert sorted(reads) == ["/media/c0.mp4", "/media/c1.mp4", "/media/c58.mp4", "/media/c59.mp4", "/media/top.mp4"]

    def test_partly_covered_clip_is_read_only_where_it_shows(self) -> None:
        # V2's B (0..3 s) shows before V1's A (1..2 s) and after it.
        tracks = [_track("v1", "video"), _track("v2", "video")]
        clips = [_clip("A", "v1", T, "a", 0, T), _clip("B", "v2", 0, "b", 0, 3 * T)]
        parsed = parse_sequence(json.dumps(_doc(clips, tracks=tracks)))
        visible = sequence_render_graph.visible_spans(
            parsed, sequence_render_graph.render_tracks(parsed.doc)[0], 0, 3 * T
        )
        assert visible == {"A": [(T, 2 * T)], "B": [(0, T), (2 * T, 3 * T)]}

    def test_too_many_short_clips_within_a_segment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # One-frame clips back to back: a segment is at least 3 frames, so it holds 3 of them.
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_CLIPS", 1)
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_INPUTS", 2)
        clips = [_clip(f"c{k}", "v1", k * T // 24, "a", 0, T // 24) for k in range(6)]
        with pytest.raises(ValueError, match="Too many very short clips close together"):
            _plan(_doc(clips))
        monkeypatch.setattr(sequence_render_graph, "MAX_SEGMENT_INPUTS", 3)
        _plan(_doc(clips))


class TestRefusals:
    def _refuses(self, doc: dict[str, Any], match: str, render_range: Optional[tuple[int, int]] = None) -> None:
        with pytest.raises(ValueError, match=match):
            _render(doc, render_range=render_range)

    def test_newer_schema_version(self) -> None:
        self._refuses({**_doc([_clip("A", "v1", 0, "a", 0, T)]), "schemaVersion": 2}, "version 2 is not supported")

    @pytest.mark.parametrize(
        ("fps", "match"),
        [((7, 1), "Frame rate"), ((720000, 1), "Frame rate"), ((1, 3600), "Frame rate"), ((24, 0), "greater than 0")],
    )
    def test_unsupported_frame_rate(self, fps: tuple[int, int], match: str) -> None:
        self._refuses(_doc([_clip("A", "v1", 0, "a", 0, T)], fps=fps), match)

    @pytest.mark.parametrize("size", [(0, 1080), (8192, 4320), (7680, 4322)])
    def test_unsupported_size(self, size: tuple[int, int]) -> None:
        self._refuses(_doc([_clip("A", "v1", 0, "a", 0, T)], size=size), "size")

    def test_no_format(self) -> None:
        self._refuses({**_doc([_clip("A", "v1", 0, "a", 0, T)]), "format": None}, "no format")

    def test_overlap_without_transition(self) -> None:
        clips = [_clip("A", "v1", 0, "a", 0, 2 * T), _clip("B", "v1", T, "b", 0, 2 * T)]
        self._refuses(_doc(clips), "overlaps")

    def test_transition_that_does_not_match_the_overlap(self) -> None:
        clips = [_clip("A", "v1", 0, "a", 0, 2 * T), _clip("B", "v1", T, "b", 0, 2 * T)]
        self._refuses(_doc(clips, transitions=[_transition("dissolve", "A", "B", T // 2)]), "overlap")

    def test_overlap_reaching_past_the_neighbour(self) -> None:
        # A->B and B->C each match, but C also overlaps A.
        clips = [
            _clip("A", "v1", 0, "a", 0, 2 * T),
            _clip("B", "v1", T, "b", 0, T + T // 2),
            _clip("C", "v1", 3 * T // 2, "c", 0, T),
        ]
        transitions = [_transition("dissolve", "A", "B", T), _transition("dissolve", "B", "C", T)]
        self._refuses(_doc(clips, transitions=transitions), "overlaps")

    def test_clip_stream_must_match_its_track(self) -> None:
        self._refuses(_doc([_clip("A", "a1", 0, "a", 0, T)]), "audio track")

    @pytest.mark.parametrize(
        "clip",
        [
            _clip("A", "v1", 1, "a", 0, T),
            _clip("A", "v1", 0, "a", 1, T),
            _clip("A", "v1", 0, "a", 0, T + 1),
            _clip("A", "v1", 0, "a", 0, T, fadeIn=1),
        ],
    )
    def test_off_the_frame_grid(self, clip: dict[str, Any]) -> None:
        self._refuses(_doc([clip]), "off the sequence frame grid")

    def test_transition_or_range_off_the_frame_grid(self) -> None:
        clips = [_clip("A", "v1", 0, "a", 0, 2 * T), _clip("B", "v1", 3 * T // 2, "b", 0, 2 * T)]
        doc = _doc(clips, transitions=[_transition("dissolve", "A", "B", T // 2)])
        doc["transitions"][0]["duration"] += 1
        self._refuses(doc, "off the sequence frame grid")
        self._refuses(_doc(clips[:1]), "off the sequence frame grid", render_range=(0, T + 1))

    def test_duplicate_track_ids(self) -> None:
        tracks = [_track("t", "video"), _track("t", "audio")]
        self._refuses(_doc([_clip("A", "t", 0, "a", 0, T, stream="audio")], tracks=tracks), "share an id")

    def test_unknown_track(self) -> None:
        self._refuses(_doc([_clip("A", "nope", 0, "a", 0, T)]), "unknown track")

    def test_empty_source_span(self) -> None:
        self._refuses(_doc([_clip("A", "v1", 0, "a", T, T)]), "in must precede out")

    def test_too_many_clips(self) -> None:
        clips = [_clip(f"c{n}", "v1", n * T, "a", 0, T) for n in range(501)]
        self._refuses(_doc(clips), "at most 500")

    def test_render_longer_than_four_hours(self) -> None:
        doc = _doc([_clip("A", "v1", 0, "a", 0, 5 * 3600 * T)])
        self._refuses(doc, "at most 4 hours")
        _render(doc, render_range=(0, 4 * 3600 * T))  # a range within the cap renders

    def test_huge_tick_values_are_refused_not_overflowed(self) -> None:
        self._refuses(_doc([_clip("A", "v1", 10**400, "a", 0, T)]), "less than or equal")

    @pytest.mark.parametrize("render_range", [(2 * T, 3 * T), (T, T), (T // 2, 0)])
    def test_bad_range(self, render_range: tuple[int, int]) -> None:
        self._refuses(_doc([_clip("A", "v1", 0, "a", 0, 2 * T)]), "range", render_range=render_range)


def _region(
    region_id: str, track: str, start: int, duration: int, ats: list[int], videos: list[Optional[str]]
) -> dict[str, Any]:
    """A free region; segment ``i`` has one candidate, accepted, with video ``videos[i]`` (``None``: nothing accepted)."""
    return {
        "id": region_id,
        "kind": "free",
        "attach": None,
        "prompt": "",
        "settings": None,
        "trackId": track,
        "start": start,
        "duration": duration,
        "keyframes": [
            {"id": f"{region_id}-k{i}", "at": at, "image": {"imageName": "x.png"}} for i, at in enumerate(ats)
        ],
        "segments": [
            {
                "id": f"{region_id}-s{i}",
                "acceptedCandidateId": f"{region_id}-c{i}" if video else None,
                "candidates": [{"id": f"{region_id}-c{i}", "queueItemId": "q", "seed": 1, "videoName": video}],
            }
            for i, video in enumerate(videos)
        ],
    }


class TestRegions:
    def _placed(self, doc: dict[str, Any], picture_ends: dict[str, int]) -> dict[str, tuple[int, int, int, str]]:
        parsed = place_regions(parse_sequence(json.dumps(doc)), picture_ends)
        return {c.id: (c.start, c.source.in_, c.source.out, c.source.videoName) for c in parsed.doc.clips}

    def test_accepted_segment_plays_its_video_from_0_at_the_region_start(self) -> None:
        doc = _doc([_clip("A", "v1", 0, "a", 0, T)], regions=[_region("R", "v1", T, 2 * T, [], ["g"])])
        assert self._placed(doc, {"g": 5 * T})["R-s0"] == (T, 0, 2 * T, "g")
        args, _ = _render(doc, picture_ends={"g": 5 * T})
        assert ("", "3.000000", "/media/g.mp4") in _inputs(args)
        assert parse_sequence(json.dumps(doc)).end == 3 * T

    def test_only_the_accepted_second_segment_renders(self) -> None:
        doc = _doc(
            [_clip("A", "v1", 0, "a", 0, T)], regions=[_region("R", "v1", 2 * T, 3 * T, [0, T, 3 * T], [None, "g"])]
        )
        placed = self._placed(doc, {"g": 5 * T})
        assert "R-s0" not in placed and placed["R-s1"] == (3 * T, 0, 2 * T, "g")
        args, _ = _render(doc, picture_ends={"g": 5 * T})
        assert [path for _, _, path in _inputs(args)] == ["/media/a.mp4", "/media/g.mp4"]

    def test_short_video_plays_its_whole_frames_then_a_gap(self) -> None:
        # 24 fps: a frame is 30000 ticks; 1.5 s plus a part of a frame floors to 36 frames.
        doc = _doc([_clip("A", "v1", 0, "a", 0, T)], regions=[_region("R", "v1", T, 2 * T, [], ["g"])])
        parsed = place_regions(parse_sequence(json.dumps(doc)), {"g": 1_080_000 + 12_345})
        clip = next(c for c in parsed.doc.clips if c.id == "R-s0")
        assert (clip.start, clip.source.out, parsed.end) == (T, 1_080_000, T + 1_080_000)

    def test_unaccepted_region_is_a_gap_that_does_not_extend_the_sequence(self) -> None:
        region = _region("R", "v1", 2 * T, 2 * T, [], ["g"])
        region["segments"][0]["acceptedCandidateId"] = "gone"
        unrendered = _region("S", "v1", 5 * T, T, [], [None])
        doc = _doc([_clip("A", "v1", 0, "a", 0, T)], regions=[region, unrendered])
        parsed = parse_sequence(json.dumps(doc))
        assert [c.id for c in parsed.doc.clips] == ["A"] and parsed.end == T

    def test_region_on_a_hidden_track_is_not_drawn(self) -> None:
        tracks = [_track("v1", "video"), _track("v2", "video", off=True), _track("a1", "audio")]
        doc = _doc([_clip("A", "v1", 0, "a", 0, 2 * T)], tracks=tracks, regions=[_region("R", "v2", 0, T, [], ["g"])])
        args, _ = _render(doc)
        assert [path for _, _, path in _inputs(args)] == ["/media/a.mp4"]

    def test_take_on_a_higher_track_covers_the_clip_below_and_its_gap_does_not(self) -> None:
        tracks = [_track("v1", "video"), _track("v2", "video")]
        below = _clip("B", "v2", 0, "b", 0, 3 * T)
        # Whole cover: B is never read.
        doc = _doc([below], tracks=tracks, regions=[_region("R", "v1", 0, 3 * T, [], ["g"])])
        args, _ = _render(doc, picture_ends={"g": 5 * T})
        assert [path for _, _, path in _inputs(args)] == ["/media/g.mp4"]
        # Segment 1 is a gap and the take of segment 0 has only 0.5 s of picture: B shows from 0.5 s on.
        doc = _doc([below], tracks=tracks, regions=[_region("R", "v1", 0, 2 * T, [0, T, 2 * T], ["g", None])])
        parsed = place_regions(parse_sequence(json.dumps(doc)), {"g": T // 2})
        visible = sequence_render_graph.visible_spans(
            parsed, sequence_render_graph.render_tracks(parsed.doc)[0], 0, 3 * T
        )
        assert visible == {"R-s0": [(0, T // 2)], "B": [(T // 2, 3 * T)]}

    def test_saved_document_has_no_region_clips(self) -> None:
        doc = _doc([_clip("A", "v1", 0, "a", 0, T)], regions=[_region("R", "v1", T, T, [], ["g"])])
        assert [c.id for c in parse_sequence(json.dumps(doc)).saved.clips] == ["A"]

    def test_wrong_segment_count_is_refused(self) -> None:
        doc = _doc([_clip("A", "v1", 0, "a", 0, T)], regions=[_region("R", "v1", T, 2 * T, [0, T, 2 * T], ["g"])])
        with pytest.raises(ValueError, match="needs 2 segments"):
            parse_sequence(json.dumps(doc))

    def test_a_transition_into_a_take_is_refused(self) -> None:
        doc = _doc(
            [_clip("B", "v1", 3 * T, "b", 0, T)],
            regions=[_region("R", "v1", 0, 3 * T, [], ["g"])],
            transitions=[_transition("dissolve", "R-s0", "B", T // 2)],
        )
        with pytest.raises(ValueError, match="missing clip"):
            parse_sequence(json.dumps(doc))

    def test_a_clip_sharing_an_unaccepted_segment_id_keeps_its_own_name(self) -> None:
        doc = _doc([_clip("R-s0", "v1", 0, "a", 0, T)], regions=[_region("R", "v1", 2 * T, T, [], [None])])
        assert sequence_render_graph.clip_label(parse_sequence(json.dumps(doc)).doc, "R-s0") == "Clip R-s0"

    def test_region_over_a_clip_is_refused(self) -> None:
        doc = _doc([_clip("A", "v1", 0, "a", 0, 2 * T)], regions=[_region("R", "v1", T, 2 * T, [], ["g"])])
        with pytest.raises(ValueError, match="overlaps"):
            parse_sequence(json.dumps(doc))

    def test_extension_take_plays_from_its_offset(self) -> None:
        # The run's video holds the 1 s of source first; only the frames after it are the extension.
        region = _region("R", "v1", T, 2 * T, [], ["g"])
        region["kind"] = "extend"
        region["segments"][0]["candidates"][0]["in"] = T
        doc = _doc([_clip("A", "v1", 0, "a", 0, T)], regions=[region])
        assert self._placed(doc, {"g": 5 * T})["R-s0"] == (T, T, 3 * T, "g")
        # A video only as long as its source part leaves nothing to play.
        assert "R-s0" not in self._placed(doc, {"g": T})

    def test_generated_transition_is_its_bridge_region_or_a_gap(self) -> None:
        clips = [_clip("A", "v1", 0, "a", 0, T), _clip("B", "v1", 2 * T, "b", 0, T)]
        bridge = _region("R", "v1", T, T, [0, T], ["g"])
        bridge["kind"] = "bridge"
        transition = {**_transition("generate", "A", "B", T), "regionId": "R"}
        args, _ = _render(_doc(clips, transitions=[transition], regions=[bridge]), picture_ends={"g": 5 * T})
        assert [path for _, _, path in _inputs(args)] == ["/media/a.mp4", "/media/g.mp4", "/media/b.mp4"]

        bridge["segments"][0]["acceptedCandidateId"] = None
        args, _ = _render(_doc(clips, transitions=[transition], regions=[bridge]))
        assert [path for _, _, path in _inputs(args)] == ["/media/a.mp4", "/media/b.mp4"]
