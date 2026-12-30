"""Parse a timeline sequence document and turn it into the ffmpeg runs that render it.

The document is the webv2 sequence contract (``features/sequence/core/document.ts``). It arrives from
the client, so it is untrusted: :func:`parse_sequence` refuses anything the render depends on that is
broken. :func:`build_render_plan` is pure: document, source probes, range and mode in, ffmpeg
arguments and filter graphs out.

Time is integer ticks, ``TICKS_PER_SECOND`` per second. Tracks are listed top to bottom as the
timeline shows them: the first video track is the top layer and covers the ones below it. Every layer is
an opaque full frame (letterboxed on black), so only the parts of a clip no higher clip covers are
decoded; at any instant one chain of clips is visible.
"""

import json
import os
from dataclasses import dataclass, replace
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from invokeai.app.util.h264_splice import MIN_ENCODED_FRAMES
from invokeai.app.util.video_audio import AAC_ENCODE_ARGS
from invokeai.app.util.video_ingest import MediaProbe

TICKS_PER_SECOND = 720_000
AUDIO_RATE = 48_000
_TICKS_PER_SAMPLE = TICKS_PER_SECOND // AUDIO_RATE
# Samples decoded before each audio read and dropped, so a seek's first frame is not heard.
AUDIO_PREROLL = AUDIO_RATE // 10
MAX_CLIPS = 500
# A video segment decodes the visible clips it overlaps at once; a segment grows while it needs at most this many.
MAX_SEGMENT_CLIPS = 8
# A video segment is at least MIN_ENCODED_FRAMES frames, so very short clips close together all land in one;
# this bounds the decoders that can force open at once.
MAX_SEGMENT_INPUTS = 48
# A rendered span (the whole sequence or the range) longer than this is refused.
MAX_RENDER_TICKS = 4 * 3600 * TICKS_PER_SECOND
# Every tick count stays an exact float, so huge client integers are refused instead of overflowing.
MAX_TICKS = 2**53
MAX_FPS = 240
MAX_PIXELS = 7680 * 4320
MAX_SIDE = 7680
# A short fade at every clip edge keeps a cut into or out of sound from clicking.
EDGE_FADE_TICKS = TICKS_PER_SECOND // 200
# shortcut: a sound read starting before this many samples decodes from the file start instead of seeking, since
# an MP4 seek follows the picture and drops sound before its first packet; probe the first video packet's time
# if a source's picture can start later than this.
AUDIO_SEEK_FLOOR = 10 * AUDIO_RATE

RenderMode = Literal["preview", "high_quality"]
_BLENDS = {"dissolve": "fade", "dip": "fadeblack", "wipe": "wipeleft"}
_MODES: dict[str, tuple[str, int, str]] = {"preview": ("veryfast", 28, "128k"), "high_quality": ("slow", 18, "192k")}


class _Model(BaseModel):
    # Keys this render does not read are kept, so the saved copy is the whole document.
    model_config = ConfigDict(extra="allow")


class FrameRate(_Model):
    num: int = Field(gt=0)
    den: int = Field(gt=0)


class Format(_Model):
    fps: FrameRate
    width: int
    height: int


class Track(_Model):
    id: str
    name: str = ""
    kind: Literal["video", "audio"]
    off: bool
    solo: bool


class Source(_Model):
    videoName: str = Field(min_length=1)
    stream: Literal["video", "audio"]
    in_: int = Field(alias="in", ge=0, le=MAX_TICKS)
    out: int = Field(ge=0, le=MAX_TICKS)


class Clip(_Model):
    id: str
    trackId: str
    start: int = Field(ge=0, le=MAX_TICKS)
    source: Source
    linkId: Optional[str] = None
    gainDb: Optional[float] = Field(default=None, ge=-200, le=60)
    fadeIn: Optional[int] = Field(default=None, ge=0, le=MAX_TICKS)
    fadeOut: Optional[int] = Field(default=None, ge=0, le=MAX_TICKS)

    @property
    def length(self) -> int:
        return self.source.out - self.source.in_

    @property
    def end(self) -> int:
        return self.start + self.length


class Transition(_Model):
    id: str
    type: Literal["dissolve", "dip", "wipe", "cut", "generate"]
    fromClipId: str
    toClipId: str
    duration: int = Field(ge=0, le=MAX_TICKS)


class Keyframe(_Model):
    at: int = Field(ge=0, le=MAX_TICKS)


class Candidate(_Model):
    id: str
    videoName: Optional[str] = Field(default=None, min_length=1)
    # Ticks into the video where the take starts: an extension's video holds its source first.
    in_: int = Field(default=0, alias="in", ge=0, le=MAX_TICKS)


class Segment(_Model):
    id: str
    acceptedCandidateId: Optional[str] = None
    candidates: list[Candidate]


class Region(_Model):
    id: str
    trackId: str
    start: int = Field(ge=0, le=MAX_TICKS)
    duration: int = Field(gt=0, le=MAX_TICKS)
    prompt: str = ""
    keyframes: list[Keyframe]
    segments: list[Segment]


class SequenceDocument(_Model):
    schemaVersion: Literal[1]
    id: str
    format: Optional[Format]
    tracks: list[Track]
    clips: list[Clip] = Field(max_length=MAX_CLIPS)
    transitions: list[Transition]
    # Only accepted segments render, as video-only clips (see _region_clips); the rest of a region is a gap.
    regions: list[Region]


def _region_clips(doc: SequenceDocument) -> list[Clip]:
    """Each accepted segment as a clip on its region's track that plays its video from its take's ``in`` for the
    segment's length.

    Segment ``i`` covers region ticks between keyframes ``i`` and ``i + 1`` when the region has two or more,
    else the whole region. A segment whose accepted candidate is missing or has no video is a gap.
    The clip takes the segment's id; :func:`place_regions` shortens it to its video once that is probed.
    """
    clips: list[Clip] = []
    for region in doc.regions:
        ats = [k.at for k in region.keyframes] if len(region.keyframes) >= 2 else [0, region.duration]
        if len(region.segments) != len(ats) - 1:
            raise ValueError(f"Region {region.id} needs {len(ats) - 1} segments")
        for a, b, segment in zip(ats, ats[1:], region.segments, strict=False):
            take = next((c for c in segment.candidates if c.id == segment.acceptedCandidateId), None)
            if take is not None and take.videoName is not None:
                source = Source.model_validate(
                    {"videoName": take.videoName, "stream": "video", "in": take.in_, "out": take.in_ + b - a}
                )
                clips.append(Clip(id=segment.id, trackId=region.trackId, start=region.start + a, source=source))
    return clips


def clip_label(doc: SequenceDocument, clip_id: str) -> str:
    """How a message names a clip. A region take has no clip the user sees: name the take and its region."""
    for region in doc.regions:
        for index, segment in enumerate(region.segments):
            take = next((i for i, c in enumerate(segment.candidates, 1) if c.id == segment.acceptedCandidateId), None)
            if segment.id != clip_id or take is None:
                continue
            part = f" (segment {index + 1})" if len(region.segments) > 1 else ""
            if region.prompt.strip():
                prompt = " ".join(region.prompt.split())
                where = f'"{prompt[:40]}..."' if len(prompt) > 40 else f'"{prompt}"'
            else:
                track = next((t.name or t.id for t in doc.tracks if t.id == region.trackId), region.trackId)
                where = f"at {region.start / TICKS_PER_SECOND:.1f} s on track {track}"
            return f"Take {take} of region {where}{part}"
    return f"Clip {clip_id}"


@dataclass(frozen=True)
class Join:
    """A blending transition: ``to`` starts ``duration`` before ``from`` ends, on the same track."""

    type: str
    from_id: str
    to_id: str
    duration: int


@dataclass(frozen=True)
class ParsedSequence:
    doc: SequenceDocument
    """The document to render: its clips include one per accepted region segment."""
    saved: SequenceDocument
    """The document as the client sent it."""
    region_clip_ids: frozenset[str]
    joins: list[Join]
    """Video joins, then the joins between their linked audio partners."""
    end: int
    """Ticks: the end of the last clip on any track."""


def parse_sequence(text: str) -> ParsedSequence:
    """Validate the document as far as the render relies on it. Raises ValueError with the reason."""
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("The sequence must be a JSON object")
    version = raw.get("schemaVersion")
    if version != 1:
        raise ValueError(f"Sequence schema version {version!r} is not supported; this InvokeAI renders version 1")
    saved = SequenceDocument.model_validate(raw)
    region_clips = _region_clips(saved)
    if len(saved.clips) + len(region_clips) > MAX_CLIPS:
        raise ValueError(f"The sequence has more than {MAX_CLIPS} clips and accepted region segments")
    doc = saved.model_copy(update={"clips": [*saved.clips, *region_clips]})

    fmt = doc.format
    if fmt is None:
        raise ValueError("The sequence has no format; add a clip first")
    fps = fmt.fps
    if (TICKS_PER_SECOND * fps.den) % fps.num or not fps.den <= fps.num <= MAX_FPS * fps.den:
        raise ValueError(f"Frame rate {fps.num}/{fps.den} is not supported")
    w, h = fmt.width, fmt.height
    if w <= 0 or h <= 0 or max(w, h) > MAX_SIDE or w * h > MAX_PIXELS:
        raise ValueError(f"Sequence size {w}x{h} is not supported: it must be at most 7680x4320")

    # Like the timeline, every time must fall on a frame: a sub-frame clip would still need its own decoder.
    frame = frame_ticks(fmt)
    on_grid = [t for c in doc.clips for t in (c.start, c.source.in_, c.source.out, c.fadeIn or 0, c.fadeOut or 0)]
    if any(t % frame for t in [*on_grid, *(transition.duration for transition in doc.transitions)]):
        raise ValueError("A clip or transition is off the sequence frame grid")

    tracks = {track.id: track for track in doc.tracks}
    if len(tracks) != len(doc.tracks):
        raise ValueError("Two tracks share an id")
    clips = {clip.id: clip for clip in doc.clips}
    if len(clips) != len(doc.clips):
        raise ValueError("Two clips share an id")
    for clip in doc.clips:
        track = tracks.get(clip.trackId)
        if track is None:
            raise ValueError(f"Clip {clip.id} is on unknown track {clip.trackId}")
        if track.kind != clip.source.stream:
            raise ValueError(f"Clip {clip.id} carries {clip.source.stream} but is on a {track.kind} track")
        if clip.length <= 0:
            raise ValueError(f"Clip {clip.id} source in must precede out")
    if not doc.clips:
        raise ValueError("The sequence has no clips to render")

    joins: list[Join] = []
    for transition in doc.transitions:
        # A generated transition's clips do not overlap: its bridge region renders between them, or a gap.
        if transition.type in ("cut", "generate") or transition.duration == 0:
            continue
        a, b = clips.get(transition.fromClipId), clips.get(transition.toClipId)
        # A take is shortened to its picture after parsing, which would leave the join stale.
        if a is None or b is None or {a.id, b.id} & {clip.id for clip in region_clips}:
            raise ValueError(f"Transition {transition.id} references a missing clip")
        if a.id == b.id or a.trackId != b.trackId or a.source.stream != "video":
            raise ValueError(f"Transition {transition.id} must join two clips on one video track")
        if transition.duration > min(a.length, b.length):
            raise ValueError(f"Transition {transition.id} is longer than a clip it joins")
        if b.start != a.end - transition.duration:
            raise ValueError(f"Transition {transition.id} does not match its clips' overlap")
        joins.append(Join(transition.type, a.id, b.id, transition.duration))

    for join in list(joins):
        a, b = _partner(doc, clips[join.from_id]), _partner(doc, clips[join.to_id])
        if a and b and a.trackId == b.trackId and b.start == a.end - join.duration:
            joins.append(Join(join.type, a.id, b.id, join.duration))

    starts = [join.from_id for join in joins]
    ends = [join.to_id for join in joins]
    if len(set(starts)) != len(starts) or len(set(ends)) != len(ends):
        raise ValueError("A clip edge has more than one transition")
    joined = {(join.from_id, join.to_id) for join in joins}
    used = {clip.trackId for clip in doc.clips}
    for track in (track for track in doc.tracks if track.id in used):
        on_track = clips_on_track(doc, track.id, joins)
        earlier_end = 0
        for prev, clip in zip([None, *on_track], on_track, strict=False):
            if clip.start < earlier_end or (prev and clip.start < prev.end and (prev.id, clip.id) not in joined):
                raise ValueError(f"Clip {clip.id} overlaps another clip on its track without a transition")
            if prev:
                earlier_end = max(earlier_end, prev.end)

    region_ids = frozenset(clip.id for clip in region_clips)
    return ParsedSequence(doc, saved, region_ids, joins, max(clip.end for clip in doc.clips))


def place_regions(parsed: ParsedSequence, picture_ends: dict[str, int]) -> ParsedSequence:
    """Shorten each region clip to its video's picture, floored to the frame grid; the rest of its segment is a gap.

    ``picture_ends`` is in ticks by video name; a video missing from it keeps its whole segment.
    """
    assert parsed.doc.format is not None
    frame = frame_ticks(parsed.doc.format)
    clips: list[Clip] = []
    for clip in parsed.doc.clips:
        picture_end = picture_ends.get(clip.source.videoName)
        if clip.id in parsed.region_clip_ids and picture_end is not None:
            out = min(clip.source.out, picture_end // frame * frame)
            if out <= clip.source.in_:
                continue
            clip = clip.model_copy(update={"source": clip.source.model_copy(update={"out": out})})
        clips.append(clip)
    doc = parsed.doc.model_copy(update={"clips": clips})
    return replace(parsed, doc=doc, end=max((clip.end for clip in clips), default=0))


def clips_on_track(doc: SequenceDocument, track_id: str, joins: list[Join]) -> list[Clip]:
    """The track's clips in time order; a transition that covers a whole clip still puts its ``from`` first."""
    to_ids = {join.to_id for join in joins}
    return sorted((c for c in doc.clips if c.trackId == track_id), key=lambda c: (c.start, c.id in to_ids))


def _partner(doc: SequenceDocument, clip: Clip) -> Optional[Clip]:
    if clip.linkId is None:
        return None
    return next((other for other in doc.clips if other.linkId == clip.linkId and other.source.stream == "audio"), None)


def _s(ticks: float) -> str:
    return f"{ticks / TICKS_PER_SECOND:.6f}"


def output_size(fmt: Format, mode: RenderMode) -> tuple[int, int]:
    """The rendered size: even, as yuv420p needs, so an odd format (from an odd first clip) loses a line."""
    if mode == "high_quality":
        return max(2, fmt.width // 2 * 2), max(2, fmt.height // 2 * 2)
    return max(2, fmt.width // 4 * 2), max(2, fmt.height // 4 * 2)


def frame_ticks(fmt: Format) -> int:
    """Ticks per frame; whole for every allowed frame rate."""
    return TICKS_PER_SECOND * fmt.fps.den // fmt.fps.num


def render_tracks(doc: SequenceDocument) -> tuple[list[Track], list[Track]]:
    """The video and audio tracks that are rendered: holding a clip, not off, and only soloed audio tracks if any
    is soloed, even an empty one."""
    # Tracks are not capped but clips are: planning cost must follow the clips.
    used = {clip.trackId for clip in doc.clips}
    video = [t for t in doc.tracks if t.kind == "video" and not t.off and t.id in used]
    audio = [t for t in doc.tracks if t.kind == "audio" and not t.off and t.id in used]
    if any(t.solo for t in doc.tracks if t.kind == "audio"):
        audio = [t for t in audio if t.solo]
    return video, audio


def render_span(parsed: ParsedSequence, render_range: Optional[tuple[int, int]]) -> tuple[int, int]:
    """The ticks ``[start, end)`` to render, a range end past the sequence end cut to it. Raises ValueError for an
    empty, outside or overlong span."""
    r0, r1 = render_range or (0, parsed.end)
    assert parsed.doc.format is not None
    if r0 % frame_ticks(parsed.doc.format) or r1 % frame_ticks(parsed.doc.format):
        raise ValueError("The render range is off the sequence frame grid")
    # The client measures a take by its container, which can outlast the picture this end is measured by.
    r1 = min(r1, parsed.end) if r0 < parsed.end else r1
    if not 0 <= r0 < r1 <= parsed.end:
        raise ValueError(f"Render range {r0}-{r1} is outside the sequence (0-{parsed.end}) or empty")
    if r1 - r0 > MAX_RENDER_TICKS:
        raise ValueError("A render can be at most 4 hours long; render a shorter range")
    return r0, r1


def _chains(clips: list[Clip], joins: dict[str, Join]) -> list[list[Clip]]:
    """Split one track's clips (sorted by start) into runs joined by blending transitions."""
    chains: list[list[Clip]] = []
    for clip in clips:
        if chains and joins.get(chains[-1][-1].id) is not None and joins[chains[-1][-1].id].to_id == clip.id:
            chains[-1].append(clip)
        else:
            chains.append([clip])
    return chains


@dataclass(frozen=True)
class RenderStep:
    args: list[str]
    seconds: float
    """Length of what the step writes: its timeout, and how its ``out_time`` maps to progress."""
    weight: float
    """Its share of the whole job's progress."""


@dataclass(frozen=True)
class RenderPlan:
    files: dict[str, str]
    """Text files to write into the work directory before the steps run, by name."""
    steps: list[RenderStep]
    """ffmpeg runs in order: video segments, sound segments, then the join that writes the output."""
    segments: list[tuple[int, int]]
    """Each video segment's first frame and frame count."""
    sound_segments: list[tuple[int, int]]
    """Each sound segment's first sample and sample count, at AUDIO_RATE from the render start."""

    @property
    def frames(self) -> int:
        return sum(count for _, count in self.segments)


def _subtract(span: tuple[int, int], covered: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """``span`` less ``covered`` (sorted, disjoint spans)."""
    at, end = span
    parts: list[tuple[int, int]] = []
    for s, e in covered:
        if s >= end:
            break
        if e <= at:
            continue
        if s > at:
            parts.append((at, s))
        at = max(at, e)
    if at < end:
        parts.append((at, end))
    return parts


def visible_spans(
    parsed: ParsedSequence, video_tracks: list[Track], r0: int, r1: int
) -> dict[str, list[tuple[int, int]]]:
    """Each rendered video clip's visible parts within ``[r0, r1)``, by clip id: its span less the spans of
    clips on the tracks above it. Every layer is an opaque full frame, so nothing below a clip shows."""
    visible: dict[str, list[tuple[int, int]]] = {}
    covered: list[tuple[int, int]] = []
    for track in video_tracks:
        spans = []
        for c in parsed.doc.clips:
            if c.trackId == track.id and c.start < r1 and c.end > r0:
                span = (max(c.start, r0), min(c.end, r1))
                visible[c.id] = _subtract(span, covered)
                spans.append(span)
        merged: list[tuple[int, int]] = []
        for s, e in sorted(covered + spans):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        covered = merged
    return visible


def _split(
    spans: list[tuple[int, int]], cuts: list[int], lo: int, hi: int, min_length: int, avoid: set[int]
) -> list[int]:
    """Cut ``[lo, hi)`` at some of ``cuts`` so each part overlaps at most MAX_SEGMENT_CLIPS ``spans``.

    Each part grows to the last cut that keeps it within the bound (or takes the first cut if none
    does); a cut in ``avoid`` is used only when no other cut in that reach is. No part is shorter than
    ``min_length``. Returns the part boundaries, ``lo`` and ``hi`` included.
    """

    def count(a: int, b: int) -> int:
        return sum(1 for s, e in spans if s < b and e > a)

    bounds = [lo]
    while True:
        first = bounds[-1]
        if count(first, hi) <= MAX_SEGMENT_CLIPS:
            break
        reach: list[int] = []
        for cut in cuts:
            if cut - first < min_length or hi - cut < min_length:
                continue
            if reach and count(first, cut) > MAX_SEGMENT_CLIPS:
                break
            reach.append(cut)
        if not reach:
            break
        preferred = [cut for cut in reach if cut not in avoid]
        bounds.append((preferred or reach)[-1])
    return [*bounds, hi]


def _video_segments(
    parsed: ParsedSequence, visible: dict[str, list[tuple[int, int]]], r0: int, r1: int, frame: int
) -> list[int]:
    """Whole-frame video segment boundaries (frame numbers from ``r0``), cut where clips come into or out of view.

    A cut inside a transition is rendered correctly (each side renders the whole crossfade and
    trims it) but wastes decoding, so it is avoided when another cut will do. Every segment has at
    least MIN_ENCODED_FRAMES frames: x264 gives a shorter one a smaller reorder delay, and the stream-copy
    join would then squeeze its timestamps.
    """
    frames = -(-(r1 - r0) // frame)
    # A clip covered in the middle counts once for each visible part: a segment may hold a little less.
    spans = [span for parts in visible.values() for span in parts]
    by_id = {c.id: c for c in parsed.doc.clips if c.id in visible}
    blends = [(by_id[j.to_id].start, by_id[j.to_id].start + j.duration) for j in parsed.joins if j.to_id in by_id]
    cuts = sorted({r0 + (edge - r0) // frame * frame for span in spans for edge in span} - {r0})
    cuts = [cut for cut in cuts if cut < r0 + frames * frame]
    avoid = {cut for cut in cuts if any(a < cut < b for a, b in blends)}
    bounds = _split(spans, cuts, r0, r0 + frames * frame, MIN_ENCODED_FRAMES * frame, avoid)
    return [(bound - r0) // frame for bound in bounds]


def _sample(ticks: int) -> int:
    return ticks * AUDIO_RATE // TICKS_PER_SECOND


class _Inputs:
    """One ffmpeg command's inputs: a single-threaded read of each clip span, seeked unless it starts at 0."""

    def __init__(self, paths: dict[str, str]) -> None:
        self.paths = paths
        self.args: list[str] = []
        self.count = 0

    def add(self, clip: Clip, source_at: int, length: int) -> int:
        # One decoding thread per input: every input's decoder stays open for the whole command.
        self.args += ["-threads", "1", *(("-ss", _s(source_at)) if source_at else ())]
        self.args += ["-t", _s(length), "-i", self.paths[clip.source.videoName]]
        self.count += 1
        return self.count - 1


def build_render_plan(
    parsed: ParsedSequence,
    paths: dict[str, str],
    probes: dict[str, MediaProbe],
    picture_ends: dict[str, int],
    render_range: Optional[tuple[int, int]],
    mode: RenderMode,
    work_dir: str,
    output: str,
) -> RenderPlan:
    """The ffmpeg runs that render the sequence to ``output``, using ``work_dir`` for their files.

    Picture and sound each render in segments, so a run only decodes the clips of its segment.
    Video segments are encoded alike with an exact whole number of frames and joined by stream copy;
    sound segments are PCM with an exact number of samples, joined and encoded to AAC once by the
    same final run.

    ``paths``, ``probes`` and ``picture_ends`` are keyed by video name, for the sources of rendered tracks;
    ``picture_ends`` is where each source's picture ends, in ticks, when known.
    ``render_range`` is ticks ``[start, end)``, ``None`` for the whole sequence.
    """
    doc = parsed.doc
    assert doc.format is not None
    rate = doc.format.fps
    fps = f"{rate.num}/{rate.den}"
    frame = TICKS_PER_SECOND * rate.den // rate.num
    r0, r1 = render_span(parsed, render_range)
    width, height = output_size(doc.format, mode)
    preset, crf, audio_bitrate = _MODES[mode]
    video_tracks, audio_tracks = render_tracks(doc)

    def work(name: str) -> str:
        return os.path.join(work_dir, name)

    files: dict[str, str] = {}
    steps: list[RenderStep] = []
    visible = visible_spans(parsed, video_tracks, r0, r1)
    bounds = _video_segments(parsed, visible, r0, r1, frame)
    segments = [(a, b - a) for a, b in zip(bounds, bounds[1:], strict=False)]
    for n, (first, count) in enumerate(segments):
        s0 = r0 + first * frame
        inputs = _Inputs(paths)
        graph = _video_graph(
            parsed, video_tracks, visible, (s0, s0 + count * frame), r1, (width, height), rate, picture_ends, inputs
        )
        if inputs.count > MAX_SEGMENT_INPUTS:
            raise ValueError(
                f"Too many very short clips close together: {inputs.count} video clips fall within a few frames "
                f"of each other (at most {MAX_SEGMENT_INPUTS}); lengthen or remove some"
            )
        files[f"segment{n}.txt"] = graph
        args = [*inputs.args, "-/filter_complex", work(f"segment{n}.txt"), "-map", "[vout]", "-an"]
        args += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", fps]
        args += ["-frames:v", str(count), work(f"segment{n}.mp4")]
        seconds = count * frame / TICKS_PER_SECOND
        steps.append(RenderStep(args, seconds, seconds))
    # Names relative to a list resolve beside it, which the concat demuxer accepts as safe.
    files["segments.txt"] = "".join(f"file 'segment{n}.mp4'\n" for n in range(len(segments)))

    has_audio = {name: probe.has_audio for name, probe in probes.items()}
    mono = {name for name, probe in probes.items() if probe.audio_channels == "mono"}
    audio_ids = {track.id for track in audio_tracks}
    sounding = [
        c for c in doc.clips if c.trackId in audio_ids and has_audio[c.source.videoName] and c.start < r1 and c.end > r0
    ]
    sound: list[tuple[int, int]] = []
    if sounding:
        spans = [(max(c.start, r0), min(c.end, r1)) for c in sounding]
        cuts = sorted({edge for span in spans for edge in span} - {r0, r1})
        # PCM joins cleanly anywhere; the floor only keeps runs from being uselessly short.
        sound_bounds = _split(spans, cuts, r0, r1, TICKS_PER_SECOND // 10, set())
        for n, (a, b) in enumerate(zip(sound_bounds, sound_bounds[1:], strict=False)):
            inputs = _Inputs(paths)
            files[f"sound{n}.txt"] = _audio_graph(parsed, sounding, (a, b), r0, mono, inputs)
            args = [*inputs.args, "-/filter_complex", work(f"sound{n}.txt"), "-map", "[aout]", "-c:a", "pcm_f32le"]
            args.append(work(f"sound{n}.wav"))
            seconds = (b - a) / TICKS_PER_SECOND
            # Mixing sound runs far faster than encoding picture.
            steps.append(RenderStep(args, seconds, seconds / 10))
            sound.append((_sample(a - r0), _sample(b - r0) - _sample(a - r0)))
        files["sound.txt"] = "".join(f"file 'sound{n}.wav'\n" for n in range(len(sound)))

    args = ["-f", "concat", "-i", work("segments.txt")]
    if sound:
        args += ["-f", "concat", "-i", work("sound.txt"), "-map", "0:v:0", "-map", "1:a:0"]
        args += ["-c:v", "copy", *AAC_ENCODE_ARGS, "-b:a", audio_bitrate]
    else:
        args += ["-c", "copy"]
    args += ["-movflags", "+faststart", output]
    seconds = (r1 - r0) / TICKS_PER_SECOND
    steps.append(RenderStep(args, seconds, seconds / 20 if sound else 0))
    return RenderPlan(files, steps, segments, sound)


def _video_graph(
    parsed: ParsedSequence,
    video_tracks: list[Track],
    visible: dict[str, list[tuple[int, int]]],
    span: tuple[int, int],
    r1: int,
    size: tuple[int, int],
    rate: FrameRate,
    ends: dict[str, int],
    inputs: _Inputs,
) -> str:
    """One segment's picture, ``span`` in ticks, on black; nothing past the render end ``r1`` shows.

    A chain is read only over the stretches of the segment where one of its clips is ``visible``.
    ``ends`` holds each source's probed length in ticks: a clip that runs past its source's end holds
    the last frame, as it does when it is read from its start.
    """
    doc = parsed.doc
    fps = f"{rate.num}/{rate.den}"
    frame = TICKS_PER_SECOND * rate.den // rate.num
    s0, s1 = span
    width, height = size
    joins_from = {join.from_id: join for join in parsed.joins}
    joins_to = {join.to_id: join for join in parsed.joins}
    graph = [f"color=c=black:s={width}x{height}:r={fps}:d={_s(s1 - s0)},format=yuv420p,setsar=1[base]"]
    end = min(s1, r1)
    layers: list[str] = []
    # Bottom track first, so each overlay covers the tracks below it.
    for track in reversed(video_tracks):
        for chain in _chains(clips_on_track(doc, track.id, parsed.joins), joins_from):
            seen = sorted(
                (max(a, s0), min(b, end)) for c in chain for a, b in visible.get(c.id, ()) if a < end and b > s0
            )
            # One layer per stretch the chain shows: clips covered between two stretches are never read.
            runs: list[tuple[int, int]] = []
            for a, b in seen:
                if runs and a <= runs[-1][1]:
                    runs[-1] = (runs[-1][0], max(runs[-1][1], b))
                else:
                    runs.append((a, b))
            for c0, c1 in runs:
                overlaps = [(joins_to[c.id].duration, c) for c in chain[1:]]
                # Widen the span to whole transitions so no xfade is cut; the chain's output is trimmed back.
                lo = min([c.start for d, c in overlaps if c.start <= c0 < c.start + d], default=c0)
                hi = max([c.start + d for d, c in overlaps if c.start < c1 < c.start + d], default=c1)
                kept = [c for c in chain if c.start < hi and c.end > lo]
                if not kept:
                    continue
                label = ""
                chain_start = max(kept[0].start, lo)
                for clip in kept:
                    begin, clip_end = max(clip.start, lo), min(clip.end, hi)
                    at = clip.source.in_ + begin - clip.start
                    # Frame k shows the source frame on screen at at + k*frame: the last one starting by then, or up
                    # to a sixth of a frame later (at least 1 ms, as millisecond and 1/600 s timestamps need), so
                    # small timestamp jitter repeats and drops nothing.
                    # The input seek drops frames before its point, so read from at least a second early to decode
                    # the frame on screen at at (it may start before in); past the source's end, its last frame
                    # holds. ffmpeg rounds the seek and the length to the source's time base, as coarse as a whole
                    # frame, so seek to a whole second, exact in every 1/n one, and read a second too long.
                    source_end = ends.get(clip.source.videoName)
                    last = min(at, source_end - TICKS_PER_SECOND) if source_end else at
                    read_from = max(0, last // TICKS_PER_SECOND - 1) * TICKS_PER_SECOND
                    lead, length = at - read_from, clip_end - begin
                    allowance = max(frame / 6, TICKS_PER_SECOND / 1000)
                    index = inputs.add(clip, read_from, lead + length + TICKS_PER_SECOND)
                    # settb first: setpts truncates to the time base, a whole frame in some sources. tpad before
                    # fps, so a read wholly before at still yields frames for it. round=up puts a frame
                    # in the first slot at or after its pts, so each slot keeps the latest frame at or before
                    # it; start_time=0 fills a late first frame from 0. fps sets the rate xfade needs.
                    graph.append(
                        f"[{index}:v:0]settb=1/{TICKS_PER_SECOND},tpad=stop_mode=clone:stop_duration={_s(lead + length)},"
                        f"setpts=PTS-{_s(lead + allowance)}/TB,fps={fps}:start_time=0:round=up,"
                        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuv420p,"
                        f"trim=duration={_s(length)}[v{index}]"
                    )
                    if not label:
                        label = f"v{index}"
                        continue
                    join = joins_to[clip.id]
                    graph.append(
                        f"[{label}][v{index}]xfade=transition={_BLENDS[join.type]}:duration={_s(join.duration)}"
                        f":offset={_s(clip.start - chain_start)}[x{index}]"
                    )
                    label = f"x{index}"
                chain_end = min(kept[-1].end, hi)
                visible_start = max(chain_start, c0)
                # Every chain runs at 1/fps time base here (fps and xfade set it): place it by whole frames, as
                # setpts truncates and a seconds offset can land a hair short of its frame.
                graph.append(
                    f"[{label}]trim=start={_s(visible_start - chain_start)}:end={_s(min(chain_end, c1) - chain_start)},"
                    f"setpts=PTS-STARTPTS+{(visible_start - s0) // frame}[c{label}]"
                )
                layers.append(f"c{label}")

    below = "base"
    for n, layer in enumerate(layers):
        graph.append(f"[{below}][{layer}]overlay=eof_action=pass[o{n}]")
        below = f"o{n}"
    graph.append(f"[{below}]null[vout]")
    return ";\n".join(graph)


def _audio_graph(
    parsed: ParsedSequence,
    clips: list[Clip],
    span: tuple[int, int],
    r0: int,
    mono: set[str],
    inputs: _Inputs,
) -> str:
    """One sound segment, ``span`` in ticks, mixed to ``[aout]`` with exactly its share of samples.

    Every position is a whole sample on one grid, ``_sample(t - r0)``: a clip's samples are numbered
    from its timeline start, its source's from ``_sample(in)``. A clip reads exactly its samples in
    the segment, stamped with their clip sample numbers so its fades (given in those numbers) land on
    the same samples whichever segment renders them, and is placed after silence from the segment
    start. Segments therefore join into exactly the samples one pass would make.
    """
    a, b = span
    joins_from = {join.from_id: join for join in parsed.joins}
    joins_to = {join.to_id: join for join in parsed.joins}
    first = _sample(a - r0)
    # Where each track's clips end, and their sources and gains with them: a clip that starts there continues the
    # sound, unless either side fades that edge itself.
    edges = {
        (c.trackId, c.end, c.source.videoName, c.source.out, c.gainDb or 0) for c in parsed.doc.clips if not c.fadeOut
    }
    starts = {
        (c.trackId, c.start, c.source.videoName, c.source.in_, c.gainDb or 0) for c in parsed.doc.clips if not c.fadeIn
    }
    graph: list[str] = []
    mixed: list[str] = []
    for clip in clips:
        begin, end = max(clip.start, a), min(clip.end, b)
        if begin >= end:
            continue
        origin = _sample(clip.start - r0)
        head, count = _sample(begin - r0) - origin, _sample(end - r0) - _sample(begin - r0)
        # One source offset per clip, the same for both halves of a split, so a split runs on sample for sample;
        # rounded up, so the first wanted sample is never before the source's start.
        wanted = _sample(begin - r0) - _sample(clip.start - r0 - clip.source.in_)
        # Seek a little early, so the decoder and resampler have settled by the first wanted sample.
        seek = wanted - AUDIO_PREROLL if wanted - AUDIO_PREROLL >= AUDIO_SEEK_FLOOR else 0
        index = inputs.add(clip, seek * _TICKS_PER_SAMPLE, (wanted - seek + count + AUDIO_PREROLL) * _TICKS_PER_SAMPLE)
        filters = ["pan=stereo|c0=c0|c1=c0"] if clip.source.videoName in mono else []
        filters += [
            # Sample 0 is the seek point (or the file start): pads silence before sound that starts later (the source's A/V offset).
            f"aresample={AUDIO_RATE}:async=1:first_pts=0",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"atrim=start_sample={wanted - seek}",
            # aresample set the time base to 1/AUDIO_RATE: stamp whole samples.
            f"asetpts=N+{head}",
            f"apad=whole_len={count}",
            f"atrim=end_sample={count}",
        ]
        if clip.gainDb:
            filters.append(f"volume={clip.gainDb}dB")
        length = _sample(clip.end - r0) - origin
        gain = clip.gainDb or 0
        continued = (
            not clip.fadeIn and (clip.trackId, clip.start, clip.source.videoName, clip.source.in_, gain) in edges
        )
        continues = (
            not clip.fadeOut and (clip.trackId, clip.end, clip.source.videoName, clip.source.out, gain) in starts
        )
        filters += _audio_fades(clip, length, joins_to.get(clip.id), joins_from.get(clip.id), continued, continues)
        filters.append("asetpts=PTS-STARTPTS")
        delay = _sample(begin - r0) - first
        if not delay:
            graph.append(f"[{index}:a:0]{','.join(filters)}[a{index}]")
        else:
            # Silence first, then the clip, so every amix input starts at 0 whatever order the clips are
            # listed in. A source makes the silence as amix asks for it; padding by timestamp (aresample)
            # makes it all at once, and adelay stamps it with no timestamps.
            graph.append(f"[{index}:a:0]{','.join(filters)}[c{index}]")
            graph.append(
                f"anullsrc=r={AUDIO_RATE}:cl=stereo,aformat=sample_fmts=fltp,atrim=end_sample={delay}[d{index}]"
            )
            graph.append(f"[d{index}][c{index}]concat=n=2:v=0:a=1[a{index}]")
        mixed.append(f"[a{index}]")
    samples = _sample(b - r0) - first
    if mixed:
        mix = f"{''.join(mixed)}amix=inputs={len(mixed)}:normalize=0:duration=longest,"
    else:
        mix = f"anullsrc=r={AUDIO_RATE}:cl=stereo,aformat=sample_fmts=fltp,"
    graph.append(f"{mix}apad=whole_len={samples},atrim=end_sample={samples}[aout]")
    return ";\n".join(graph)


def _audio_fades(
    clip: Clip, length: int, entering: Optional[Join], leaving: Optional[Join], continued: bool, continues: bool
) -> list[str]:
    """Fades in clip sample numbers (``length`` samples): across a transition's overlap, else the clip's
    own or a short one at each edge. An edge where the clip ``continued`` (or ``continues`` into) the same
    source on its track, a plain split, gets no short fade: the sound runs on unbroken."""

    def fade(kind: str, start: int, samples: int, curve: str = "") -> str:
        return f"afade=t={kind}:ss={start}:ns={max(1, samples)}{curve}"

    if entering is None and continued and not clip.fadeIn:
        fade_in = ""
    elif entering is None:
        fade_in = fade("in", 0, _sample(min(clip.fadeIn or EDGE_FADE_TICKS, clip.length)))
    elif entering.type == "dip":
        half = _sample(entering.duration // 2)
        fade_in = fade("in", half, _sample(entering.duration) - half)
    else:
        fade_in = fade("in", 0, _sample(entering.duration), ":curve=qsin")
    if leaving is None and continues and not clip.fadeOut:
        fade_out = ""
    elif leaving is None:
        samples = _sample(min(clip.fadeOut or EDGE_FADE_TICKS, clip.length))
        fade_out = fade("out", length - samples, samples)
    elif leaving.type == "dip":
        fade_out = fade("out", length - _sample(leaving.duration), _sample(leaving.duration // 2))
    else:
        samples = _sample(leaving.duration)
        fade_out = fade("out", length - samples, samples, ":curve=qsin")
    return [f for f in (fade_in, fade_out) if f]
