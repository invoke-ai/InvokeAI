"""Render a timeline sequence document to one MP4 with a single ffmpeg run.

The graph itself is built by :mod:`invokeai.app.util.sequence_render_graph`; this node resolves
and probes the sources, runs ffmpeg with progress and cancellation, and saves the result.
"""

import math
import os
import re
import subprocess
import tempfile
from functools import partial
from pathlib import Path
from typing import Literal, Optional

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import InputField, MetadataField, WithBoard
from invokeai.app.invocations.primitives import VideoOutput
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.util.h264_splice import probes_as, read_h264_layout
from invokeai.app.util.mp4_metadata import MAX_TAG_BYTES
from invokeai.app.util.sequence_render_graph import (
    MAX_TICKS,
    TICKS_PER_SECOND,
    RenderMode,
    RenderStep,
    build_render_plan,
    clip_label,
    output_size,
    parse_sequence,
    place_regions,
    render_span,
    render_tracks,
)
from invokeai.app.util.video_audio import run_ffmpeg_process
from invokeai.app.util.video_ingest import MediaProbe, VideoIngestError, probe_media_streams

_OUT_TIME = re.compile(rb"out_time_us=(\d+)")
# Seconds of ffmpeg time allowed per second of output, plus a floor for start-up; a slow-preset 4K
# encode on a CPU runs far below real time.
_TIMEOUT_PER_SECOND = 120
_TIMEOUT_FLOOR = 600


def _picture_end(path: Path, probe: MediaProbe) -> Optional[float]:
    """Seconds until the source's picture ends: from the H.264 sample table of an MP4 this app stored, else
    the container's duration, which is the longest stream's and can run past the picture."""
    layout = read_h264_layout(path) if probe.has_video else None
    if layout is not None and layout.frame_duration is not None:
        return layout.sample_count * layout.frame_duration / layout.time_scale
    return probe.duration


@invocation(
    "sequence_render",
    title="Render Sequence",
    tags=["video", "sequence", "render"],
    category="video",
    version="1.0.0",
    classification=Classification.Prototype,
    use_cache=False,
)
class SequenceRenderInvocation(BaseInvocation, WithBoard):
    """Render a timeline sequence (clips, tracks, transitions and audio) to one video."""

    sequence: str = InputField(
        max_length=4_000_000, description="The sequence document as JSON, as the timeline saves it."
    )
    range_start: Optional[int] = InputField(
        default=None, ge=0, le=MAX_TICKS, description="Start of the part to render, in ticks. Set both or neither."
    )
    range_end: Optional[int] = InputField(
        default=None, ge=0, le=MAX_TICKS, description="End of the part to render, in ticks. Set both or neither."
    )
    mode: Literal["preview", "high_quality"] = InputField(
        default="preview", description="Preview renders at half size and encodes fast; high quality at full size."
    )

    def get_event_invocation(self) -> "SequenceRenderInvocation":
        # Every progress event carries the invocation; the document can be megabytes.
        event_invocation = self.model_copy()
        event_invocation.sequence = ""
        return event_invocation

    def invoke(self, context: InvocationContext) -> VideoOutput:
        if (self.range_start is None) != (self.range_end is None):
            raise ValueError("Set both range start and range end, or neither")
        parsed = parse_sequence(self.sequence)
        render_range = None
        if self.range_start is not None and self.range_end is not None:
            render_range = (self.range_start, self.range_end)
        mode: RenderMode = self.mode
        metadata = MetadataField(
            {
                "sequence_render": {
                    "sequence_id": parsed.doc.id,
                    "range": list(render_range) if render_range else None,
                    "mode": mode,
                    "sequence": parsed.saved.model_dump(mode="json", by_alias=True, exclude_unset=True),
                }
            }
        )
        # The frozen copy is embedded in the MP4 as one tag, which readers refuse past MAX_TAG_BYTES.
        if len(metadata.model_dump_json().encode("utf-8")) > MAX_TAG_BYTES:
            raise ValueError("The sequence is too large to save with its render")

        # Only the sources of rendered tracks, accepted region videos included, are required to have a picture.
        # Accepted region videos on hidden tracks are opened and probed too: their picture sets the sequence end.
        rendered = {track.id for tracks in render_tracks(parsed.doc) for track in tracks}
        clips = [clip for clip in parsed.doc.clips if clip.trackId in rendered]
        needed = {clip.source.videoName for clip in clips}
        hidden_takes = {c.source.videoName for c in parsed.doc.clips if c.id in parsed.region_clip_ids} - needed
        paths: dict[str, Path] = {}
        probes: dict[str, MediaProbe] = {}
        picture_ends: dict[str, int] = {}
        for name in sorted(needed | hidden_takes):
            if context.util.is_canceled():
                raise CanceledException
            try:
                path = context.videos.get_path(name)
                probe = probe_media_streams(path)
                picture_end = _picture_end(path, probe)
            except PermissionError:
                raise
            except Exception as e:
                # A hidden take that cannot be read keeps its whole segment, as the client counts it.
                if name in hidden_takes:
                    continue
                if isinstance(e, VideoIngestError):
                    user = next(clip.id for clip in clips if clip.source.videoName == name)
                    raise ValueError(
                        f"{clip_label(parsed.doc, user)} uses {name}, which could not be read: {e}"
                    ) from None
                raise
            paths[name], probes[name] = path, probe
            if picture_end is not None:
                picture_ends[name] = round(picture_end * TICKS_PER_SECOND)
        for clip in clips:
            probe = probes[clip.source.videoName]
            if clip.source.stream == "video" and not probe.has_video:
                raise ValueError(
                    f"{clip_label(parsed.doc, clip.id)} uses {clip.source.videoName}, which has no picture"
                )
            source_end = (
                picture_ends.get(clip.source.videoName)
                if clip.source.stream == "video"
                else (round(probe.duration * TICKS_PER_SECOND) if probe.duration is not None else None)
            )
            if source_end is not None and clip.source.in_ >= source_end:
                raise ValueError(f"{clip_label(parsed.doc, clip.id)} starts past the end of {clip.source.videoName}")
        parsed = place_regions(parsed, picture_ends)
        start, end = render_span(parsed, render_range)
        if render_range:
            metadata.root["sequence_render"]["range"] = [start, end]

        duration = (end - start) / TICKS_PER_SECOND
        assert parsed.doc.format is not None
        fps = parsed.doc.format.fps
        width, height = output_size(parsed.doc.format, mode)

        with tempfile.TemporaryDirectory(prefix="invokeai_sequence_render_") as work:
            work_dir = Path(work)
            progress, output = work_dir / "progress.txt", work_dir / "render.mp4"
            plan = build_render_plan(
                parsed,
                {name: str(path) for name, path in paths.items()},
                probes,
                picture_ends,
                render_range,
                mode,
                work,
                str(output),
            )
            for name, text in plan.files.items():
                (work_dir / name).write_text(text, encoding="utf-8")
            total_weight = sum(step.weight for step in plan.steps)
            done = 0.0
            sent = -1.0

            def signal(value: float) -> None:
                nonlocal sent
                # Only forward: a step's end is rounded to the nearest, the next step's polls down.
                if value > sent:
                    sent = value
                    context.util.signal_progress("Rendering sequence", value)

            def report_progress(step: RenderStep) -> None:
                try:
                    with open(progress, "rb") as f:
                        f.seek(max(0, f.seek(0, 2) - 4096))
                        times = _OUT_TIME.findall(f.read())
                except OSError:
                    return
                if times:
                    # Short of 1: a step still running (the join's faststart rewrite, say) never reads as done.
                    part = min(0.999, max(0.0, int(times[-1]) / 1_000_000 / step.seconds))
                    signal(math.floor((done + part * step.weight) / total_weight * 1000) / 1000)

            signal(0.0)
            for step in plan.steps:
                progress.unlink(missing_ok=True)
                try:
                    result = run_ffmpeg_process(
                        ["-progress", str(progress), "-nostats", *step.args],
                        timeout=_TIMEOUT_FLOOR + step.seconds * _TIMEOUT_PER_SECOND,
                        is_canceled=context.util.is_canceled,
                        on_poll=partial(report_progress, step),
                    )
                except subprocess.TimeoutExpired:
                    # The timeout's own message is the ffmpeg command, with server paths in it.
                    raise RuntimeError("Rendering the sequence timed out") from None
                if result.returncode != 0:
                    tail = result.stderr.decode("utf-8", errors="replace").strip().replace(os.path.join(work, ""), "")
                    for name, path in paths.items():
                        tail = tail.replace(str(path), name)
                    raise RuntimeError(f"ffmpeg could not render the sequence: {tail}")
                done += step.weight
                signal(round(done / total_weight, 3))
            if context.util.is_canceled():
                raise CanceledException
            # The join copies each segment's timestamps; a player must see exactly the frames rendered.
            try:
                joined = probes_as(output, fps.num / fps.den, plan.frames)
            except Exception:
                # The probe's own message names the temp file; the node error must not.
                raise RuntimeError("The rendered sequence could not be read back") from None
            if not joined:
                raise RuntimeError("The rendered segments did not join into one even timeline")

            video_dto = context.videos.save(
                source_path=output,
                width=width,
                height=height,
                duration=duration,
                fps=fps.num / fps.den,
                metadata=metadata,
            )
        return VideoOutput.build(video_dto)
