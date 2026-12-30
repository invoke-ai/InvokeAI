"""Convert a video's frame rate by repeating or dropping frames, keeping its duration.

Unlike the ``fps`` inputs of ``extract_video_range`` and ``video_concat``, which retime (the
same frames played at a new rate, so motion speeds up or slows down), this node resamples:
motion keeps its speed. Video extension uses it to bring a clip generated at a model's own
rate (Wan's 16 fps) to the source clip's rate before joining them.

The output is exact and computed here, not by ffmpeg's ``fps`` filter: see
``resampled_frame_count`` and ``resampled_source_frame``.
"""

import math
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import InputField, VideoField, WithBoard, WithMetadata
from invokeai.app.invocations.primitives import VideoOutput
from invokeai.app.invocations.video_frame_extract_range import _validate_even_dimensions
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.util.mp4_metadata import read_mp4_movie_duration, write_mp4_tags
from invokeai.app.util.video_audio import extract_audio_pcm, mux_audio_into_video
from invokeai.app.util.video_encoding import make_mp4_writer, write_stereo_wav
from invokeai.app.util.video_thumbnails import decoder_frame_count, iter_video_frames, probe_video


def resampled_frame_count(n_frames: int, in_fps: float, out_fps: float) -> int:
    """Frames in an ``n_frames`` clip at ``in_fps`` resampled to ``out_fps``: the count whose
    duration is nearest the source's, so the two durations differ by at most half an output
    frame. At least one. Computed as ``floor(n * out / in + 0.5)`` in that order so the editor's
    copy of this formula (JavaScript, same IEEE doubles) gets the same count."""
    return max(1, math.floor(n_frames * out_fps / in_fps + 0.5))


def resampled_source_frame(j: int, n_frames: int, in_fps: float, out_fps: float) -> int:
    """The input frame shown as output frame ``j``: the one nearest in time to ``j / out_fps``.

    Nearest rather than the frame on screen at that instant (floor) because the probed rates
    are rounded: a 29.97 clip resampled to 30000/1001 must map every frame to itself, which
    floor would miss by one from the second frame on. Output frame 0 is input frame 0, and the
    mapping never decreases, so frames stream through in order.
    """
    return min(n_frames - 1, math.floor(j * in_fps / out_fps + 0.5))


@invocation(
    "video_resample",
    title="Resample Video Frame Rate",
    tags=["video", "fps", "frame rate", "resample"],
    category="video",
    version="1.0.0",
    classification=Classification.Prototype,
)
class VideoResampleInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Convert a video to a new frame rate by repeating or dropping frames, keeping its duration.

    A clip of N frames at rate R becomes ``floor(N * fps / R + 0.5)`` frames (at least one) at
    ``fps``; output frame j shows the input frame nearest its time, ``floor(j * R / fps + 0.5)``.
    Motion keeps its speed, unlike the fps inputs of Frame Range from Video and Concatenate
    Videos, which retime. A video already at ``fps`` is not re-encoded: an intermediate
    node returns the video itself, any other node saves a copy. A soundtrack is carried
    over unchanged, trimmed or padded with silence to the output's length.
    """

    video: VideoField = InputField(description="The video to resample.")
    fps: float = InputField(gt=0, le=120, description="Output frame rate.")

    def invoke(self, context: InvocationContext) -> VideoOutput:
        video_path = context.videos.get_path(self.video.video_name)
        width, height, duration, in_fps = probe_video(video_path)
        n_frames = decoder_frame_count(video_path)
        if n_frames is None:
            if not in_fps or duration <= 0:
                raise ValueError(
                    f"Cannot determine frame count for {self.video.video_name}: "
                    f"probe returned duration={duration}, fps={in_fps}."
                )
            n_frames = int(round(duration * in_fps))
        if not in_fps:
            if duration <= 0:
                raise ValueError(f"Cannot determine the frame rate of {self.video.video_name}.")
            in_fps = n_frames / duration
        if n_frames <= 0:
            raise ValueError(f"Video {self.video.video_name} has no decodable frames.")

        if math.isclose(in_fps, self.fps, rel_tol=1e-9):
            if self.is_intermediate:
                return VideoOutput(
                    video=self.video,
                    width=width,
                    height=height,
                    num_frames=n_frames,
                    fps=in_fps,
                    duration=n_frames / in_fps,
                )
            # A copy keeps sound that outlasts the picture, or an edit list that hides frames, and would then not
            # last as long as its frames say: those go the ordinary way, which trims the sound or refuses the file.
            movie_duration = read_mp4_movie_duration(video_path)
            if movie_duration is not None and all(
                abs(d - n_frames / in_fps) <= 0.5 / in_fps + 0.01 for d in (duration, movie_duration)
            ):
                return self._save_unchanged(context, video_path, width, height, n_frames, in_fps)

        _validate_even_dimensions(width, height, self.video.video_name)
        out_frames = resampled_frame_count(n_frames, in_fps, self.fps)
        context.util.signal_progress(
            f"Resampling {n_frames} frames at {in_fps:.2f} fps to {out_frames} at {self.fps:.2f}"
        )

        with tempfile.TemporaryDirectory(prefix="invokeai_video_resample_") as work:
            work_dir = Path(work)
            encoded = work_dir / "video.mp4"
            written = self._write_resampled(context, video_path, n_frames, in_fps, out_frames, encoded)
            if written != out_frames:
                raise ValueError(
                    f"Decoded too few frames of {self.video.video_name} to resample it "
                    f"(wrote {written} of {out_frames}; probed {n_frames}). The container's metadata may be inaccurate."
                )
            saved = self._carry_audio(context, video_path, encoded, out_frames / self.fps, work_dir)
            if context.util.is_canceled():
                raise CanceledException
            video_dto = context.videos.save(
                source_path=saved, width=width, height=height, duration=out_frames / self.fps, fps=self.fps
            )
        return VideoOutput.build(video_dto, num_frames=out_frames)

    def _save_unchanged(
        self, context: InvocationContext, video_path: Path, width: int, height: int, n_frames: int, fps: float
    ) -> VideoOutput:
        """Save a copy of the source as the output, so this node's board and metadata apply to it."""
        with tempfile.TemporaryDirectory(prefix="invokeai_video_resample_") as work:
            copy_path = Path(work) / "source.mp4"
            # A stream-copy remux without the source's keyed metadata: save() writes this node's own.
            write_mp4_tags(video_path, copy_path, {}, context.util.is_canceled, first_audio_only=True)
            if context.util.is_canceled():
                raise CanceledException
            video_dto = context.videos.save(
                source_path=copy_path, width=width, height=height, duration=n_frames / fps, fps=fps
            )
        return VideoOutput.build(video_dto, num_frames=n_frames)

    def _write_resampled(
        self,
        context: InvocationContext,
        video_path: Path,
        n_frames: int,
        in_fps: float,
        out_frames: int,
        out_path: Path,
    ) -> int:
        """Stream the source through the encoder, writing each input frame once per output frame
        that maps to it. One decoded frame is held at a time. Returns the frames written."""
        writer = make_mp4_writer(out_path, self.fps)
        j = 0
        try:
            with closing(iter_video_frames(video_path, is_canceled=context.util.is_canceled)) as frames:
                for i, frame in enumerate(frames):
                    if context.util.is_canceled():
                        raise CanceledException
                    if j >= out_frames:
                        break
                    frame = np.ascontiguousarray(frame)
                    while j < out_frames and resampled_source_frame(j, n_frames, in_fps, self.fps) == i:
                        writer.append_data(frame)
                        j += 1
        finally:
            writer.close()
        return j

    def _carry_audio(
        self, context: InvocationContext, video_path: Path, encoded: Path, out_duration: float, work_dir: Path
    ) -> Path:
        """``encoded`` with the source's soundtrack, unchanged but fitted to ``out_duration``;
        ``encoded`` itself when the source is silent. Like the sibling video nodes, an audio
        failure fails the node rather than emit a silently-stripped clip."""
        extracted = extract_audio_pcm(video_path, is_canceled=context.util.is_canceled)
        if extracted is None:
            return encoded
        pcm, rate = extracted
        target = round(out_duration * rate)
        pcm = pcm[:, :target] if pcm.shape[1] >= target else np.pad(pcm, ((0, 0), (0, target - pcm.shape[1])))
        wav = work_dir / "audio.wav"
        write_stereo_wav(wav, pcm, rate)
        muxed = work_dir / "muxed.mp4"
        context.util.signal_progress("Muxing audio")
        mux_audio_into_video(encoded, wav, muxed, context.util.is_canceled)
        return muxed
