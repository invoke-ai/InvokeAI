"""A compact peak table of a video's sound, for drawing waveforms on the timeline."""

import subprocess
import tempfile
import threading
import wave
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import numpy as np

from invokeai.app.util.process_tree import kill_process_tree
from invokeai.app.util.video_audio import AudioExtractionError, _ffmpeg_exe
from invokeai.app.util.video_ingest import PROBE_TIMEOUT_SECONDS, VideoIngestError, probe_media_streams
from invokeai.backend.util.logging import InvokeAILogger

PEAKS_PER_SECOND = 100
# Every source rate up to 48 kHz keeps its whole band, and each bucket is a whole 480 frames.
_DECODE_SAMPLE_RATE = 48_000
_BUCKET_FRAMES = _DECODE_SAMPLE_RATE // PEAKS_PER_SECOND
# About 1.9 MB of stereo PCM per read, whatever the file's length.
_READ_FRAMES = _DECODE_SAMPLE_RATE * 10
# Decoding runs far faster than real time; the cap bounds a stuck decode of a multi-hour file.
_TIMEOUT_BASE_SECONDS = 60.0
_TIMEOUT_PER_AUDIO_SECOND = 0.25
_TIMEOUT_MAX_SECONDS = 1800.0
# A timeline opening many clips at once must not start one decoder per clip. Requests never wait for one: a
# wait would hold a shared server thread, so a busy answer sends the client back to retry.
_DECODE_SLOTS = threading.BoundedSemaphore(2)
# A delete waits this long for a cancelled computation: past the probe's own timeout and the kill's reaping.
_CANCEL_WAIT_SECONDS = PROBE_TIMEOUT_SECONDS + 15.0
# Guards _JOBS, _PAUSED and each job's cancelled/proc.
_LOCK = threading.Lock()


@dataclass
class AudioPeaksJob:
    """One admitted peaks computation for a video; a delete cancels it and waits for ``done``."""

    cancelled: bool = False
    proc: Optional[subprocess.Popen[Any]] = None
    done: threading.Event = field(default_factory=threading.Event)


_JOBS: dict[Path, AudioPeaksJob] = {}
_PAUSED: Counter[Path] = Counter()


class AudioPeaksBusyError(RuntimeError):
    """This video's peaks are already being computed, or every decoder is busy; the caller may ask again later."""


class AudioPeaksCancelledError(RuntimeError):
    """The video is being deleted; the delete may still roll back."""


@contextmanager
def audio_peaks_job(video_path: Path) -> Iterator[AudioPeaksJob]:
    """Admit one computation for ``video_path`` at once, within the decode slots, or raise AudioPeaksBusyError."""
    with _LOCK:
        if video_path in _JOBS or _PAUSED[video_path] or not _DECODE_SLOTS.acquire(blocking=False):
            raise AudioPeaksBusyError("every sound decoder is busy")
        job = _JOBS[video_path] = AudioPeaksJob()
    try:
        yield job
    finally:
        with _LOCK:
            del _JOBS[video_path]
        _DECODE_SLOTS.release()
        job.done.set()


@contextmanager
def audio_peaks_paused(video_path: Path) -> Iterator[None]:
    """Cancel any peaks computation of ``video_path``, wait for it to end, and admit none until the block exits.

    A file ffmpeg holds open cannot be renamed or unlinked on Windows, and on POSIX the decode would go on
    reading the deleted file. A job still running after ``_CANCEL_WAIT_SECONDS`` is left behind: on POSIX the delete
    goes ahead, on Windows its rename fails and the delete is refused, as for any file another program holds open.
    """
    with _LOCK:
        _PAUSED[video_path] += 1
        job = _JOBS.get(video_path)
        if job is not None:
            job.cancelled = True
        proc = job.proc if job is not None else None
    try:
        if proc is not None:
            kill_process_tree(proc)
        # A process stuck in uninterruptible I/O survives the kill; the delete, and every delete queued behind it,
        # must not wait forever. The cancelled job writes no table when it does finish.
        if job is not None and not job.done.wait(_CANCEL_WAIT_SECONDS):
            InvokeAILogger.get_logger().warning(f"Deleting {video_path.name} while its sound is still being read")
        yield
    finally:
        with _LOCK:
            _PAUSED[video_path] -= 1
            if not _PAUSED[video_path]:
                del _PAUSED[video_path]


def compute_audio_peaks(video_path: Path, job: AudioPeaksJob) -> bytes:
    """One byte per 1/100 s of the first audio stream from its sample 0: the largest |sample| over every
    channel in that bucket, linear, 255 = full scale. Empty when the file has no sound.

    The decode streams through a pipe, so memory stays bounded by one read however long the file is.
    ``job`` comes from ``audio_peaks_job``; a cancelled job raises AudioPeaksCancelledError.
    """
    if job.cancelled:
        raise AudioPeaksCancelledError(video_path.name)
    # shortcut: the probe cannot be killed, so a delete waits for it (up to PROBE_TIMEOUT_SECONDS), and so does every
    # other delete, queued behind videos_default's _delete_lock; start it through Popen under _LOCK like the decode
    # if that wait shows up.
    try:
        probe = probe_media_streams(video_path)
    except VideoIngestError as e:
        raise AudioExtractionError(f"ffmpeg could not read {video_path.name}") from e
    if not probe.has_audio:
        return b""
    timeout = min(_TIMEOUT_MAX_SECONDS, _TIMEOUT_BASE_SECONDS + (probe.duration or 0.0) * _TIMEOUT_PER_AUDIO_SECOND)
    command = [
        _ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-vn",
        # As the render reads sound: a stream that starts after the picture, or has a gap, is padded with silence,
        # so the table lines up with the rendered timeline.
        "-af",
        f"aresample={_DECODE_SAMPLE_RATE}:async=1:first_pts=0",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]
    return _decode_peaks(command, timeout, video_path, job)


def _decode_peaks(command: list[str], timeout: float, video_path: Path, job: AudioPeaksJob) -> bytes:
    timed_out = threading.Event()
    peaks: list[np.ndarray] = []
    with tempfile.TemporaryFile() as stderr:
        # Started and published under the lock, so a delete either sees the process to kill or stops its start.
        with _LOCK:
            if job.cancelled:
                raise AudioPeaksCancelledError(video_path.name)
            job.proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr)
        with job.proc as proc:

            def stop() -> None:
                timed_out.set()
                kill_process_tree(proc)

            timer = threading.Timer(timeout, stop)
            timer.start()
            try:
                assert proc.stdout is not None
                carry = np.empty(0, dtype=np.int32)
                try:
                    # Only the header is read through `wave`: on a pipe ffmpeg cannot fill in the data size, which
                    # it caps at 4 GiB, so the samples are read straight from the pipe to its end.
                    # `wave` sees only `read`: a Windows pipe also accepts seeks, but they move nothing, so it would
                    # misread the header.
                    channels = wave.open(SimpleNamespace(read=proc.stdout.read), "rb").getnchannels()
                    if channels > 0:
                        while raw := proc.stdout.read(_READ_FRAMES * 2 * channels):
                            # A decode killed mid-read can end on a partial frame.
                            count = len(raw) // (2 * channels) * channels
                            samples = np.abs(np.frombuffer(raw, dtype="<i2", count=count).astype(np.int32))
                            frames = np.concatenate((carry, samples.reshape(-1, channels).max(axis=1)))
                            whole = len(frames) // _BUCKET_FRAMES * _BUCKET_FRAMES
                            peaks.append(frames[:whole].reshape(-1, _BUCKET_FRAMES).max(axis=1))
                            carry = frames[whole:]
                except (EOFError, wave.Error):
                    pass  # No WAV header came: ffmpeg failed, which its exit status reports below.
                if len(carry):
                    peaks.append(carry.max(keepdims=True))
                # Unread output (a header `wave` refused) would block ffmpeg on a full pipe until the timeout.
                proc.stdout.close()
                proc.wait()
            finally:
                timer.cancel()
                kill_process_tree(proc)
        if job.cancelled:
            raise AudioPeaksCancelledError(video_path.name)
        if timed_out.is_set():
            raise AudioExtractionError(f"ffmpeg timed out reading the sound of {video_path.name}")
        if proc.returncode != 0:
            stderr.seek(0)
            message = stderr.read()[-500:].decode("utf-8", errors="replace").strip()
            raise AudioExtractionError(f"ffmpeg could not read the sound of {video_path.name}: {message}")
    if not peaks:
        return b""
    table = np.concatenate(peaks)
    return np.minimum((table * 255 + 16384) // 32768, 255).astype(np.uint8).tobytes()
