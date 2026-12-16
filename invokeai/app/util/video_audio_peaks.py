"""A compact peak table of a video's sound, for drawing waveforms on the timeline."""

import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from invokeai.app.util.process_tree import kill_process_tree
from invokeai.app.util.video_audio import AudioExtractionError, _ffmpeg_exe
from invokeai.app.util.video_ingest import probe_media_streams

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
# A timeline opening many clips at once must not start one decoder per clip.
_DECODE_SLOTS = threading.BoundedSemaphore(2)
# A request waits this long for a decoder, holding a server thread, before it is turned away as busy.
_SLOT_WAIT_SECONDS = 30.0


class AudioPeaksBusyError(RuntimeError):
    """Every decoder stayed busy for the whole wait; the caller may ask again later."""


def compute_audio_peaks(video_path: Path) -> bytes:
    """One byte per 1/100 s of the first audio stream from its sample 0: the largest |sample| over every
    channel in that bucket, linear, 255 = full scale. Empty when the file has no sound.

    The decode streams through a pipe, so memory stays bounded by one read however long the file is.
    """
    probe = probe_media_streams(video_path)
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
    if not _DECODE_SLOTS.acquire(timeout=_SLOT_WAIT_SECONDS):
        raise AudioPeaksBusyError("every sound decoder is busy")
    try:
        return _decode_peaks(command, timeout, video_path)
    finally:
        _DECODE_SLOTS.release()


def _decode_peaks(command: list[str], timeout: float, video_path: Path) -> bytes:
    timed_out = threading.Event()
    peaks: list[np.ndarray] = []
    with tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr) as proc:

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
