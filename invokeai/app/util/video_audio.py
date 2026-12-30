"""Audio extraction and remuxing helpers for video-editing invocations.

The decode side of the app's video plumbing (imageio's FFMPEG reader) exposes only video
frames, so audio work shells out to the same bundled ffmpeg binary imageio uses. Two
operations are provided:

- :func:`extract_audio_pcm` — decode a container's audio track to float stereo PCM
  (returns ``None`` for silent containers, which is how Wan clips present).
- :func:`mux_audio_into_video` — attach a WAV to an already-encoded MP4 by stream-copying
  the video (no re-encode) and encoding the audio to AAC-LC, the browser-safe codec used
  everywhere else in the app.

Plus :func:`resample_linear`, a dependency-free linear resampler used both to unify
sample rates across inputs and to retime audio when a clip's video is retimed by an
output-fps override (a deliberate speed/pitch change, matching what retiming does to the
video).
"""

import subprocess
import tempfile
import time
import wave
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.util.process_tree import kill_process_tree

# How often a running ffmpeg child is checked for cancellation, and how much of its stderr is kept.
_CANCEL_POLL_SECONDS = 0.1
_STDERR_TAIL_BYTES = 8 * 1024

# How every soundtrack the app writes is encoded; ``aac_splice`` matches a spliced tail to it.
# Perceptual noise substitution is off: the decoder fills those bands from a random generator
# whose state carries across packets, so a freshly encoded lead-in that used it would change
# how the stream-copied packets after it decode, and a splice could not verify them exact.
AAC_ENCODER_OPTIONS = ["-aac_pns", "0"]
AAC_ENCODE_ARGS = ["-c:a", "aac", *AAC_ENCODER_OPTIONS]


def _ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg_process(
    args: list[str],
    timeout: float,
    is_canceled: Optional[Callable[[], bool]] = None,
    *,
    capture_stdout: bool = False,
    on_poll: Optional[Callable[[], None]] = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run the bundled ffmpeg (quiet, overwriting) with ``args``; returns its exit status and stderr.

    The child is polled rather than waited on, so ``is_canceled`` can stop it: a cancellation
    (checked before it starts, too) kills and reaps it and raises CanceledException, and
    outliving ``timeout`` kills and reaps it and raises ``subprocess.TimeoutExpired``. A
    canceled node therefore never waits on a long decode, encode or copy.

    Stdout is discarded unless ``capture_stdout`` is set. Captured output goes to a
    temporary file so waiting for the child cannot deadlock on a full pipe buffer.

    ``on_poll`` runs at every poll while the child works, e.g. to report progress.
    """
    if is_canceled is not None and is_canceled():
        raise CanceledException
    command = [_ffmpeg_exe(), "-y", "-loglevel", "error", *args]
    with (
        tempfile.TemporaryFile() as stderr,
        tempfile.TemporaryFile() if capture_stdout else nullcontext() as stdout,
    ):
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout if stdout is not None else subprocess.DEVNULL,
            stderr=stderr,
        )
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    proc.wait(timeout=_CANCEL_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if is_canceled is not None and is_canceled():
                    raise CanceledException
                if on_poll is not None:
                    on_poll()
                if time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired(command, timeout)
        finally:
            if proc.returncode is None:
                kill_process_tree(proc)
        # Only the tail is ever reported; a decoder logging per packet could write a great deal.
        stderr.seek(0, 2)
        stderr.seek(max(0, stderr.tell() - _STDERR_TAIL_BYTES))
        if stdout is not None:
            stdout.seek(0)
        return subprocess.CompletedProcess(
            command, proc.returncode, stdout.read() if stdout is not None else b"", stderr.read()
        )


class AudioExtractionError(RuntimeError):
    """ffmpeg failed to decode an audio track for a reason other than 'no audio stream'."""


def extract_audio_pcm(
    video_path: Path, *, float_pcm: bool = False, is_canceled: Optional[Callable[[], bool]] = None
) -> tuple[np.ndarray, int] | None:
    """Decode ``video_path``'s first audio stream to float32 stereo PCM at its native sample rate.

    Returns ``(samples, sample_rate)`` with ``samples`` shaped ``(2, n)`` in [-1, 1], or
    ``None`` when the container has no audio stream. Mono sources are upmixed to stereo by
    ffmpeg; multi-channel sources are downmixed (MiniMax H3's reference implementation would
    reject >2 channels instead — an accepted divergence).

    With ``float_pcm=True`` the decode goes through ``pcm_f32le`` instead of ``pcm_s16le``,
    preserving the container's float samples without an int16 quantization. MiniMax H3
    reference conditioning requires this: upstream conditions on the decoder's float output.

    ``is_canceled`` stops the decode promptly (see :func:`run_ffmpeg_process`).
    """
    suffix = ".f32" if float_pcm else ".wav"
    with tempfile.NamedTemporaryFile(prefix="invokeai_audio_extract_", suffix=suffix, delete=False) as tmp:
        out_path = Path(tmp.name)
    codec_args = (
        # Raw float32 interleaved stereo: the stdlib `wave` module cannot read float WAVs,
        # so the float branch writes a headerless `f32le` stream and notes the rate below.
        ["-acodec", "pcm_f32le", "-f", "f32le"] if float_pcm else ["-acodec", "pcm_s16le"]
    )
    try:
        try:
            proc = run_ffmpeg_process(
                ["-i", str(video_path), "-map", "0:a:0?", "-vn", "-ac", "2", *codec_args, str(out_path)],
                timeout=600,
                is_canceled=is_canceled,
            )
        except subprocess.TimeoutExpired as e:
            raise AudioExtractionError(f"ffmpeg timed out extracting audio from {video_path.name}") from e
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace")
            # A PCM output without a stream is an error even with an optional map.
            # Classify the input structurally, not by FFmpeg's version-dependent prose.
            if _is_silent_container(video_path, is_canceled=is_canceled):
                return None
            raise AudioExtractionError(
                f"ffmpeg could not extract audio from {video_path.name}: {stderr.strip()[-500:]}"
            )
        if float_pcm:
            rate = _probe_audio_sample_rate(video_path)
            raw = out_path.read_bytes()
            if not raw or rate is None:
                return None
            data = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T
            return np.ascontiguousarray(data), rate
        with wave.open(str(out_path), "rb") as wav:
            rate = wav.getframerate()
            n = wav.getnframes()
            raw = wav.readframes(n)
        if n == 0:
            return None
        data = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).T
        return data.astype(np.float32) / 32768.0, rate
    finally:
        out_path.unlink(missing_ok=True)


def _is_silent_container(video_path: Path, is_canceled: Optional[Callable[[], bool]] = None) -> bool:
    """Confirm no audio stream with the bundled FFmpeg; unknown/failed probes aren't silence.

    Unlike PCM muxers, ffmetadata can emit a valid header with zero streams. Optional
    audio mapping emits a [STREAM] section when audio exists, without decoding samples.
    Suppress non-audio streams and copied metadata so neither automatic selection nor
    user-supplied tags can masquerade as a stream section. Only failed decodes pay for
    this extra process; normal extraction and its stream-selection semantics are unchanged.
    """
    try:
        proc = run_ffmpeg_process(
            [
                "-i",
                str(video_path),
                "-map",
                "0:a:0?",
                "-vn",
                "-sn",
                "-dn",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-c",
                "copy",
                "-t",
                "0",
                "-f",
                "ffmetadata",
                "pipe:1",
            ],
            timeout=60,
            is_canceled=is_canceled,
            capture_stdout=True,
        )
    except subprocess.TimeoutExpired as e:
        raise AudioExtractionError(f"ffmpeg timed out probing audio in {video_path.name}") from e
    except OSError:
        return False  # Preserve the original extraction error if probing cannot start.
    lines = proc.stdout.splitlines()
    return proc.returncode == 0 and bool(lines) and lines[0] == b";FFMETADATA1" and b"[STREAM]" not in lines


def _probe_audio_sample_rate(video_path: Path) -> int | None:
    """The native sample rate of ``video_path``'s FIRST audio stream, or None without one.

    A raw ``f32le`` dump carries no header, so the rate is read off the container instead —
    and the float decode pins ``-map 0:a:0`` precisely so this banner-order lookup and the
    decoded stream agree. The bundled ffmpeg binary ships without ffprobe; parsing the
    stream banner ffmpeg prints for an input with no output is the established fallback.
    """
    try:
        proc = subprocess.run(
            [_ffmpeg_exe(), "-hide_banner", "-i", str(video_path)],
            capture_output=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as e:
        raise AudioExtractionError(f"ffmpeg timed out probing audio in {video_path.name}") from e
    # ffmpeg exits non-zero for probe-only invocations; the stream info is on stderr, e.g.
    # "Stream #0:1[0x2](und): Audio: aac (LC) ..., 44100 Hz, stereo, ...".
    stderr = proc.stderr.decode("utf-8", errors="replace")
    for line in stderr.splitlines():
        if "Audio:" in line and "Hz" in line:
            for token in line.split(","):
                token = token.strip()
                if token.endswith("Hz"):
                    try:
                        return int(token[:-2].strip())
                    except ValueError:
                        continue
    return None


def resample_linear(samples: np.ndarray, num_output_samples: int) -> np.ndarray:
    """Linearly resample ``(2, n)`` PCM to ``(2, num_output_samples)``.

    Used for sample-rate unification and for retiming (where the accompanying video is
    being speed-changed, so the pitch shift this introduces is the correct behavior, not
    an artifact). An empty input yields silence.
    """
    if samples.ndim != 2 or samples.shape[0] != 2:
        raise ValueError(f"Expected samples shaped (2, n), got {samples.shape}")
    n_in = samples.shape[1]
    if num_output_samples <= 0:
        return np.zeros((2, 0), dtype=np.float32)
    if n_in == 0:
        return np.zeros((2, num_output_samples), dtype=np.float32)
    if n_in == num_output_samples:
        return samples.astype(np.float32, copy=False)
    positions = np.linspace(0.0, n_in - 1, num_output_samples)
    grid = np.arange(n_in, dtype=np.float64)
    return np.stack([np.interp(positions, grid, samples[c]) for c in range(2)]).astype(np.float32)


def mux_audio_into_video(
    video_path: Path, wav_path: Path, output_path: Path, is_canceled: Optional[Callable[[], bool]] = None
) -> None:
    """Produce ``output_path`` = ``video_path``'s streams with ``wav_path`` as an AAC track.

    The video stream is copied bit-exactly (no re-encode); only the audio is encoded.
    ``is_canceled`` stops the mux promptly (see :func:`run_ffmpeg_process`).
    """
    try:
        proc = _run_mux(video_path, wav_path, output_path, is_canceled)
    except subprocess.TimeoutExpired as e:
        raise AudioExtractionError(f"ffmpeg timed out muxing audio into {output_path.name}") from e
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")
        raise AudioExtractionError(f"ffmpeg could not mux audio into {output_path.name}: {stderr.strip()[-500:]}")


def _run_mux(
    video_path: Path, wav_path: Path, output_path: Path, is_canceled: Optional[Callable[[], bool]]
) -> subprocess.CompletedProcess[bytes]:
    return run_ffmpeg_process(
        [
            "-i",
            str(video_path),
            "-i",
            str(wav_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            *AAC_ENCODE_ARGS,
            str(output_path),
        ],
        timeout=600,
        is_canceled=is_canceled,
    )
