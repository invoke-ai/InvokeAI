"""Generation metadata carried inside MP4 files.

Images carry their ``invokeai_metadata`` / ``invokeai_workflow`` / ``invokeai_graph`` JSON as
PNG text chunks, so a file dragged into any Invoke instance is recallable. This module gives
MP4s the same property: the three strings are stored as QuickTime *keyed metadata* — the
``moov/udta/meta`` box with an ``mdta`` ``keys`` table and an ``ilst`` of UTF-8 ``data``
atoms. That is the layout ffmpeg writes for ``-movflags use_metadata_tags`` and the one
ffprobe, exiftool and mediainfo display, so the tags are inspectable with ordinary tools. Like
PNG text chunks they survive a container-aware copy — an ffmpeg remux that passes
``-movflags use_metadata_tags`` — and not a plain ``-c copy`` or a re-encode.

Writing goes through the bundled ffmpeg as a stream-copy remux: hand-inserting a box into
``moov`` would mean re-pointing every chunk offset table when ``moov`` precedes ``mdat``.
The file's own global tags are replaced by ours (``-map_metadata``); per-stream metadata is
kept. The values travel in an *ffmetadata* file rather than ``-metadata`` arguments because
a graph JSON routinely exceeds the per-argument (Linux, 128 KiB) and whole-command-line
(Windows, 32 K) limits.

Reading is a pure-Python box walk: the bundled ffmpeg ships without ffprobe, and walking by
box sizes costs a handful of seeks regardless of file size (``mdat`` is skipped, never read).
"""

import struct
import subprocess
import tempfile
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import BinaryIO, Callable, Optional

# A single tag is a JSON string the app itself produced; a graph JSON is the largest and
# runs to a few hundred KiB. The cap exists only so a hostile file cannot make the reader
# allocate its declared box size.
MAX_TAG_BYTES = 8 * 1024 * 1024
# ``keys`` is a table of short names; a hostile count or name length is refused, not read.
_MAX_KEYS = 4096
_MAX_KEY_NAME_BYTES = 1024
# Bound strict walks of metadata containers, including duplicate/unknown boxes.
_MAX_METADATA_BOXES = 4096
# A real file has a dozen top-level boxes at most, and ``moov`` precedes every fragment in a
# fragmented file, so a raw upload padded with tiny top-level boxes is given up on rather than
# walked. Children of ``moov`` are bounded by ``moov``'s own size.
_MAX_TOP_LEVEL_BOXES = 1024
# Movie headers are near the start of ``moov``; bound this walk for uploaded files.
_MAX_MOVIE_HEADER_CHILDREN = 64
# Same wall-clock bound as the audio mux: a stream copy of a 1 GB upload is disk-bound and
# finishes in seconds, so this only stops a wedged child from holding the save forever.
REMUX_TIMEOUT_SECONDS = 600

_UTF8_TYPE_INDICATOR = 1
_FFMETADATA_HEADER = ";FFMETADATA1\n"


class Mp4MetadataError(RuntimeError):
    """The MP4 metadata could not be inspected or rewritten safely."""


def iter_boxes(
    fh: BinaryIO, start: int, end: int, max_boxes: Optional[int] = None, *, strict: bool = False
) -> Iterator[tuple[bytes, int, int]]:
    """Yield ``(type, payload_start, payload_end)`` for each box in ``[start, end)``.

    Stops silently at the first structurally impossible box (size smaller than its own
    header, or one that overruns ``end``), which is how a truncated or non-MP4 file reads as
    "no tags" rather than raising. ``max_boxes`` stops the walk after that many boxes.
    Strict walks reject incomplete inspection instead of returning a partial result.
    """
    position = start
    seen = 0
    while position + 8 <= end and (max_boxes is None or seen < max_boxes):
        seen += 1
        fh.seek(position)
        header = fh.read(8)
        if len(header) < 8:
            if strict:
                raise Mp4MetadataError("Truncated MP4 box header")
            return
        size = int.from_bytes(header[:4], "big")
        box_type = header[4:8]
        header_size = 8
        if size == 1:
            extended = fh.read(8)
            if len(extended) < 8:
                if strict:
                    raise Mp4MetadataError("Truncated extended MP4 box header")
                return
            size = int.from_bytes(extended, "big")
            header_size = 16
        elif size == 0:
            # "Extends to end of file" — legal only for the last top-level box.
            size = end - position
        if size < header_size or position + size > end:
            if strict:
                raise Mp4MetadataError("Invalid MP4 box size")
            return
        yield box_type, position + header_size, position + size
        position += size
    if strict and position != end:
        raise Mp4MetadataError("Incomplete MP4 box walk")


def find_box(
    fh: BinaryIO, start: int, end: int, box_type: bytes, max_boxes: Optional[int] = None, *, strict: bool = False
) -> Optional[tuple[int, int]]:
    result = None
    for found_type, payload_start, payload_end in iter_boxes(fh, start, end, max_boxes, strict=strict):
        if found_type == box_type:
            if not strict:
                return payload_start, payload_end
            if result is not None:
                raise Mp4MetadataError("Ambiguous MP4 metadata box")
            result = (payload_start, payload_end)
    return result


def read_mp4_movie_duration(path: Path) -> Optional[float]:
    """Return the MP4 movie-header duration in seconds, or None if it is unavailable or invalid.

    Unlike OpenCV's video-only fallback probe, ``mvhd`` covers the movie timeline across tracks.
    The bounded box walks and fixed-size reads keep this safe for uploaded containers.
    """
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        moov = find_box(fh, 0, fh.tell(), b"moov", max_boxes=_MAX_TOP_LEVEL_BOXES)
        if moov is None:
            return None
        mvhd = find_box(fh, *moov, b"mvhd", max_boxes=_MAX_MOVIE_HEADER_CHILDREN)
        if mvhd is None or mvhd[0] >= mvhd[1]:
            return None
        fh.seek(mvhd[0])
        version = fh.read(1)
        if not version or version[0] not in (0, 1):
            return None
        if version[0] == 0:
            timescale_offset, duration_offset, duration_size = 12, 16, 4
        else:
            timescale_offset, duration_offset, duration_size = 20, 24, 8
        if mvhd[0] + duration_offset + duration_size > mvhd[1]:
            return None
        fh.seek(mvhd[0] + timescale_offset)
        timescale_raw = fh.read(4)
        fh.seek(mvhd[0] + duration_offset)
        duration_raw = fh.read(duration_size)
        if len(timescale_raw) != 4 or len(duration_raw) != duration_size:
            return None
        timescale = struct.unpack(">I", timescale_raw)[0]
        duration = int.from_bytes(duration_raw, "big")
        if timescale == 0 or duration == (1 << (duration_size * 8)) - 1:
            return None
        return duration / timescale


def _meta_payload_start(fh: BinaryIO, start: int, end: int) -> int:
    """``meta`` is a FullBox (4 bytes of version/flags) in ISO BMFF but a plain box in
    QuickTime files. Disambiguate the way ffmpeg does: if the bytes right after the header
    already spell a child box type, there is no version/flags word."""
    if start + 8 > end:
        return start
    fh.seek(start + 4)
    if fh.read(4) in (b"hdlr", b"keys", b"ilst", b"mhdr"):
        return start
    return start + 4


def _read_keys(fh: BinaryIO, start: int, end: int, *, strict: bool = False) -> dict[int, str]:
    """The ``keys`` table: 1-based index → key name, ``mdta`` namespace only."""
    if start + 8 > end:
        if strict:
            raise Mp4MetadataError("Truncated MP4 metadata keys")
        return {}
    fh.seek(start)
    _version_flags, count = struct.unpack(">II", fh.read(8))
    if count > _MAX_KEYS:
        if strict:
            raise Mp4MetadataError("MP4 metadata key count exceeds inspection limit")
        return {}
    keys: dict[int, str] = {}
    position = start + 8
    for index in range(1, count + 1):
        if position + 8 > end:
            if strict:
                raise Mp4MetadataError("Truncated MP4 metadata key")
            break
        fh.seek(position)
        size, namespace = struct.unpack(">I4s", fh.read(8))
        if size < 8 or position + size > end:
            if strict:
                raise Mp4MetadataError("Invalid MP4 metadata key size")
            break
        if namespace == b"mdta" and size - 8 <= _MAX_KEY_NAME_BYTES:
            name = fh.read(size - 8)
            try:
                keys[index] = name.decode("utf-8")
            except UnicodeDecodeError:
                if strict:
                    raise Mp4MetadataError("Invalid UTF-8 MP4 metadata key") from None
        elif strict:
            raise Mp4MetadataError("Unsupported or oversized MP4 metadata key")
        position += size
    if strict and position != end:
        raise Mp4MetadataError("Incomplete MP4 metadata key table")
    return keys


def _read_utf8_data(fh: BinaryIO, start: int, end: int, *, strict: bool = False) -> Optional[str]:
    """The first UTF-8 ``data`` atom of an ``ilst`` item, or None."""
    result = None
    for box_type, payload_start, payload_end in iter_boxes(
        fh, start, end, _MAX_METADATA_BOXES if strict else None, strict=strict
    ):
        if box_type != b"data" or payload_end - payload_start < 8:
            if strict:
                raise Mp4MetadataError("Invalid MP4 metadata value box")
            continue
        fh.seek(payload_start)
        type_indicator, _locale = struct.unpack(">II", fh.read(8))
        if type_indicator != _UTF8_TYPE_INDICATOR:
            if strict:
                raise Mp4MetadataError("Unsupported MP4 metadata value encoding")
            continue
        length = payload_end - payload_start - 8
        if length > MAX_TAG_BYTES:
            if strict:
                raise Mp4MetadataError("MP4 metadata value exceeds inspection limit")
            return None
        data = fh.read(length)
        if strict and len(data) != length:
            raise Mp4MetadataError("Truncated MP4 metadata value")
        try:
            value = data.decode("utf-8")
        except UnicodeDecodeError:
            if strict:
                raise Mp4MetadataError("Invalid UTF-8 MP4 metadata value") from None
            return None
        if not strict:
            return value
        if result is not None:
            raise Mp4MetadataError("Ambiguous MP4 metadata value")
        result = value
    if strict and result is None:
        raise Mp4MetadataError("Missing MP4 metadata value")
    return result


def read_mp4_tags(path: Path, keys: Optional[Collection[str]] = None, *, strict: bool = False) -> dict[str, str]:
    """Return the file's ``mdta`` keyed metadata as ``{key: value}`` for UTF-8 values.

    ``keys`` restricts the result (and the bytes read) to the named tags. By default a file
    without readable keyed metadata yields ``{}``; only I/O errors propagate. Strict mode
    raises Mp4MetadataError for incomplete or ambiguous inspection of the keyed metadata
    layout, including a missing movie box, rather than treating unreadable tags as absent.
    """
    wanted = set(keys) if keys is not None else None
    result: dict[str, str] = {}
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        file_size = fh.tell()
        moov = find_box(fh, 0, file_size, b"moov", max_boxes=_MAX_TOP_LEVEL_BOXES, strict=strict)
        if moov is None:
            if strict:
                raise Mp4MetadataError("Missing MP4 movie box")
            return result
        limit = _MAX_METADATA_BOXES if strict else None
        if strict and find_box(fh, *moov, b"meta", limit, strict=True) is not None:
            raise Mp4MetadataError("Unsupported MP4 metadata layout")
        udta = find_box(fh, *moov, b"udta", limit, strict=strict)
        if udta is None:
            return result
        meta = find_box(fh, *udta, b"meta", limit, strict=strict)
        if meta is None:
            return result
        meta_start = _meta_payload_start(fh, *meta)
        keys_box = find_box(fh, meta_start, meta[1], b"keys", limit, strict=strict)
        ilst = find_box(fh, meta_start, meta[1], b"ilst", limit, strict=strict)
        if keys_box is None or ilst is None:
            if strict:
                # Standard non-keyed (mdir) metadata, e.g. an encoder tag, has no
                # mdta key table. Do not confuse it with an incomplete keyed layout.
                hdlr = find_box(fh, meta_start, meta[1], b"hdlr", limit, strict=True)
                handler = None
                if hdlr is not None and hdlr[1] - hdlr[0] >= 12:
                    fh.seek(hdlr[0] + 8)
                    handler = fh.read(4)
                if keys_box is not None or handler != b"mdir":
                    raise Mp4MetadataError("Incomplete MP4 keyed metadata layout")
            return result
        names = _read_keys(fh, *keys_box, strict=strict)
        for item_type, item_start, item_end in iter_boxes(fh, *ilst, limit, strict=strict):
            name = names.get(int.from_bytes(item_type, "big"))
            if name is None:
                if strict:
                    raise Mp4MetadataError("Unknown MP4 metadata key index")
                continue
            if wanted is not None and name not in wanted:
                continue
            if strict and name in result:
                raise Mp4MetadataError("Duplicate MP4 metadata tag")
            value = _read_utf8_data(fh, item_start, item_end, strict=strict)
            if value is not None:
                result[name] = value
    return result


def read_ftyp_major_brand(path: Path, search_limit: int = 64 * 1024) -> Optional[bytes]:
    """The ``ftyp`` major brand if a well-formed one appears within the first ``search_limit``
    bytes, else None."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        end = min(fh.tell(), search_limit)
        for box_type, payload_start, payload_end in iter_boxes(fh, 0, end):
            if box_type == b"ftyp":
                if payload_end - payload_start < 4:
                    return None
                fh.seek(payload_start)
                return fh.read(4)
    return None


def _escape_ffmetadata(value: str) -> str:
    # The ffmetadata grammar: '=', ';', '#', '\\' and line breaks are special in keys and
    # values; a backslash before a CR or LF continues the line, which is how both are carried.
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", "\\\n")
        .replace("\r", "\\\r")
    )


def write_mp4_tags(
    src: Path,
    dst: Path,
    tags: Mapping[str, str],
    is_canceled: Optional[Callable[[], bool]] = None,
    *,
    first_audio_only: bool = False,
) -> None:
    """Write ``dst`` = ``src``'s first video stream and every audio stream (or only the first,
    with ``first_audio_only``), stream-copied, with ``tags`` as the file's keyed metadata
    (replacing any global tags ``src`` had). An empty mapping therefore strips ``src``'s
    global tags.

    Subtitle, data and further video tracks are not carried: InvokeAI stores only what it
    serves, and the ingest path already narrows uploads the same way. ``dst`` is written with
    ``+faststart`` so progressive playback is preserved. Raises Mp4MetadataError when ffmpeg
    fails and ValueError for a tag the format cannot carry; ``dst`` may then be absent or
    partial and the caller owns cleanup.
    """
    if any(not key or "\r" in key or "\n" in key or value.endswith("\\") for key, value in tags.items()):
        # ffmpeg's ffmetadata reader treats any backslash right before the line break as a
        # continuation, escaped or not, so a value ending in a backslash would swallow the
        # next tag. JSON text never ends that way; the caller falls back to a sidecar.
        raise ValueError("MP4 tag keys must be single-line and non-empty; values may not end in a backslash")
    body = "".join(f"{_escape_ffmetadata(key)}={_escape_ffmetadata(value)}\n" for key, value in tags.items())
    # newline="\n": the escaped line breaks must reach ffmpeg byte-for-byte, never as CRLF.
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", suffix=".ffmeta", delete=False) as ffmeta:
        ffmeta.write(_FFMETADATA_HEADER + body)
        ffmeta_path = Path(ffmeta.name)
    try:
        try:
            # Imported here: video_audio is a heavier module than this one's other callers need.
            from invokeai.app.util.video_audio import run_ffmpeg_process

            proc = run_ffmpeg_process(
                [
                    "-i",
                    str(src),
                    "-i",
                    str(ffmeta_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?" if first_audio_only else "0:a?",
                    "-map_metadata",
                    "1",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart+use_metadata_tags",
                    "-f",
                    "mp4",
                    str(dst),
                ],
                REMUX_TIMEOUT_SECONDS,
                is_canceled,
            )
        except subprocess.TimeoutExpired as e:
            raise Mp4MetadataError(f"ffmpeg timed out writing metadata into {dst.name}") from e
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise Mp4MetadataError(f"ffmpeg could not write metadata into {dst.name}: {stderr[-500:]}")
        try:
            if dst.stat().st_size == 0:
                raise Mp4MetadataError(f"ffmpeg wrote an empty file for {dst.name}")
        except OSError as e:
            raise Mp4MetadataError(f"ffmpeg produced no output for {dst.name}") from e
    finally:
        ffmeta_path.unlink(missing_ok=True)
