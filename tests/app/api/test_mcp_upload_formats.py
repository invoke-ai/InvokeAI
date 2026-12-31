"""Direct gallery imports check the declared media format before decoding."""

import asyncio
import base64
import io
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image, PngImagePlugin

from invokeai.app.util import video_thumbnails
from tests.app.api import test_mcp_uploads as uploads
from tests.app.util import test_mp4_metadata

gallery = uploads.gallery
mock_sqlite_database = uploads.mock_sqlite_database
tiny_mp4 = test_mp4_metadata.tiny_mp4


def _upload(gallery: Any, mime_type: str, data: bytes) -> dict[str, Any]:
    args = {
        "kind": mime_type.split("/")[0],
        "mime_type": mime_type,
        "data_base64": base64.b64encode(data).decode(),
        "upload_key": "format",
    }
    return asyncio.run(uploads._call(gallery.owner, args))


@pytest.mark.parametrize(
    ("chunk", "message"),
    [
        (b"VP8X\x0a" + bytes(7) + b"\x00\x10\x00\xff\x0f\x00", "pixel"),  # 4097 x 4096
        (b"VP8X\x0a" + bytes(12), "image"),
        (b"VP8L\x05" + bytes(8), "image"),
        (b"VP8 \x0a" + bytes(6) + b"\x9d\x01\x2a" + bytes(4), "image"),
        (b"VP8X" + bytes(14), "image"),
        (b"VP8X\x0b" + bytes(13), "image"),
    ],
    ids=["oversized-canvas", "truncated", "invalid-lossless", "zero-size", "empty-chunk", "chunk-overrun"],
)
def test_webp_bad_dimensions_rejected_before_canvas_allocation(
    gallery: Any, monkeypatch: pytest.MonkeyPatch, chunk: bytes, message: str
) -> None:
    data = b"RIFF" + (len(chunk) + 4).to_bytes(4, "little") + b"WEBP" + chunk

    def reject_open(*args: Any, **kwargs: Any) -> None:
        pytest.fail("WebP reached Pillow's allocating open before header validation")

    monkeypatch.setattr(Image, "open", reject_open)
    with pytest.raises(ToolError, match=message):
        _upload(gallery, "image/webp", data)


@pytest.mark.parametrize(("mode", "lossless"), [("RGB", False), ("RGBA", True), ("RGBA", False)])
def test_webp_import_preserves_dimensions_and_alpha(gallery: Any, mode: str, lossless: bool) -> None:
    contents = io.BytesIO()
    source = Image.new(mode, (32, 24), (255, 0, 0, 127) if mode == "RGBA" else "red")
    source.save(contents, "WEBP", lossless=lossless)
    result = _upload(gallery, "image/webp", contents.getvalue())
    with Image.open(gallery.services.images.get_path(result["name"])) as saved:
        assert saved.size == source.size
        assert saved.convert("RGBA").getpixel((0, 0))[3] == (127 if mode == "RGBA" else 255)


def test_cmyk_jpeg_import_saves_rgb_pixels(gallery: Any) -> None:
    contents = io.BytesIO()
    Image.new("CMYK", (8, 8), (0, 255, 255, 0)).save(contents, "JPEG")
    result = _upload(gallery, "image/jpeg", contents.getvalue())
    with Image.open(gallery.services.images.get_path(result["name"])) as saved:
        assert saved.getpixel((0, 0)) == (255, 0, 0)


def test_palette_png_preserves_transparency_and_invoke_metadata(gallery: Any) -> None:
    source = Image.new("P", (2, 1))
    source.putpalette([255, 0, 0, 0, 255, 0])
    source.putpixel((1, 0), 1)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("invokeai_metadata", '{"seed":42}')
    contents = io.BytesIO()
    source.save(contents, "PNG", transparency=bytes([0, 128]), pnginfo=metadata)
    result = _upload(gallery, "image/png", contents.getvalue())
    with Image.open(gallery.services.images.get_path(result["name"])) as saved:
        assert saved.convert("RGBA").getchannel("A").tobytes() == bytes([0, 128])
    assert gallery.services.images.get_metadata(result["name"]).root == {"seed": 42}


@pytest.mark.parametrize(("mode", "key"), [("RGB", (0, 0, 0)), ("L", 0)])
def test_png_transparent_color_survives_gallery_save(gallery: Any, mode: str, key: Any) -> None:
    contents = io.BytesIO()
    Image.new(mode, (8, 8), "black").save(contents, "PNG", transparency=key)
    result = _upload(gallery, "image/png", contents.getvalue())
    with Image.open(gallery.services.images.get_path(result["name"])) as saved:
        assert saved.convert("RGBA").getpixel((0, 0))[3] == 0


def test_16_bit_png_rejects_transparency_without_binding_key_and_preserves_opaque_samples(gallery: Any) -> None:
    source = Image.new("I;16", (2, 1), 1024)
    source.putpixel((1, 0), 42123)
    transparent = io.BytesIO()
    source.save(transparent, "PNG", transparency=1024)
    with pytest.raises(ToolError, match="16-bit grayscale PNG.*transparency.*RGBA"):
        _upload(gallery, "image/png", transparent.getvalue())
    assert gallery.services.image_records.get_many(user_id=gallery.owner.user_id).total == 0
    assert not list(gallery.services.image_files.iter_image_paths())
    assert not gallery.services.events.events

    # The corrected file can use the same upload key.
    opaque = io.BytesIO()
    source.save(opaque, "PNG")
    result = _upload(gallery, "image/png", opaque.getvalue())
    with Image.open(gallery.services.images.get_path(result["name"])) as saved:
        assert (saved.getpixel((0, 0)), saved.getpixel((1, 0))) == (1024, 42123)


@pytest.mark.ffmpeg
@pytest.mark.parametrize("brand", [b"3gp6", b"avif", b"qt  ", b"mp42"])
def test_video_requires_mp4_major_brand_even_for_decodable_tracks(gallery: Any, tiny_mp4: Path, brand: bytes) -> None:
    data = tiny_mp4.read_bytes()
    assert data[4:8] == b"ftyp"
    data = data[:8] + brand + data[12:]
    if brand == b"mp42":
        assert _upload(gallery, "video/mp4", data)["kind"] == "video"
    else:
        with pytest.raises(ToolError, match="video"):
            _upload(gallery, "video/mp4", data)
        assert not gallery.services.events.events


@pytest.mark.ffmpeg
def test_direct_video_rejects_oversized_frames_before_decode(
    gallery: Any, tiny_mp4: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject_decode(*args: Any, **kwargs: Any) -> None:
        pytest.fail("An oversized direct upload reached thumbnail decoding")

    monkeypatch.setattr(video_thumbnails, "probe_video_with_codec", lambda path: (4097, 4096, 1.0, 8.0, "h264"))
    monkeypatch.setattr(video_thumbnails, "extract_representative_video_frame", reject_decode)
    with pytest.raises(ToolError, match="pixel"):
        _upload(gallery, "video/mp4", tiny_mp4.read_bytes())
    assert not gallery.services.events.events
