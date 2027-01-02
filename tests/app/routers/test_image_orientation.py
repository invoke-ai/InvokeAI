import io
import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import ExifTags, Image, ImageOps
from PIL.PngImagePlugin import PngInfo
from PIL.TiffImagePlugin import IFDRational, ImageFileDirectory_v2

from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_images.model_images_default import ModelImageFileStorageDisk
from invokeai.app.services.style_preset_images.style_preset_images_disk import StylePresetImageFileStorageDisk
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.workflow_thumbnails.workflow_thumbnails_disk import WorkflowThumbnailFileStorageDisk
from invokeai.app.util.thumbnails import apply_exif_orientation
from tests.app.routers.conftest import _auth
from tests.app.routers.test_workflows_multiuser import create_workflow


def _jpeg(exif: bytes, xmp: bytes = b"") -> bytes:
    photo = Image.new("RGB", (480, 320), "blue")
    photo.paste("red", (10, 20, 150, 80))
    data = io.BytesIO()
    photo.save(data, "JPEG", exif=exif, xmp=xmp)
    return data.getvalue()


@pytest.mark.parametrize("orientation", range(1, 9))
def test_upload_orientation(
    client: TestClient, user1_token: str, mock_invoker: Invoker, real_images: DiskImageFileStorage, orientation: int
) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    data = _jpeg(exif.tobytes())
    expected = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))

    response = client.post(
        "/api/v1/images/upload",
        params={"image_category": "user", "is_intermediate": False},
        headers=_auth(user1_token),
        files={"file": ("photo.jpg", data, "image/jpeg")},
    )
    assert response.status_code == 201, response.text
    name = response.json()["image_name"]
    record = mock_invoker.services.image_records.get(name)
    assert (record.width, record.height) == expected.size
    with Image.open(real_images.get_path(name, image_subfolder=record.image_subfolder)) as saved:
        assert saved.size == expected.size
        assert saved.tobytes() == expected.tobytes()
        assert 274 not in saved.getexif()

    expected.thumbnail((256, 256))
    encoded = io.BytesIO()
    expected.save(encoded, "WEBP")
    with Image.open(real_images.get_path(name, thumbnail=True, image_subfolder=record.image_subfolder)) as thumb:
        assert thumb.size == expected.size
        assert thumb.tobytes() == Image.open(encoded).tobytes()


def test_upload_with_rational_software_tag(
    client: TestClient, user1_token: str, real_images: DiskImageFileStorage
) -> None:
    directory = ImageFileDirectory_v2()
    directory[ExifTags.Base.Orientation] = 6
    directory.tagtype[ExifTags.Base.Software] = 5  # RATIONAL instead of ASCII
    directory[ExifTags.Base.Software] = IFDRational(3, 2)
    tiff = io.BytesIO()
    directory.save(tiff)
    data = _jpeg(b"Exif\0\0" + tiff.getvalue())
    expected = Image.open(io.BytesIO(data)).transpose(Image.Transpose.ROTATE_270)

    response = client.post(
        "/api/v1/images/upload",
        params={"image_category": "user", "is_intermediate": False},
        headers=_auth(user1_token),
        files={"file": ("photo.jpg", data, "image/jpeg")},
    )
    assert response.status_code == 201, response.text
    with Image.open(real_images.get_path(response.json()["image_name"])) as saved:
        assert saved.size == expected.size
        assert saved.tobytes() == expected.tobytes()


@pytest.mark.parametrize("cover", ["style", "workflow", "model"])
def test_cover_orientation(
    client: TestClient, user1_token: str, admin_token: str, mock_invoker: Invoker, tmp_path: Path, cover: str
) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    data = _jpeg(exif.tobytes())
    files = {"image": ("cover.jpg", data, "image/jpeg")}
    services = mock_invoker.services
    services.urls = LocalUrlService()
    if cover == "style":
        storage = StylePresetImageFileStorageDisk(tmp_path)
        services.style_preset_image_files = storage
        storage.start(mock_invoker)
        response = client.post(
            "/api/v1/style_presets/",
            headers=_auth(user1_token),
            data={
                "data": '{"name":"Test","positive_prompt":"p","negative_prompt":"n","type":"user","is_public":false}'
            },
            files=files,
        )
        assert response.status_code == 200, response.text
        path = storage.get_path(response.json()["id"])
    elif cover == "workflow":
        workflow_id = create_workflow(client, user1_token)
        thumbnails = WorkflowThumbnailFileStorageDisk(tmp_path)
        services.workflow_thumbnails = thumbnails
        thumbnails.start(mock_invoker)
        response = client.put(f"/api/v1/workflows/i/{workflow_id}/thumbnail", headers=_auth(user1_token), files=files)
        assert response.status_code == 200, response.text
        path = thumbnails.get_path(workflow_id)
    else:
        models = ModelImageFileStorageDisk(tmp_path)
        services.model_images = models
        models.start(mock_invoker)
        response = client.patch("/api/v2/models/i/test/image", headers=_auth(admin_token), files=files)
        assert response.status_code == 200, response.text
        path = models.get_path("test")

    expected = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    expected.thumbnail((256, 256))
    encoded = io.BytesIO()
    expected.save(encoded, "WEBP")
    assert path.read_bytes() == encoded.getvalue()


def test_orientation_propagates_png_decode_errors() -> None:
    data = io.BytesIO()
    Image.new("RGB", (10, 10)).save(data, "PNG")
    png = bytearray(data.getvalue())
    # Break the zlib header but leave the PNG header readable for lazy decoding.
    png[png.index(b"IDAT") + 4] = 0
    with Image.open(io.BytesIO(png)) as image, pytest.raises(OSError):
        apply_exif_orientation(image)


@pytest.mark.parametrize("orientation", [None, 1, 6])
def test_oriented_png_upload_preserves_records(
    client: TestClient, user1_token: str, real_images: DiskImageFileStorage, orientation: int | None
) -> None:
    image = Image.new("RGBA", (40, 30))
    image.paste((12, 34, 56, 128), (3, 2, 23, 14))
    info = PngInfo()
    records = {
        "invokeai_metadata": '{"seed": 18}',
        "invokeai_graph": '{"nodes": {}, "edges": []}',
        "invokeai_workflow": (
            '{"name":"Test","author":"","description":"","version":"1.0.0","contact":"","tags":"","notes":"",'
            '"exposedFields":[],"meta":{"version":"3.0.0","category":"user"},"nodes":[],"edges":[]}'
        ),
    }
    for key, value in records.items():
        info.add_text(key, value)
    exif = Image.Exif()
    if orientation:
        exif[274] = orientation
    data = io.BytesIO()
    image.save(data, "PNG", pnginfo=info, exif=exif if orientation else b"")
    response = client.post(
        "/api/v1/images/upload",
        params={"image_category": "user", "is_intermediate": False, "crop_visible": True},
        headers=_auth(user1_token),
        files={"file": ("image.png", data.getvalue(), "image/png")},
    )
    assert response.status_code == 201, response.text
    with Image.open(real_images.get_path(response.json()["image_name"])) as saved:
        assert saved.size == ((12, 20) if orientation == 6 else (20, 12))
        assert saved.mode == "RGBA"
        assert saved.info == records


@pytest.mark.parametrize("orientation", [None, 0, 1, 9, "truncated"])
def test_no_transform_keeps_original_image(orientation: int | str | None) -> None:
    image = Image.new("I;16", (3, 2), 50000)
    if orientation == "truncated":
        image.info["exif"] = b"Exif\0\0MM\0*"
    elif orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        image.info["exif"] = exif.tobytes()
    assert apply_exif_orientation(image) is image


def test_palette_image_with_raw_exif_and_xmp_is_oriented_once() -> None:
    image = Image.new("P", (3, 2))
    image.putpalette([0, 0, 0, 255, 0, 0])
    image.putpixel((0, 0), 1)
    image.info["transparency"] = 0
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    raw = exif.tobytes()
    image.info["Raw profile type exif"] = f"\nexif\n{len(raw)}\n{raw.hex()}"
    image.info["XML:com.adobe.xmp"] = 'tiff:Orientation="6"'

    oriented = apply_exif_orientation(image)
    assert oriented.mode == "P"
    assert oriented.size == (2, 3)
    assert oriented.getpalette() == image.getpalette()
    assert oriented.convert("RGBA").getpixel((1, 0)) == (255, 0, 0, 255)
    assert oriented.convert("RGBA").getpixel((0, 0)) == (0, 0, 0, 0)
    assert ExifTags.Base.Orientation not in oriented.getexif()


@pytest.mark.parametrize("rotate", [False, True])
def test_node_save_uses_current_pixels(real_images: DiskImageFileStorage, rotate: bool) -> None:
    exif = Image.Exif()
    exif[274] = 6
    image = Image.open(io.BytesIO(_jpeg(exif.tobytes())))
    if rotate:
        image = image.rotate(270, expand=True)

    rng = random.Random(6)
    for step in range(6):
        if step:
            image = image.transpose(rng.choice(list(Image.Transpose)))
        name = f"{step}.png"
        real_images.save(image, name)
        with Image.open(real_images.get_path(name)) as saved:
            assert saved.size == image.size
            assert saved.tobytes() == image.tobytes()
            saved.thumbnail((256, 256))
            expected = io.BytesIO()
            saved.save(expected, "WEBP")
        thumb = real_images.get_path(name, thumbnail=True)
        assert thumb.read_bytes() == expected.getvalue()
        if rng.choice((True, False)):
            thumb.unlink()
            assert real_images.generate_thumbnail_if_missing(name)
            assert thumb.read_bytes() == expected.getvalue()


def test_xmp_only_jpeg_is_oriented_once() -> None:
    data = _jpeg(b"", xmp=b'<rdf:Description tiff:Orientation="6"/>')
    image = Image.open(io.BytesIO(data))
    assert "exif" not in image.info
    oriented = apply_exif_orientation(image)
    assert oriented.size == (320, 480)
    assert oriented.tobytes() == image.transpose(Image.Transpose.ROTATE_270).tobytes()
    assert apply_exif_orientation(oriented) is oriented


def test_rational_orientation_is_not_an_integer_tag() -> None:
    directory = ImageFileDirectory_v2()
    directory.tagtype[274] = 5
    directory[274] = IFDRational(6, 1)
    tiff = io.BytesIO()
    directory.save(tiff)
    image = Image.open(io.BytesIO(_jpeg(b"Exif\0\0" + tiff.getvalue())))
    assert isinstance(image.getexif()[274], IFDRational)
    assert apply_exif_orientation(image) is image


def test_upload_orients_before_resize(client: TestClient, user1_token: str, real_images: DiskImageFileStorage) -> None:
    exif = Image.Exif()
    exif[274] = 6
    response = client.post(
        "/api/v1/images/upload",
        params={"image_category": "user", "is_intermediate": False},
        headers=_auth(user1_token),
        data={"resize_to": '{"width":80,"height":120}'},
        files={"file": ("photo.jpg", _jpeg(exif.tobytes()), "image/jpeg")},
    )
    assert response.status_code == 201, response.text
    with Image.open(real_images.get_path(response.json()["image_name"])) as saved:
        assert saved.size == (80, 120)
        # The red patch moves from the top left to the top right.
        assert saved.convert("RGB").getpixel((68, 20))[0] > 240
