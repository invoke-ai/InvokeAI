"""Body-delivery tests for the image-serving routes (get_image_full / get_image_thumbnail).

Every backend goes through the same path: the 410/503 check (`get_served_path`), then `open_stream()`, streamed in
chunks and closed when the response ends. Mount only the images router so the unauthenticated content routes can be
exercised in isolation.
"""

import io
import sys
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from fastapi import FastAPI
from fastapi.testclient import TestClient

from invokeai.app.api.auth_dependencies import get_current_media_user_or_default
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers.images import images_router
from invokeai.app.services.image_files.image_files_common import (
    ImageFileNotFoundException,
    ImageStorageUnavailableException,
)
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_files.image_files_s3 import S3CompatibleImageFileStorage
from invokeai.app.services.image_records.image_records_common import ImageRecordNotFoundException

ROUTES = ["/v1/images/i/img.png/full", "/v1/images/i/img.png/thumbnail"]


class _ContentLengthStream(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.content_length = len(data)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        super().close()


def _client(monkeypatch, images: MagicMock, *, raise_server_exceptions: bool = True) -> TestClient:
    app = FastAPI()
    app.include_router(images_router)
    invoker = MagicMock()
    invoker.services.images = images
    invoker.services.configuration.multiuser = False
    invoker.services.image_moves.is_maintenance_active.return_value = False
    monkeypatch.setattr(ApiDependencies, "invoker", invoker, raising=False)
    # Access control is covered by the authorization tests; these cover body delivery only.
    monkeypatch.setattr("invokeai.app.api.routers.images._assert_image_read_access", lambda *args, **kwargs: None)
    app.dependency_overrides[get_current_media_user_or_default] = lambda: MagicMock()
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def test_get_image_full_streams_and_closes_the_stream(monkeypatch):
    data = b"png-bytes"
    stream = _ContentLengthStream(data)
    images = MagicMock()
    images.open_stream.return_value = stream
    client = _client(monkeypatch, images)

    r = client.get("/v1/images/i/img.png/full")

    assert r.status_code == 200
    assert r.content == data
    assert r.headers["content-type"].startswith("image/png")
    assert r.headers["content-length"] == str(len(data))
    assert r.headers["content-disposition"] == 'inline; filename="img.png"'
    images.get_served_path.assert_called_once_with("img.png")
    assert stream.close_calls >= 1


def test_get_image_full_streams_a_disk_file_with_its_length(tmp_path, monkeypatch):
    data = b"local-png-bytes"
    (tmp_path / "img.png").write_bytes(data)
    images = MagicMock()
    images.open_stream.side_effect = lambda *args: open(tmp_path / "img.png", "rb")
    client = _client(monkeypatch, images)

    r = client.get("/v1/images/i/img.png/full")

    assert r.status_code == 200
    assert r.content == data
    assert r.headers["content-length"] == str(len(data))


def test_head_image_full_does_not_open_stream(monkeypatch):
    images = MagicMock()
    images.get_content_length.return_value = 123
    client = _client(monkeypatch, images)

    r = client.head("/v1/images/i/img.png/full")

    assert r.status_code == 200
    assert r.content == b""
    assert r.headers["content-type"].startswith("image/png")
    assert r.headers["content-length"] == "123"
    images.get_content_length.assert_called_once_with("img.png", False)
    images.open_stream.assert_not_called()


def test_get_image_thumbnail_streams(monkeypatch):
    data = b"webp-bytes"
    images = MagicMock()
    images.open_stream.return_value = io.BytesIO(data)
    client = _client(monkeypatch, images)

    r = client.get("/v1/images/i/img.png/thumbnail")

    assert r.status_code == 200
    assert r.content == data
    assert r.headers["content-type"].startswith("image/webp")
    images.get_served_path.assert_called_once_with("img.png", thumbnail=True)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "error,status",
    [
        (ImageFileNotFoundException(), 410),
        (ImageStorageUnavailableException(), 503),
        (ImageRecordNotFoundException(), 404),
        (ValueError("Invalid image name"), 404),
    ],
)
def test_served_path_failures_map_to_uncacheable_statuses(monkeypatch, route, error, status):
    images = MagicMock()
    images.get_served_path.side_effect = error
    client = _client(monkeypatch, images)

    r = client.get(route)

    assert r.status_code == status
    assert r.headers["cache-control"] == "no-store"
    images.open_stream.assert_not_called()


@pytest.mark.parametrize("route", ROUTES)
def test_storage_outage_while_opening_is_503_no_store(monkeypatch, route):
    images = MagicMock()
    images.open_stream.side_effect = ImageStorageUnavailableException()
    client = _client(monkeypatch, images)

    r = client.get(route)

    assert r.status_code == 503
    assert r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("route", ROUTES)
def test_file_gone_after_the_check_is_404_not_a_broken_response(monkeypatch, route):
    # A move or delete between the 410 check and the open: the file was there a moment ago, so not 410.
    images = MagicMock()
    images.open_stream.side_effect = ImageFileNotFoundException()
    client = _client(monkeypatch, images)

    r = client.get(route)

    assert r.status_code == 404
    assert r.headers["cache-control"] == "no-store"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows refuses to rename an open file")
def test_disk_file_moved_after_open_still_serves_whole_body(tmp_path, monkeypatch):
    storage = DiskImageFileStorage(tmp_path / "images")
    data = b"x" * (600 * 1024)
    path = storage.get_path("img.png")
    path.write_bytes(data)
    images = MagicMock()

    def _open_then_move(image_name, thumbnail):
        stream = storage.open_stream(image_name, thumbnail=thumbnail)
        path.rename(tmp_path / "moved.png")
        return stream

    images.open_stream.side_effect = _open_then_move
    client = _client(monkeypatch, images)

    r = client.get("/v1/images/i/img.png/full")

    assert r.status_code == 200
    assert r.content == data


def test_disk_open_stream_reports_missing_file(tmp_path):
    storage = DiskImageFileStorage(tmp_path / "images")
    with pytest.raises(ImageFileNotFoundException):
        storage.open_stream("missing.png")


@pytest.mark.parametrize(
    "error",
    [
        ClientError({"Error": {"Code": "InternalError", "Message": "boom"}}, "GetObject"),
        ClientError({"Error": {"Code": "403", "Message": "Forbidden"}}, "GetObject"),
        EndpointConnectionError(endpoint_url="https://s3.example.com"),
    ],
)
def test_s3_outage_while_serving_is_503_no_store(monkeypatch, error):
    client_mock = MagicMock()
    client_mock.head_object.side_effect = error
    client_mock.get_object.side_effect = error
    storage = S3CompatibleImageFileStorage(bucket="test-bucket", client=client_mock)
    images = MagicMock()
    images.get_served_path.side_effect = lambda name, thumbnail=False: storage.validate_path(storage.get_path(name))
    client = _client(monkeypatch, images)

    r = client.get("/v1/images/i/img.png/full")

    assert r.status_code == 503
    assert r.headers["cache-control"] == "no-store"
    with pytest.raises(ImageStorageUnavailableException):
        storage.open_stream("img.png")
    with pytest.raises(ImageStorageUnavailableException):
        storage.get_content_length("img.png")


def test_get_image_full_unexpected_error_is_500(monkeypatch):
    images = MagicMock()
    images.open_stream.side_effect = RuntimeError("backend exploded")
    client = _client(monkeypatch, images, raise_server_exceptions=False)

    r = client.get("/v1/images/i/x.png/full")

    assert r.status_code == 500


def test_stream_is_closed_when_the_client_disconnects(monkeypatch):
    import asyncio

    from starlette.requests import ClientDisconnect

    from invokeai.app.api.routers.images import _ClosingStreamingResponse

    stream = _ContentLengthStream(b"y" * (1024 * 1024))
    response = _ClosingStreamingResponse(stream, media_type="image/png")
    sent: list[dict] = []

    async def receive() -> dict:
        await asyncio.sleep(0)
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        sent.append(message)
        if message["type"] == "http.response.body":
            raise OSError("client went away")

    async def run() -> None:
        with pytest.raises(ClientDisconnect):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

    asyncio.run(run())

    assert stream.close_calls >= 1


def test_inline_content_disposition_is_injection_safe():
    from invokeai.app.api.routers.images import _inline_content_disposition

    header = _inline_content_disposition('evil".png\r\nSet-Cookie: x=y')
    # No raw quotes/CRLF can leak into the header (percent-encoded via filename*).
    assert "\r" not in header and "\n" not in header
    assert header.startswith("inline; filename*=utf-8''")


def test_inline_content_disposition_plain_name():
    from invokeai.app.api.routers.images import _inline_content_disposition

    assert _inline_content_disposition("abc-123.png") == 'inline; filename="abc-123.png"'


def test_inline_content_disposition_escapes_path_separators():
    from invokeai.app.api.routers.images import _inline_content_disposition

    # A name with "/" must not be emitted as a path-like quoted filename; it
    # falls back to percent-encoded filename* (RFC 5987).
    assert _inline_content_disposition("a/b.png") == "inline; filename*=utf-8''a%2Fb.png"
