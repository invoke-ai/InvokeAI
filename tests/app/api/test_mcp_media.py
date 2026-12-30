import asyncio
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
from fastapi import FastAPI
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from invokeai.app.api.routers.videos import videos_router
from invokeai.app.services.auth import token_service
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.util.video_encoding import make_mp4_writer
from tests.app.api import test_mcp_jobs as jobs

job_env = jobs.job_env
mock_sqlite_database = jobs.mock_sqlite_database


def test_get_media_reads_only_the_requested_video_content(
    job_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs._save_video(job_env, "gallery.mp4")
    files = job_env.invoker.services.video_files
    reads = jobs._track_media_reads(job_env, monkeypatch)
    args = {"kind": "video", "name": "gallery.mp4"}
    result = jobs._call_tool("get_media", args, root_path="/gallery")
    assert result.structured_content == {
        "status": "available",
        "kind": "video",
        "name": "gallery.mp4",
        "width": 16,
        "height": 8,
        "duration": 2.5,
        "fps": 24.0,
        "video_url": "/gallery/api/v1/videos/i/gallery.mp4/full",
        "thumbnail_url": "/gallery/api/v1/videos/i/gallery.mp4/thumbnail",
        "embedded": True,
        "content_block_index": 0,
    }
    poster, text = result.content
    assert json.loads(text.text) == result.structured_content
    assert poster.mime_type == "image/webp"
    assert base64.b64decode(poster.data) == b"poster"
    urls = jobs._call_tool("get_media", args | {"content": "none"}, root_path="//shared/files here/")
    assert len(urls.content) == 1
    assert urls.structured_content["video_url"] == "/shared/files%20here/api/v1/videos/i/gallery.mp4/full"
    assert reads == [files.get_path("gallery.mp4", thumbnail=True)]
    original = jobs._call_tool("get_media", args | {"content": "original"})
    assert reads == [files.get_path("gallery.mp4", thumbnail=True), files.get_path("gallery.mp4")]
    assert original.content[0].resource.mime_type == "video/mp4"
    assert base64.b64decode(original.content[0].resource.blob) == b"original video"


@pytest.mark.ffmpeg
@pytest.mark.parametrize("input_prefix", ["", "/invoke"])
def test_sdk_get_media_streams_from_authenticated_public_path(
    job_env: SimpleNamespace, input_prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.api_app import SubPathASGIMiddleware, _mount_mcp_server

    jobs._save_video(job_env, "clip.mp4")
    path = job_env.invoker.services.video_files.get_path("clip.mp4")
    with make_mp4_writer(path, fps=24.0) as writer:
        for frame in range(60):
            writer.append_data(np.full((8, 16, 3), frame * 4, dtype=np.uint8))
    expected = path.read_bytes()
    job_env.invoker.services.configuration.multiuser = True
    monkeypatch.setattr(token_service, "_jwt_secret", "test-only-key-invokeai-mcp-media")
    token = token_service.create_access_token(token_service.TokenData(user_id="job-owner", is_admin=False))
    app = FastAPI()
    app.include_router(videos_router, prefix="/api")
    manager = _mount_mcp_server(app, enabled=True)
    assert manager is not None
    transport = httpx2.ASGITransport(app=SubPathASGIMiddleware(app, "/invoke"))

    async def get_video() -> None:
        async with (
            manager.run(),
            httpx2.AsyncClient(transport=transport, base_url="http://localhost") as http,
        ):
            endpoint = f"http://localhost{input_prefix}/api/mcp"
            http.headers["Authorization"] = f"Bearer {token}"
            async with Client(streamable_http_client(endpoint, http_client=http)) as client:
                result = await client.call_tool(
                    "get_media", {"kind": "video", "name": "clip.mp4", "content": "original"}
                )
            assert not result.is_error
            assert token not in str(result)
            assert base64.b64decode(result.content[0].resource.blob) == expected
            url = result.structured_content["video_url"]
            assert url == "/invoke/api/v1/videos/i/clip.mp4/full"
            response = await http.get(url, headers={"Range": "bytes=4-7"})
            assert response.status_code == 206 and response.content == b"ftyp"
            del http.headers["Authorization"]
            assert (await http.get(url)).status_code == 401

    asyncio.run(asyncio.wait_for(get_video(), timeout=10))


@pytest.mark.parametrize(("mode", "color"), [("RGBA", (50, 40, 30, 64)), ("I;16", 1024)])
def test_image_preview_preserves_cached_pixels_and_original(
    job_env: SimpleNamespace, mode: str, color: tuple[int, ...] | int
) -> None:
    services = job_env.invoker.services
    files = services.image_files = DiskImageFileStorage(job_env.tmp_path / "images")
    files.start(job_env.invoker)
    name = "photo.png"
    image = Image.new(mode, (512, 128), color)
    services.image_records.save(
        image_name=name,
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=image.width,
        height=image.height,
        has_workflow=True,
        user_id="job-owner",
    )
    files.save(image, name, metadata='{"prompt":"private"}')
    cached = files.get(name)
    args = {"kind": "image", "name": name}
    preview = jobs._call_tool("get_media", args)
    assert preview.structured_content["image_url"] == "/api/v1/images/i/photo.png/full"
    assert preview.structured_content["width"] == 512
    assert "private" not in str(preview.structured_content)
    with Image.open(BytesIO(base64.b64decode(preview.content[0].data))) as thumbnail:
        assert thumbnail.size == (256, 64)
        if mode == "RGBA":
            assert thumbnail.getpixel((0, 0))[3] == 64
    assert cached.size == image.size and cached.getpixel((0, 0)) == image.getpixel((0, 0))
    original = jobs._call_tool("get_media", args | {"content": "original"})
    assert base64.b64decode(original.content[0].data) == files.get_path(name).read_bytes()
    services.image_moves = SimpleNamespace(is_maintenance_active=lambda: True)
    with pytest.raises(ToolError, match="maintenance"):
        jobs._call_tool("get_media", args)


def test_media_access_follows_current_board_grant_and_filters_private_outputs(job_env: SimpleNamespace) -> None:
    services = job_env.invoker.services
    board = services.board_records.save("shared", "other-user")
    jobs._save_video(job_env, "private.mp4", user_id="other-user")
    services.board_video_records.add_video_to_board(board.board_id, "private.mp4")
    args = {"kind": "video", "name": "private.mp4"}
    services.board_records.update(board.board_id, BoardChanges(general_access="viewer"))
    assert jobs._call_tool("get_media", args).structured_content["name"] == "private.mp4"
    services.board_records.update(board.board_id, BoardChanges(general_access="restricted"))
    assert (
        jobs._call_tool("get_media", args, user_id="admin-user", is_admin=True).structured_content["name"]
        == "private.mp4"
    )
    jobs._save_video(job_env, "temp.mp4", is_intermediate=True)
    jobs._save_video(job_env, "gone.mp4")
    services.video_files.get_path("gone.mp4").unlink()
    jobs._save_image(job_env, "foreign.png", b"private", user_id="other-user")
    for request in (
        args,
        {"kind": "image", "name": "foreign.png"},
        {"kind": "video", "name": "gone.mp4"},
        {"kind": "video", "name": "temp.mp4"},
        {"kind": "video", "name": "absent.mp4"},
        {"kind": "image", "name": "private.mp4"},
    ):
        result = jobs._call_tool("get_media", request)
        assert result.structured_content == {"status": "unavailable"}
        assert len(result.content) == 1 and json.loads(result.content[0].text) == result.structured_content


def test_get_media_reports_retryable_offline_storage_without_exposing_private_names(job_env: SimpleNamespace) -> None:
    jobs._save_image(job_env, "offline.png", b"owner image")
    jobs._save_image(job_env, "private.png", b"other user's image", user_id="other-user")
    job_env.image_paths["offline.png"].unlink()
    job_env.invoker.services.image_files.image_root = job_env.tmp_path / "offline-images"
    job_env.invoker.services.image_files.thumbnail_root = job_env.tmp_path / "offline-thumbnails"

    with pytest.raises(ToolError, match="storage.*Retry") as error:
        jobs._call_tool("get_media", {"kind": "image", "name": "offline.png"})
    assert "offline.png" not in str(error.value)
    assert jobs._call_tool("get_media", {"kind": "image", "name": "private.png"}).structured_content == {
        "status": "unavailable"
    }


def test_media_rejects_paths_urls_and_unknown_kinds(job_env: SimpleNamespace) -> None:
    for name in ("", "..", "../file.png", r"C:\file.png", "https://example.com", "a#b", "a%2fb", "x" * 256):
        with pytest.raises(ToolError):
            jobs._call_tool("get_media", {"kind": "image", "name": name})
    with pytest.raises(ToolError):
        jobs._call_tool("get_media", {"kind": "file", "name": "clip.mp4"})


def test_get_media_reads_an_original_at_the_limit_and_skips_larger_files(
    job_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs._save_image(job_env, "boundary.png", b"image")
    path = job_env.image_paths["boundary.png"]
    args = {"kind": "image", "name": "boundary.png", "content": "original"}
    limit = 16 * 1024 * 1024
    with path.open("ab") as file:
        file.truncate(limit)
    reads = jobs._track_media_reads(job_env, monkeypatch)
    boundary = jobs._call_tool("get_media", args)
    assert [block.type for block in boundary.content] == ["image", "text"]
    assert len(base64.b64decode(boundary.content[0].data)) == limit
    with path.open("ab") as file:
        file.write(b"x")
    larger = jobs._call_tool("get_media", args)
    assert reads == [path]
    assert len(larger.content) == 1 and larger.structured_content["embedded"] is False
    assert larger.structured_content["image_url"] == "/api/v1/images/i/boundary.png/full"


def test_large_video_and_missing_poster_retain_only_download_urls(job_env: SimpleNamespace) -> None:
    jobs._save_video(job_env, "large.mp4")
    files = job_env.invoker.services.video_files
    with files.get_path("large.mp4").open("wb") as video:
        video.truncate(16 * 1024 * 1024 + 1)
    files.get_path("large.mp4", thumbnail=True).unlink()
    for content in ("none", "original", "preview"):
        result = jobs._call_tool("get_media", {"kind": "video", "name": "large.mp4", "content": content})
        assert len(result.content) == 1
        assert (
            result.structured_content["embedded"] is False and result.structured_content["content_block_index"] is None
        )
        assert result.structured_content["video_url"] == "/api/v1/videos/i/large.mp4/full"
