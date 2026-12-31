"""Direct media uploads through the registered MCP tool and the mounted HTTP transport."""

import asyncio
import base64
import io
import json
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
import pytest
from fastapi import FastAPI
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CLIENT_CAPABILITIES_META_KEY, CLIENT_INFO_META_KEY, PROTOCOL_VERSION_META_KEY
from PIL import Image, PngImagePlugin
from sqlalchemy import update

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.token_service import TokenData, create_access_token, set_jwt_secret
from invokeai.app.services.board_access.board_access_common import GeneralAccess
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.events.events_common import ImageUploadedEvent, VideoUploadedEvent
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_records.image_records_common import ImageRecordChanges
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.names.names_default import SimpleNameService
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.uploads import media_upload_receipts
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.users.users_common import UserCreateRequest
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.videos.videos_default import VideoService
from invokeai.mcp.auth import MCP_USER_SCOPE_KEY
from invokeai.mcp.server import create_mcp_server


@pytest.fixture
def mock_sqlite_database(database: Database) -> Database:
    return database


@pytest.fixture
def gallery(mock_services: InvocationServices, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    set_jwt_secret("mcp-test-secret-for-invokeai-upload-only")
    services = mock_services
    services.configuration.multiuser = True
    services.image_files = DiskImageFileStorage(tmp_path / "images")
    services.video_files = DiskVideoFileStorage(tmp_path / "videos")
    services.videos = VideoService()
    services.names = SimpleNameService()
    services.urls = LocalUrlService()
    monkeypatch.setattr(ApiDependencies, "invoker", Invoker(services), raising=False)

    def user(username: str) -> TokenData:
        record = services.users.create(UserCreateRequest(username=username, password="TestPass123"))
        return TokenData(user_id=record.user_id, email=record.email, is_admin=False)

    return SimpleNamespace(services=services, owner=user("owner"), other=user("other"))


def _png(color: str = "red", size: tuple[int, int] = (32, 24), *, compress_level: int = 6) -> dict[str, Any]:
    contents = io.BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("invokeai_metadata", '{"seed":42}')
    Image.new("RGBA", size, color).save(contents, "PNG", pnginfo=metadata, compress_level=compress_level)
    return {
        "kind": "image",
        "mime_type": "image/png",
        "data_base64": base64.b64encode(contents.getvalue()).decode(),
        "upload_key": "test-upload",
    }


async def _call(user: TokenData, args: dict[str, Any]) -> dict[str, Any]:
    request = SimpleNamespace(scope={"state": {MCP_USER_SCOPE_KEY: user}, "root_path": "/invoke"})
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=request))
    result = await create_mcp_server().call_tool("upload_media", args, context=ctx)
    return result.structured_content


def test_image_upload_retains_metadata_and_replays_only_for_same_user_content_and_board(gallery: Any) -> None:
    services, owner = gallery.services, gallery.owner
    board = services.board_records.save("Destination", owner.user_id)
    args = {**_png(), "board_id": board.board_id}
    uploaded = asyncio.run(_call(owner, args))
    name = uploaded["name"]
    assert uploaded == {
        "status": "available",
        "kind": "image",
        "name": name,
        "width": 32,
        "height": 24,
        "board_id": board.board_id,
        "image_url": f"/invoke/api/v1/images/i/{name}/full",
        "thumbnail_url": f"/invoke/api/v1/images/i/{name}/thumbnail",
    }
    assert services.image_records.get_user_id(name) == owner.user_id
    assert services.images.get_metadata(name).root == {"seed": 42}
    assert services.images.get_dto(name).board_id == board.board_id
    with Image.open(services.images.get_path(name)) as saved:
        assert saved.getpixel((0, 0)) == (255, 0, 0, 255)
    assert asyncio.run(_call(owner, args)) == uploaded
    for conflict in (_png(), {**_png("blue"), "board_id": board.board_id}):
        with pytest.raises(ToolError, match="upload_key"):
            asyncio.run(_call(owner, conflict))
    [event] = [event for event in services.events.events if isinstance(event, ImageUploadedEvent)]
    assert event.image_category == "user"
    assert (event.user_id, event.board_id, event.image_name) == (owner.user_id, board.board_id, name)
    other_name = asyncio.run(_call(gallery.other, _png()))["name"]
    assert other_name != name
    assert services.image_records.get_user_id(other_name) == gallery.other.user_id

    services.images.delete(name)
    with pytest.raises(ToolError, match="unavailable"):
        asyncio.run(_call(owner, args))
    assert not services.board_image_records.get_all_board_image_names_for_board(board.board_id, None, None)


@pytest.mark.parametrize("unavailable", ["intermediate", "empty", "storage_timeout"])
def test_upload_replay_rejects_unavailable_media_and_recovers_with_same_key(
    gallery: Any, unavailable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    services, owner = gallery.services, gallery.owner
    args = _png()
    uploaded = asyncio.run(_call(owner, args))
    name = uploaded["name"]
    path = Path(services.images.get_path(name))
    contents = path.read_bytes()
    events_before = len([event for event in services.events.events if isinstance(event, ImageUploadedEvent)])

    if unavailable == "intermediate":
        services.image_records.update(name, ImageRecordChanges(is_intermediate=True))
    elif unavailable == "empty":
        path.write_bytes(b"")
    else:
        path.unlink()

        @contextmanager
        def contend_for_lock(*, timeout: float) -> Any:
            yield False

        monkeypatch.setattr(
            services,
            "image_moves",
            SimpleNamespace(is_maintenance_active=lambda: False, image_mutation_lock=contend_for_lock),
        )

    expected_error = "same upload_key" if unavailable == "storage_timeout" else "unavailable"
    with pytest.raises(ToolError, match=expected_error) as error:
        asyncio.run(_call(owner, args))
    if unavailable == "storage_timeout":
        assert name not in str(error.value)
    assert len(list(services.image_files.iter_image_paths())) == (0 if unavailable == "storage_timeout" else 1)
    assert len([event for event in services.events.events if isinstance(event, ImageUploadedEvent)]) == events_before

    if unavailable == "intermediate":
        services.image_records.update(name, ImageRecordChanges(is_intermediate=False))
    else:
        path.write_bytes(contents)

    assert asyncio.run(_call(owner, args)) == uploaded
    assert len(list(services.image_files.iter_image_paths())) == 1
    assert len([event for event in services.events.events if isinstance(event, ImageUploadedEvent)]) == events_before


def test_upload_obeys_current_board_access_and_maintenance(gallery: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    services, owner = gallery.services, gallery.owner
    board = services.board_records.save("Shared", gallery.other.user_id)
    args = {**_png(), "board_id": board.board_id}
    services.board_records.update(board.board_id, BoardChanges(general_access=GeneralAccess.Viewer))
    with pytest.raises(ToolError, match="board"):
        asyncio.run(_call(owner, args))
    services.board_records.update(board.board_id, BoardChanges(general_access=GeneralAccess.Contributor))
    with monkeypatch.context() as patch:
        patch.setattr(services, "image_moves", SimpleNamespace(is_maintenance_active=lambda: True))
        with pytest.raises(ToolError, match="maintenance"):
            asyncio.run(_call(owner, args))
    assert not list(services.image_files.iter_image_paths())
    assert asyncio.run(_call(owner, args))["board_id"] == board.board_id


@pytest.mark.parametrize(
    "bad_args",
    [
        {"data_base64": "!not base64!"},
        {"data_base64": "dGVzdA=="},
        {"mime_type": "image/jpeg"},
        {"mime_type": "video/mp4"},
        {"kind": "video", "mime_type": "video/mp4"},
    ],
)
def test_upload_rejects_invalid_or_mislabeled_content(
    gallery: Any, bad_args: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(ToolError, match="image|video|base64|MIME"):
        asyncio.run(_call(gallery.owner, {**_png(), **bad_args}))
    assert not list(gallery.services.image_files.iter_image_paths())
    assert not gallery.services.events.events
    assert not list(tmp_path.glob("invokeai_upload_*"))


def test_upload_rejects_oversized_decoded_bytes_and_pixels(gallery: Any) -> None:
    args = {**_png(), "data_base64": base64.b64encode(bytes(2 * 1024 * 1024 + 1)).decode()}
    with pytest.raises(ToolError, match="multipart"):
        asyncio.run(_call(gallery.owner, args))
    with pytest.raises(ToolError, match="pixel"):
        asyncio.run(_call(gallery.owner, _png(size=(4097, 4096))))
    assert not list(gallery.services.image_files.iter_image_paths())


@pytest.mark.ffmpeg
@pytest.mark.parametrize("before_remux", [False, True])
def test_mp4_upload_normalizes_video_and_replays_once(
    gallery: Any, tmp_path: Path, before_remux: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imageio_ffmpeg

    from invokeai.app.services.video_files import video_files_disk
    from invokeai.app.util.mp4_metadata import write_mp4_tags
    from invokeai.app.util.video_thumbnails import probe_video_with_codec

    def restart_during_remux(src: Path, dst: Path, tags: dict[str, str]) -> None:
        write_mp4_tags(src, dst, tags)
        DiskVideoFileStorage(tmp_path / "videos").start(ApiDependencies.invoker)

    monkeypatch.setattr(video_files_disk, "write_mp4_tags", restart_during_remux)

    clip = tmp_path / "source.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x48:r=8:d=1",
            "-c:v",
            "libx264" if before_remux else "mpeg4",
            *(
                ["-metadata", "invokeai_workflow=bad-workflow", "-movflags", "+faststart+use_metadata_tags"]
                if before_remux
                else []
            ),
            str(clip),
        ],
        check=True,
    )
    args = {
        "kind": "video",
        "mime_type": "video/mp4",
        "data_base64": base64.b64encode(clip.read_bytes()).decode(),
        "upload_key": "clip",
    }
    uploaded = asyncio.run(_call(gallery.owner, args))
    name = uploaded["name"]
    assert uploaded["video_url"] == f"/invoke/api/v1/videos/i/{name}/full"
    assert (uploaded["width"], uploaded["height"], uploaded["duration"]) == (64, 48, 1.0)
    assert uploaded["board_id"] is None
    assert gallery.services.video_records.get_user_id(name) == gallery.owner.user_id
    assert probe_video_with_codec(Path(gallery.services.videos.get_path(name)))[4] == "h264"
    assert asyncio.run(_call(gallery.owner, args)) == uploaded
    # An older server could have committed the receipt before finishing the MP4.
    path = Path(gallery.services.videos.get_path(name))
    original = path.read_bytes()
    with gallery.services.database.begin(write=True) as conn:
        conn.execute(update(media_upload_receipts).values(complete=False))
    if before_remux:
        assert gallery.services.videos.get_workflow(name) is None
        assert original != clip.read_bytes()
        path.write_bytes(clip.read_bytes())
    else:
        path.write_bytes(original[:32])
    assert asyncio.run(_call(gallery.owner, args)) == uploaded
    assert path.read_bytes() == original
    [event] = [event for event in gallery.services.events.events if isinstance(event, VideoUploadedEvent)]
    assert event.video_category == "user"
    assert (event.user_id, event.video_name) == (gallery.owner.user_id, name)


def test_mounted_upload_enforces_ingress_before_sdk_and_accepts_retries(gallery: Any) -> None:
    from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE

    from invokeai.app.api_app import _mount_mcp_server

    app = FastAPI()
    manager = _mount_mcp_server(app, enabled=True)
    headers = {
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {create_access_token(gallery.owner)}",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": "2026-07-28",
        "MCP-Method": "tools/call",
        "MCP-Name": "upload_media",
    }
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "upload_media",
            "arguments": _png(),
            "_meta": {
                PROTOCOL_VERSION_META_KEY: "2026-07-28",
                CLIENT_CAPABILITIES_META_KEY: {},
                CLIENT_INFO_META_KEY: {"name": "test", "version": "1"},
            },
        },
    }

    async def run() -> None:
        started = [asyncio.Event(), asyncio.Event()]
        release = asyncio.Event()

        async def blocked(index: int):
            started[index].set()
            await release.wait()
            yield b" " * DEFAULT_MAX_REQUEST_BODY_SIZE
            yield b"x"

        async with (
            manager.run(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost", headers=headers
            ) as client,
        ):
            pending = [asyncio.create_task(client.post("/api/mcp", content=blocked(index))) for index in range(2)]
            try:
                await asyncio.gather(*(event.wait() for event in started))
                rejected = await client.post("/api/mcp", json=body)
                assert rejected.status_code == 429
                assert rejected.headers["retry-after"]
            finally:
                release.set()
                rejected_bodies = await asyncio.gather(*pending)
            assert all(response.status_code == 413 for response in rejected_bodies)
            assert all(response.headers["connection"] == "close" for response in rejected_bodies)
            assert not list(gallery.services.image_files.iter_image_paths())
            # The JSON itself is valid, but the client never finished sending the body.
            messages = iter(
                [
                    {"type": "http.request", "body": json.dumps(body).encode(), "more_body": True},
                    {"type": "http.disconnect"},
                ]
            )

            async def receive() -> Any:
                return next(messages)

            statuses: list[int] = []

            async def send(message: Any) -> None:
                if message["type"] == "http.response.start":
                    statuses.append(message["status"])

            await app(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/api/mcp",
                    "query_string": b"",
                    "headers": [
                        (name.lower(), value) for name, value in httpx.Headers({**headers, "Host": "localhost"}).raw
                    ],
                },
                receive,
                send,
            )
            assert statuses == [400]
            assert not list(gallery.services.image_files.iter_image_paths())
            # An uncompressed RGBA PNG just below 2 MiB fits the SDK envelope after base64 expansion.
            body["params"]["arguments"] = _png(size=(1024, 511), compress_level=0)
            first = await client.post("/api/mcp", json=body)
            retry = await client.post("/api/mcp", json=body)
            assert first.status_code == retry.status_code == 200
            assert (
                first.json()["result"]["structuredContent"]["name"]
                == retry.json()["result"]["structuredContent"]["name"]
            )

    asyncio.run(asyncio.wait_for(run(), timeout=15))
    assert len(list(gallery.services.image_files.iter_image_paths())) == 1


@pytest.mark.parametrize("disconnect", ["asyncio", "anyio"])
def test_disconnect_during_save_keeps_receipt_pending_and_replays_after_completion(
    gallery: Any, monkeypatch: pytest.MonkeyPatch, disconnect: str
) -> None:
    saving, release = threading.Event(), threading.Event()
    services = gallery.services
    original_save = services.image_files.save

    def block_save(**kwargs: Any) -> None:
        saving.set()
        assert release.wait(10)
        original_save(**kwargs)

    monkeypatch.setattr(services.image_files, "save", block_save)

    async def run() -> None:
        scope = anyio.CancelScope()

        async def request() -> None:
            with scope:
                await _call(gallery.owner, _png())

        first = asyncio.create_task(request())
        try:
            assert await asyncio.to_thread(saving.wait, 5)
            if disconnect == "anyio":
                scope.cancel()
            else:
                first.cancel()
                await asyncio.sleep(0)
                first.cancel()  # Server shutdown follows the disconnect.
            with pytest.raises(ToolError, match="busy|progress"):
                await _call(gallery.owner, _png())
            # Orderly shutdown drains requests before closing the database.
            assert not first.done()
        finally:
            release.set()

        if disconnect == "anyio":
            await first
            assert scope.cancelled_caught
        else:
            with pytest.raises(asyncio.CancelledError):
                await first
        [path] = list(services.image_files.iter_image_paths())
        result = await _call(gallery.owner, _png())
        assert result["name"] == path.name

    asyncio.run(run())


def test_disk_failure_leaves_no_media_or_replay_and_same_key_can_retry(
    gallery: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.services.image_files.image_files_common import ImageFileSaveException

    def fail(**kwargs: Any) -> None:
        raise ImageFileSaveException("private-disk-path")

    with monkeypatch.context() as patch:
        patch.setattr(gallery.services.image_files, "save", fail)
        with pytest.raises(ToolError, match="save|store") as caught:
            asyncio.run(_call(gallery.owner, _png()))
    assert "private-disk-path" not in str(caught.value)
    assert not list(gallery.services.image_files.iter_image_paths())
    assert not gallery.services.events.events
    name = asyncio.run(_call(gallery.owner, _png()))["name"]
    assert gallery.services.image_records.exists(name)


def test_multipart_and_direct_video_uploads_share_capacity(gallery: Any) -> None:
    from invokeai.app.api_app import VideoUploadLimitASGIMiddleware, app

    middleware = next(item for item in app.user_middleware if item.cls is VideoUploadLimitASGIMiddleware)
    headers = {"Authorization": f"Bearer {create_access_token(gallery.owner)}"}
    invalid = {**_png(), "kind": "video", "mime_type": "video/mp4"}

    async def run() -> None:
        started, release = asyncio.Event(), asyncio.Event()

        async def receiving(scope: Any, receive: Any, send: Any) -> None:
            started.set()
            await release.wait()
            await receive()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        transport = httpx.ASGITransport(app=middleware.cls(receiving, **middleware.kwargs))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            active = asyncio.create_task(client.post("/api/v1/videos/upload", headers=headers))
            try:
                await started.wait()
                with pytest.raises(ToolError, match="busy"):
                    await _call(gallery.owner, invalid)
                with pytest.raises(ToolError, match="unsupported video"):
                    await _call(gallery.other, invalid)
            finally:
                release.set()
                await active
            with pytest.raises(ToolError, match="unsupported video"):
                await _call(gallery.owner, invalid)

    asyncio.run(asyncio.wait_for(run(), timeout=10))


@pytest.mark.parametrize("failure", ["partial", "before_commit", "after_commit"])
def test_interrupted_upload_recovers_one_file_and_one_record(
    gallery: Any, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    services, owner = gallery.services, gallery.owner
    board = services.board_records.save("Destination", owner.user_id)
    args = {**_png(), "board_id": board.board_id}
    original_save = services.image_files.save
    save_record = services.image_records.save

    def interrupt_save(**kwargs: Any) -> None:
        original_save(**kwargs)
        if failure == "partial":
            path = services.image_files.get_path(kwargs["image_name"], image_subfolder=kwargs["image_subfolder"])
            path.write_bytes(b"partial")
        raise RuntimeError("interrupted after writing the file")

    def lose_response(**kwargs: Any) -> None:
        save_record(**kwargs)
        raise RuntimeError("lost commit response")

    with monkeypatch.context() as patch:
        if failure == "after_commit":
            patch.setattr(services.image_records, "save", lose_response)
        else:
            patch.setattr(services.image_files, "save", interrupt_save)
        with pytest.raises(ToolError, match="save"):
            asyncio.run(_call(owner, args))
    original_names = services.board_image_records.get_all_board_image_names_for_board(board.board_id, None, None)
    if failure == "after_commit":
        assert len(original_names) == 1
    else:
        assert not original_names

    uploaded = asyncio.run(_call(owner, args))
    assert asyncio.run(_call(owner, args)) == uploaded
    name = uploaded["name"]
    assert not original_names or original_names == [name]
    assert services.board_image_records.get_all_board_image_names_for_board(board.board_id, None, None) == [name]
    assert [path.name for path in services.image_files.iter_image_paths()] == [name]
    with Image.open(services.images.get_path(name)) as saved:
        assert saved.getpixel((0, 0)) == (255, 0, 0, 255)


@pytest.mark.parametrize("state", ["missing", "partial", "intact", "deleted", "transferred", "moved", "replaced"])
def test_retry_repairs_only_the_original_interrupted_upload(gallery: Any, state: str) -> None:
    services, owner = gallery.services, gallery.owner
    board = services.board_records.save("Original", owner.user_id)
    args = {**_png(), "board_id": board.board_id}
    original = asyncio.run(_call(owner, args))
    name = original["name"]
    path = Path(services.images.get_path(name))
    thumbnail = Path(services.images.get_path(name, thumbnail=True))
    contents = path.read_bytes()
    with services.database.begin(write=True) as conn:
        conn.execute(update(media_upload_receipts).values(complete=False))
        if state == "transferred":
            conn.execute(update(images).where(images.c.image_name == name).values(user_id=gallery.other.user_id))

    if state == "deleted":
        services.images.delete(name)
    elif state == "moved":
        services.board_image_records.remove_image_from_board(name, board.board_id)
    elif state == "missing":
        path.unlink()
        thumbnail.unlink()
    elif state == "partial":
        path.write_bytes(contents[:24])
        thumbnail.unlink()
    elif state == "replaced":
        path.write_bytes(b"someone else's file")
    before = path.read_bytes() if path.exists() else None

    with pytest.raises(ToolError, match="different"):
        asyncio.run(_call(owner, {**args, **_png("blue")}))
    if state in ("deleted", "transferred", "moved", "replaced"):
        with pytest.raises(ToolError, match="unavailable"):
            asyncio.run(_call(owner, args))
        assert (path.read_bytes() if path.exists() else None) == before
    else:
        assert asyncio.run(_call(owner, args)) == original
        assert asyncio.run(_call(owner, args)) == original
        assert path.read_bytes() == contents
        assert thumbnail.is_file()
    assert [item.name for item in services.image_files.iter_image_paths()] == ([] if state == "deleted" else [name])


@pytest.mark.parametrize("collision", ["record", "file", "thumbnail"])
def test_upload_cannot_overwrite_an_existing_name(
    gallery: Any, monkeypatch: pytest.MonkeyPatch, collision: str
) -> None:
    services = gallery.services
    services.configuration.image_subfolder_strategy = "flat"
    name = asyncio.run(_call(gallery.other, _png()))["name"]
    full, thumbnail = services.image_files.get_storage_paths(name, "")
    if collision != "record":
        services.image_records.delete(name)
    if collision == "thumbnail":
        full.unlink()
    if collision == "file":
        thumbnail.unlink()
    before = {path: path.read_bytes() for path in (full, thumbnail) if path.exists()}
    monkeypatch.setattr(services.names, "create_image_name", lambda: name)
    with pytest.raises(ToolError, match="save"):
        asyncio.run(_call(gallery.owner, _png("blue")))
    assert {path: path.read_bytes() for path in (full, thumbnail) if path.exists()} == before
    assert services.image_records.get_user_id(name) == (gallery.other.user_id if collision == "record" else None)
