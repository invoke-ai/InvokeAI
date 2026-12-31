"""Authorized gallery reads and bounded MCP response content."""

import asyncio
import base64
import json
import mimetypes
from collections.abc import Callable, Mapping
from contextvars import copy_context
from pathlib import Path
from stat import S_ISREG
from time import monotonic
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import HTTPException
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import BlobResourceContents, CallToolResult, EmbeddedResource, ImageContent, TextContent
from pydantic import Field, TypeAdapter
from starlette.requests import Request

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.request_capacity import RequestCapacity
from invokeai.app.api.routers._access import assert_image_read_access, assert_video_read_access
from invokeai.app.api.routers._limits import MAX_IMAGE_BATCH_SIZE, MAX_VIDEO_BATCH_SIZE
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.image_files.image_files_common import (
    ImageFileNotFoundException,
    ImageStorageUnavailableException,
)
from invokeai.app.services.image_records.image_records_common import ImageRecord, ImageRecordNotFoundException
from invokeai.app.services.shared.media_references import MediaKind
from invokeai.app.services.video_files.video_files_common import VideoFileNotFoundException
from invokeai.app.services.video_records.video_records_common import VideoRecord, VideoRecordNotFoundException
from invokeai.mcp.auth import require_mcp_user

_MAX_MEDIA_BYTES = 16 * 1024 * 1024
_RESULT_BUILD_CAPACITY = RequestCapacity(2, 1)

MediaName = Annotated[str, Field(strict=True, min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$")]
MediaContent = Literal["none", "preview", "original"]
_MEDIA_NAME = TypeAdapter(MediaName)
_READ_ERRORS = (
    ImageFileNotFoundException,
    ImageRecordNotFoundException,
    VideoFileNotFoundException,
    VideoRecordNotFoundException,
    OSError,
    ValueError,
)


def media_input_schema(kind: MediaKind) -> dict[str, Any]:
    key = f"{kind}_name"
    return {
        "type": "object",
        "properties": {key: _MEDIA_NAME.json_schema()},
        "required": [key],
        "additionalProperties": False,
    }


class MediaUnavailable(ValueError):
    """A media reference cannot be used by this caller."""


class IntermediateMedia(MediaUnavailable):
    """Intermediate outputs are omitted entirely from job results."""


class RetryableStorageError(ToolError):
    """Image storage is temporarily unavailable; callers can retry the same request."""

    def __init__(self) -> None:
        super().__init__("Image storage is temporarily unavailable. Retry the request.")


def resolve_media(
    kind: MediaKind, name: str, user: TokenData, *, batch_started_at: float | None = None
) -> tuple[ImageRecord | VideoRecord, Path, int]:
    """Resolve an exact gallery reference using the same grants and storage paths as the HTTP routes."""
    services = ApiDependencies.invoker.services
    try:
        _MEDIA_NAME.validate_python(name)
        if kind == "image":
            assert_image_read_access(name, user)
            record: ImageRecord | VideoRecord = services.image_records.get(name)
        elif kind == "video":
            assert_video_read_access(name, user)
            record = services.video_records.get(name)
        else:
            raise MediaUnavailable
        if record.is_intermediate:
            raise IntermediateMedia
        if kind == "image":
            assert_image_move_maintenance_inactive()
            path = Path(services.images.get_served_path(name, batch_started_at=batch_started_at))
        else:
            path = Path(services.videos.get_path(name))
        stat = path.stat()
        if not S_ISREG(stat.st_mode) or stat.st_size <= 0:
            raise MediaUnavailable
        return record, path, stat.st_size
    except HTTPException as error:
        if error.status_code == 409:
            raise ToolError("Image storage maintenance is active; retry later") from error
        if error.status_code in (403, 404):
            raise MediaUnavailable from error
        raise
    except MediaUnavailable:
        raise
    except ImageStorageUnavailableException as error:
        raise RetryableStorageError() from error
    except _READ_ERRORS as error:
        raise MediaUnavailable from error


class MediaBatch:
    """Count all references before I/O, then resolve each distinct name once for this request."""

    def __init__(self, user: TokenData) -> None:
        self._user = user
        self._started = monotonic()
        self._counts = {"image": 0, "video": 0}
        self._records: dict[
            tuple[MediaKind, str], ImageRecord | VideoRecord | type[MediaUnavailable | RetryableStorageError]
        ] = {}

    def reserve(self, kind: MediaKind, count: int = 1) -> None:
        limit = MAX_IMAGE_BATCH_SIZE if kind == "image" else MAX_VIDEO_BATCH_SIZE
        self._counts[kind] += count
        if self._counts[kind] > limit:
            raise ToolError(f"A request may include at most {limit} {kind} references, including repeats")

    def record(self, kind: MediaKind, name: str) -> ImageRecord | VideoRecord:
        if not isinstance(name, str):
            raise MediaUnavailable
        key = kind, name
        if key not in self._records:
            try:
                self._records[key] = resolve_media(kind, name, self._user, batch_started_at=self._started)[0]
            except (MediaUnavailable, RetryableStorageError) as error:
                self._records[key] = type(error)
        record = self._records[key]
        if isinstance(record, type):
            raise record
        return record


def _request_path(url: str, scope: Mapping[str, Any]) -> str:
    root_path = scope.get("app_root_path", scope.get("root_path", ""))
    prefix = root_path.strip("/") if isinstance(root_path, str) else ""
    path = f"/{url.lstrip('/')}"
    return f"/{quote(prefix)}{path}" if prefix else path


def media_metadata(
    kind: MediaKind, name: str, record: ImageRecord | VideoRecord, scope: Mapping[str, Any]
) -> dict[str, Any]:
    services = ApiDependencies.invoker.services
    media = services.images if kind == "image" else services.videos
    metadata: dict[str, Any] = {
        "status": "available",
        f"{kind}_url": _request_path(media.get_url(name), scope),
        "thumbnail_url": _request_path(media.get_url(name, thumbnail=True), scope),
        "width": record.width,
        "height": record.height,
    }
    if isinstance(record, VideoRecord):
        metadata.update(duration=record.duration, fps=record.fps)
    return metadata


def _read_content(
    kind: MediaKind, name: str, path: Path, size: int, content: MediaContent
) -> ImageContent | EmbeddedResource | None:
    if content == "none":
        return None
    try:
        if content == "preview":
            services = ApiDependencies.invoker.services
            media = services.images if kind == "image" else services.videos
            path = Path(media.get_path(name, thumbnail=True))
            size = path.stat().st_size
        if not 0 < size <= _MAX_MEDIA_BYTES:
            return None
        with path.open("rb") as source:
            data = source.read(size + 1)
        if len(data) != size:
            raise OSError("Media changed during read")
    except (ImageRecordNotFoundException, VideoRecordNotFoundException) as error:
        raise MediaUnavailable from error
    except _READ_ERRORS as error:
        # A missing poster does not make the original unavailable.
        if content == "preview":
            return None
        raise MediaUnavailable from error

    encoded = base64.b64encode(data).decode("ascii")
    if kind == "video" and content == "original":
        return EmbeddedResource(
            resource=BlobResourceContents(uri=f"invokeai://videos/{name}", mime_type="video/mp4", blob=encoded)
        )
    mime_type = "image/webp" if content == "preview" else mimetypes.guess_type(path.name)[0] or "image/png"
    return ImageContent(data=encoded, mime_type=mime_type)


def media_result(metadata: dict[str, Any], block: ImageContent | EmbeddedResource | None = None) -> CallToolResult:
    text = TextContent(text=json.dumps(metadata, separators=(",", ":")))
    return CallToolResult(content=[text] if block is None else [block, text], structured_content=metadata)


def _release_result_slot(worker: asyncio.Future[CallToolResult], user_id: str) -> None:
    _RESULT_BUILD_CAPACITY.release(user_id)
    if not worker.cancelled():
        worker.exception()  # Observe failures even if the client disconnected.


async def build_media_result(user_id: str, build: Callable[..., CallToolResult], *args: Any) -> CallToolResult:
    if _RESULT_BUILD_CAPACITY.claim(user_id) is not None:
        raise ToolError("Media results are busy. Please retry later.")
    try:
        worker = asyncio.get_running_loop().run_in_executor(None, copy_context().run, build, *args)
    except BaseException:
        _RESULT_BUILD_CAPACITY.release(user_id)
        raise
    # Cancelling the request cannot stop a running thread. Keep its slot until it actually finishes.
    worker.add_done_callback(lambda completed: _release_result_slot(completed, user_id))
    return await asyncio.shield(worker)


async def get_media(
    ctx: Context[Any, Request], kind: MediaKind, name: MediaName, content: MediaContent = "preview"
) -> CallToolResult:
    """Fetch one gallery image or video by its exact stored name.

    The default preview is an image thumbnail or video poster. Choose none for URLs only or original for
    an image or binary video resource up to 16 MiB. The last block contains JSON metadata. Use the returned
    image_url or range-capable video_url on the same origin, with the same bearer token in multi-user mode.
    """
    user = require_mcp_user(ctx)
    scope = ctx.request_context.request.scope

    def build() -> CallToolResult:
        try:
            record, path, size = resolve_media(kind, name, user)
            block = _read_content(kind, name, path, size, content)
        except MediaUnavailable:
            return media_result({"status": "unavailable"})
        metadata = media_metadata(kind, name, record, scope)
        metadata.update(kind=kind, name=name, embedded=block is not None, content_block_index=0 if block else None)
        return media_result(metadata, block)

    return await build_media_result(user.user_id, build)
