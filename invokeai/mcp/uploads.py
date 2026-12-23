"""Bounded, retryable gallery imports from MCP clients that can send file bytes."""

import asyncio
import base64
import hashlib
import json
import tempfile
from contextlib import suppress
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
from fastapi import HTTPException
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field
from starlette.requests import Request

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.request_capacity import RequestCapacity
from invokeai.app.api.routers import images, videos
from invokeai.app.api.routers._access import (
    assert_board_write_access,
)
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import BoardAccessDeniedError
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
from invokeai.app.services.image_files.image_files_common import (
    ImageFileNotFoundException,
    ImageStorageUnavailableException,
)
from invokeai.app.services.image_records.image_records_common import ImageCategory, ImageRecordNotFoundException
from invokeai.app.services.images.images_common import ImageDTO
from invokeai.app.services.shared.database.queries.uploads import (
    UploadConflict,
    UploadInterrupted,
    UploadPending,
    UploadReplay,
    UploadRequest,
    UploadUnavailable,
)
from invokeai.app.services.shared.media_references import MediaKind
from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException
from invokeai.app.services.videos.videos_common import VideoDTO
from invokeai.mcp.auth import require_mcp_user
from invokeai.mcp.media import MediaUnavailable, _request_path, resolve_media

_MAX_BYTES = 2 * 1024 * 1024
_MAX_ENCODED = 4 * ((_MAX_BYTES + 2) // 3)
_IMAGE_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_IMAGE_UPLOAD_CAPACITY = RequestCapacity(2, 1)


def _replay(user: TokenData, kind: MediaKind, name: str) -> ImageDTO | VideoDTO:
    services = ApiDependencies.invoker.services
    try:
        resolve_media(kind, name, user)
        if kind == "image":
            owner = services.image_records.get_user_id(name)
            dto = services.images.get_dto(name)
        else:
            owner = services.video_records.get_user_id(name)
            dto = services.videos.get_dto(name)
    except MediaUnavailable as error:
        if isinstance(error.__cause__, ImageStorageUnavailableException):
            raise ToolError("Image storage is busy. Retry later.") from None
        raise ToolError("Original upload unavailable") from None
    except (HTTPException, ImageFileNotFoundException, ImageRecordNotFoundException, VideoRecordNotFoundException):
        raise ToolError("Original upload unavailable")
    except ImageStorageUnavailableException:
        raise ToolError("Image storage is busy. Retry later.")
    if owner != user.user_id:
        raise ToolError("Original upload unavailable")
    return dto


def _upload(
    user: TokenData, kind: MediaKind, mime_type: str, data_base64: str, upload_key: str, board_id: str | None
) -> ImageDTO | VideoDTO:
    services = ApiDependencies.invoker.services
    if kind == "image":
        assert_image_move_maintenance_inactive()
        if mime_type not in _IMAGE_FORMATS:
            raise ToolError("Expected PNG, JPEG or WebP image MIME type")
    elif mime_type != "video/mp4":
        raise ToolError("Expected video/mp4 MIME type")
    too_large = f"Direct uploads allow 2 MiB. Use authenticated multipart /api/v1/{kind}s/upload for larger files."
    if len(data_base64) > _MAX_ENCODED:
        raise ToolError(too_large)
    try:
        data = base64.b64decode(data_base64, validate=True)
    except ValueError:
        raise ToolError("Expected base64 file bytes")
    if len(data) > _MAX_BYTES:
        raise ToolError(too_large)

    digest = hashlib.sha256(json.dumps([kind, mime_type, board_id]).encode())
    digest.update(data)
    upload = UploadRequest(upload_key, digest.hexdigest(), board_id, user.is_admin, user.token_epoch)
    try:
        name = services.database.queries.uploads.lookup(user.user_id, upload)
    except UploadInterrupted as interrupted:
        upload = replace(upload, interrupted_name=interrupted.media_name)
    else:
        if name is not None:
            return _replay(user, kind, name)

    assert_board_write_access(board_id, user)
    try:
        if kind == "image":
            return images.ingest_image_bytes(
                data,
                user,
                image_category=ImageCategory.USER,
                is_intermediate=False,
                board_id=board_id,
                upload=upload,
                expected_format=_IMAGE_FORMATS[mime_type],
            )
        with tempfile.TemporaryDirectory(prefix="invokeai_upload_") as folder:
            path = Path(folder) / "clip.mp4"
            path.write_bytes(data)
            return videos.ingest_video_file(
                path,
                user,
                video_category=ImageCategory.USER,
                is_intermediate=False,
                board_id=board_id,
                upload=upload,
            )
    except UploadReplay as replay:
        return _replay(user, kind, replay.media_name)


def _upload_in_worker(
    user: TokenData, kind: MediaKind, mime_type: str, data_base64: str, upload_key: str, board_id: str | None
) -> ImageDTO | VideoDTO:
    # A disconnect cannot stop a running worker. It owns the slot until the file and receipt are settled.
    capacity = videos.VIDEO_UPLOAD_CAPACITY if kind == "video" else _IMAGE_UPLOAD_CAPACITY
    user_id = user.user_id if ApiDependencies.invoker.services.configuration.multiuser else None
    if capacity.claim(user_id) is not None:
        raise ToolError("Uploads are busy. Retry with the same upload_key.")
    try:
        return _upload(user, kind, mime_type, data_base64, upload_key, board_id)
    except UploadUnavailable:
        raise ToolError("Original upload unavailable")
    except UploadConflict:
        raise ToolError("This upload_key is already bound to a different upload")
    except UploadPending:
        raise ToolError("Upload receipt limit reached. Retry with the same upload_key after older receipts expire.")
    except images.Unsupported16BitTransparency:
        raise ToolError("16-bit grayscale PNGs with transparency are unsupported. Provide an RGBA PNG.")
    except (BoardAccessDeniedError, BoardRecordNotFoundException, PermissionError):
        raise ToolError("Upload to this board is not permitted")
    except HTTPException as error:
        if error.status_code in (403, 404):
            raise ToolError("Upload to this board is not permitted")
        if error.status_code == 409:
            raise ToolError("Image storage maintenance is active. Retry later.")
        if error.status_code == 413:
            raise ToolError("Direct upload pixel limit exceeded. Use authenticated multipart upload.")
        raise ToolError(f"Invalid or unsupported {kind} file")
    except ToolError:
        raise
    except Exception:
        raise ToolError("Could not save the upload. Retry with the same upload_key.")
    finally:
        capacity.release(user_id)


async def upload_media(
    ctx: Context[Any, Request],
    kind: MediaKind,
    mime_type: Literal["image/png", "image/jpeg", "image/webp", "video/mp4"],
    data_base64: Annotated[
        str, Field(min_length=1, description="Base64 bytes supplied by the client. Maximum 2 MiB decoded.")
    ],
    upload_key: Annotated[str, Field(min_length=1, max_length=255, pattern=r"^[A-Za-z0-9._:-]+$")],
    board_id: Annotated[str, Field(min_length=1, max_length=255)] | None = None,
) -> dict[str, Any]:
    """Upload a PNG, JPEG, WebP or MP4 to the gallery. Reuse the same key only for identical retries within 7 days.

    For files over 2 MiB or 16,777,216 pixels, use authenticated multipart /api/v1/images/upload or
    /api/v1/videos/upload. Do not pass a URL or a local path.
    """
    user = require_mcp_user(ctx)
    worker = asyncio.get_running_loop().run_in_executor(
        None, copy_context().run, _upload_in_worker, user, kind, mime_type, data_base64, upload_key, board_id
    )
    try:
        dto = await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Keep the request alive through SDK and repeated task cancellation until shutdown can safely close the DB.
        with anyio.CancelScope(shield=True):
            while not worker.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait([worker])
        worker.exception()  # Observe any failure without replacing the disconnect.
        raise
    scope = ctx.request_context.request.scope
    result = {
        "status": "available",
        "kind": kind,
        "width": dto.width,
        "height": dto.height,
        "board_id": dto.board_id,
        "thumbnail_url": _request_path(dto.thumbnail_url, scope),
    }
    if isinstance(dto, ImageDTO):
        return {**result, "name": dto.image_name, "image_url": _request_path(dto.image_url, scope)}
    return {
        **result,
        "name": dto.video_name,
        "video_url": _request_path(dto.video_url, scope),
        "duration": dto.duration,
        "fps": dto.fps,
    }
