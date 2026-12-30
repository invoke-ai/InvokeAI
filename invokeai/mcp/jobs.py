"""Read-only MCP tools for submitted InvokeAI jobs."""

import asyncio
import types
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Union, get_args, get_origin

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult
from pydantic import Field, ValidationError
from starlette.requests import Request

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers.session_queue import MAX_QUEUE_ITEM_IDS_PER_REQUEST
from invokeai.app.invocations.baseinvocation import BaseInvocationOutput, InvocationRegistry
from invokeai.app.invocations.fields import ImageField, VideoField
from invokeai.app.invocations.workflow_return import WorkflowReturnOutput
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.session_queue.session_queue_common import (
    DEFAULT_QUEUE_ID,
    QueueItemStatus,
    SessionQueueItem,
    SessionQueueItemNotFoundError,
)
from invokeai.app.services.shared.media_references import MediaKind
from invokeai.mcp.auth import require_mcp_user
from invokeai.mcp.media import (
    IntermediateMedia,
    MediaBatch,
    MediaUnavailable,
    RetryableStorageError,
    build_media_result,
    media_metadata,
    media_result,
)

JobItemId = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
JobItemIds = Annotated[list[JobItemId], Field(min_length=1, max_length=MAX_QUEUE_ITEM_IDS_PER_REQUEST)]
BatchId = Annotated[str, Field(min_length=1, max_length=255)]


def _unavailable(batch_id: str, item_ids: list[int]) -> dict[str, Any]:
    return {"status": "unavailable", "batch_id": batch_id, "item_ids": item_ids}


def _validate_job_item_ids(item_ids: list[int]) -> None:
    """Reject duplicate IDs before making queue reads. The MCP schema bounds the typed list."""
    if len(set(item_ids)) != len(item_ids):
        raise ToolError("item_ids must not contain duplicates")


def _get_job_statuses(batch_id: str, item_ids: list[int], user_id: str) -> list[QueueItemStatus] | None:
    """Check ownership and status without hydrating queue items or their graphs."""
    queue = ApiDependencies.invoker.services.session_queue
    statuses = queue.get_queue_item_statuses_by_ids(DEFAULT_QUEUE_ID, item_ids)
    if len(statuses) != len(item_ids):
        return None
    for item_id, status in zip(item_ids, statuses, strict=True):
        if status.item_id != item_id or status.batch_id != batch_id or status.user_id != user_id:
            return None
    return statuses


def _item_status(item_id: int, status: str, error_type: str | None, has_error_message: bool) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "status": status,
        "error_type": error_type,
        "error_message": "Job failed; detailed error omitted." if has_error_message else None,
    }


async def get_job_status(ctx: Context[Any, Request], batch_id: BatchId, item_ids: JobItemIds) -> dict[str, Any]:
    """Get queue status using the batch and item IDs from submission.

    If any requested item is missing, inaccessible or outside the batch, the entire request returns unavailable.
    """
    token = require_mcp_user(ctx)
    _validate_job_item_ids(item_ids)
    statuses = await asyncio.to_thread(_get_job_statuses, batch_id, item_ids, token.user_id)
    if statuses is None:
        return _unavailable(batch_id, item_ids)
    return {
        "status": "available",
        "batch_id": batch_id,
        "items": [
            _item_status(status.item_id, status.status, status.error_type, status.has_error_message)
            for status in statuses
        ],
    }


def _iter_declared_media(value: Any, annotation: Any) -> Iterator[ImageField | VideoField]:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        yield from _iter_declared_media(value, args[0])
    elif origin in (Union, types.UnionType):
        for arg in args:
            if arg is not type(None):
                yield from _iter_declared_media(value, arg)
    elif annotation in (ImageField, VideoField):
        if isinstance(value, annotation):
            yield value
        elif isinstance(value, Mapping):
            try:
                yield annotation.model_validate(value)
            except ValidationError:
                return
    elif origin in (list, tuple) and isinstance(value, (list, tuple)) and args:
        for child in value:
            yield from _iter_declared_media(child, args[0])


def _iter_output_media(value: Any) -> Iterator[ImageField | VideoField]:
    if isinstance(value, Mapping):
        output_type = value.get("type")
        output_class = InvocationRegistry.get_output_for_type(output_type) if isinstance(output_type, str) else None
        if output_class is None:
            return
        try:
            value = output_class.model_validate(value)
        except ValidationError:
            return
    if not isinstance(value, BaseInvocationOutput):
        return
    if isinstance(value, WorkflowReturnOutput):
        for returned_value in value.values.values():
            yield from _iter_returned_media(returned_value)
        return
    for field_name, field_info in type(value).model_fields.items():
        # ExtractVideoRangeOutput echoes its source for provenance, alongside the actual trimmed clip.
        if field_name != "source_video":
            yield from _iter_declared_media(getattr(value, field_name, None), field_info.annotation)


def _iter_returned_media(value: Any) -> Iterator[ImageField | VideoField]:
    if isinstance(value, (ImageField, VideoField)):
        yield value
    elif isinstance(value, Mapping) and value.keys() == {"image_name"}:
        yield from _iter_declared_media(value, ImageField)
    elif isinstance(value, Mapping) and value.keys() == {"video_name"}:
        yield from _iter_declared_media(value, VideoField)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_returned_media(child)
    else:
        yield from _iter_output_media(value)


def _media_key(media: ImageField | VideoField) -> tuple[MediaKind, str]:
    if isinstance(media, ImageField):
        return "image", media.image_name
    return "video", media.video_name


def _result_media(item: SessionQueueItem, exec_node_id: str, output: Any) -> Iterator[tuple[MediaKind, str]]:
    # Prepared invocations carry the connected values for this particular execution.
    node = item.session.execution_graph.nodes.get(exec_node_id)
    if node is None:
        source_node_id = item.session.prepared_source_mapping.get(exec_node_id, exec_node_id)
        node = item.session.graph.nodes.get(source_node_id)
    if node is not None and node.get_type() in {"image", "image_collection", "video"}:
        return
    inputs = None
    for media in _iter_output_media(output):
        if inputs is None and node is not None and not isinstance(output, WorkflowReturnOutput):
            inputs = {
                _media_key(value)
                for name, field in type(node).model_fields.items()
                for value in _iter_declared_media(getattr(node, name, None), field.annotation)
            }
        key = _media_key(media)
        if inputs is None or key not in inputs:
            yield key


def _build_job_results(
    batch_id: str,
    item_ids: list[int],
    user: TokenData,
    scope: Mapping[str, Any],
) -> CallToolResult:
    queue = ApiDependencies.invoker.services.session_queue
    batch = MediaBatch(user)
    if _get_job_statuses(batch_id, item_ids, user.user_id) is None:
        return media_result(_unavailable(batch_id, item_ids))

    structured_items: list[dict[str, Any]] = []
    pending: list[tuple[dict[str, Any], MediaKind, str, int, str]] = []
    for item_id in item_ids:
        try:
            item = queue.get_queue_item_for_api(item_id)
        except SessionQueueItemNotFoundError:
            return media_result(_unavailable(batch_id, item_ids))
        if item.queue_id != DEFAULT_QUEUE_ID or item.batch_id != batch_id or item.user_id != user.user_id:
            return media_result(_unavailable(batch_id, item_ids))

        entry = _item_status(item.item_id, item.status, item.error_type, item.error_message is not None) | {
            "images": [],
            "videos": [],
        }
        for node_id, output in item.session.results.items():
            if not isinstance(node_id, str):
                continue
            indices = {"image": 0, "video": 0}
            for kind, name in _result_media(item, node_id, output):
                batch.reserve(kind)
                pending.append((entry, kind, node_id, indices[kind], name))
                indices[kind] += 1
        structured_items.append(entry)

    # Check every projected item's owner before resolving any gallery reference.
    for entry, kind, node_id, index, name in pending:
        output = {"node_id": node_id, f"{kind}_index": index}
        try:
            record = batch.record(kind, name)
        except IntermediateMedia:
            continue
        except RetryableStorageError:
            output["status"] = "unavailable"
            output["retryable"] = True
        except MediaUnavailable:
            output["status"] = "unavailable"
        else:
            output[f"{kind}_name"] = name
            output.update(media_metadata(kind, name, record, scope))
        entry[f"{kind}s"].append(output)
    return media_result({"status": "available", "batch_id": batch_id, "items": structured_items})


async def get_job_results(ctx: Context[Any, Request], batch_id: BatchId, item_ids: JobItemIds) -> CallToolResult:
    """Get final image and video metadata using the batch and item IDs from submission.

    If any requested item is missing, inaccessible or outside the batch, the entire request returns unavailable.
    The single text block contains JSON metadata. Call get_media for a preview or bounded original.
    Fetch image_url, video_url or thumbnail_url on the same InvokeAI origin with the same bearer token
    in multi-user mode. Full videos support HTTP range requests.
    Retry the same request when an output has status unavailable and retryable true.
    """
    token = require_mcp_user(ctx)
    _validate_job_item_ids(item_ids)
    return await build_media_result(
        token.user_id, _build_job_results, batch_id, item_ids, token, ctx.request_context.request.scope
    )
