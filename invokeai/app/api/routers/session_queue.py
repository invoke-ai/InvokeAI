import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Annotated, Any, Literal, Optional, TypeVar

from fastapi import Body, HTTPException, Path, Query
from fastapi.routing import APIRouter
from pydantic import BaseModel, Field

from invokeai.app.api.auth_dependencies import AdminUserOrDefault, CurrentUserOrDefault
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.api.routers.working_memory import coded_conflict
from invokeai.app.services.progress_previews.progress_previews_common import ProgressPreviewDTO
from invokeai.app.services.session_processor.session_processor_common import (
    PauseAfterBatchFinishedError,
    PauseAfterBatchNotFoundError,
    SessionProcessorStatus,
)
from invokeai.app.services.session_queue.result_refs import ResultRef, media_ref, output_member, single_refs
from invokeai.app.services.session_queue.session_queue_common import (
    ActiveItemIdsResult,
    Batch,
    BatchBand,
    BatchBandResult,
    BatchItemGroup,
    BatchItemList,
    BatchList,
    BatchSection,
    BatchStatus,
    CancelAllExceptCurrentResult,
    CancelByBatchIDsResult,
    CancelByDestinationResult,
    CancelByQueueIDResult,
    ClearResult,
    DeleteAllExceptCurrentResult,
    DeleteByDestinationResult,
    EnqueueBatchReceipt,
    EnqueueBatchResult,
    EnqueueIdempotencyConflictError,
    EnqueueProjectNotFoundError,
    EnqueueReceiptLimitError,
    InvalidBatchCursorError,
    ItemIdsResult,
    PruneResult,
    QueueItemDeliveryRequest,
    QueueItemDeliveryResult,
    RetryableStatus,
    RetryItemsResult,
    SessionQueueCountsByDestination,
    SessionQueueItem,
    SessionQueueItemNotFoundError,
    SessionQueueItemSummary,
    SessionQueueMode,
    SessionQueueStatus,
    dequeue_mode,
)
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.app.services.video_records.video_records_common import VideoRecordNotFoundException
from invokeai.app.services.working_memory_calibration.working_memory_calibration_common import (
    CALIBRATION_ORIGIN_PREFIX,
    CalibrationAttemptBusyError,
    CalibrationAttemptInterleavedError,
    CalibrationStoreError,
    is_reserved_origin,
)

session_queue_router = APIRouter(prefix="/v1/queue", tags=["queue"])

# Upper bound on the number of item ids a client may ask about in one request. Without it a
# caller can post tens of thousands of ids and make the database grind through a long-running
# query. The list is meant to cover the rows a client actually has on screen, so this is far
# above any legitimate use. A limited id listing is capped at the same size, since its ids are
# fetched to be hydrated that way.
MAX_QUEUE_ITEM_IDS_PER_REQUEST = 1000


class SessionQueueAndProcessorStatus(BaseModel):
    """The overall status of session queue and processor"""

    queue: SessionQueueStatus
    processor: SessionProcessorStatus
    mode: SessionQueueMode = Field(description="The order the queue dequeues in")
    multiuser: bool = Field(description="Whether the server serves several accounts")


def _image_record_exists(image_name: str) -> bool:
    return ApiDependencies.invoker.services.image_records.exists(image_name)


def _video_record_exists(video_name: str) -> bool:
    # video_records has no exists() the way image_records does, and widening that ABC would add
    # divergence from upstream for no gain here — get() already answers the question.
    try:
        ApiDependencies.invoker.services.video_records.get(video_name)
    except VideoRecordNotFoundException:
        return False
    return True


def strip_missing_image_results(
    queue_item: SessionQueueItem,
    image_exists: Callable[[str], bool] | None = None,
    video_exists: Callable[[str], bool] | None = None,
) -> SessionQueueItem:
    """Remove result outputs whose image or video records have been deleted.

    Completed queue history can outlive its output media. API clients hydrate
    images and videos listed in `session.results`; returning stale names makes them
    loop on 404s. Keep the queue item/history, but do not advertise impossible outputs.
    """
    if not queue_item.session.results:
        return queue_item

    exists_by_kind = {"image": image_exists or _image_record_exists, "video": video_exists or _video_record_exists}
    filtered_results = {}
    did_filter = False
    cache: dict[ResultRef, bool] = {}

    def cached_exists(ref: ResultRef) -> bool:
        if ref not in cache:
            cache[ref] = exists_by_kind[ref.kind](ref.name)
        return cache[ref]

    for node_id, output in queue_item.session.results.items():
        if not all(cached_exists(ref) for ref in single_refs(output)):
            did_filter = True
            continue

        collection = output_member(output, "collection")
        if isinstance(collection, list) and any(media_ref(item) is not None for item in collection):
            filtered_collection = [
                item for item in collection if (ref := media_ref(item)) is None or cached_exists(ref)
            ]
            if len(filtered_collection) != len(collection):
                did_filter = True
                if len(filtered_collection) == 0:
                    continue
                if isinstance(output, dict):
                    output = {**output, "collection": filtered_collection}
                else:
                    output = output.model_copy(update={"collection": filtered_collection})

        filtered_results[node_id] = output

    if not did_filter:
        return queue_item

    sanitized_item = queue_item.model_copy(deep=True)
    sanitized_item.session.results = filtered_results
    return sanitized_item


def _get_workflow_call_root_queue_item(queue_item: SessionQueueItem) -> SessionQueueItem:
    if queue_item.root_item_id is None:
        return queue_item
    return _get_queue_item_for_retry(queue_item.root_item_id)


def _get_queue_item_for_retry(item_id: int) -> SessionQueueItem:
    session_queue = ApiDependencies.invoker.services.session_queue
    read_for_retry = getattr(session_queue, "_get_queue_item_for_retry", None)
    if read_for_retry is not None:
        return read_for_retry(item_id)
    return session_queue.get_queue_item(item_id)


# What a non-admin must not see on another user's queue item, and what each field is replaced
# with. One table for both the full item and the list summary: the two are different projections
# of the same row, and a second redaction list is how they drift apart - a field stripped from the
# list but left on the detail view is still leaked. Fields absent from a model are skipped, so the
# full-item-only entries below simply do not apply to the summary.
#
# Replacements are built per call so that no two sanitized items share one mutable object.
#
# `device` is deliberately not redacted: it names the GPU the instance ran the job on, which is a
# property of the hardware rather than of the other user's work, and the queue list has always
# shown it.
_REDACTIONS: dict[str, Callable[[], Any]] = {
    "user_id": lambda: "redacted",
    "user_display_name": lambda: None,
    "user_email": lambda: None,
    "project_id": lambda: None,
    "batch_id": lambda: "redacted",
    "session_id": lambda: "redacted",
    "origin": lambda: None,
    "destination": lambda: None,
    "priority": lambda: 0,
    "field_values": lambda: None,
    "retried_from_item_id": lambda: None,
    "workflow_call_id": lambda: None,
    "parent_item_id": lambda: None,
    "parent_session_id": lambda: None,
    "root_item_id": lambda: None,
    "workflow_call_depth": lambda: None,
    "workflow": lambda: None,
    "error_type": lambda: None,
    "error_message": lambda: None,
    "error_traceback": lambda: None,
    "result_refs": lambda: None,
    "session": lambda: GraphExecutionState(id="redacted", graph=Graph()),
}

AnyQueueItem = TypeVar("AnyQueueItem", SessionQueueItem, SessionQueueItemSummary)


def origin_owner(current_user: CurrentUserOrDefault, origin_prefix: Optional[str]) -> Optional[str]:
    """The account an origin-scoped read is limited to: the caller's own, unless they are an admin.

    A project's origin names one account's project, so another account's items under it are not part of it. Matching
    the prefix against everyone's items would also let any caller probe, prefix by prefix, for other accounts' project
    ids."""
    return None if origin_prefix is None or current_user.is_admin else current_user.user_id


def sanitize_queue_item_for_user(queue_item: AnyQueueItem, current_user_id: str, is_admin: bool) -> AnyQueueItem:
    """Sanitize a queue item, or a queue item summary, for a non-admin viewing another user's item.

    Only item_id, queue_id, status, device and the timestamps survive; identity, generation
    parameters, graphs and workflows are stripped. Admins and the item's owner see everything.

    Args:
        queue_item: The queue item or summary to sanitize
        current_user_id: The ID of the current user viewing the item
        is_admin: Whether the current user is an admin

    Returns:
        The sanitized item (sensitive fields cleared if necessary)
    """
    # Admins and item owners can see everything
    if is_admin or queue_item.user_id == current_user_id:
        if isinstance(queue_item, SessionQueueItem):
            return strip_missing_image_results(queue_item)
        return queue_item

    updates = {
        field: build_replacement()
        for field, build_replacement in _REDACTIONS.items()
        if field in type(queue_item).model_fields
    }
    return queue_item.model_copy(update=updates)


def get_queue_item_for_mutation(queue_id: str, item_id: int, current_user: CurrentUserOrDefault) -> SessionQueueItem:
    queue_item = ApiDependencies.invoker.services.session_queue.get_queue_item(item_id)

    if queue_item.queue_id != queue_id:
        raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")

    if queue_item.user_id != current_user.user_id and not current_user.is_admin:
        raise HTTPException(status_code=403, detail=f"You do not have permission to mutate queue item {item_id}")

    return queue_item


@session_queue_router.post(
    "/{queue_id}/enqueue_batch",
    operation_id="enqueue_batch",
    responses={
        201: {"model": EnqueueBatchResult},
        400: {
            "description": f"The batch's origin starts with '{CALIBRATION_ORIGIN_PREFIX}' (in any case), which is "
            "reserved for working-memory calibration runs"
        },
    },
)
async def enqueue_batch(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on", max_length=255),
    batch: Batch = Body(description="Batch to process"),
    prepend: bool = Body(default=False, description="Whether or not to prepend this batch in the queue"),
) -> EnqueueBatchResult:
    """Processes a batch and enqueues the output graphs for execution for the current user."""
    # Calibration items are measured and admitted as such by the session runner; only the calibration route may
    # create them, for administrators.
    if is_reserved_origin(batch.origin):
        raise HTTPException(
            status_code=400,
            detail=f"Origins starting with '{CALIBRATION_ORIGIN_PREFIX}' are reserved for working-memory calibration "
            "runs, which start through POST /api/v2/models/i/{key}/working_memory/calibrate.",
        )
    await asyncio.to_thread(assert_image_move_maintenance_inactive)

    try:
        return await ApiDependencies.invoker.services.session_queue.enqueue_batch(
            queue_id=queue_id, batch=batch, prepend=prepend, user_id=current_user.user_id
        )
    except EnqueueIdempotencyConflictError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except EnqueueProjectNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except EnqueueReceiptLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while enqueuing batch: {e}")


@session_queue_router.post(
    "/{queue_id}/enqueue_batch/acknowledge",
    operation_id="acknowledge_enqueue_batch",
    status_code=204,
)
def acknowledge_enqueue_batch(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id that accepted the batch"),
    idempotency_key: str = Body(
        description="The acknowledged enqueue retry key", embed=True, min_length=1, max_length=255
    ),
) -> None:
    ApiDependencies.invoker.services.session_queue.acknowledge_enqueue(
        queue_id=queue_id,
        idempotency_key=idempotency_key,
        user_id=current_user.user_id,
    )


@session_queue_router.get(
    "/{queue_id}/enqueue_batch/receipt",
    operation_id="get_enqueue_batch_receipt",
    response_model=EnqueueBatchReceipt,
)
def get_enqueue_batch_receipt(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id that accepted the batch"),
    idempotency_key: str = Query(description="The enqueue retry key", min_length=1, max_length=255),
) -> EnqueueBatchReceipt:
    receipt = ApiDependencies.invoker.services.session_queue.get_enqueue_receipt(
        queue_id=queue_id,
        idempotency_key=idempotency_key,
        user_id=current_user.user_id,
    )
    if receipt is None:
        raise HTTPException(status_code=404, detail="Enqueue receipt not found")
    return receipt


@session_queue_router.get(
    "/{queue_id}/list_all",
    operation_id="list_all_queue_items",
    responses={
        200: {"model": list[SessionQueueItem]},
    },
)
def list_all_queue_items(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    destination: Optional[str] = Query(default=None, description="The destination of queue items to fetch"),
) -> list[SessionQueueItem]:
    """Gets all queue items"""
    try:
        items = ApiDependencies.invoker.services.session_queue.list_all_queue_items_for_api(
            queue_id=queue_id,
            destination=destination,
        )
        # Sanitize items for non-admin users
        return [sanitize_queue_item_for_user(item, current_user.user_id, current_user.is_admin) for item in items]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while listing all queue items: {e}")


@session_queue_router.get(
    "/{queue_id}/item_ids",
    operation_id="get_queue_item_ids",
    responses={
        200: {"model": ItemIdsResult},
    },
)
def get_queue_item_ids(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    order_dir: SQLiteDirection = Query(default=SQLiteDirection.Descending, description="The order of sort"),
    origin_prefix: Optional[str] = Query(
        default=None,
        description=(
            "Only include queue items whose origin starts with this prefix. For a non-admin caller, only their own"
            " items match"
        ),
    ),
    limit: Optional[int] = Query(
        default=None,
        ge=1,
        le=MAX_QUEUE_ITEM_IDS_PER_REQUEST,
        description="Return at most this many ids, from the start of the requested order. Omit to return every matching id",
    ),
) -> ItemIdsResult:
    """Gets the queue item ids that match the given parameters, ordered by creation time.

    `total_count` is the number of ids in `item_ids`. Without `limit`, every matching id is returned, so it
    equals the number of matching items. With `limit`, only the first `limit` ids of the same order are
    returned, and it is not a total (counting every match would read the whole queue history); use the queue
    status for totals.

    Without `origin_prefix`, IDs for every user's items are returned (item ids carry no sensitive data on their
    own); with it, a non-admin gets only their own.
    When the corresponding items are hydrated via get_queue_items_by_item_ids, those belonging
    to other users are redacted by sanitize_queue_item_for_user. This lets a non-admin see
    partially-redacted entries for other users' jobs in the queue list, while still revealing
    only timestamps and status for items they do not own.

    current_user is required so the endpoint stays behind authentication in multiuser mode.
    """
    try:
        return ApiDependencies.invoker.services.session_queue.get_queue_item_ids(
            queue_id=queue_id,
            order_dir=order_dir,
            owner_id=origin_owner(current_user, origin_prefix),
            origin_prefix=origin_prefix,
            limit=limit,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while listing all queue item ids: {e}")


@session_queue_router.get(
    "/{queue_id}/active_ids",
    operation_id="get_active_queue_item_ids",
    responses={200: {"model": ActiveItemIdsResult}},
)
def get_active_queue_item_ids(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform the operation on"),
    origin_prefix: Optional[str] = Query(
        default=None,
        description="Only include active items whose origin starts with this prefix; non-admins see only their own",
    ),
) -> ActiveItemIdsResult:
    """Read all executing ids followed by up to 50 waiting parent ids, independently of recent history.

    Origin-scoped reads retain all waiting roots of executing children, even if this exceeds 50.
    Executing root ids are returned only for origin-scoped reads; otherwise they are null.
    """
    try:
        return ApiDependencies.invoker.services.session_queue.get_active_queue_item_ids(
            queue_id=queue_id,
            owner_id=origin_owner(current_user, origin_prefix),
            origin_prefix=origin_prefix,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while listing active queue item ids: {e}")


@session_queue_router.post(
    "/{queue_id}/items_by_ids",
    operation_id="get_queue_items_by_item_ids",
    responses={200: {"model": list[SessionQueueItem]}},
)
def get_queue_items_by_item_ids(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    item_ids: list[int] = Body(
        embed=True,
        max_length=MAX_QUEUE_ITEM_IDS_PER_REQUEST,
        description="Object containing list of queue item ids to fetch queue items for",
    ),
) -> list[SessionQueueItem]:
    """Gets queue items for the specified queue item ids. Maintains order of item ids.

    Bound the legacy full-item endpoint as well as the summary endpoint: callers can otherwise
    force one graph deserialization and response copy per supplied id, defeating the queue-list
    optimization with an authenticated memory/CPU exhaustion request.
    """
    try:
        session_queue_service = ApiDependencies.invoker.services.session_queue

        # Fetch queue items preserving the order of requested item ids
        queue_items: list[SessionQueueItem] = []
        for item_id in item_ids:
            try:
                queue_item = session_queue_service.get_queue_item_for_api(item_id=item_id)
                if queue_item.queue_id != queue_id:  # Auth protection for items from other queues
                    continue
                # Sanitize item for non-admin users
                sanitized_item = sanitize_queue_item_for_user(queue_item, current_user.user_id, current_user.is_admin)
                queue_items.append(sanitized_item)
            except Exception:
                # Skip missing queue items - they may have been deleted between item id fetch and queue item fetch
                continue

        return queue_items
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to get queue items")


@session_queue_router.post(
    "/{queue_id}/item_summaries_by_ids",
    operation_id="get_queue_item_summaries_by_ids",
    responses={200: {"model": list[SessionQueueItemSummary]}},
)
def get_queue_item_summaries_by_ids(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    item_ids: list[int] = Body(
        embed=True,
        max_length=MAX_QUEUE_ITEM_IDS_PER_REQUEST,
        description="Object containing list of queue item ids to fetch summaries for",
    ),
) -> list[SessionQueueItemSummary]:
    """Gets lightweight queue item summaries for specified IDs in requested order."""
    try:
        summaries = ApiDependencies.invoker.services.session_queue.get_queue_item_summaries_by_ids(
            queue_id=queue_id, item_ids=item_ids
        )
        return [sanitize_queue_item_for_user(item, current_user.user_id, current_user.is_admin) for item in summaries]
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to get queue item summaries")


@session_queue_router.put(
    "/{queue_id}/processor/resume",
    operation_id="resume",
    responses={200: {"model": SessionProcessorStatus}},
)
def resume(
    current_user: AdminUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
) -> SessionProcessorStatus:
    """Resumes session processor. Admin only."""
    try:
        return ApiDependencies.invoker.services.session_processor.resume()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while resuming queue: {e}")


@session_queue_router.put(
    "/{queue_id}/processor/pause",
    operation_id="pause",
    responses={200: {"model": SessionProcessorStatus}},
)
def pause(
    current_user: AdminUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
) -> SessionProcessorStatus:
    """Pauses session processor. Admin only."""
    try:
        return ApiDependencies.invoker.services.session_processor.pause()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while pausing queue: {e}")


@session_queue_router.put(
    "/{queue_id}/processor/pause_after",
    operation_id="pause_after",
    responses={
        200: {"model": SessionProcessorStatus},
        404: {"description": "The queue holds no item of the batch"},
        409: {"description": "The batch has nothing left to run"},
    },
)
def pause_after(
    current_user: AdminUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    batch_id: Optional[str] = Body(
        default=None, embed=True, description="The batch to pause after; null clears the marker"
    ),
) -> SessionProcessorStatus:
    """Pauses the processor once the batch has no pending, in-progress or waiting items, or clears that marker. A bulk
    cancel, clear or delete that leaves the batch nothing pending clears the marker without pausing; canceling a single
    item does not. Kept in memory: a restart clears it, as it does a pause. Admin only."""
    try:
        return ApiDependencies.invoker.services.session_processor.set_pause_after(queue_id, batch_id)
    except PauseAfterBatchNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PauseAfterBatchFinishedError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while setting pause after: {e}")


@session_queue_router.put(
    "/{queue_id}/cancel_all_except_current",
    operation_id="cancel_all_except_current",
    responses={200: {"model": CancelAllExceptCurrentResult}},
)
def cancel_all_except_current(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    origin_prefix: Optional[str] = Query(
        default=None, description="Only cancel queue items whose origin starts with this prefix"
    ),
    owner: Literal["me", "all"] = Query(
        default="all", description="The caller's items, or everyone's (an admin's 'all'; a non-admin's are their own)"
    ),
) -> CancelAllExceptCurrentResult:
    """Immediately cancels all queue items except in-processing items. Non-admin users can only cancel their own items."""
    try:
        # Admin users can cancel all items, non-admin users can only cancel their own
        user_id = None if current_user.is_admin and owner == "all" else current_user.user_id
        with ApiDependencies.invoker.services.session_processor.bulk_removal(queue_id):
            return ApiDependencies.invoker.services.session_queue.cancel_all_except_current(
                queue_id=queue_id, user_id=user_id, origin_prefix=origin_prefix
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while canceling all except current: {e}")


@session_queue_router.put(
    "/{queue_id}/cancel_all",
    operation_id="cancel_all",
    responses={200: {"model": CancelByQueueIDResult}},
)
def cancel_all(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    origin_prefix: Optional[str] = Query(
        default=None, description="Only cancel queue items whose origin starts with this prefix"
    ),
    owner: Literal["me", "all"] = Query(
        default="all", description="The caller's items, or everyone's (an admin's 'all'; a non-admin's are their own)"
    ),
) -> CancelByQueueIDResult:
    """Immediately cancels all queue items, in-progress items included. Non-admin users can only cancel their own items."""
    try:
        # Admin users can cancel all items, non-admin users can only cancel their own
        user_id = None if current_user.is_admin and owner == "all" else current_user.user_id
        with ApiDependencies.invoker.services.session_processor.bulk_removal(queue_id):
            return ApiDependencies.invoker.services.session_queue.cancel_by_queue_id(
                queue_id=queue_id, user_id=user_id, origin_prefix=origin_prefix
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while canceling all: {e}")


@session_queue_router.put(
    "/{queue_id}/delete_all_except_current",
    operation_id="delete_all_except_current",
    responses={200: {"model": DeleteAllExceptCurrentResult}},
)
def delete_all_except_current(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
) -> DeleteAllExceptCurrentResult:
    """Immediately deletes all queue items except in-processing items. Non-admin users can only delete their own items."""
    try:
        # Admin users can delete all items, non-admin users can only delete their own
        user_id = None if current_user.is_admin else current_user.user_id
        with ApiDependencies.invoker.services.session_processor.bulk_removal(queue_id):
            return ApiDependencies.invoker.services.session_queue.delete_all_except_current(
                queue_id=queue_id, user_id=user_id
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while deleting all except current: {e}")


@session_queue_router.put(
    "/{queue_id}/cancel_by_batch_ids",
    operation_id="cancel_by_batch_ids",
    responses={200: {"model": CancelByBatchIDsResult}},
)
def cancel_by_batch_ids(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    batch_ids: list[str] = Body(description="The list of batch_ids to cancel all queue items for", embed=True),
    include_in_progress: bool = Body(
        default=True,
        description="Whether to cancel the running items too; without, only pending and waiting items are canceled, "
        "and the workflow-call chains of the running items are left alone",
    ),
) -> CancelByBatchIDsResult:
    """Immediately cancels all queue items from the given batch ids. Non-admin users can only cancel their own items."""
    try:
        # Admin users can cancel all items, non-admin users can only cancel their own
        user_id = None if current_user.is_admin else current_user.user_id
        with ApiDependencies.invoker.services.session_processor.bulk_removal(queue_id):
            return ApiDependencies.invoker.services.session_queue.cancel_by_batch_ids(
                queue_id=queue_id, batch_ids=batch_ids, user_id=user_id, include_in_progress=include_in_progress
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while canceling by batch id: {e}")


@session_queue_router.put(
    "/{queue_id}/cancel_by_destination",
    operation_id="cancel_by_destination",
    responses={200: {"model": CancelByDestinationResult}},
)
def cancel_by_destination(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    destination: str = Query(description="The destination to cancel all queue items for"),
) -> CancelByDestinationResult:
    """Immediately cancels all queue items with the given destination. Non-admin users can only cancel their own items."""
    try:
        # Admin users can cancel all items, non-admin users can only cancel their own
        user_id = None if current_user.is_admin else current_user.user_id
        with ApiDependencies.invoker.services.session_processor.bulk_removal(queue_id):
            return ApiDependencies.invoker.services.session_queue.cancel_by_destination(
                queue_id=queue_id, destination=destination, user_id=user_id
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while canceling by destination: {e}")


@session_queue_router.put(
    "/{queue_id}/retry_items_by_id",
    operation_id="retry_items_by_id",
    responses={
        200: {"model": RetryItemsResult},
        409: {
            "description": "The items include a working-memory calibration's whose retry would break attempt "
            "exclusivity on its GPU: no item is retried, the request's other items included. Carries a code, as "
            '`{"code": ..., "message": ...}` in `detail`: `calibration_running`, another calibration attempt still '
            "runs on that GPU or is between its steps (also for an item of a calibration without an attempt); "
            "`calibration_interleaved`, another calibration ran on that GPU since the item's attempt began"
        },
        503: {
            "description": "The items include a working-memory calibration's, and its store cannot be written now "
            "(unwritable root, lock timeout): no item is retried, the request's other items included"
        },
    },
)
def retry_items_by_id(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    item_ids: list[int] = Body(description="The queue item ids to retry"),
) -> RetryItemsResult:
    """Retries the given queue items. Users can only retry their own items unless they are an admin.

    A calibration item's retry is recorded in the calibration store as it commits. When that store cannot be written,
    the request retries nothing, also its items that are no calibration's (503); retry again once it can. A calibration
    item whose retry would measure between another calibration attempt's steps, or after another calibration cut its
    own attempt off, refuses the whole request too, generations included (409 with a code). The web UI retries one
    item per request; an API client that retries several at once should retry its calibration items on their own."""
    try:
        # Check queue membership for all items and ownership for non-admins.
        valid_item_ids: list[int] = []
        for item_id in item_ids:
            try:
                queue_item = ApiDependencies.invoker.services.session_queue.get_queue_item(item_id)
                if queue_item.queue_id != queue_id:
                    raise HTTPException(
                        status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}"
                    )
                root_queue_item = _get_workflow_call_root_queue_item(queue_item)
                if root_queue_item.queue_id != queue_id:
                    raise HTTPException(
                        status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}"
                    )
                if not current_user.is_admin and root_queue_item.user_id != current_user.user_id:
                    raise HTTPException(
                        status_code=403, detail=f"You do not have permission to retry queue item {item_id}"
                    )
                valid_item_ids.append(item_id)
            except SessionQueueItemNotFoundError:
                # Skip items that don't exist - they will be handled by retry_items_by_id
                continue

        with _retry_errors():
            return ApiDependencies.invoker.services.session_queue.retry_items_by_id(
                queue_id=queue_id, item_ids=valid_item_ids
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while retrying queue items: {e}")


@contextmanager
def _retry_errors() -> Iterator[None]:
    """Maps a calibration store's refusal of a retry to its HTTP response."""
    try:
        yield
    except (CalibrationAttemptBusyError, CalibrationAttemptInterleavedError) as error:
        raise coded_conflict(error) from error
    except CalibrationStoreError:
        # The error names the store's path on the server.
        raise HTTPException(
            status_code=503,
            detail="The working-memory calibration store cannot be written now, so no item was retried. Try again.",
        )


@session_queue_router.put(
    "/{queue_id}/retry_by_selector",
    operation_id="retry_by_selector",
    responses={
        200: {"model": RetryItemsResult},
        404: {"description": "No batch of the caller's (or any, for an admin) has the id"},
        409: {"description": "As for retry_items_by_id"},
        503: {"description": "As for retry_items_by_id"},
    },
)
def retry_by_selector(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    batch_id: Optional[str] = Body(default=None, description="Only this batch's items (owner or admin)"),
    origin_prefix: Optional[str] = Body(default=None, description="Only items whose origin starts with this"),
    statuses: list[RetryableStatus] = Body(default=["failed"], min_length=1, description="The statuses to retry"),
    except_origin_prefixes: Optional[list[Annotated[str, Field(min_length=1, max_length=128)]]] = Body(
        default=None, max_length=8, description="Leave out the items whose origin starts with any of these"
    ),
) -> RetryItemsResult:
    """Retries the counted items (root items, and of an item and its retries only the newest) of the statuses, as
    many as the queue has room for, oldest first. Without `batch_id`, only the caller's own items, admins included."""
    owner_id = None if batch_id is not None and current_user.is_admin else current_user.user_id
    try:
        with _retry_errors():
            result = ApiDependencies.invoker.services.session_queue.retry_by_selector(
                queue_id,
                owner_id=owner_id,
                batch_id=batch_id,
                origin_prefix=origin_prefix,
                statuses=statuses,
                except_origin_prefixes=except_origin_prefixes or (),
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while retrying queue items: {e}")
    if result is None:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found in queue {queue_id}")
    return result


@session_queue_router.put(
    "/{queue_id}/clear",
    operation_id="clear",
    responses={
        200: {"model": ClearResult},
    },
)
def clear(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
) -> ClearResult:
    """Clears the queue. Admin users clear (and cancel) all items; non-admin users clear only their
    own items — other users' queued and running items are untouched."""
    try:
        # The service cancels every in-progress item in scope itself (there can be several
        # with multiple workers), so there is no per-item authorization to do here: a
        # non-admin's scope is exactly their own items. The previous single get_current()
        # check both 403'd users whose arbitrary selected row belonged to someone else and
        # let a scoped clear interrupt another user's running generation.
        user_id = None if current_user.is_admin else current_user.user_id
        with ApiDependencies.invoker.services.session_processor.bulk_removal(queue_id):
            return ApiDependencies.invoker.services.session_queue.clear(queue_id, user_id=user_id)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while clearing queue: {e}")


@session_queue_router.put(
    "/{queue_id}/prune",
    operation_id="prune",
    responses={
        200: {"model": PruneResult},
    },
)
def prune(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    origin_prefix: Optional[str] = Query(default=None, description="Only prune items whose origin starts with this"),
    owner: Literal["me", "all"] = Query(
        default="all", description="The caller's items, or everyone's (an admin's 'all'; a non-admin's are their own)"
    ),
) -> PruneResult:
    """Prunes all completed or errored queue items. Non-admin users can only prune their own items."""
    try:
        # Admin users can prune all items, non-admin users can only prune their own
        user_id = None if current_user.is_admin and owner == "all" else current_user.user_id
        return ApiDependencies.invoker.services.session_queue.prune(
            queue_id, user_id=user_id, origin_prefix=origin_prefix
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while pruning queue: {e}")


@session_queue_router.get(
    "/{queue_id}/current",
    operation_id="get_current_queue_item",
    responses={
        200: {"model": Optional[SessionQueueItem]},
    },
)
def get_current_queue_item(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    origin_prefix: Optional[str] = Query(
        default=None,
        description=(
            "Only include queue items whose origin starts with this prefix. For a non-admin caller, only their own"
            " items match"
        ),
    ),
) -> Optional[SessionQueueItem]:
    """Gets the currently execution queue item"""
    try:
        item = ApiDependencies.invoker.services.session_queue.get_current_for_api(
            queue_id, origin_prefix=origin_prefix, owner_id=origin_owner(current_user, origin_prefix)
        )
        if item is not None:
            item = sanitize_queue_item_for_user(item, current_user.user_id, current_user.is_admin)
        return item
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while getting current queue item: {e}")


@session_queue_router.get(
    "/{queue_id}/previews",
    operation_id="get_progress_previews",
    responses={
        200: {"model": list[ProgressPreviewDTO]},
    },
)
def get_progress_previews(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
) -> list[ProgressPreviewDTO]:
    """The latest denoising preview frame of each of the caller's running queue items: the same
    payloads as the `invocation_progress` socket events, with their revisions. A client whose socket
    was dropped, or whose tab was hidden, reconciles from this instead of waiting for the next step.
    Owner-scoped: progress is personal UI, so even admins see only their own."""
    try:
        previews = ApiDependencies.invoker.services.progress_previews.list_for_user(current_user.user_id, queue_id)
        return [ProgressPreviewDTO.from_event(event) for event in previews]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while getting progress previews: {e}")


@session_queue_router.get(
    "/{queue_id}/next",
    operation_id="get_next_queue_item",
    responses={
        200: {"model": Optional[SessionQueueItem]},
    },
)
def get_next_queue_item(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    origin_prefix: Optional[str] = Query(
        default=None,
        description=(
            "Only include queue items whose origin starts with this prefix. For a non-admin caller, only their own"
            " items match"
        ),
    ),
) -> Optional[SessionQueueItem]:
    """Gets the next queue item, without executing it"""
    try:
        item = ApiDependencies.invoker.services.session_queue.get_next_for_api(
            queue_id, origin_prefix=origin_prefix, owner_id=origin_owner(current_user, origin_prefix)
        )
        if item is not None:
            item = sanitize_queue_item_for_user(item, current_user.user_id, current_user.is_admin)
        return item
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while getting next queue item: {e}")


@session_queue_router.get(
    "/{queue_id}/status",
    operation_id="get_queue_status",
    responses={
        200: {"model": SessionQueueAndProcessorStatus},
    },
)
def get_queue_status(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    origin_prefix: Optional[str] = Query(
        default=None,
        description=(
            "Only include queue items whose origin starts with this prefix. For a non-admin caller, only their own"
            " items match"
        ),
    ),
) -> SessionQueueAndProcessorStatus:
    """Gets the status of the session queue. Returns global counts (a non-admin's counts are their own when
    `origin_prefix` is given); every user additionally gets their own pending/in_progress counts (so the UI
    can show an X/Y badge and scope personal UI like the progress bar to the user's own activity). Non-admin
    users cannot see the current item's identifiers unless they own it."""
    try:
        queue = ApiDependencies.invoker.services.session_queue.get_queue_status(
            queue_id,
            user_id=current_user.user_id,
            acting_user_id=current_user.user_id,
            origin_prefix=origin_prefix,
            is_admin=current_user.is_admin,
            owner_id=origin_owner(current_user, origin_prefix),
        )
        processor = ApiDependencies.invoker.services.session_processor.get_status()
        if not current_user.is_admin:
            processor = processor.model_copy(update={"pause_after_batch_id": None})
        config = ApiDependencies.invoker.services.configuration
        return SessionQueueAndProcessorStatus(
            queue=queue,
            processor=processor,
            mode=dequeue_mode(config.multiuser, config.session_queue_mode),
            multiuser=config.multiuser,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while getting queue status: {e}")


@session_queue_router.get(
    "/{queue_id}/batches",
    operation_id="list_queue_batches",
    responses={200: {"model": BatchList}, 400: {"description": "A cursor this read did not return"}},
)
def list_queue_batches(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    section: BatchSection = Query(
        description="now: batches with an item in progress or waiting; next: batches with pending items and none "
        "running; history: batches with nothing left to run"
    ),
    owner: Literal["me", "all"] = Query(default="me", description="The caller's batches, or everyone's (admins)"),
    origin_prefix: Optional[str] = Query(default=None, description="Only batches whose origin starts with this"),
    status: Optional[Literal["failed", "canceled"]] = Query(
        default=None, description="history only: batches with a counted item in this status"
    ),
    cursor: Optional[str] = Query(default=None, description="The next_cursor of the previous page"),
    limit: int = Query(default=30, ge=1, le=100, description="The most batches to return"),
) -> BatchList:
    """A page of a section's batches, in its order, with each batch's counts and results. A batch counts its root
    items, and of an item and its retries only the newest."""
    if owner == "all" and not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Only administrators can list everyone's batches")
    if status is not None and section != "history":
        raise HTTPException(status_code=400, detail="The status filter applies to the history section only")
    try:
        batches = ApiDependencies.invoker.services.session_queue.list_batches(
            queue_id,
            section,
            caller_id=current_user.user_id,
            owner_id=current_user.user_id if owner == "me" else None,
            origin_prefix=origin_prefix,
            status=status,
            cursor=cursor,
            limit=limit,
        )
        marked = ApiDependencies.invoker.services.session_processor.get_pause_after()
    except InvalidBatchCursorError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while listing batches: {e}")
    for batch in batches.items:
        batch.pause_after = (queue_id, batch.batch_id) == marked
    return batches


@session_queue_router.put(
    "/{queue_id}/b/{batch_id}/band",
    operation_id="set_queue_batch_band",
    responses={
        200: {"model": BatchBandResult},
        404: {"description": "No batch of the caller's (or any, for an admin) has the id"},
    },
)
def set_queue_batch_band(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    batch_id: str = Path(description="The batch to move"),
    band: BatchBand = Body(embed=True, description="first: above its owner's other pending items; normal; last"),
) -> BatchBandResult:
    """Moves the batch's pending items to a band, by their priority. Owner or admin."""
    try:
        result = ApiDependencies.invoker.services.session_queue.set_batch_band(
            queue_id, batch_id, band, owner_id=None if current_user.is_admin else current_user.user_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while moving batch: {e}")
    if result is None:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found in queue {queue_id}")
    return result


@session_queue_router.get(
    "/{queue_id}/b/{batch_id}/items",
    operation_id="list_queue_batch_items",
    responses={
        200: {"model": BatchItemList},
        400: {"description": "A cursor this read did not return"},
        404: {"description": "No batch of the caller's (or any, for an admin) has the id"},
    },
)
def list_queue_batch_items(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    batch_id: str = Path(description="The batch whose items to list"),
    group: BatchItemGroup = Query(description="open: running, then pending; finished: failed, completed, canceled"),
    user_id: Optional[str] = Query(
        default=None,
        description="Only this account's items (admins): a batch id was unique per account only before batches had "
        "owners, so two accounts' batches may share one",
    ),
    cursor: Optional[str] = Query(default=None, description="The next_cursor of the previous page"),
    limit: int = Query(default=50, ge=1, le=200, description="The most items to return"),
) -> BatchItemList:
    """A page of a batch's counted items of a group, in its order. Owner or admin."""
    not_found = HTTPException(status_code=404, detail=f"Batch {batch_id} not found in queue {queue_id}")
    if current_user.is_admin:
        owner_id = user_id
    elif user_id is None or user_id == current_user.user_id:
        owner_id = current_user.user_id
    else:
        raise not_found
    try:
        items = ApiDependencies.invoker.services.session_queue.list_batch_items(
            queue_id, batch_id, group, owner_id=owner_id, cursor=cursor, limit=limit
        )
    except InvalidBatchCursorError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while listing batch items: {e}")
    if items is None:
        raise not_found
    return items


@session_queue_router.get(
    "/{queue_id}/b/{batch_id}/status",
    operation_id="get_batch_status",
    responses={
        200: {"model": BatchStatus},
    },
)
def get_batch_status(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    batch_id: str = Path(description="The batch to get the status of"),
) -> BatchStatus:
    """Gets the status of a batch. Non-admin users only see their own batches."""
    try:
        user_id = None if current_user.is_admin else current_user.user_id
        return ApiDependencies.invoker.services.session_queue.get_batch_status(
            queue_id=queue_id, batch_id=batch_id, user_id=user_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while getting batch status: {e}")


@session_queue_router.get(
    "/{queue_id}/i/{item_id}",
    operation_id="get_queue_item",
    responses={
        200: {"model": SessionQueueItem},
    },
    response_model_exclude_none=True,
)
def get_queue_item(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    item_id: int = Path(description="The queue item to get"),
) -> SessionQueueItem:
    """Gets a queue item"""
    try:
        queue_item = ApiDependencies.invoker.services.session_queue.get_queue_item_for_api(item_id=item_id)
        if queue_item.queue_id != queue_id:
            raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")
        # Sanitize item for non-admin users
        return sanitize_queue_item_for_user(queue_item, current_user.user_id, current_user.is_admin)
    except SessionQueueItemNotFoundError:
        raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while fetching queue item: {e}")


@session_queue_router.delete(
    "/{queue_id}/i/{item_id}",
    operation_id="delete_queue_item",
)
def delete_queue_item(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    item_id: int = Path(description="The queue item to delete"),
) -> None:
    """Deletes a queue item. Users can only delete their own items unless they are an admin."""
    try:
        # Get the queue item to check ownership
        queue_item = ApiDependencies.invoker.services.session_queue.get_queue_item(item_id)
        if queue_item.queue_id != queue_id:
            raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")

        root_queue_item = _get_workflow_call_root_queue_item(queue_item)
        if root_queue_item.queue_id != queue_id:
            raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")

        # The queue service deletes the entire chain, so authorization must use the root owner.
        if root_queue_item.user_id != current_user.user_id and not current_user.is_admin:
            raise HTTPException(status_code=403, detail="You do not have permission to delete this queue item")

        ApiDependencies.invoker.services.session_queue.delete_queue_item(item_id)
    except SessionQueueItemNotFoundError:
        raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while deleting queue item: {e}")


@session_queue_router.put(
    "/{queue_id}/i/{item_id}/cancel",
    operation_id="cancel_queue_item",
    responses={
        200: {"model": SessionQueueItem},
    },
)
def cancel_queue_item(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    item_id: int = Path(description="The queue item to cancel"),
) -> SessionQueueItem:
    """Cancels a queue item. Users can only cancel their own items unless they are an admin."""
    try:
        get_queue_item_for_mutation(queue_id, item_id, current_user)

        return ApiDependencies.invoker.services.session_queue.cancel_queue_item(item_id)
    except SessionQueueItemNotFoundError:
        raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while canceling queue item: {e}")


@session_queue_router.post(
    "/{queue_id}/i/{item_id}/delivery",
    operation_id="claim_queue_item_delivery",
    response_model=QueueItemDeliveryResult,
)
def claim_queue_item_delivery(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to perform this operation on"),
    item_id: int = Path(description="The queue item whose results are delivered"),
    request: QueueItemDeliveryRequest = Body(description="The delivery change"),
) -> QueueItemDeliveryResult:
    """Claims, confirms or releases staging a queue item's results, so that only one of its owner's browsers stages
    them. A claim is held for a while unless confirmed, released or renewed."""
    session_queue = ApiDependencies.invoker.services.session_queue
    try:
        # Waiting browsers ask often: authorize by the item's owner alone, without reading its session.
        owner = session_queue.get_queue_item_owner(item_id)
        if owner.queue_id != queue_id:
            raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")
        if owner.user_id != current_user.user_id and not current_user.is_admin:
            raise HTTPException(status_code=403, detail=f"You do not have permission to mutate queue item {item_id}")
        if request.action == "claim":
            return session_queue.claim_queue_item_delivery(item_id, request.claimant)
        if request.action == "confirm":
            return session_queue.confirm_queue_item_delivery(item_id)
        return session_queue.release_queue_item_delivery(item_id, request.claimant)
    except SessionQueueItemNotFoundError:
        raise HTTPException(status_code=404, detail=f"Queue item with id {item_id} not found in queue {queue_id}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while changing queue item delivery: {e}")


@session_queue_router.get(
    "/{queue_id}/counts_by_destination",
    operation_id="counts_by_destination",
    responses={200: {"model": SessionQueueCountsByDestination}},
)
def counts_by_destination(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to query"),
    destination: str = Query(description="The destination to query"),
) -> SessionQueueCountsByDestination:
    """Gets the counts of queue items by destination. Non-admin users only see their own items."""
    try:
        user_id = None if current_user.is_admin else current_user.user_id
        return ApiDependencies.invoker.services.session_queue.get_counts_by_destination(
            queue_id=queue_id, destination=destination, user_id=user_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while fetching counts by destination: {e}")


@session_queue_router.delete(
    "/{queue_id}/d/{destination}",
    operation_id="delete_by_destination",
    responses={200: {"model": DeleteByDestinationResult}},
)
def delete_by_destination(
    current_user: CurrentUserOrDefault,
    queue_id: str = Path(description="The queue id to query"),
    destination: str = Path(description="The destination to query"),
) -> DeleteByDestinationResult:
    """Deletes all items with the given destination. Non-admin users can only delete their own items."""
    try:
        # Admin users can delete all items, non-admin users can only delete their own
        user_id = None if current_user.is_admin else current_user.user_id
        with ApiDependencies.invoker.services.session_processor.bulk_removal(queue_id):
            return ApiDependencies.invoker.services.session_queue.delete_by_destination(
                queue_id=queue_id, destination=destination, user_id=user_id
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error while deleting by destination: {e}")
