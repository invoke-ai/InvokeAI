from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Coroutine, Literal, Optional

from invokeai.app.services.session_queue.session_queue_common import (
    QUEUE_ITEM_STATUS,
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
    IsEmptyResult,
    IsFullResult,
    ItemIdsResult,
    NodeFieldValue,
    PruneResult,
    QueueItemDeliveryResult,
    QueueItemLineage,
    QueueItemOwner,
    RetryableStatus,
    RetryItemsResult,
    SessionQueueCountsByDestination,
    SessionQueueItem,
    SessionQueueItemSummary,
    SessionQueueStatus,
)
from invokeai.app.services.shared.graph import GraphExecutionState
from invokeai.app.services.shared.pagination import CursorPaginatedResults, SQLiteDirection


@dataclass(frozen=True)
class WorkflowCallChildCompletion:
    parent_queue_item: SessionQueueItem
    should_resume: bool
    aggregated_values: dict[str, Any]


class SessionQueueBase(ABC):
    """Base class for session queue"""

    @abstractmethod
    def dequeue(self, device: Optional[str] = None) -> Optional[SessionQueueItem]:
        """Dequeues the next session queue item, recording the processing device (e.g. 'cuda:1') if given.

        When a device is given, implementations may prefer — among the fairness-chosen user's
        equal-priority pending items — one whose models are already cached on that device, to
        avoid expensive model reloads (device affinity).
        """
        pass

    @abstractmethod
    def enqueue_batch(
        self, queue_id: str, batch: Batch, prepend: bool, user_id: str = "system", *, all_or_none: bool = False
    ) -> Coroutine[Any, Any, EnqueueBatchResult]:
        """Enqueues all permutations of a batch for execution for a specific user. A queue without room for all of
        them takes as many as fit, or with `all_or_none` none of them. A repeat with the batch's idempotency key
        returns the key's settled receipt as it is: `all_or_none` is not part of the payload the receipt matches."""
        pass

    @abstractmethod
    def acknowledge_enqueue(self, queue_id: str, idempotency_key: str, user_id: str = "system") -> None:
        """Acknowledge that the caller recorded an enqueue result durably."""
        pass

    @abstractmethod
    def get_enqueue_receipt(
        self, queue_id: str, idempotency_key: str, user_id: str = "system"
    ) -> Optional[EnqueueBatchReceipt]:
        """Get an idempotent enqueue result owned by the user, if it exists."""
        pass

    @abstractmethod
    def replay_enqueue(
        self, queue_id: str, batch: Batch, prepend: bool, user_id: str = "system"
    ) -> Optional[EnqueueBatchResult]:
        """What `enqueue_batch` answers a repeat of `batch` (which has an idempotency key) with, from the key's receipt;
        None once the queue has collected the receipt. Never admits items: unlike a repeat of the enqueue, a receipt
        collected meanwhile cannot let the batch in a second time. A receipt of another payload raises
        `EnqueueIdempotencyConflictError`."""
        pass

    @abstractmethod
    def get_current(self, queue_id: str, origin_prefix: Optional[str] = None) -> Optional[SessionQueueItem]:
        """Gets the currently-executing session queue item"""
        pass

    @abstractmethod
    def get_current_for_api(
        self, queue_id: str, origin_prefix: Optional[str] = None, owner_id: Optional[str] = None
    ) -> Optional[SessionQueueItem]:
        """Gets the current item in the response projection used by API reads; with owner_id, of that user's items
        only."""
        pass

    @abstractmethod
    def get_next(self, queue_id: str, origin_prefix: Optional[str] = None) -> Optional[SessionQueueItem]:
        """Gets the next session queue item (does not dequeue it)"""
        pass

    @abstractmethod
    def get_next_for_api(
        self, queue_id: str, origin_prefix: Optional[str] = None, owner_id: Optional[str] = None
    ) -> Optional[SessionQueueItem]:
        """Gets the next item in the response projection used by API reads; with owner_id, of that user's items
        only."""
        pass

    @abstractmethod
    def clear(self, queue_id: str, user_id: Optional[str] = None) -> ClearResult:
        """Deletes all session queue items. If user_id is provided, only clears items owned by that user."""
        pass

    @abstractmethod
    def prune(self, queue_id: str, user_id: Optional[str] = None, origin_prefix: Optional[str] = None) -> PruneResult:
        """Deletes all completed and errored session queue items. If user_id is provided, only prunes items owned by that
        user; if origin_prefix is, only items whose origin starts with it (ignoring case)."""
        pass

    @abstractmethod
    def is_empty(self, queue_id: str) -> IsEmptyResult:
        """Checks if the queue is empty"""
        pass

    @abstractmethod
    def is_full(self, queue_id: str) -> IsFullResult:
        """Checks if the queue is empty"""
        pass

    @abstractmethod
    def get_queue_status(
        self,
        queue_id: str,
        user_id: Optional[str] = None,
        acting_user_id: Optional[str] = None,
        origin_prefix: Optional[str] = None,
        is_admin: bool = False,
        owner_id: Optional[str] = None,
    ) -> SessionQueueStatus:
        """Gets the status of the queue.

        owner_id limits everything below, counts and current item alike, to that user's items; it is a filter,
        unlike user_id. Without it, aggregate counts (pending/in_progress/.../total) are global across all users.
        If user_id is provided, the requesting user's own counts are additionally returned in
        the user_pending/user_in_progress fields (left None otherwise). Admin callers should
        also pass their user_id so personal UI (e.g. the progress bar) can distinguish their
        own activity from other users'.

        acting_user_id is independent of user_id and controls only current-item redaction:
        when set, the returned status omits item_id/session_id/batch_id unless the
        currently-running item belongs to acting_user_id. The redaction is decided from the
        same database snapshot used to embed those identifiers, so it cannot race against a
        concurrent state change.

        is_admin disables current-item redaction entirely: admins may see the identifiers of
        any user's current item. Redaction stays fail-closed - a caller that passes user_id
        without is_admin gets the non-admin behavior.
        """
        pass

    @abstractmethod
    def has_active_queue_work(self) -> bool:
        """Return whether any queue has pending or in-progress work."""
        pass

    @abstractmethod
    def get_counts_by_destination(
        self, queue_id: str, destination: str, user_id: Optional[str] = None
    ) -> SessionQueueCountsByDestination:
        """Gets the counts of queue items by destination. If user_id is provided, only counts that user's items."""
        pass

    @abstractmethod
    def get_batch_status(self, queue_id: str, batch_id: str, user_id: Optional[str] = None) -> BatchStatus:
        """Gets the status of a batch. If user_id is provided, only counts that user's items."""
        pass

    @abstractmethod
    def complete_queue_item(self, item_id: int, queue_item: Optional[SessionQueueItem] = None) -> SessionQueueItem:
        """Completes a session queue item"""
        pass

    @abstractmethod
    def suspend_queue_item(self, item_id: int, queue_item: Optional[SessionQueueItem] = None) -> SessionQueueItem:
        """Suspends a session queue item while waiting on a child workflow execution."""
        pass

    @abstractmethod
    def resume_queue_item(self, item_id: int, queue_item: Optional[SessionQueueItem] = None) -> SessionQueueItem:
        """Resumes a suspended session queue item by returning it to pending state."""
        pass

    @abstractmethod
    def cancel_queue_item(self, item_id: int, queue_item: Optional[SessionQueueItem] = None) -> SessionQueueItem:
        """Cancels a session queue item and its workflow-call chain. A supplied `queue_item`, the item's own, takes the
        committed cancellation before it is announced, as with `complete_queue_item`."""
        pass

    @abstractmethod
    def delete_queue_item(self, item_id: int) -> None:
        """Deletes a session queue item"""
        pass

    @abstractmethod
    def delete_queue_items_by_id(self, item_ids: list[int]) -> None:
        """Deletes session queue items by ID."""
        pass

    @abstractmethod
    def fail_queue_item(
        self,
        item_id: int,
        error_type: str,
        error_message: str,
        error_traceback: str,
        queue_item: Optional[SessionQueueItem] = None,
    ) -> SessionQueueItem:
        """Fails a session queue item. A supplied `queue_item`, the item's own, takes the committed failure before it is
        announced, as with `complete_queue_item`."""
        pass

    @abstractmethod
    def cancel_by_batch_ids(
        self, queue_id: str, batch_ids: list[str], user_id: Optional[str] = None, include_in_progress: bool = True
    ) -> CancelByBatchIDsResult:
        """Cancels all queue items with matching batch IDs. If user_id is provided, only cancels items owned by that user.
        Without include_in_progress, only pending and waiting items are canceled, and the workflow-call chains of the
        items running are left alone."""
        pass

    @abstractmethod
    def cancel_by_destination(
        self, queue_id: str, destination: str, user_id: Optional[str] = None
    ) -> CancelByDestinationResult:
        """Cancels all queue items with the given batch destination. If user_id is provided, only cancels items owned by that user."""
        pass

    @abstractmethod
    def delete_by_destination(
        self, queue_id: str, destination: str, user_id: Optional[str] = None
    ) -> DeleteByDestinationResult:
        """Deletes all queue items with the given batch destination. If user_id is provided, only deletes items owned by that user."""
        pass

    @abstractmethod
    def cancel_by_queue_id(
        self, queue_id: str, user_id: Optional[str] = None, origin_prefix: Optional[str] = None
    ) -> CancelByQueueIDResult:
        """Cancels every queue item, in-progress items included. If user_id is provided, only cancels items
        owned by that user; if origin_prefix is provided, only cancels items whose origin starts with it."""
        pass

    @abstractmethod
    def cancel_all_except_current(
        self, queue_id: str, user_id: Optional[str] = None, origin_prefix: Optional[str] = None
    ) -> CancelAllExceptCurrentResult:
        """Cancels all queue items except in-progress items. If user_id is provided, only cancels items owned by
        that user; if origin_prefix is provided, only cancels items whose origin starts with it."""
        pass

    @abstractmethod
    def delete_all_except_current(self, queue_id: str, user_id: Optional[str] = None) -> DeleteAllExceptCurrentResult:
        """Deletes all queue items except in-progress items. If user_id is provided, only deletes items owned by that user."""
        pass

    @abstractmethod
    def list_queue_items(
        self,
        queue_id: str,
        limit: int,
        priority: int,
        cursor: Optional[int] = None,
        status: Optional[QUEUE_ITEM_STATUS] = None,
        destination: Optional[str] = None,
    ) -> CursorPaginatedResults[SessionQueueItem]:
        """Gets a page of session queue items. Do not remove."""
        pass

    @abstractmethod
    def list_all_queue_items(
        self,
        queue_id: str,
        destination: Optional[str] = None,
    ) -> list[SessionQueueItem]:
        """Gets all queue items that match the given parameters"""
        pass

    def list_all_queue_items_for_api(
        self,
        queue_id: str,
        destination: Optional[str] = None,
    ) -> list[SessionQueueItem]:
        """Gets queue items for API serialization without changing the service read contract."""
        return self.list_all_queue_items(queue_id=queue_id, destination=destination)

    @abstractmethod
    def get_queue_item_ids(
        self,
        queue_id: str,
        order_dir: SQLiteDirection = SQLiteDirection.Descending,
        owner_id: Optional[str] = None,
        origin_prefix: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> ItemIdsResult:
        """Gets the ids of queue items that match the given parameters, in the requested created_at order.

        If owner_id is provided, only returns items for that user. If limit is provided, returns only the first
        `limit` ids of that order. total_count is the number of ids in item_ids, which equals the number of
        matching items only when no limit is given."""
        pass

    @abstractmethod
    def get_active_queue_item_ids(
        self,
        queue_id: str,
        owner_id: Optional[str] = None,
        origin_prefix: Optional[str] = None,
    ) -> ActiveItemIdsResult:
        """Gets all executing ids, then waiting parent ids, descending within each group through the status index.

        If owner_id or origin_prefix is provided, restricts the read to that scope. Without an origin prefix,
        returns at most 50 newest waiting parents and no executing root metadata (None). With an origin prefix,
        retains all matching waiting roots of executing children, even beyond 50, then fills any remaining
        capacity with the newest ordinary waiting parents. Distinct executing root ids are returned in
        ascending order (an empty list when none are executing).
        Pending and terminal items are excluded. total_count counts the ids returned."""
        pass

    @abstractmethod
    def get_queue_item_lineage(self, queue_id: str, origin_prefix: str) -> list[QueueItemLineage]:
        """The status, origin and retry source of every item whose origin starts with `origin_prefix` (ignoring
        case), in no order."""
        pass

    @abstractmethod
    def get_unfinished_origins(self, queue_id: str, origin_prefix: str) -> set[str]:
        """The origins of the items pending, in progress or waiting whose origin starts with `origin_prefix` (ignoring
        case). Found through the items' status: it costs the queue's unfinished items, not its history."""
        pass

    @abstractmethod
    def get_queue_item_summaries_by_ids(self, queue_id: str, item_ids: list[int]) -> list[SessionQueueItemSummary]:
        """Gets lightweight queue item summaries in the requested item ID order."""
        pass

    @abstractmethod
    def list_batches(
        self,
        queue_id: str,
        section: BatchSection,
        *,
        caller_id: str,
        owner_id: Optional[str],
        origin_prefix: Optional[str] = None,
        status: Optional[Literal["failed", "canceled"]] = None,
        cursor: Optional[str] = None,
        limit: int = 30,
    ) -> BatchList:
        """A page of the section's batches (`owner_id`'s, or everyone's for None), with the section's totals. With
        everyone's, `caller_id`'s batches come first in `next`. Raises InvalidBatchCursorError for a foreign cursor."""
        pass

    @abstractmethod
    def list_batch_items(
        self,
        queue_id: str,
        batch_id: str,
        group: BatchItemGroup,
        *,
        owner_id: Optional[str],
        cursor: Optional[str] = None,
        limit: int = 50,
    ) -> Optional[BatchItemList]:
        """A page of the batch's counted items of the group; None if the queue holds no item of the batch (none of
        `owner_id`'s, when given). Raises InvalidBatchCursorError for a foreign cursor."""
        pass

    @abstractmethod
    def set_batch_band(
        self, queue_id: str, batch_id: str, band: BatchBand, *, owner_id: Optional[str]
    ) -> Optional[BatchBandResult]:
        """Moves the batch's pending items to a band by their priority: `first` above every other pending item of
        their owner, `normal` 0, `last` -1. Only `owner_id`'s items when given, else every owner's, each owner's
        `first` computed apart. None if the queue holds no item of the batch (none of `owner_id`'s, when given)."""
        pass

    @abstractmethod
    def retry_by_selector(
        self,
        queue_id: str,
        *,
        owner_id: Optional[str],
        batch_id: Optional[str] = None,
        origin_prefix: Optional[str] = None,
        statuses: Sequence[RetryableStatus] = ("failed",),
        except_origin_prefixes: Sequence[str] = (),
    ) -> Optional[RetryItemsResult]:
        """Retries the counted items of the statuses (`owner_id`'s, if given), narrowed by batch and origin prefix, as
        `retry_items_by_id` does and as many as the queue has room for. Items whose origin starts with one of
        `except_origin_prefixes` are left out, and without `batch_id` calibration items too. None if `batch_id` names no batch of the queue (of `owner_id`'s, when given)."""
        pass

    @abstractmethod
    def get_queue_item(self, item_id: int) -> SessionQueueItem:
        """Gets a session queue item by ID for a given queue"""
        pass

    def get_queue_item_for_api(self, item_id: int) -> SessionQueueItem:
        """Gets a queue item in the response projection used by API reads."""
        return self.get_queue_item(item_id=item_id)

    @abstractmethod
    def get_queue_item_owner(self, item_id: int) -> QueueItemOwner:
        """Gets a queue item's queue and owner without reading its session, for authorizing frequent requests."""
        pass

    @abstractmethod
    def claim_queue_item_delivery(self, item_id: int, claimant: str) -> QueueItemDeliveryResult:
        """Claims delivering a queue item's results for a claimant: `claimed` unless they were delivered or another
        claimant's unexpired claim holds them."""
        pass

    @abstractmethod
    def confirm_queue_item_delivery(self, item_id: int) -> QueueItemDeliveryResult:
        """Marks a queue item's results delivered, whoever claimed them."""
        pass

    @abstractmethod
    def release_queue_item_delivery(self, item_id: int, claimant: str) -> QueueItemDeliveryResult:
        """Drops a claimant's claim of a queue item's undelivered results, if it holds one."""
        pass

    @abstractmethod
    def get_queue_item_workflow_json(self, item_id: int) -> str | None:
        """Gets only the workflow metadata JSON for a queue item, if present."""
        pass

    @abstractmethod
    def set_queue_item_session(self, item_id: int, session: GraphExecutionState) -> SessionQueueItem:
        """Sets the session for a session queue item. Use this to update the session state."""
        pass

    @abstractmethod
    def save_queue_item_session(self, item_id: int, session: GraphExecutionState) -> None:
        """Persists a queue item's session without loading and returning the full queue item."""
        pass

    @abstractmethod
    def record_workflow_call_child_completion(
        self, parent_item_id: int, child_item_id: int, output_values: dict[str, Any]
    ) -> WorkflowCallChildCompletion | None:
        """Records one child completion against the latest parent session atomically."""
        pass

    @abstractmethod
    def enqueue_workflow_call_children(
        self,
        parent_queue_item: SessionQueueItem,
        child_sessions: list[tuple[GraphExecutionState, list[NodeFieldValue] | None]],
    ) -> list[SessionQueueItem]:
        """Enqueues child executions and publishes the complete waiting parent state atomically."""
        pass

    @abstractmethod
    def enqueue_workflow_call_child(
        self,
        parent_queue_item: SessionQueueItem,
        child_session: GraphExecutionState,
        field_values: list[NodeFieldValue] | None = None,
    ) -> SessionQueueItem:
        """Enqueues a child workflow execution linked to a suspended parent queue item."""
        pass

    @abstractmethod
    def cancel_workflow_call_children(
        self, workflow_call_id: str, exclude_item_ids: set[int] | None = None
    ) -> list[int]:
        """Cancels child workflow queue items for a workflow call without canceling the waiting parent chain."""
        pass

    @abstractmethod
    def retry_items_by_id(self, queue_id: str, item_ids: list[int]) -> RetryItemsResult:
        """Retries the given queue items"""
        pass
