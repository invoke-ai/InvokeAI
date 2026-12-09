import type { QueueRetrySelector } from '@features/queue/core/lane';
import type { QueueBackendPort } from '@features/queue/core/types';
import type { QueueItemsRetriedEvent } from '@features/queue/data/events';
import type { RetryItemsResultDTO } from '@features/queue/data/serverTypes';

import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { withRequestDeadline } from '@platform/transport/http';
import { socketHub } from '@platform/transport/socketHub';

import { retryQueueItemsBySelector } from './batchApi';
import {
  mapQueueBackendItemDTO,
  mapQueueItemDetailDTO,
  mapQueueItemDTO,
  mapQueueItemIdsDTO,
  mapQueueStatusDTO,
} from './mappers';
import {
  cancelByBatchIds,
  claimQueueItemDelivery,
  cancelQueueItem,
  cancelQueueItems,
  cancelScopedQueueItems,
  getActiveQueueItemIds,
  getProgressPreviews,
  getQueueItem,
  getQueueItemsByIds,
  getQueueStatus,
  listAllQueueItems,
  pauseQueueProcessor,
  retryItemsById,
  resumeQueueProcessor,
} from './serverApi';
import {
  acknowledgeQueueEnqueue,
  enqueueGenerate,
  enqueueWorkflow,
  getQueueEnqueueReceipt,
  getResultImages,
  getResultVideoNames,
  getResultVideos,
} from './submissionApi';

/**
 * This tab's own retry answers, delivered like the socket's `queue_items_retried` so a rerun is adopted even when the
 * socket misses that event; handlers ignore the pairs they have already seen.
 */
const ownRetryHandlers = new Set<(payload: never) => void>();

const announceOwnRetry = (result: RetryItemsResultDTO): number[] => {
  if (result.retried_items?.length) {
    const event: QueueItemsRetriedEvent = {
      queue_id: result.queue_id,
      retried_item_ids: result.retried_item_ids,
      retried_item_ids_by_user: {},
      retried_items: result.retried_items,
      timestamp: Date.now(),
      user_ids: [],
    };
    for (const handler of ownRetryHandlers) {
      handler(event as never);
    }
  }
  return result.retried_item_ids;
};

export const retryQueueBySelector = async (selector: QueueRetrySelector): Promise<number[]> =>
  announceOwnRetry(await retryQueueItemsBySelector(selector));

/**
 * How long one item's cancel may take. A request the server never answers would otherwise hold cancel-current, which
 * runs one at a time, and leave the viewer's cancel button doing nothing.
 */
export const CANCEL_ITEM_TIMEOUT_MS = 10_000;

/** Production adapter for the queue backend port. */
export const queueBackend: QueueBackendPort = {
  acknowledgeEnqueue: acknowledgeQueueEnqueue,
  cancelBatch: async (batchId) => (await cancelByBatchIds([batchId])).canceled,
  cancelQueueItems,
  cancelQueueItemsByBatchIds: async (batchIds) => {
    await cancelByBatchIds(batchIds);
  },
  cancelItem: async (itemId) => {
    const owner = captureAccountScope();
    // An account change aborts the request; either way it ends, the answer belongs to the account that asked or to
    // nobody, and the caller hears that as the account being gone.
    const item = await withRequestDeadline(
      (signal) => cancelQueueItem(itemId, signal),
      CANCEL_ITEM_TIMEOUT_MS,
      owner.signal
    ).finally(() => assertAccountScopeCurrent(owner));

    return mapQueueItemDTO(item);
  },
  cancelScopedItems: cancelScopedQueueItems,
  emit: socketHub.emit,
  enqueueGenerate,
  enqueueWorkflow,
  getEnqueueReceipt: getQueueEnqueueReceipt,
  getItem: async (itemId) => mapQueueBackendItemDTO(await getQueueItem(itemId)),
  getResultImages,
  getResultVideoNames,
  getResultVideos,
  listItems: async () => (await listAllQueueItems()).map(mapQueueBackendItemDTO),
  on: (event, handler) => {
    const detachSocket = socketHub.on(event, handler);
    if (event !== 'queue_items_retried') {
      return detachSocket;
    }
    ownRetryHandlers.add(handler);
    return () => {
      detachSocket();
      ownRetryHandlers.delete(handler);
    };
  },
  onConnectionChange: socketHub.onConnectionChange,
  pauseProcessor: async () => {
    await pauseQueueProcessor();
  },
  readItemDetail: async (itemId, signal) => mapQueueItemDetailDTO(await getQueueItem(itemId, signal)),
  readActiveItemIds: async (scope, signal) => mapQueueItemIdsDTO(await getActiveQueueItemIds(scope, signal)),
  readItemsById: async (itemIds, signal) => (await getQueueItemsByIds(itemIds, signal)).map(mapQueueItemDTO),
  readProgressPreviews: getProgressPreviews,
  readStatus: async (scope, signal) => mapQueueStatusDTO(await getQueueStatus(scope, signal)),
  claimItemDelivery: async (itemId, action, claimant) => {
    const result = await claimQueueItemDelivery(itemId, action, claimant);

    return result.status === 'held'
      ? { kind: 'held', retryInMs: Math.max(1, result.retry_after_ms ?? 0) }
      : { kind: result.status };
  },
  retryItems: async (itemIds) => announceOwnRetry(await retryItemsById(itemIds)),
  resumeProcessor: async () => {
    await resumeQueueProcessor();
  },
};
