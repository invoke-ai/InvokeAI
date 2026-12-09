import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';

/** An item, or a whole batch (as the palette's batch search finds them). */
export type QueueItemRevealRequest = { requestId: number } & (
  | { batchId?: undefined; itemId: number }
  | { batchId: string; itemId?: undefined }
);

let nextRevealRequestId = 0;
const queueRevealStore = createExternalStore<{ pendingReveal: QueueItemRevealRequest | null }>({
  pendingReveal: null,
});

export const requestQueueItemReveal = (itemId: number): void => {
  queueRevealStore.setSnapshot({ pendingReveal: { itemId, requestId: ++nextRevealRequestId } });
};

export const requestQueueBatchReveal = (batchId: string): void => {
  queueRevealStore.setSnapshot({ pendingReveal: { batchId, requestId: ++nextRevealRequestId } });
};

/** Settles the request once: false when it was already settled or replaced. */
export const clearPendingQueueItemReveal = (requestId: number): boolean => {
  if (queueRevealStore.getSnapshot().pendingReveal?.requestId !== requestId) {
    return false;
  }

  queueRevealStore.setSnapshot({ pendingReveal: null });
  return true;
};

const resetQueueUi = (): void => {
  nextRevealRequestId = 0;
  queueRevealStore.setSnapshot({ pendingReveal: null });
};

registerAccountOwnedResource({
  clear: resetQueueUi,
  name: 'queue-ui',
});

export const getPendingQueueItemReveal = (): QueueItemRevealRequest | null =>
  queueRevealStore.getSnapshot().pendingReveal;

export const usePendingQueueItemReveal = (): QueueItemRevealRequest | null =>
  queueRevealStore.useSelector((snapshot) => snapshot.pendingReveal, Object.is);
