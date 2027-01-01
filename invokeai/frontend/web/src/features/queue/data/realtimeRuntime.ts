import type { QueueBackendPort } from '@features/queue/core/types';
import type {
  InvocationProgressEvent,
  InvocationStartedEvent,
  QueueItemsCanceledEvent,
  QueueItemStatusChangedEvent,
} from '@features/queue/data/events';
import type { QueueItemStatusChange } from '@features/queue/data/queries';

import { isTerminalBackendStatus } from '@features/queue/data/events';
import { mapQueueItemStatusChangedEvent } from '@features/queue/data/mappers';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';

import { isRemoteModelTransferMessage } from './remoteModelTransferMessage';

export interface QueueItemProgressPort {
  clear(itemId: number): void;
  clearAll(): void;
  set(
    itemId: number,
    progress: {
      /** The accelerator running this session, e.g. `cuda:1` or `xpu:1`; null on unindexed and single-device installs. */
      device?: string | null;
      image?: { dataUrl: string; height: number; width: number };
      message: string;
      percentage: number | null;
    }
  ): void;
}

type QueueItemProgressUpdate = Parameters<QueueItemProgressPort['set']>[1];

/** Runs `flush` before the next paint, or after a short delay while the document is hidden; returns a cancel. */
export type ScheduleProgressFrame = (flush: () => void) => () => void;

const HIDDEN_PROGRESS_FLUSH_MS = 100;

// Hidden documents pause animation frames, and the document title still shows progress, so a timer always races the
// frame: it covers a document hidden now and one hidden after the frame was requested.
const scheduleProgressFlush: ScheduleProgressFrame = (flush) => {
  let frame: number | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const cancel = (): void => {
    if (timer !== null) {
      clearTimeout(timer);
    }

    if (frame !== null) {
      cancelAnimationFrame(frame);
    }
  };
  const run = (): void => {
    cancel();
    flush();
  };

  timer = setTimeout(run, HIDDEN_PROGRESS_FLUSH_MS);

  if (typeof document === 'undefined' || !document.hidden) {
    frame = requestAnimationFrame(run);
  }

  return cancel;
};

export interface QueueRealtimeRuntime {
  dispose(): void;
  start(): void;
}

/**
 * Own one realtime subscription. Status changes apply to the read model at once and invalidate it, coalesced, to
 * reconcile; progress steps update transient stores at most once per animation frame per item, or per
 * timer tick while the document is hidden.
 */
export const createQueueRealtimeRuntime = ({
  applyStatusChange,
  backend,
  coalesceMs = 50,
  invalidate,
  progress,
  refreshModelCache,
  scheduleProgressFrame = typeof requestAnimationFrame === 'function' ? scheduleProgressFlush : undefined,
}: {
  /** Applies one item's status change to the loaded read models, which fence it against what they already hold. */
  applyStatusChange: (change: QueueItemStatusChange) => void;
  backend: Pick<QueueBackendPort, 'on' | 'onConnectionChange'>;
  coalesceMs?: number;
  invalidate: () => void | Promise<void>;
  progress: QueueItemProgressPort;
  refreshModelCache: () => void | Promise<void>;
  /** Without a frame scheduler, progress writes apply synchronously. */
  scheduleProgressFrame?: ScheduleProgressFrame;
}): QueueRealtimeRuntime => {
  const owner = captureAccountScope();
  const detachers: Array<() => void> = [];
  let invalidationTimer: ReturnType<typeof setTimeout> | null = null;
  let isStarted = false;
  const isActive = (): boolean => isStarted && isAccountScopeCurrent(owner);
  const pendingProgress = new Map<number, QueueItemProgressUpdate>();
  let cancelProgressFrame: (() => void) | null = null;

  const flushProgress = (): void => {
    cancelProgressFrame?.();
    cancelProgressFrame = null;
    const updates = [...pendingProgress];
    pendingProgress.clear();

    for (const [itemId, update] of updates) {
      progress.set(itemId, update);
    }
  };

  const dropPendingProgress = (): void => {
    cancelProgressFrame?.();
    cancelProgressFrame = null;
    pendingProgress.clear();
  };

  const queueProgress = (itemId: number, update: QueueItemProgressUpdate): void => {
    if (!scheduleProgressFrame) {
      progress.set(itemId, update);
      return;
    }

    // A frame without a preview keeps the latest preview that the skipped steps carried.
    const pendingImage = pendingProgress.get(itemId)?.image;
    pendingProgress.set(
      itemId,
      update.image === undefined && pendingImage ? { ...update, image: pendingImage } : update
    );
    cancelProgressFrame ??= scheduleProgressFrame(() => {
      cancelProgressFrame = null;

      if (isActive()) {
        flushProgress();
      } else {
        pendingProgress.clear();
      }
    });
  };

  const scheduleInvalidation = (): void => {
    if (!isActive() || invalidationTimer !== null) {
      return;
    }

    invalidationTimer = setTimeout(() => {
      invalidationTimer = null;

      if (isActive()) {
        void invalidate();
      }
    }, coalesceMs);
  };

  const start = (): void => {
    if (isStarted || !isAccountScopeCurrent(owner)) {
      return;
    }

    isStarted = true;
    void refreshModelCache();
    scheduleInvalidation();

    detachers.push(
      backend.on('queue_item_status_changed', (payload: never) => {
        if (!isActive()) {
          return;
        }

        const event = payload as unknown as QueueItemStatusChangedEvent;

        // Status and progress must apply in arrival order.
        flushProgress();

        if (isTerminalBackendStatus(event.status) && event.status !== 'completed') {
          progress.clear(event.item_id);
        }

        if (event.queue_status) {
          applyStatusChange(mapQueueItemStatusChangedEvent(event));
        }

        scheduleInvalidation();
      }),
      backend.on('batch_enqueued', scheduleInvalidation),
      backend.on('queue_cleared', scheduleInvalidation),
      backend.on('queue_items_retried', scheduleInvalidation),
      backend.on('queue_items_canceled', (payload: never) => {
        if (!isActive()) {
          return;
        }

        const event = payload as unknown as QueueItemsCanceledEvent;

        for (const itemId of event.canceled_item_ids) {
          pendingProgress.delete(itemId);
          progress.clear(itemId);
        }

        scheduleInvalidation();
      }),
      backend.on('invocation_started', (payload: never) => {
        if (!isActive()) {
          return;
        }

        const event = payload as unknown as InvocationStartedEvent;

        flushProgress();
        progress.set(event.item_id, { message: '', percentage: null });
      }),
      backend.on('invocation_progress', (payload: never) => {
        if (!isActive()) {
          return;
        }

        const event = payload as unknown as InvocationProgressEvent;
        if (isRemoteModelTransferMessage(event.message)) {
          return;
        }

        queueProgress(event.item_id, {
          device: event.device,
          image: event.image?.dataURL
            ? { dataUrl: event.image.dataURL, height: event.image.height, width: event.image.width }
            : undefined,
          message: event.message,
          percentage: event.percentage,
        });
      }),
      backend.on('model_load_complete', () => {
        if (isActive()) {
          void refreshModelCache();
        }
      }),
      backend.onConnectionChange((status) => {
        if (!isActive()) {
          return;
        }

        if (status === 'connected') {
          dropPendingProgress();
          progress.clearAll();
          scheduleInvalidation();
          void refreshModelCache();
        }
      })
    );
  };

  const dispose = (): void => {
    isStarted = false;

    for (const detach of detachers.splice(0)) {
      detach();
    }

    if (invalidationTimer !== null) {
      clearTimeout(invalidationTimer);
      invalidationTimer = null;
    }

    dropPendingProgress();
    progress.clearAll();
  };

  return { dispose, start };
};
