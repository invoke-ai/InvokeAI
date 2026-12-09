import type { QueueBackendPort } from '@features/queue/core/types';
import type {
  InvocationProgressEvent,
  InvocationStartedEvent,
  QueueItemStatusChangedEvent,
} from '@features/queue/data/events';
import type { QueueRefresher } from '@features/queue/data/queueRefresh';

import { isTerminalBackendStatus } from '@features/queue/data/events';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';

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
      step?: number | null;
      totalSteps?: number | null;
    }
  ): void;
}

export interface QueueRealtimeRuntime {
  dispose(): void;
  start(): void;
}

/**
 * Own one realtime subscription. Each queue event refreshes the reads it can have changed, throttled by the refresher;
 * progress frames update transient stores directly and refresh nothing.
 */
export const createQueueRealtimeRuntime = ({
  backend,
  progress,
  refreshModelCache,
  refresher,
}: {
  backend: Pick<QueueBackendPort, 'on' | 'onConnectionChange'>;
  progress: QueueItemProgressPort;
  refreshModelCache: () => void | Promise<void>;
  refresher: Pick<QueueRefresher, 'refresh' | 'refreshAll'>;
}): QueueRealtimeRuntime => {
  const owner = captureAccountScope();
  const detachers: Array<() => void> = [];
  let isStarted = false;
  const isActive = (): boolean => isStarted && isAccountScopeCurrent(owner);
  const on = (event: Parameters<typeof backend.on>[0], handle: (payload: never) => void) =>
    backend.on(event, (payload: never) => {
      if (isActive()) {
        handle(payload);
      }
    });
  const refreshOn = (kind: 'bulk' | 'enqueued' | 'order' | 'processor') => () => void refresher.refresh({ kind });

  const start = (): void => {
    if (isStarted || !isAccountScopeCurrent(owner)) {
      return;
    }

    isStarted = true;
    void refreshModelCache();
    // Events sent before this subscription were missed.
    void refresher.refreshAll();

    detachers.push(
      on('queue_item_status_changed', (payload) => {
        const event = payload as unknown as QueueItemStatusChangedEvent;
        const batch = event.batch_status as QueueItemStatusChangedEvent['batch_status'] | undefined;
        const refreshed = refresher.refresh({
          batchId: event.batch_id,
          batchOpen: batch ? batch.pending + batch.in_progress + batch.waiting > 0 : false,
          itemId: event.item_id,
          kind: 'item',
          status: event.status,
        });

        if (event.status === 'completed') {
          // A completed item keeps its last frame until the read that brings its results lands.
          void refreshed.finally(() => {
            if (isActive()) {
              progress.clear(event.item_id);
            }
          });
        } else if (isTerminalBackendStatus(event.status)) {
          progress.clear(event.item_id);
        }
      }),
      on('batch_enqueued', refreshOn('enqueued')),
      on('queue_cleared', refreshOn('bulk')),
      on('queue_items_retried', refreshOn('bulk')),
      on('queue_items_canceled', refreshOn('bulk')),
      on('batch_order_changed', refreshOn('order')),
      on('queue_processor_status_changed', refreshOn('processor')),
      on('invocation_started', (payload) => {
        const event = payload as unknown as InvocationStartedEvent;

        progress.set(event.item_id, { message: '', percentage: null });
      }),
      on('invocation_progress', (payload) => {
        const event = payload as unknown as InvocationProgressEvent;

        progress.set(event.item_id, {
          device: event.device,
          image: event.image?.dataURL
            ? { dataUrl: event.image.dataURL, height: event.image.height, width: event.image.width }
            : undefined,
          message: event.message,
          percentage: event.percentage,
          step: event.step ?? null,
          totalSteps: event.total_steps ?? null,
        });
      }),
      on('model_load_complete', () => void refreshModelCache()),
      backend.onConnectionChange((status) => {
        if (isActive() && status === 'connected') {
          progress.clearAll();
          void refresher.refreshAll();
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

    progress.clearAll();
  };

  return { dispose, start };
};
