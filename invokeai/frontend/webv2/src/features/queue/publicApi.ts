import type { QueueLaneCommands } from './core/lane';
import type { QueueFeatureCommands } from './core/types';
import type { QueueRefresher } from './data/queueRefresh';
import type { QueueItemProgressPort, QueueRealtimeRuntime } from './data/realtimeRuntime';
import type {
  QueueHistoryPort,
  QueueResultDestinationPort,
  QueueRunJournalPort,
  QueueRunLockPort,
  QueueRuntime,
} from './runtime';
import type { QueueModelLoadPort, QueueNodeExecutionPort } from './runtime/coordinator';

import {
  cancelQueueBatchesQueued,
  pruneQueueHistory,
  setQueueBatchBand,
  setQueuePauseAfterBatch,
} from './data/batchApi';
import { queueBackend, retryQueueBySelector } from './data/httpRealtimeQueueBackend';
import { queueItemDetailOptions } from './data/queries';
import { createQueueRealtimeRuntime } from './data/realtimeRuntime';
import { createQueueRuntime } from './runtime';
import { queueCancelRequests } from './runtime/cancelRequests';
import { createQueueReceiptAcknowledgements, type QueueReceiptStorePort } from './runtime/receiptAcknowledgements';

export const createProductionQueueReceiptAcknowledgements = (store: QueueReceiptStorePort, isActive: () => boolean) =>
  createQueueReceiptAcknowledgements({
    acknowledge: (projectId, queueItemId) => queueBackend.acknowledgeEnqueue!(projectId, queueItemId),
    isActive,
    store,
  });

export const queueCommands: QueueFeatureCommands & QueueLaneCommands = {
  cancelBatch: queueBackend.cancelBatch,
  cancelBatchQueued: (batchId) => cancelQueueBatchesQueued([batchId]),
  cancelItem: queueBackend.cancelItem,
  cancelScopedItems: queueBackend.cancelScopedItems,
  clearHistory: pruneQueueHistory,
  pauseAfterBatch: setQueuePauseAfterBatch,
  pauseProcessor: async () => {
    await queueBackend.pauseProcessor();
  },
  resumeProcessor: async () => {
    await queueBackend.resumeProcessor();
  },
  retryBySelector: retryQueueBySelector,
  retryItems: queueBackend.retryItems,
  setBatchBand: setQueueBatchBand,
};

export const getQueueItemDetailOptions = (itemId: number) => queueItemDetailOptions(queueBackend, itemId);

export const createProductionQueueRealtimeRuntime = (ports: {
  progress: QueueItemProgressPort;
  refreshModelCache: () => void | Promise<void>;
  refresher: Pick<QueueRefresher, 'refresh' | 'refreshAll'>;
}): QueueRealtimeRuntime => createQueueRealtimeRuntime({ backend: queueBackend, ...ports });

export const createProductionQueueRuntime = ({
  destinations,
  ensureProjectPersisted,
  ensureTemplatesLoaded,
  history,
  journal,
  locks,
  modelLoads,
  nodeExecution,
  viewerUserId,
}: {
  destinations: QueueResultDestinationPort;
  ensureProjectPersisted?(projectId: string): Promise<'ready' | 'refused' | 'retry'>;
  ensureTemplatesLoaded: () => void;
  history: QueueHistoryPort;
  journal?: QueueRunJournalPort;
  locks?: QueueRunLockPort;
  modelLoads: QueueModelLoadPort;
  nodeExecution: QueueNodeExecutionPort;
  viewerUserId: string | null;
}): QueueRuntime =>
  createQueueRuntime({
    backend: queueBackend,
    cancelRequests: queueCancelRequests,
    destinations,
    ensureProjectPersisted,
    ensureTemplatesLoaded,
    history,
    journal,
    locks,
    modelLoads,
    nodeExecution,
    viewerUserId,
  });
