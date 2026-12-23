import type { QueueItemReadModel, QueueItemStatus } from '@features/queue/core/types';

import { getServerRemoteWorkersEnabled } from '@features/identity';

export interface QueueStatusMeta {
  labelKey: string;
  /** A row's visible text when the label is too long for a narrow widget; its status dot is still named by the label. */
  shortLabelKey?: string;
  colorPalette: string;
  dotColor: string;
}

const STATUS_META: Record<QueueItemStatus, QueueStatusMeta> = {
  canceled: { colorPalette: 'orange', dotColor: 'orange.solid', labelKey: 'common.status.canceled' },
  completed: { colorPalette: 'green', dotColor: 'green.solid', labelKey: 'common.status.completed' },
  failed: { colorPalette: 'red', dotColor: 'red.solid', labelKey: 'common.status.failed' },
  in_progress: { colorPalette: 'accent', dotColor: 'accent.solid', labelKey: 'common.generating' },
  pending: { colorPalette: 'gray', dotColor: 'fg.muted', labelKey: 'common.status.pending' },
  waiting: { colorPalette: 'gray', dotColor: 'accent.muted', labelKey: 'widgets.queue.waiting' },
};

const REMOTE_WAIT: QueueStatusMeta = {
  ...STATUS_META.waiting,
  labelKey: 'widgets.queue.waitingForRemoteWorker',
  shortLabelKey: 'widgets.queue.waitingForWorker',
};

const WORKFLOW_WAIT: QueueStatusMeta = {
  ...STATUS_META.waiting,
  labelKey: 'widgets.queue.waitingOnCalledWorkflow',
  shortLabelKey: 'widgets.queue.waitingOnCall',
};

export const getStatusMeta = (
  status: QueueItemStatus,
  item?: Pick<QueueItemReadModel, 'device' | 'hydration' | 'startedAt'>
): QueueStatusMeta => {
  if (status !== 'waiting') {
    return STATUS_META[status];
  }
  if (getServerRemoteWorkersEnabled() === false) {
    // Keep explicit persisted remote waits identifiable, but preserve the upstream native label before hydration.
    return item?.hydration && (item.startedAt === null || item.device?.startsWith('remote:'))
      ? REMOTE_WAIT
      : WORKFLOW_WAIT;
  }
  if (!item) {
    return STATUS_META.waiting;
  }
  // Parked Remote Only jobs may never have started, or may retain a previous remote claim.
  if (item.startedAt === null) {
    return REMOTE_WAIT;
  }
  // Status events do not carry the device. A stale device cannot identify the reason after a hand-off.
  if (!item.hydration || item.device === undefined) {
    return STATUS_META.waiting;
  }
  if (item.device?.startsWith('remote:')) {
    return REMOTE_WAIT;
  }
  return item.startedAt ? WORKFLOW_WAIT : STATUS_META.waiting;
};
