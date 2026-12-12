import type { QueueItemStatus } from '@features/queue/core/types';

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
  // A workflow-call parent, suspended until the workflows it called finish.
  waiting: {
    colorPalette: 'gray',
    dotColor: 'accent.muted',
    labelKey: 'widgets.queue.waitingOnCalledWorkflow',
    shortLabelKey: 'widgets.queue.waitingOnCall',
  },
};

export const getStatusMeta = (status: QueueItemStatus): QueueStatusMeta => STATUS_META[status];
