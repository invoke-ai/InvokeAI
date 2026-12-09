import type { QueueBatchOwner } from './lane';
import type { QueueCounts } from './types';

/**
 * One reading of the queue scope and the connection, shared by the top-bar queue button, the status-bar chips and the
 * screen-reader announcement, so none of them reads as idle while open work waits on a lost connection.
 */
export type QueueActivity = 'idle' | 'loading-model' | 'offline' | 'paused' | 'running';

export const getQueueActivity = ({
  hasOpenWork,
  isConnected,
  isLoadingModels,
  isPaused,
}: {
  hasOpenWork: boolean;
  isConnected: boolean;
  isLoadingModels: boolean;
  isPaused: boolean;
}): QueueActivity => {
  // Offline first: the processor's paused state is a stale reading until the connection returns.
  if (!isConnected) {
    return hasOpenWork ? 'offline' : 'idle';
  }

  // A paused processor holds back the next Invoke too, so it shows with nothing queued.
  if (isPaused) {
    return 'paused';
  }

  if (!hasOpenWork) {
    return 'idle';
  }

  return isLoadingModels ? 'loading-model' : 'running';
};

export interface QueueOpenCounts {
  queued: number;
  running: number;
}

/** The scope's open work as the lane counts it: the viewer's own, or everyone's when the scope is everyone's. */
export const getQueueOpenCounts = (counts: QueueCounts, owner: QueueBatchOwner): QueueOpenCounts =>
  owner === 'all'
    ? { queued: counts.pending, running: counts.inProgress }
    : { queued: counts.userPending ?? counts.pending, running: counts.userInProgress ?? counts.inProgress };

export type QueueChipPart =
  | { kind: 'finishing' | 'queued' | 'running'; count: number }
  | { kind: 'idle' | 'loading' | 'paused' | 'reconnecting' };

/**
 * "2 running · 33 queued", "Paused · 1 finishing", "Paused · 33 queued", "Reconnecting · 33 queued", "Idle", and a
 * model load leading the counts.
 */
export const getQueueChipParts = (activity: QueueActivity, { queued, running }: QueueOpenCounts): QueueChipPart[] => {
  switch (activity) {
    case 'idle':
      return [{ kind: 'idle' }];
    case 'offline':
      return queued > 0 ? [{ kind: 'reconnecting' }, { count: queued, kind: 'queued' }] : [{ kind: 'reconnecting' }];
    case 'paused':
      return running > 0
        ? [{ kind: 'paused' }, { count: running, kind: 'finishing' }]
        : queued > 0
          ? [{ kind: 'paused' }, { count: queued, kind: 'queued' }]
          : [{ kind: 'paused' }];
    case 'loading-model':
    case 'running':
      return [
        ...(activity === 'loading-model' ? [{ kind: 'loading' as const }] : []),
        ...(running > 0 ? [{ count: running, kind: 'running' as const }] : []),
        ...(queued > 0 || running === 0 ? [{ count: queued, kind: 'queued' as const }] : []),
      ];
  }
};
