import type { AuthSession } from '@features/identity';
import type { QueueItemReadModel } from '@features/queue/core/types';

import { isUtilityQueueItemOrigin, parseQueueItemOriginProjectId } from '@features/queue/data/events';

export interface QueueViewer {
  currentUserId: string | null;
  isAdmin: boolean;
  multiuserEnabled: boolean;
}

/** The signed-in viewer the queue's ownership rules answer for. */
export const getQueueViewer = ({
  multiuserEnabled,
  user,
}: Pick<AuthSession, 'multiuserEnabled' | 'user'>): QueueViewer => ({
  currentUserId: user?.user_id ?? null,
  isAdmin: user?.is_admin === true,
  multiuserEnabled,
});

export interface QueueItemAccess {
  /** The item can be canceled and the viewer may manage it. */
  canCancel: boolean;
  canManage: boolean;
  /** The item can be retried and the viewer may manage it. */
  canRetry: boolean;
  canViewDetails: boolean;
}

/** Interprets owner metadata and the backend's explicit redaction marker. */
export const getQueueItemAccess = (item: QueueItemReadModel, viewer: QueueViewer): QueueItemAccess => {
  const canManage =
    !viewer.multiuserEnabled ||
    viewer.isAdmin ||
    (viewer.currentUserId !== null && item.userId === viewer.currentUserId);

  return {
    canCancel: canManage && isCancellableQueueItem(item),
    canManage,
    canRetry: canManage && isRetryableQueueItem(item),
    canViewDetails: item.userId !== 'redacted',
  };
};

/**
 * Only failed or canceled roots retry: the backend clones the root session, so a child offers nothing extra. Utility
 * work (canvas filters, layer workflows) awaits its result in the caller that enqueued it, which a rerun cannot reach.
 */
export const isRetryableQueueItem = (item: Pick<QueueItemReadModel, 'origin' | 'parentItemId' | 'status'>): boolean =>
  (item.status === 'failed' || item.status === 'canceled') &&
  (item.parentItemId === null || item.parentItemId === undefined) &&
  !isUtilityQueueItemOrigin(item.origin);

/** Pending, waiting (a workflow-call parent) and running items can all be canceled. */
export const isCancellableQueueItem = (item: Pick<QueueItemReadModel, 'status'>): boolean =>
  item.status === 'pending' || item.status === 'waiting' || item.status === 'in_progress';

/** A Canvas rerun is staged by a tab with its project open, which need not be this one (or this user's). */
export const isQueueRetryForClosedProject = (
  item: Pick<QueueItemReadModel, 'destination' | 'origin'>,
  isProjectOpen: (projectId: string) => boolean
): boolean => {
  const originProjectId = parseQueueItemOriginProjectId(item.origin);

  return item.destination === 'canvas' && originProjectId !== null && !isProjectOpen(originProjectId);
};
