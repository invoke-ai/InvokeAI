import type { QueueItemReadModel } from '@features/queue/core/types';

import { buildUtilityQueueItemOrigin } from '@features/queue/data/events';
import { describe, expect, it } from 'vitest';

import { getQueueItemAccess, isCancellableQueueItem, isRetryableQueueItem } from './queueOwnership';

const item = { userId: 'owner' } as QueueItemReadModel;

describe('queue item ownership', () => {
  it('lets owners and admins manage an item', () => {
    expect(getQueueItemAccess(item, { currentUserId: 'owner', isAdmin: false, multiuserEnabled: true }).canManage).toBe(
      true
    );
    expect(getQueueItemAccess(item, { currentUserId: 'admin', isAdmin: true, multiuserEnabled: true }).canManage).toBe(
      true
    );
  });

  it('blocks foreign users from management and redacted details', () => {
    expect(
      getQueueItemAccess(
        { ...item, userId: 'redacted' },
        { currentUserId: 'viewer', isAdmin: false, multiuserEnabled: true }
      )
    ).toEqual({ canCancel: false, canManage: false, canRetry: false, canViewDetails: false });
  });

  it('offers retry and cancel only to viewers who may manage the item', () => {
    const member = { currentUserId: 'viewer', isAdmin: false, multiuserEnabled: true };
    const failed = { ...item, parentItemId: null, status: 'failed' } as QueueItemReadModel;
    const running = { ...item, status: 'in_progress' } as QueueItemReadModel;

    expect(getQueueItemAccess(failed, { ...member, currentUserId: 'owner' })).toMatchObject({
      canCancel: false,
      canRetry: true,
    });
    expect(getQueueItemAccess(running, { ...member, currentUserId: 'owner' })).toMatchObject({
      canCancel: true,
      canRetry: false,
    });
    expect(getQueueItemAccess(failed, member).canRetry).toBe(false);
    expect(getQueueItemAccess(running, member).canCancel).toBe(false);
  });

  it('preserves single-user behavior', () => {
    expect(getQueueItemAccess(item, { currentUserId: null, isAdmin: false, multiuserEnabled: false }).canManage).toBe(
      true
    );
  });
});

describe('queue item row actions', () => {
  it('offers cancel to pending, waiting and running items only', () => {
    expect(isCancellableQueueItem({ status: 'pending' })).toBe(true);
    expect(isCancellableQueueItem({ status: 'waiting' })).toBe(true);
    expect(isCancellableQueueItem({ status: 'in_progress' })).toBe(true);
    expect(isCancellableQueueItem({ status: 'completed' })).toBe(false);
    expect(isCancellableQueueItem({ status: 'failed' })).toBe(false);
    expect(isCancellableQueueItem({ status: 'canceled' })).toBe(false);
  });

  it('offers retry to failed and canceled roots but not to workflow-call children', () => {
    expect(isRetryableQueueItem({ parentItemId: null, status: 'failed' })).toBe(true);
    expect(isRetryableQueueItem({ status: 'canceled' })).toBe(true);
    expect(isRetryableQueueItem({ parentItemId: 3, status: 'failed' })).toBe(false);
    expect(isRetryableQueueItem({ parentItemId: null, status: 'completed' })).toBe(false);
    expect(isRetryableQueueItem({ parentItemId: null, status: 'pending' })).toBe(false);
    expect(isRetryableQueueItem({ origin: buildUtilityQueueItemOrigin('thumbnail'), status: 'failed' })).toBe(false);
  });
});
