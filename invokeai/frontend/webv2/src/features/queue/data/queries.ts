import type {
  QueueBackendPort,
  QueueItemDetailReadModel,
  QueueQueryScope,
  QueueStatusReadModel,
} from '@features/queue/core/types';

import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { queryOptions } from '@tanstack/react-query';

export const queueKeys = {
  all: ['queue'] as const,
  itemDetail: (itemId: number) => [...queueKeys.all, 'item-detail', itemId] as const,
  status: (scope: QueueQueryScope) => [...queueKeys.all, 'status', scope.originPrefix ?? 'all'] as const,
};

/** Counts and processor state: the one read every chrome surface shares, keyed by origin prefix alone. */
export const queueStatusOptions = (backend: QueueBackendPort, scope: QueueQueryScope) =>
  (() => {
    const owner = captureAccountScope();

    return queryOptions({
      queryFn: async ({ signal }): Promise<QueueStatusReadModel> => {
        const status = await backend.readStatus(scope, AbortSignal.any([signal, owner.signal]));

        assertAccountScopeCurrent(owner);

        return status;
      },
      queryKey: queueKeys.status(scope),
      staleTime: 5_000,
    });
  })();

/**
 * One item's saved execution data, read when a details view opens. Only a running item's session changes; its own
 * status events refresh the rest.
 */
export const queueItemDetailOptions = (backend: QueueBackendPort, itemId: number) =>
  (() => {
    const owner = captureAccountScope();

    return queryOptions({
      queryFn: async ({ signal }): Promise<QueueItemDetailReadModel> => {
        const detail = await backend.readItemDetail(itemId, AbortSignal.any([signal, owner.signal]));

        assertAccountScopeCurrent(owner);

        return detail;
      },
      queryKey: queueKeys.itemDetail(itemId),
      staleTime: ({ state }) =>
        state.data?.status === 'in_progress' || state.data?.status === 'waiting' ? 5_000 : Number.POSITIVE_INFINITY,
    });
  })();
