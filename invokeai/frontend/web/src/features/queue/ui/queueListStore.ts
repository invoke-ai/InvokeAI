import type { QueueFilterId, QueueListing } from '@features/queue/core/queueTabs';
import type { QueueItemReadModel, QueueQueryScope, QueueReadModel } from '@features/queue/core/types';

import { queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { queueKeys } from '@features/queue/data/queries';
import {
  getQueueListing,
  hasPendingQueueListRequest,
  queueListOptions,
  requestQueueListPage,
  showQueueListRows,
  type QueueListExtension,
} from '@features/queue/data/queueList';
import { useQuery, type QueryClient } from '@tanstack/react-query';
import { useMemo } from 'react';

import { getScopedQueueReadModelOptions } from './queueDataStore';
import { useQueueQueryScope } from './queueScope';

/** Where a request for more rows stands: none pending, one being read, or the last read failed. */
export type QueueListLoadState = 'idle' | 'loading' | 'error';

export interface QueueListState {
  extension: QueueListExtension | undefined;
  /** Null until the read model loads. */
  listing: QueueListing | null;
  loadState: QueueListLoadState;
}

/** Every item the Queue widget knows in its scope: the read model, and what the widget loaded beyond it. */
export const useQueueList = (): QueueListState => {
  const scope = useQueueQueryScope();
  const baseOptions = getScopedQueueReadModelOptions(scope);
  const base = useQuery(baseOptions).data;
  const list = useQuery(queueListOptions(queueBackend, scope, baseOptions));
  const listing = useMemo(() => (base ? getQueueListing(base, list.data) : null), [base, list.data]);
  const pending = hasPendingQueueListRequest(list.data);
  // The first read goes on behind the read model's rows; only a page someone asked for shows as loading.
  const incomplete = pending || (list.data === undefined && base !== undefined);
  const loadState: QueueListLoadState =
    list.isError && list.fetchStatus === 'idle' && incomplete ? 'error' : pending ? 'loading' : 'idle';

  return { extension: list.data, listing, loadState };
};

/** A page more of `filter`'s rows; `auto` when the end of the list scrolled into view. Failures show as `loadState`. */
export const loadMoreQueueRows = (
  client: QueryClient,
  scope: QueueQueryScope,
  filter: QueueFilterId,
  auto: boolean
): void => {
  requestQueueListPage(client, scope, filter, auto).catch(() => undefined);
};

export const showQueueRows = (client: QueryClient, scope: QueueQueryScope, filter: QueueFilterId, count: number) => {
  showQueueListRows(client, scope, filter, count).catch(() => undefined);
};

/** Reads the list again, so a decision about what it lacks is not made from rows kept while the widget was hidden. */
export const refreshQueueList = (client: QueryClient, scope: QueueQueryScope): Promise<void> =>
  client.refetchQueries({ exact: true, queryKey: queueKeys.list(scope) }, { cancelRefetch: false });

/** The item as the widget lists it, read when needed rather than subscribed to. */
export const findQueueListItem = (
  client: QueryClient,
  scope: QueueQueryScope,
  itemId: number
): QueueItemReadModel | undefined => {
  const base = client.getQueryData<QueueReadModel>(getScopedQueueReadModelOptions(scope).queryKey);

  return base
    ? getQueueListing(base, client.getQueryData<QueueListExtension>(queueKeys.list(scope))).items.find(
        (item) => item.id === itemId
      )
    : undefined;
};
