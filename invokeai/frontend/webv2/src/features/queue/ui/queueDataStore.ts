import type { QueueBatchPage } from '@features/queue/core/lane';
import type { QueueItemDetailReadModel, QueueStatusReadModel } from '@features/queue/core/types';

import { getQueueOpenCounts, type QueueOpenCounts } from '@features/queue/core/queueActivity';
import { queueBatchSectionOptions } from '@features/queue/data/batchQueries';
import { queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { queueStatusOptions } from '@features/queue/data/queries';
import { getQueueRefresher } from '@features/queue/data/queueRefresh';
import { getQueueItemDetailOptions } from '@features/queue/publicApi';
import { queryClient } from '@platform/query/client';
import { useInfiniteQuery, useQuery, type InfiniteData } from '@tanstack/react-query';

import { useQueueQueryScope, useShownLocalRuns } from './queueScope';

/** After the viewer's own change: every queue read at once, each after any read of its own already in flight. */
export const refreshQueue = (): Promise<void> => getQueueRefresher(queryClient).refreshAll();

/** The status read of the viewer's queue scope: one request every chrome surface and the lane share. */
export const useQueueStatus = () => {
  const { originPrefix } = useQueueQueryScope();

  return useQuery(queueStatusOptions(queueBackend, { originPrefix }));
};

export const useQueueStatusData = (): QueueStatusReadModel | null => useQueueStatus().data ?? null;

export const useIsProcessorPaused = (): boolean => useQueueStatusData()?.processor.isStarted === false;

const selectFirstRunningItemId = (data: InfiniteData<QueueBatchPage>): number | null =>
  data.pages[0]?.items.find((batch) => batch.running.length > 0)?.running[0]?.itemId ?? null;

/** The scope's first running item, from its Now read, which runs only while `enabled`. */
export const useScopedRunningItemId = (enabled: boolean): number | null => {
  const scope = useQueueQueryScope();

  return (
    useInfiniteQuery({ ...queueBatchSectionOptions('now', scope), enabled, select: selectFirstRunningItemId }).data ??
    null
  );
};

const NO_OPEN_WORK: QueueOpenCounts = { queued: 0, running: 0 };

/** Open work in the queue scope as the lane counts it: Up next includes this tab's runs the server has no row for. */
export const useQueueOpenCounts = (): QueueOpenCounts => {
  const { owner } = useQueueQueryScope();
  const counts = useQueueStatusData()?.queue;
  const localRuns = useShownLocalRuns().length;
  const server = counts ? getQueueOpenCounts(counts, owner) : NO_OPEN_WORK;

  return { queued: server.queued + localRuns, running: server.running };
};

export interface QueueItemDetailState {
  detail: QueueItemDetailReadModel | null;
  error: string | null;
  loadState: 'idle' | 'loading' | 'loaded' | 'error';
  retry: () => void;
  /** A retry of a failed read is in flight; the failure stays shown until it settles. */
  retrying: boolean;
}

/** One item's saved execution data, fetched only while `enabled` (a details dialog is open). */
export const useQueueItemDetail = (itemId: number, enabled: boolean): QueueItemDetailState => {
  const query = useQuery({ ...getQueueItemDetailOptions(itemId), enabled });
  const retry = query.refetch;

  if (!enabled) {
    return { detail: null, error: null, loadState: 'idle', retry, retrying: false };
  }

  if (query.isError) {
    return {
      detail: null,
      // The view words the failure; only a reason the server gave is worth adding to it.
      error: query.error instanceof Error ? query.error.message : null,
      loadState: 'error',
      retry,
      retrying: query.isFetching,
    };
  }

  return {
    detail: query.data ?? null,
    error: null,
    loadState: query.isPending ? 'loading' : 'loaded',
    retry,
    retrying: false,
  };
};
