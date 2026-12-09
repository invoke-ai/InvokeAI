import type {
  QueueBatchItem,
  QueueBatchItemGroup,
  QueueBatchItemPage,
  QueueBatchSummary,
} from '@features/queue/core/lane';

import { queueBatchItemsOptions, queueBatchKeys } from '@features/queue/data/batchQueries';
import { useQueueQueryScope } from '@features/queue/ui/queueScope';
import { useInfiniteQuery, type InfiniteData, type QueryClient } from '@tanstack/react-query';
import { useMemo } from 'react';

export interface BatchItemGroup {
  fetchNextPage: () => void;
  hasNextPage: boolean;
  /** Load more waits for any read of the group, so render its trigger only when false. */
  isFetching: boolean;
  isFetchingNextPage: boolean;
  isPending: boolean;
  items: readonly QueueBatchItem[];
}

const NO_ITEMS: readonly QueueBatchItem[] = [];

/**
 * One page at a time, read only while the batch is open: a large batch is never read whole. In the Everyone scope the
 * read names the row's owner, since a legacy batch id can belong to two accounts.
 */
export const useBatchItemGroup = (
  batch: Pick<QueueBatchSummary, 'batchId' | 'userId'>,
  group: QueueBatchItemGroup,
  enabled: boolean
): BatchItemGroup => {
  const userId = useQueueQueryScope().owner === 'all' ? batch.userId : null;
  const query = useInfiniteQuery({ ...queueBatchItemsOptions(batch.batchId, userId, group), enabled });
  const pages = query.data?.pages;
  const items = useMemo(() => pages?.flatMap((page) => page.items) ?? NO_ITEMS, [pages]);
  const { fetchNextPage, hasNextPage, isFetching, isFetchingNextPage, isFetchNextPageError } = query;

  return {
    // Never over a refresh, which a Load more would cancel and leave page one stale.
    fetchNextPage: () => {
      if (hasNextPage && !isFetching) {
        void fetchNextPage({ cancelRefetch: false });
      }
    },
    hasNextPage: hasNextPage && !isFetchNextPageError,
    isFetching,
    isFetchingNextPage,
    isPending: enabled && query.isPending,
    items,
  };
};

export const findLoadedBatchItem = (queryClient: QueryClient, batchId: string, itemId: number): QueueBatchItem | null =>
  queryClient
    .getQueriesData<InfiniteData<QueueBatchItemPage>>({ queryKey: queueBatchKeys.batchItemsOf(batchId) })
    .flatMap(([, data]) => data?.pages ?? [])
    .flatMap((page) => page.items)
    .find((item) => item.id === itemId) ?? null;
