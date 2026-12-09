import type {
  QueueBatchItemGroup,
  QueueBatchItemPage,
  QueueBatchPage,
  QueueBatchSummary,
  QueueHistoryFilter,
  QueueLaneScope,
  QueueLaneSection,
} from '@features/queue/core/lane';

import { getQueueBatchIdentity } from '@features/queue/core/lane';
import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import {
  infiniteQueryOptions,
  type InfiniteData,
  type Query,
  type QueryClient,
  type QueryKey,
} from '@tanstack/react-query';

import { readQueueBatchItems, readQueueBatches } from './batchApi';
import { queueKeys } from './queries';

export const QUEUE_BATCH_PAGE_SIZE = 30;
export const QUEUE_BATCH_ITEM_PAGE_SIZE = 50;

export const queueBatchKeys = {
  /** `userId` names the owner only in the Everyone scope, where one legacy batch id can belong to two accounts. */
  batchItems: (batchId: string, userId: string | null, group: QueueBatchItemGroup) =>
    [...queueBatchKeys.batchItemsOf(batchId), userId, group] as const,
  /** Every owner's and group's item reads of a batch id. */
  batchItemsOf: (batchId: string) => [...queueKeys.all, 'batch-items', batchId] as const,
  section: (section: QueueLaneSection, scope: QueueLaneScope, status: QueueHistoryFilter | null = null) =>
    [
      ...queueKeys.all,
      'batches',
      section,
      scope.owner,
      scope.originPrefix ?? null,
      section === 'history' ? status : null,
    ] as const,
};

type SectionKey = ReturnType<typeof queueBatchKeys.section>;
type SectionData = InfiniteData<QueueBatchPage, string | null>;

export const isQueueSectionKey = (queryKey: QueryKey): queryKey is SectionKey =>
  queryKey[0] === queueKeys.all[0] && queryKey[1] === 'batches';

export const queueBatchSectionOptions = (
  section: QueueLaneSection,
  scope: QueueLaneScope,
  status: QueueHistoryFilter | null = null
) => {
  const owner = captureAccountScope();
  const queryKey = queueBatchKeys.section(section, scope, status);

  return infiniteQueryOptions({
    getNextPageParam: (lastPage: QueueBatchPage) => lastPage.nextCursor ?? undefined,
    initialPageParam: null as string | null,
    // Only a History filter change keeps the shown rows while its read loads; another section or scope never does.
    placeholderData: (previous, previousQuery) =>
      previousQuery && previousQuery.queryKey.slice(0, 5).every((part, index) => part === queryKey[index])
        ? previous
        : undefined,
    queryFn: async ({ pageParam, signal }): Promise<QueueBatchPage> => {
      const page = await readQueueBatches(
        { cursor: pageParam, limit: QUEUE_BATCH_PAGE_SIZE, scope, section, status: status ?? undefined },
        AbortSignal.any([signal, owner.signal])
      );

      assertAccountScopeCurrent(owner);

      return page;
    },
    queryKey,
    staleTime: 5_000,
  });
};

export const queueBatchItemsOptions = (batchId: string, userId: string | null, group: QueueBatchItemGroup) => {
  const owner = captureAccountScope();

  return infiniteQueryOptions({
    getNextPageParam: (lastPage: QueueBatchItemPage) => lastPage.nextCursor ?? undefined,
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam, signal }): Promise<QueueBatchItemPage> => {
      const page = await readQueueBatchItems(
        batchId,
        { cursor: pageParam, group, limit: QUEUE_BATCH_ITEM_PAGE_SIZE, userId },
        AbortSignal.any([signal, owner.signal])
      );

      assertAccountScopeCurrent(owner);

      return page;
    },
    queryKey: queueBatchKeys.batchItems(batchId, userId, group),
    staleTime: 5_000,
  });
};

/**
 * A fresh first History page over the loaded ones. Sound only for History: a row below its first page leaves it only
 * through a retry, delete, clear or prune, and those reset it instead. Rows pushed down from the first page keep their
 * place among the loaded ones; without a batch both reads share, only the first page stays.
 */
export const mergeFirstBatchPage = (data: SectionData, first: QueueBatchPage): SectionData => {
  const reset: SectionData = { pageParams: [null], pages: [first] };

  if (data.pages.length <= 1 || first.nextCursor === null) {
    return reset;
  }

  const loadedIds = data.pages.flatMap((page) => page.items.map(getQueueBatchIdentity));
  const firstIds = new Set(first.items.map(getQueueBatchIdentity));
  const anchor = Math.max(...first.items.map((batch) => loadedIds.indexOf(getQueueBatchIdentity(batch))));

  if (!(anchor >= 0)) {
    return reset;
  }

  const merged: SectionData = { pageParams: [null], pages: [first] };
  let offset = 0;

  data.pages.forEach((page, index) => {
    const start = offset;
    const items = page.items.filter((batch, at) => start + at > anchor && !firstIds.has(getQueueBatchIdentity(batch)));

    offset += page.items.length;

    // The last page keeps its cursor even when emptied, so Load more continues where it left off.
    if (items.length > 0 || index === data.pages.length - 1) {
      merged.pages.push({ ...page, items });
      merged.pageParams.push(data.pageParams[index] ?? null);
    }
  });

  return merged;
};

export const isHistorySectionQuery = (query: Query): boolean =>
  isQueueSectionKey(query.queryKey) && query.queryKey[2] === 'history';

/**
 * Reads History's first page and merges it in, unless the query fetched anything meanwhile (a Load more included),
 * whose pages the merge would overwrite or lose: then it writes nothing and resolves false.
 */
export const refreshFirstHistoryPage = async (client: QueryClient, query: Query): Promise<boolean> => {
  const [, , , ownerScope, originPrefix, status] = query.queryKey as SectionKey;
  const before = query.state.dataUpdatedAt;
  const owner = captureAccountScope();
  const first = await readQueueBatches(
    {
      cursor: null,
      limit: QUEUE_BATCH_PAGE_SIZE,
      scope: { originPrefix: originPrefix ?? undefined, owner: ownerScope },
      section: 'history',
      status: status ?? undefined,
    },
    owner.signal
  );
  const data = query.state.data as SectionData | undefined;

  assertAccountScopeCurrent(owner);

  if (!data || query.state.fetchStatus !== 'idle' || query.state.dataUpdatedAt !== before) {
    return false;
  }

  client.setQueryData<SectionData>(query.queryKey, mergeFirstBatchPage(data, first));
  return true;
};

/** Data a reader may act on: its query is observed, read successfully, and no refresh is due. */
export const readCurrentQueryData = <T>(
  client: QueryClient,
  queryKey: QueryKey,
  isRefreshDue: (queryHash: string) => boolean
): T | undefined => {
  const query = client.getQueryCache().find<T>({ exact: true, queryKey });

  return query?.isActive() && query.state.status === 'success' && !query.state.isInvalidated
    ? isRefreshDue(query.queryHash)
      ? undefined
      : query.state.data
    : undefined;
};

/**
 * For a search: the lane's loaded pages of each section while current, else one read per section per source.
 */
export const createQueueBatchSearchSource = (client: QueryClient, scope: QueueLaneScope) => {
  const reads = new Map<QueueLaneSection, Promise<QueueBatchSummary[]>>();
  const loadSection = (section: QueueLaneSection): Promise<QueueBatchSummary[]> | QueueBatchSummary[] => {
    const options = queueBatchSectionOptions(section, scope);
    const cached = client.getQueryCache().find<SectionData>({ exact: true, queryKey: options.queryKey })?.state;

    // A read an event invalidated while the lane was closed may show stale statuses.
    if (cached?.data && cached.status === 'success' && !cached.isInvalidated) {
      return cached.data.pages.flatMap((page) => page.items);
    }

    let read = reads.get(section);

    if (!read) {
      read = client.fetchInfiniteQuery(options).then((data) => data.pages.flatMap((page) => page.items));
      void read.catch(() => reads.delete(section));
      reads.set(section, read);
    }

    return read;
  };

  return async (): Promise<{ batch: QueueBatchSummary; section: QueueLaneSection }[]> =>
    (
      await Promise.all(
        (['now', 'next', 'history'] as const).map(async (section) =>
          (await loadSection(section)).map((batch) => ({ batch, section }))
        )
      )
    ).flat();
};
