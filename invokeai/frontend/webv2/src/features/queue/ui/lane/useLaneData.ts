import type {
  QueueBatchPage,
  QueueBatchSummary,
  QueueHistoryFilter,
  QueueLaneScope,
  QueueLaneSection,
  QueueStickyNow,
} from '@features/queue/core/lane';
import type { QueueQueryScope } from '@features/queue/core/types';

import { getQueueBatchIdentity, resolveStickyNow } from '@features/queue/core/lane';
import { getQueueOpenCounts } from '@features/queue/core/queueActivity';
import { queueBatchKeys, queueBatchSectionOptions } from '@features/queue/data/batchQueries';
import { isUtilityQueueItemOrigin } from '@features/queue/data/events';
import { queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { queueStatusOptions } from '@features/queue/data/queries';
import { useQueueStatusData } from '@features/queue/ui/queueDataStore';
import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import {
  hashKey,
  useInfiniteQuery,
  useQuery,
  useQueryClient,
  type InfiniteData,
  type QueryClient,
  type QueryKey,
} from '@tanstack/react-query';
import { useMemo, useSyncExternalStore } from 'react';

import type { LaneSectionData } from './laneRows';

export interface LaneSection {
  data: LaneSectionData;
  fetchNextPage: () => void;
  /** Any read of the section, a refresh included; Load more waits for it, so render its trigger only when false. */
  isFetching: boolean;
  isFetchingNextPage: boolean;
  isNextPageError: boolean;
  refetch: () => Promise<unknown>;
  totals: QueueBatchPage['totals'] | null;
}

const NO_BATCHES: LaneSectionData['batches'] = [];

type StickyNowSnapshot = QueueStickyNow & { expiresAt: number | null };

const loadedBatches = (client: QueryClient, key: QueryKey): QueueBatchSummary[] =>
  (client.getQueryData<InfiniteData<QueueBatchPage>>(key)?.pages ?? []).flatMap((page) => page.items);

const sameBatches = (left: readonly QueueBatchSummary[], right: readonly QueueBatchSummary[]) =>
  left.length === right.length && left.every((batch, index) => batch === right[index]);

/** One per scope and client, so the lane's rows and its Now ids always agree. Holds only while watched. */
const createStickyNowStore = (client: QueryClient, scope: QueueLaneScope) => {
  const nowKey = queueBatchKeys.section('now', scope);
  const nextKey = queueBatchKeys.section('next', scope);
  // Every History read of the scope, filtered or not: whichever the lane shows is the one kept current.
  const historyPrefix = queueBatchKeys.section('history', scope).slice(0, 5);
  const isWatched = (queryKey: QueryKey) =>
    hashKey(queryKey) === hashKey(nowKey) ||
    hashKey(queryKey) === hashKey(nextKey) ||
    (queryKey.length === historyPrefix.length + 1 && historyPrefix.every((part, index) => part === queryKey[index]));
  const listeners = new Set<() => void>();
  let snapshot: StickyNowSnapshot | null = null;
  let stop: (() => void) | null = null;

  const resolve = (previous: StickyNowSnapshot | null): boolean => {
    const history = new Set(
      client
        .getQueriesData<InfiniteData<QueueBatchPage>>({ queryKey: historyPrefix })
        .flatMap(([, data]) => data?.pages.flatMap((page) => page.items.map(getQueueBatchIdentity)) ?? [])
    );
    const next = resolveStickyNow(
      previous,
      { history, next: loadedBatches(client, nextKey), now: loadedBatches(client, nowKey) },
      Date.now()
    );

    if (snapshot && sameBatches(snapshot.batches, next.batches) && snapshot.expiresAt === next.expiresAt) {
      return false;
    }

    snapshot = next;
    return true;
  };

  const notify = () => {
    for (const listener of listeners) {
      listener();
    }
  };

  const start = () => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const update = () => {
      clearTimeout(timer);
      const changed = resolve(snapshot);
      const expiresAt = snapshot?.expiresAt ?? null;

      if (expiresAt !== null) {
        timer = setTimeout(update, Math.max(0, expiresAt - Date.now()));
      }
      if (changed) {
        notify();
      }
    };
    const unsubscribe = client.getQueryCache().subscribe((event) => {
      if (event.type === 'updated' && isWatched(event.query.queryKey)) {
        update();
      }
    });

    update();
    return () => {
      unsubscribe();
      clearTimeout(timer);
    };
  };

  const store = {
    /** The account changed: nothing the old one ran may show. */
    clear: () => {
      snapshot = null;
      notify();
    },
    getSnapshot: (): StickyNowSnapshot => {
      // Unwatched, nothing is held: the server's Now as the cache has it.
      if (!snapshot || !stop) {
        resolve(null);
      }

      return snapshot!;
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      watchedStickyNowStores.add(store);
      stop ??= start();

      return () => {
        listeners.delete(listener);

        if (listeners.size === 0) {
          stop?.();
          stop = null;
          snapshot = null;
          watchedStickyNowStores.delete(store);
        }
      };
    },
  };

  return store;
};

type StickyNowStore = ReturnType<typeof createStickyNowStore>;

let stickyNowStores: WeakMap<QueryClient, Map<string, StickyNowStore>> | undefined;
const watchedStickyNowStores = new Set<{ clear: () => void }>();
let accountResource: (() => void) | undefined;

export const getStickyNowStore = (client: QueryClient, scope: QueueLaneScope): StickyNowStore => {
  stickyNowStores ??= new WeakMap();
  accountResource ??= registerAccountOwnedResource({
    clear: () => {
      for (const store of watchedStickyNowStores) {
        store.clear();
      }
    },
    name: 'queue-sticky-now',
  });

  const byScope = stickyNowStores.get(client) ?? new Map<string, StickyNowStore>();
  const key = hashKey(queueBatchKeys.section('now', scope));
  const store = byScope.get(key) ?? createStickyNowStore(client, scope);

  stickyNowStores.set(client, byScope);
  byScope.set(key, store);
  return store;
};

const useStickyNow = (scope: QueueLaneScope): StickyNowSnapshot => {
  const client = useQueryClient();
  const store = useMemo(() => getStickyNowStore(client, scope), [client, scope]);

  return useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
};

const NO_STICKY_NOW = { getSnapshot: () => null, subscribe: () => () => undefined };

/**
 * One lane section's pages. Now's batches include the ones sticky Now holds. A section the view does not show passes
 * `enabled: false` and is neither read nor refreshed; its header counts come from the status read.
 */
export const useLaneSection = (
  section: QueueLaneSection,
  scope: QueueLaneScope,
  status: QueueHistoryFilter | null = null,
  { enabled = true }: { enabled?: boolean } = {}
): LaneSection => {
  const client = useQueryClient();
  const query = useInfiniteQuery({ ...queueBatchSectionOptions(section, scope, status), enabled });
  const stickyStore = useMemo(
    () => (section === 'now' ? getStickyNowStore(client, scope) : NO_STICKY_NOW),
    [client, scope, section]
  );
  const sticky = useSyncExternalStore(stickyStore.subscribe, stickyStore.getSnapshot, stickyStore.getSnapshot);
  const pages = query.data?.pages;
  const loaded = useMemo(() => pages?.flatMap((page) => page.items) ?? NO_BATCHES, [pages]);
  const batches = sticky?.batches ?? loaded;
  const { fetchNextPage, hasNextPage, isFetching, isFetchingNextPage, isFetchNextPageError, refetch } = query;

  return {
    data: {
      batches,
      hasNextPage: hasNextPage && !isFetchNextPageError,
      pageCount: pages?.length ?? 0,
      status: query.isPending ? 'pending' : query.isError && batches.length === 0 ? 'error' : 'success',
    },
    // A Load more must never cancel a refresh: page one would stay stale under the loaded pages.
    fetchNextPage: () => {
      if (!isFetching) {
        void fetchNextPage({ cancelRefetch: false });
      }
    },
    isFetching,
    isFetchingNextPage,
    isNextPageError: isFetchNextPageError,
    refetch,
    totals: pages?.[0]?.totals ?? null,
  };
};

/** Now's batches by `getQueueBatchIdentity`. */
export const useStickyNowIds = (scope: QueueLaneScope): readonly string[] => {
  const { batches } = useStickyNow(scope);

  return useMemo(() => batches.map(getQueueBatchIdentity), [batches]);
};

/**
 * How many of the viewer's failed batches Retry all failed reaches; utility jobs are never retried. A project's origins
 * never carry the utility prefix, so its failed total is exact; elsewhere the failed batches are counted when one page
 * holds them all, else the count is unknown (null).
 */
export const countRetryableFailed = (
  pages: readonly QueueBatchPage[] | undefined,
  { hasNextPage, isProject }: { hasNextPage: boolean; isProject: boolean }
): number | null => {
  if (!pages) {
    return null;
  }

  return isProject
    ? (pages[0]?.totals.failed ?? null)
    : hasNextPage
      ? null
      : pages.flatMap((page) => page.items).filter((batch) => !isUtilityQueueItemOrigin(batch.origin)).length;
};

export const useRetryableFailedCount = (scope: QueueLaneScope): number | null => {
  const isProject = scope.originPrefix !== undefined;
  const ownScope = useMemo<QueueLaneScope>(
    () => ({ originPrefix: scope.originPrefix, owner: 'me' }),
    [scope.originPrefix]
  );
  const query = useInfiniteQuery(queueBatchSectionOptions('history', ownScope, isProject ? null : 'failed'));

  return countRetryableFailed(query.data?.pages, { hasNextPage: query.hasNextPage, isProject });
};

const WHOLE_QUEUE: QueueQueryScope = {};

/** From the status read, so a collapsed section's header still counts. */
export const useLaneQueuedCounts = (
  scope: QueueLaneScope,
  multiuser: boolean
): { others: number; queued: number | null; running: number | null } => {
  const scoped = useQueueStatusData()?.queue;
  const whole = useQuery({
    ...queueStatusOptions(queueBackend, WHOLE_QUEUE),
    enabled: multiuser && scope.owner === 'me',
  }).data?.queue;

  return {
    others:
      multiuser && scope.owner === 'me' && whole
        ? Math.max(0, whole.pending - getQueueOpenCounts(whole, 'me').queued)
        : 0,
    queued: scoped ? getQueueOpenCounts(scoped, scope.owner).queued : null,
    running: scoped ? getQueueOpenCounts(scoped, scope.owner).running : null,
  };
};
