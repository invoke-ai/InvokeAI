import type { QueueBatchPage, QueueLaneSection } from '@features/queue/core/lane';
import type { QueueItemDetailReadModel, QueueItemStatus } from '@features/queue/core/types';
import type { InfiniteData, Query, QueryClient } from '@tanstack/react-query';

import { QUEUE_BATCH_READ_TIMEOUT_MS } from './batchApi';
import { isHistorySectionQuery, isQueueSectionKey, refreshFirstHistoryPage } from './batchQueries';
import { isTerminalBackendStatus } from './events';
import { queueKeys } from './queries';

/** What a queue event can have changed, in terms of the reads that show it. */
export type QueueRefreshEvent =
  /** `batchOpen`: the batch still has pending, running or waiting rows after the change. */
  | { batchId: string; batchOpen: boolean; itemId: number; kind: 'item'; status: QueueItemStatus }
  | { kind: 'bulk' | 'enqueued' | 'order' | 'processor' };

type SectionMode = 'merge' | 'reset';

interface RefreshGroup {
  id: string;
  matches(query: Query): boolean;
  /** How a History read with more than one page loaded refreshes: its first page merged in, or reset to it. */
  mode: SectionMode;
}

const isQueueRead = (query: Query, kind: string): boolean =>
  query.queryKey[0] === queueKeys.all[0] && query.queryKey[1] === kind;

const STATUS: RefreshGroup = { id: 'status', matches: (query) => isQueueRead(query, 'status'), mode: 'merge' };

const section = (name: QueueLaneSection, mode: SectionMode = 'reset'): RefreshGroup => ({
  id: `section:${name}`,
  matches: (query) => isQueueSectionKey(query.queryKey) && query.queryKey[2] === name,
  mode,
});

const NOW = section('now');
const NEXT = section('next');

const batchItems = (batchId: string | null): RefreshGroup => ({
  id: `items:${batchId ?? '*'}`,
  matches: (query) => isQueueRead(query, 'batch-items') && (batchId === null || query.queryKey[2] === batchId),
  mode: 'reset',
});

/** Only a detail that was read: one the server answered 404 for waits for its viewer to retry. */
const itemDetail = (itemId: number): RefreshGroup => ({
  id: `detail:${itemId}`,
  matches: (query) =>
    isQueueRead(query, 'item-detail') && query.queryKey[2] === itemId && query.state.data !== undefined,
  mode: 'merge',
});

const OPEN_DETAILS: RefreshGroup = {
  id: 'detail:open',
  matches: (query) => {
    const status = (query.state.data as QueueItemDetailReadModel | undefined)?.status;

    return isQueueRead(query, 'item-detail') && status !== undefined && !isTerminalBackendStatus(status);
  },
  mode: 'merge',
};

/** After a change that can reach anywhere: a reconnect, an account's own action, a bulk cancel, clear or retry. */
const EVERYTHING: readonly RefreshGroup[] = [
  STATUS,
  NOW,
  NEXT,
  section('history', 'reset'),
  batchItems(null),
  OPEN_DETAILS,
];

/**
 * The reads an event can have changed. Progress changes none; model-cache and invocation-cache reads have their own
 * triggers. `isLoaded` says whether a section read in the cache holds the batch.
 */
export const planQueueRefresh = (
  event: QueueRefreshEvent,
  isLoaded: (section: QueueLaneSection, batchId: string) => boolean
): readonly RefreshGroup[] => {
  switch (event.kind) {
    case 'item': {
      const groups = [STATUS, NOW, batchItems(event.batchId), itemDetail(event.itemId)];

      if (isTerminalBackendStatus(event.status)) {
        if (!event.batchOpen) {
          groups.push(section('history', 'merge'));
        }
        // An open batch returns to Up next when nothing of it starts next, as when the queue pauses.
        if (event.batchOpen || isLoaded('next', event.batchId)) {
          groups.push(NEXT);
        }
      } else if (event.status === 'pending' || !isLoaded('now', event.batchId)) {
        // A first item starting moves its batch out of Up next.
        groups.push(NEXT);
      }

      return groups;
    }
    case 'enqueued':
      return [STATUS, NEXT, NOW];
    case 'order':
      return [NEXT];
    case 'processor':
      // Pausing changes Now, and a pause-after mark shows on an Up next batch.
      return [STATUS, NOW, NEXT];
    case 'bulk':
      return EVERYTHING;
  }
};

export interface QueueRefresher {
  /** Throttled per group of reads; resolves once a refresh that covers the event has landed. */
  refresh(event: QueueRefreshEvent): Promise<void>;
  /** At once: after the viewer's own action, a reconnect, or the runtime starting. */
  refreshAll(): Promise<void>;
  /** A refresh that covers this read is scheduled or running, so its data may predate the latest event. */
  isRefreshDue(queryHash: string): boolean;
}

interface GroupState {
  group: RefreshGroup;
  lastRunAt: number;
  mode: SectionMode;
  queue: Promise<void>;
  running: number;
  timer: ReturnType<typeof setTimeout> | null;
  waiters: (() => void)[];
}

const noop = () => undefined;

/**
 * A paged read with up to this many pages refetches them all, so a reader scrolled into them keeps their rows; above
 * it, it drops to its first page and the rest reload on scroll, so one refresh never costs more than this many reads.
 */
const QUEUE_REFETCH_PAGE_LIMIT = 3;

/**
 * One refresh per group of reads at a time, at most one per `throttleMs` after the first, which waits `leadMs` to gather
 * a burst. A group never refetches over an in-flight read of its own (a Load more included): it waits for that read
 * and then runs once.
 */
export const createQueueRefresher = (
  client: QueryClient,
  {
    idleLimitMs = QUEUE_BATCH_READ_TIMEOUT_MS,
    leadMs = 50,
    throttleMs = 750,
  }: { idleLimitMs?: number; leadMs?: number; throttleMs?: number } = {}
): QueueRefresher & { readonly groupCount: number } => {
  const cache = client.getQueryCache();
  const states = new Map<string, GroupState>();

  const isFetching = (matches: RefreshGroup['matches']): boolean =>
    cache.findAll({ predicate: matches }).some((query) => query.state.fetchStatus === 'fetching');

  /** Reads carry their own deadline; this one only keeps a read without one from holding the group for good. */
  const whenIdle = (matches: RefreshGroup['matches']): Promise<void> =>
    new Promise((resolve) => {
      if (!isFetching(matches)) {
        resolve();
        return;
      }

      const done = () => {
        clearTimeout(limit);
        unsubscribe();
        resolve();
      };
      const limit = setTimeout(done, idleLimitMs);
      const unsubscribe = cache.subscribe(() => {
        if (!isFetching(matches)) {
          done();
        }
      });
    });

  /** Refetched through the query, in order, so cursors stay right and no row that left survives. */
  const reset = async (queries: readonly Query[]): Promise<void> => {
    if (queries.length === 0) {
      return;
    }

    for (const query of queries) {
      const data = query.state.data as InfiniteData<unknown> | undefined;

      if (Array.isArray(data?.pages) && data.pages.length > QUEUE_REFETCH_PAGE_LIMIT) {
        client.setQueryData(query.queryKey, { pageParams: data.pageParams.slice(0, 1), pages: data.pages.slice(0, 1) });
      }
    }

    await client.invalidateQueries({ predicate: (query) => queries.includes(query) }, { cancelRefetch: false });
  };

  const canMergeFirstPage = (query: Query): boolean =>
    isHistorySectionQuery(query) &&
    query.isActive() &&
    ((query.state.data as InfiniteData<QueueBatchPage> | undefined)?.pages.length ?? 0) > 1;

  /** Runs while the group's reads are idle, so trimming and refetching start before any Load more can. */
  const run = async ({ matches }: RefreshGroup, mode: SectionMode): Promise<void> => {
    const queries = cache.findAll({ predicate: matches });
    const merged = mode === 'merge' ? queries.filter(canMergeFirstPage) : [];

    await Promise.all([
      reset(queries.filter((query) => !merged.includes(query))),
      ...merged.map(async (query) => {
        if (!(await refreshFirstHistoryPage(client, query).catch(() => true))) {
          await whenIdle((candidate) => candidate === query);
          await reset([query]);
        }
      }),
    ]);
  };

  const fire = (state: GroupState): void => {
    const { group, mode } = state;
    const waiters = state.waiters.splice(0);

    state.mode = 'merge';
    state.running += 1;
    state.queue = state.queue
      .then(async () => {
        await whenIdle(group.matches);
        state.lastRunAt = Date.now();
        await run(group, mode);
      })
      .catch(noop)
      .finally(() => {
        state.running -= 1;
        for (const resolve of waiters) {
          resolve();
        }
      });
  };

  /** A group with nothing scheduled or running, and past its throttle, holds nothing worth keeping. */
  const forgetSettled = (now: number): void => {
    for (const [id, state] of states) {
      if (state.timer === null && state.running === 0 && now - state.lastRunAt >= throttleMs) {
        states.delete(id);
      }
    }
  };

  const schedule = (group: RefreshGroup, immediate: boolean): Promise<void> => {
    forgetSettled(Date.now());

    const state = states.get(group.id) ?? {
      group,
      lastRunAt: Number.NEGATIVE_INFINITY,
      mode: 'merge',
      queue: Promise.resolve(),
      running: 0,
      timer: null,
      waiters: [],
    };
    const done = new Promise<void>((resolve) => {
      state.waiters.push(resolve);
    });

    states.set(group.id, state);
    state.group = group;
    state.mode = state.mode === 'reset' || group.mode === 'reset' ? 'reset' : 'merge';

    if (immediate) {
      if (state.timer !== null) {
        clearTimeout(state.timer);
        state.timer = null;
      }
      fire(state);
    } else if (state.timer === null) {
      state.timer = setTimeout(
        () => {
          state.timer = null;
          fire(state);
        },
        Math.max(leadMs, state.lastRunAt + throttleMs - Date.now())
      );
    }

    return done;
  };

  const isLoaded = (name: QueueLaneSection, batchId: string): boolean =>
    cache
      .findAll({ predicate: (query) => isQueueSectionKey(query.queryKey) && query.queryKey[2] === name })
      .some((query) =>
        (query.state.data as InfiniteData<QueueBatchPage> | undefined)?.pages.some((page) =>
          page.items.some((batch) => batch.batchId === batchId)
        )
      );

  return {
    get groupCount() {
      return states.size;
    },
    isRefreshDue: (queryHash) => {
      const query = cache.get(queryHash);

      return (
        query !== undefined &&
        [...states.values()].some((state) => (state.timer !== null || state.running > 0) && state.group.matches(query))
      );
    },
    refresh: async (event) => {
      await Promise.all(planQueueRefresh(event, isLoaded).map((group) => schedule(group, false)));
    },
    refreshAll: async () => {
      await Promise.all(EVERYTHING.map((group) => schedule(group, true)));
    },
  };
};

let refreshers: WeakMap<QueryClient, QueueRefresher> | undefined;

/** The one refresher of a client, shared by the realtime runtime and every command that refreshes after itself. */
export const getQueueRefresher = (client: QueryClient): QueueRefresher => {
  refreshers ??= new WeakMap();

  let refresher = refreshers.get(client);

  if (!refresher) {
    refresher = createQueueRefresher(client);
    refreshers.set(client, refresher);
  }

  return refresher;
};
