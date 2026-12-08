import type { QueueCounts, QueueItemReadModel, QueueItemStatus, QueueReadModel } from './types';

import { compareQueuedItems, QUEUE_STATUS_COUNT_KEYS } from './types';

/** Status filters for the queue list, in tab order. */
export type QueueFilterId = 'all' | 'active' | 'completed' | 'failed' | 'canceled';

export const QUEUE_FILTERS: { id: QueueFilterId; labelKey: string }[] = [
  { id: 'all', labelKey: 'common.all' },
  { id: 'active', labelKey: 'common.active' },
  { id: 'completed', labelKey: 'common.done' },
  { id: 'failed', labelKey: 'common.failed' },
  { id: 'canceled', labelKey: 'common.canceled' },
];

/** Rows a tab adds each time its list reaches the end. */
export const QUEUE_TAB_PAGE = 50;

/** The one definition of which tab holds a status: a tab's count and its rows both read it. */
const STATUS_FILTERS = {
  canceled: 'canceled',
  completed: 'completed',
  failed: 'failed',
  in_progress: 'active',
  pending: 'active',
  waiting: 'active',
} satisfies Record<QueueItemStatus, Exclude<QueueFilterId, 'all'>>;

export const matchesFilter = (status: QueueItemStatus, filter: QueueFilterId): boolean =>
  filter === 'all' || STATUS_FILTERS[status] === filter;

export const isOpenQueueStatus = (status: QueueItemStatus): boolean => STATUS_FILTERS[status] === 'active';

/** This tab's runs the backend has not accepted yet list where pending items do. */
export const listsLocalRuns = (filter: QueueFilterId): boolean => matchesFilter('pending', filter);

/** The scope's whole count for a tab, everyone's items alike, from its status counts. */
export const getFilterCount = (counts: QueueCounts, filter: QueueFilterId, localRuns: number): number => {
  let count = listsLocalRuns(filter) ? localRuns : 0;

  for (const [status, key] of Object.entries(QUEUE_STATUS_COUNT_KEYS)) {
    if (matchesFilter(status as QueueItemStatus, filter)) {
      count += counts[key];
    }
  }

  return count;
};

/** Running items of every batch, then the unfinished items of the current (or next) item's batch, by id. */
export const getCurrentBatchItems = ({
  current,
  items,
  next,
}: Pick<QueueReadModel, 'current' | 'items' | 'next'>): QueueItemReadModel[] => {
  const batchId = current?.batchId ?? next?.batchId ?? null;
  const itemsById = new Map<number, QueueItemReadModel>();

  for (const item of [current, next, ...items]) {
    if (!item || !isOpenQueueStatus(item.status)) {
      continue;
    }

    if (item.status === 'in_progress' || (batchId !== null && item.batchId === batchId)) {
      itemsById.set(item.id, item);
    }
  }

  return [...itemsById.values()].sort(
    (left, right) =>
      Number(right.status === 'in_progress') - Number(left.status === 'in_progress') || left.id - right.id
  );
};

/** Every item the widget knows in a scope: `items` newest first, `complete` once they are all of the scope's. */
export interface QueueListing extends Pick<QueueReadModel, 'current' | 'items' | 'next'> {
  complete: boolean;
  counts: QueueCounts;
}

export interface QueueTabRows {
  currentBatch: QueueItemReadModel[];
  /** The whole current batch's rows in the tab, shown or not. */
  currentBatchCount: number;
  /** The tab's other rows: Active's in run order, the others newest first. */
  rest: QueueItemReadModel[];
  /** What `rest` holds once the tab is fully loaded, from the tab's count. */
  restCount: number;
  /** The tab counts or knows of more rows than it shows: reaching the end of its list loads them. */
  hasMore: boolean;
}

/** Each tab's rows in order: its current-batch rows, then the rest. */
export const getQueueTabSequence = (
  listing: Pick<QueueListing, 'current' | 'items' | 'next'>,
  filter: QueueFilterId
): { currentBatch: QueueItemReadModel[]; rest: QueueItemReadModel[] } => {
  const batch = getCurrentBatchItems(listing);
  const inBatch = new Set(batch.map((item) => item.id));
  const rest = listing.items.filter((item) => !inBatch.has(item.id) && matchesFilter(item.status, filter));
  const nextId = listing.next?.id;

  return {
    currentBatch: batch.filter((item) => matchesFilter(item.status, filter)),
    // The server's next item leads: its run order (round robin, priorities) is the server's to say. Summaries carry no
    // priority, so past it this is oldest first except among items read in full.
    rest:
      filter === 'active'
        ? rest.sort(
            (left, right) => Number(right.id === nextId) - Number(left.id === nextId) || compareQueuedItems(left, right)
          )
        : rest,
  };
};

/** The first `shown` rows of a tab, across its sections. */
export const getQueueTabRows = (
  listing: QueueListing,
  filter: QueueFilterId,
  shown: number,
  localRuns: number
): QueueTabRows => {
  const { currentBatch, rest } = getQueueTabSequence(listing, filter);
  const known = currentBatch.length + rest.length;
  const count = getFilterCount(listing.counts, filter, localRuns) - (listsLocalRuns(filter) ? localRuns : 0);

  return {
    currentBatch: currentBatch.slice(0, shown),
    currentBatchCount: currentBatch.length,
    hasMore: shown < known || (!listing.complete && known < count),
    rest: rest.slice(0, Math.max(0, shown - currentBatch.length)),
    restCount: Math.max(rest.length, count - currentBatch.length),
  };
};
