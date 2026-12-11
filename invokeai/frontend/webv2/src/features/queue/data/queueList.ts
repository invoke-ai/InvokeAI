import type { QueueFilterId, QueueListing } from '@features/queue/core/queueTabs';
import type { QueueBackendPort, QueueItemReadModel, QueueQueryScope, QueueReadModel } from '@features/queue/core/types';
import type { QueryClient } from '@tanstack/react-query';

import { getFilterCount, getQueueTabSequence, isOpenQueueStatus, QUEUE_TAB_PAGE } from '@features/queue/core/queueTabs';
import { isTerminalBackendStatus } from '@features/queue/data/events';
import {
  QUEUE_RECENT_WINDOW,
  queueKeys,
  readWithoutDeletedResults,
  withoutDeletedItemResults,
  type queueReadModelOptions,
} from '@features/queue/data/queries';
import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { queryOptions } from '@tanstack/react-query';

/** The server's cap on a limited `item_ids` read; past it, a read returns every id. */
const LIMITED_ID_READ_MAX = 1000;
/** Ids one step of finding open work, or of loading a tab, covers at most. */
const SUMMARY_STEP = 1000;
/** Newest ids a refresh reads to find what arrived; covered ids are never read again unless items were deleted. */
const HEAD_READ = 100;
/** How often unfinished items outside the read model are summarized when nothing says they changed. */
const RECONCILE_MS = 30_000;
/** Reads one fetch of the list makes at most while the read model or a request keeps moving on. */
const MAX_PASSES = 3;

type QueueListBackend = Pick<QueueBackendPort, 'readItemIds' | 'readItemsById' | 'readItemSummaries'>;

/**
 * What the Queue widget lists beyond the read model: the scope's ids newest first as far as `covered`, with an item for
 * each outside the read model (a summary, or for the rows a visited tab shows, a full read). Kept only while the widget
 * is open.
 */
export interface QueueListExtension {
  /** Newest-first ids of the scope, as far as read. */
  ids: number[];
  /** How many leading `ids` the list holds items for. */
  covered: number;
  /** `ids` holds every id of the scope. */
  exhaustive: boolean;
  /** Items of covered ids outside the read model. */
  items: Record<number, QueueItemReadModel>;
  /** The scope's total and finished counts when `ids` were read: either dropping means items were deleted. */
  total: number;
  finished: number;
  /** When the unfinished `items` were last summarized. */
  reconciledAt: number;
  /** Rows each visited tab shows, each read in full when shown. */
  shown: Partial<Record<QueueFilterId, number>>;
  /** Rows and coverage asked for since, which the next read applies. */
  wantShown: Partial<Record<QueueFilterId, number>>;
  wantCovered: number;
}

const baseItemsOf = (base: QueueReadModel): Map<number, QueueItemReadModel> =>
  new Map([...base.items, base.current, base.next].flatMap((item) => (item ? [[item.id, item] as const] : [])));

export const getQueueListing = (base: QueueReadModel, extension: QueueListExtension | undefined): QueueListing => {
  const baseItems = baseItemsOf(base);
  const covered = extension ? extension.ids.slice(0, extension.covered) : [];
  const coveredIds = new Set(covered);
  // Items newer than the covered ids arrived since the list's last read: they lead, in the read model's order.
  const newestCovered = covered[0] ?? Number.POSITIVE_INFINITY;
  const newer = base.items.filter((item) => !coveredIds.has(item.id) && item.id > newestCovered);
  const items = [...(extension ? newer : base.items)];
  const listed = new Set([...coveredIds, ...items.map((item) => item.id)]);

  for (const id of covered) {
    const item = baseItems.get(id) ?? extension?.items[id];
    if (item) {
      items.push(item);
    }
  }

  // Running items, waiting parents, and the current and next items the read model holds from before the listed ones.
  const older = [...baseItems.values()]
    .filter((item) => !listed.has(item.id))
    .sort((left, right) => right.id - left.id);

  return {
    complete: extension ? extension.exhaustive && extension.covered >= extension.ids.length : false,
    counts: base.status.queue,
    current: base.current,
    items: [...items, ...older],
    next: base.next,
  };
};

const countListed = (listing: QueueListing, status: QueueItemReadModel['status']): number =>
  listing.items.filter((item) => item.status === status).length;

/** Ids newest first, at least `wanted` of them when the scope has that many, and whether that is all of them. */
const readIds = async (backend: QueueListBackend, scope: QueueQueryScope, wanted: number, signal: AbortSignal) => {
  const limit = wanted <= LIMITED_ID_READ_MAX ? wanted : undefined;
  const { itemIds } = await backend.readItemIds('desc', scope, signal, limit);

  // A server that predates `limit` answers with every id.
  return { exhaustive: limit === undefined || itemIds.length !== limit, ids: itemIds };
};

/**
 * The scope's ids as far as the list covers: new ones from a head read in front of the ids already read (finished
 * history never changes and ids are never reused), or every id again as far as covered once items were deleted.
 */
const readCoveredIds = async (
  backend: QueueListBackend,
  scope: QueueQueryScope,
  base: QueueReadModel,
  previous: QueueListExtension | undefined,
  signal: AbortSignal
) => {
  const { canceled, completed, failed, total } = base.status.queue;
  const deleted = previous && (total < previous.total || completed + failed + canceled < previous.finished);
  const wanted = Math.max(QUEUE_RECENT_WINDOW, previous?.covered ?? 0, previous?.wantCovered ?? 0);

  if (previous && !deleted && previous.ids.length > 0) {
    const head = await readIds(backend, scope, HEAD_READ, signal);
    const boundary = head.ids.indexOf(previous.ids[0]!);

    if (head.exhaustive && boundary !== -1) {
      return { covered: Math.max(wanted, previous.covered + boundary), exhaustive: true, ids: head.ids };
    }
    if (boundary !== -1) {
      const ids = [...head.ids.slice(0, boundary), ...previous.ids];
      const covered = Math.max(wanted, previous.covered + boundary);

      return covered <= ids.length || previous.exhaustive
        ? { covered: Math.min(covered, ids.length), exhaustive: previous.exhaustive, ids }
        : { covered, ...(await readIds(backend, scope, covered, signal)) };
    }
  }

  return { covered: wanted, ...(await readIds(backend, scope, wanted, signal)) };
};

/**
 * One read of the list: its ids (see `readCoveredIds`), a summary of each covered item outside the read model that is
 * new or left the read model (unfinished ones too, when a reconciliation is due or the listed pending or waiting items
 * outnumber the counts), then more coverage while the scope's open work is not all found (up to the limited id read),
 * and full reads of the rows visited tabs show. Its items come only from these reads, never from events.
 */
export const readQueueListExtension = async (
  backend: QueueListBackend,
  scope: QueueQueryScope,
  base: QueueReadModel,
  previous: QueueListExtension | undefined,
  signal: AbortSignal,
  now = Date.now()
): Promise<QueueListExtension> => {
  const readSummaries = backend.readItemSummaries;
  const counts = base.status.queue;
  const baseIds = new Set(baseItemsOf(base).keys());
  let { covered, exhaustive, ids } = await readCoveredIds(backend, scope, base, previous, signal);
  covered = Math.min(covered, ids.length);
  const previousListing = previous ? getQueueListing(base, previous) : null;
  const reconcile =
    !previousListing ||
    now - previous!.reconciledAt >= RECONCILE_MS ||
    countListed(previousListing, 'pending') > counts.pending ||
    countListed(previousListing, 'waiting') > counts.waiting;
  const items: Record<number, QueueItemReadModel> = {};

  /** Items for `ids[from, to)` outside the read model. */
  const cover = async (from: number, to: number) => {
    const toSummarize: number[] = [];

    for (const id of ids.slice(from, to)) {
      const known = previous?.items[id];
      // A finished item is kept (a deleted result leaves it without a read); an open one between reconciliations.
      const keep = known && (isTerminalBackendStatus(known.status) || !reconcile);

      if (baseIds.has(id)) {
        continue;
      } else if (known && keep) {
        items[id] = known;
      } else {
        toSummarize.push(id);
      }
    }

    // A covered id without a summary was deleted.
    for (const summary of readSummaries && toSummarize.length > 0 ? await readSummaries(toSummarize, signal) : []) {
      const known = previous?.items[summary.id];

      items[summary.id] =
        known?.status === summary.status
          ? {
              ...known,
              completedAt: summary.completedAt,
              device: summary.device,
              hydration: known.hydration ?? 'summary',
              startedAt: summary.startedAt,
            }
          : summary;
    }
  };

  await cover(0, covered);

  // Active lists all open work: cover further while the counts say some is missing, as far as the limited id read.
  const openCount = counts.inProgress + counts.pending + counts.waiting;
  const extensionOf = (): QueueListExtension => ({
    covered,
    exhaustive,
    finished: counts.completed + counts.failed + counts.canceled,
    ids,
    items,
    reconciledAt: reconcile ? now : previous!.reconciledAt,
    shown: {},
    total: counts.total,
    wantCovered: 0,
    wantShown: {},
  });
  const countOpen = () =>
    getQueueListing(base, extensionOf()).items.filter((item) => isOpenQueueStatus(item.status)).length;

  while (
    covered < (readSummaries ? LIMITED_ID_READ_MAX : 0) &&
    !(exhaustive && covered >= ids.length) &&
    countOpen() < openCount
  ) {
    const target = Math.min(LIMITED_ID_READ_MAX, covered + SUMMARY_STEP);

    if (target > ids.length && !exhaustive) {
      ({ exhaustive, ids } = await readIds(backend, scope, target, signal));
    }

    const from = covered;
    covered = Math.min(ids.length, target);
    if (covered === from) {
      break;
    }
    await cover(from, covered);
  }

  // Rows visited tabs show are read in full, and again once a summary shows their status moved on.
  const shown = { ...(previous?.shown ?? { all: QUEUE_TAB_PAGE }) };
  for (const [filter, count] of Object.entries(previous?.wantShown ?? {}) as [QueueFilterId, number][]) {
    shown[filter] = Math.max(shown[filter] ?? 0, count);
  }

  const listing = getQueueListing(base, extensionOf());
  const toRead = new Set<number>();

  for (const [filter, count] of Object.entries(shown) as [QueueFilterId, number][]) {
    const { currentBatch, rest } = getQueueTabSequence(listing, filter);

    for (const item of [...currentBatch, ...rest].slice(0, count)) {
      if (!baseIds.has(item.id) && item.hydration !== 'full') {
        toRead.add(item.id);
      }
    }
  }

  for (const item of toRead.size > 0 ? await backend.readItemsById([...toRead], signal) : []) {
    if (items[item.id]) {
      items[item.id] = item;
    }
  }

  return { ...extensionOf(), shown };
};

export const hasPendingQueueListRequest = (extension: QueueListExtension | undefined): boolean =>
  extension !== undefined &&
  (extension.wantCovered > extension.covered ||
    Object.entries(extension.wantShown).some(
      ([filter, count]) => count > (extension.shown[filter as QueueFilterId] ?? 0)
    ));

/** `extension` with the requests `cached` holds that it has not applied yet. */
const withRequests = (
  extension: QueueListExtension | undefined,
  cached: QueueListExtension | undefined
): QueueListExtension | undefined =>
  extension && cached && cached !== extension
    ? {
        ...extension,
        wantCovered: Math.max(extension.wantCovered, cached.wantCovered),
        wantShown: { ...cached.wantShown, ...extension.wantShown },
      }
    : extension;

export const queueListOptions = (
  backend: QueueListBackend,
  scope: QueueQueryScope,
  baseOptions: ReturnType<typeof queueReadModelOptions>
) =>
  (() => {
    const owner = captureAccountScope();
    const key = queueKeys.list(scope);

    return queryOptions({
      // Dropped once the widget closes or its scope changes, and with it everything loaded past the read model.
      gcTime: 0,
      queryFn: ({ client, signal }): Promise<QueueListExtension> =>
        readWithoutDeletedResults(client, withoutDeletedItemResults, async () => {
          const requestSignal = AbortSignal.any([signal, owner.signal]);
          let extension: QueueListExtension | undefined;

          // Refreshes join a read in flight rather than restart it, so the read goes again when the read model moved on
          // or a request arrived while it ran.
          for (let pass = 1; ; pass += 1) {
            const base = await client.fetchQuery(baseOptions);
            const baseRead = client.getQueryState(baseOptions.queryKey)?.dataUpdatedAt;
            const cached = client.getQueryData<QueueListExtension>(key);

            assertAccountScopeCurrent(owner);
            requestSignal.throwIfAborted();
            extension = await readQueueListExtension(
              backend,
              scope,
              base,
              withRequests(extension, cached) ?? cached,
              requestSignal
            );
            assertAccountScopeCurrent(owner);
            requestSignal.throwIfAborted();

            const baseState = client.getQueryState(baseOptions.queryKey);
            const latest = client.getQueryData<QueueListExtension>(key);
            const moved =
              baseState?.isInvalidated === true ||
              baseState?.fetchStatus === 'fetching' ||
              baseState?.dataUpdatedAt !== baseRead;
            const asked =
              latest !== undefined &&
              (latest.wantShown !== cached?.wantShown || latest.wantCovered !== cached?.wantCovered);

            if (pass >= MAX_PASSES || !(moved || asked)) {
              // A request this read had no pass left for stays pending for the next.
              return asked ? withRequests(extension, latest)! : extension;
            }
          }
        }),
      queryKey: key,
      staleTime: 5_000,
    });
  })();

/** Applies the pending requests: reads the list, joining a read in flight, until they land or a read fails. */
const settleQueueListRequests = async (client: QueryClient, scope: QueueQueryScope): Promise<void> => {
  const key = queueKeys.list(scope);

  for (let attempt = 0; attempt < MAX_PASSES; attempt += 1) {
    await client.refetchQueries({ exact: true, queryKey: key }, { cancelRefetch: false, throwOnError: true });
    if (!hasPendingQueueListRequest(client.getQueryData<QueueListExtension>(key))) {
      return;
    }
  }
};

/**
 * Asks for a page more of `filter`'s rows, covering further ids first when the tab has shown all it knows, and reads
 * them. One page at a time: while one is pending, an explicit request reads it again (Retry after a failure). `auto`
 * (the end of the list scrolled into view) asks nothing after a read failed.
 */
export const requestQueueListPage = async (
  client: QueryClient,
  scope: QueueQueryScope,
  filter: QueueFilterId,
  auto: boolean
): Promise<void> => {
  const key = queueKeys.list(scope);
  const extension = client.getQueryData<QueueListExtension>(key);
  const base = client.getQueryData<QueueReadModel>(queueKeys.readModel(scope));

  if (auto && (hasPendingQueueListRequest(extension) || client.getQueryState(key)?.status === 'error')) {
    return;
  }
  if (hasPendingQueueListRequest(extension)) {
    await settleQueueListRequests(client, scope);
    return;
  }
  if (!extension || !base) {
    await client.refetchQueries({ exact: true, queryKey: key }, { cancelRefetch: false, throwOnError: true });
    return;
  }

  const listing = getQueueListing(base, extension);
  const { currentBatch, rest } = getQueueTabSequence(listing, filter);
  const nextShown = Math.max(QUEUE_TAB_PAGE, extension.shown[filter] ?? 0) + QUEUE_TAB_PAGE;
  const needsCoverage = !listing.complete && nextShown > currentBatch.length + rest.length;

  client.setQueryData<QueueListExtension>(key, {
    ...extension,
    wantCovered: needsCoverage ? extension.covered + SUMMARY_STEP : extension.wantCovered,
    wantShown: { ...extension.wantShown, [filter]: nextShown },
  });
  await settleQueueListRequests(client, scope);
};

/**
 * Shows at least `count` of `filter`'s rows (a page for a tab just visited), reading them in full, and first covers the
 * newest 1,000 ids when the tab counts a first page it does not list.
 */
export const showQueueListRows = async (
  client: QueryClient,
  scope: QueueQueryScope,
  filter: QueueFilterId,
  count: number
): Promise<void> => {
  const key = queueKeys.list(scope);
  const extension = client.getQueryData<QueueListExtension>(key);
  const base = client.getQueryData<QueueReadModel>(queueKeys.readModel(scope));

  if (!extension || !base || Math.max(extension.shown[filter] ?? 0, extension.wantShown[filter] ?? 0) >= count) {
    return;
  }

  // A tab whose items are older than the covered ids opens on its count and no rows. Unasked, it covers only as far as
  // the limited id read: past it a read returns every id of the scope, which waits for Show more.
  const listing = getQueueListing(base, extension);
  const { currentBatch, rest } = getQueueTabSequence(listing, filter);
  const firstPage = Math.min(QUEUE_TAB_PAGE, getFilterCount(listing.counts, filter, 0));
  const needsCoverage =
    !listing.complete && extension.covered < LIMITED_ID_READ_MAX && currentBatch.length + rest.length < firstPage;

  client.setQueryData<QueueListExtension>(key, {
    ...extension,
    wantCovered: needsCoverage ? Math.max(LIMITED_ID_READ_MAX, extension.wantCovered) : extension.wantCovered,
    wantShown: { ...extension.wantShown, [filter]: count },
  });
  await settleQueueListRequests(client, scope);
};

/** Rows `filter` shows: what it was shown, or for a tab not visited yet, its leading rows already read in full. */
export const getShownRowCount = (
  listing: QueueListing,
  extension: QueueListExtension | undefined,
  filter: QueueFilterId
): number => {
  const shown = extension ? extension.shown[filter] : QUEUE_TAB_PAGE;

  if (shown !== undefined || !extension) {
    return shown ?? QUEUE_TAB_PAGE;
  }

  const { currentBatch, rest } = getQueueTabSequence(listing, filter);
  const firstSummary = [...currentBatch, ...rest].findIndex(
    (item) => extension.items[item.id] !== undefined && item.hydration !== 'full'
  );

  return firstSummary === -1 ? QUEUE_TAB_PAGE : Math.min(QUEUE_TAB_PAGE, firstSummary);
};
