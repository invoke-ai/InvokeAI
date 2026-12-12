import type {
  QueueBackendPort,
  QueueCounts,
  QueueItemReadModel,
  QueueItemDetailReadModel,
  QueueQueryScope,
  QueueReadModel,
  QueueStatusReadModel,
} from '@features/queue/core/types';

import { compareQueuedItems, QUEUE_STATUS_COUNT_KEYS } from '@features/queue/core/types';
import { isTerminalBackendStatus } from '@features/queue/data/events';
import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { queryOptions, type QueryClient, type QueryKey } from '@tanstack/react-query';

export const QUEUE_RECENT_WINDOW = 50;

export const queueKeys = {
  all: ['queue'] as const,
  itemDetail: (itemId: number) => [...queueKeys.all, 'item-detail', itemId] as const,
  list: (scope: QueueQueryScope) => [...queueKeys.all, 'list', scope.originPrefix ?? 'all'] as const,
  readModel: (scope: QueueQueryScope) => [...queueKeys.all, 'read-model', scope.originPrefix ?? 'all'] as const,
  status: (scope: QueueQueryScope) => [...queueKeys.all, 'status', scope.originPrefix ?? 'all'] as const,
};

/** Counts and processor state alone, for summaries that would otherwise load and hydrate the recent window. */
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
 * Reads `itemIds` in full, in that order, keeping what `known` already holds of them: an item the server read in full
 * once finished changes only by losing results whose media was deleted, which `removeDeletedQueueResultImages` applies
 * (ids are never reused), and an unfinished one is read again only when its summary shows a new status. An item whose
 * status an event or a guess wrote is read in full once: an event carries no results or other fields (it may be the
 * only thing that named the item), and a guess can be wrong. Ids the server no longer has are left out.
 */
export const readItemsKeepingKnown = async (
  backend: Pick<QueueBackendPort, 'readItemSummaries' | 'readItemsById'>,
  itemIds: readonly number[],
  known: ReadonlyMap<number, QueueItemReadModel>,
  signal: AbortSignal
): Promise<QueueItemReadModel[]> => {
  const kept = new Map<number, QueueItemReadModel>();
  const open: number[] = [];
  const toRead: number[] = [];

  for (const id of itemIds) {
    const item = known.get(id);

    // Only a full read is kept: an item an event or guess wrote (or built, unknown before) lacks fields and is read.
    if (item?.hydration !== 'full') {
      toRead.push(id);
    } else if (isTerminalBackendStatus(item.status)) {
      kept.set(id, item);
    } else if (backend.readItemSummaries) {
      open.push(id);
    } else {
      toRead.push(id);
    }
  }

  // New items and the open ones' summaries in one round; a second only for what changed without an event.
  const [read, summaries] = await Promise.all([
    toRead.length > 0 ? backend.readItemsById(toRead, signal) : [],
    open.length > 0 && backend.readItemSummaries ? backend.readItemSummaries(open, signal) : [],
  ]);
  const readById = new Map(read.map((item) => [item.id, item]));
  const changed: number[] = [];

  for (const summary of summaries) {
    const item = known.get(summary.id)!;

    if (summary.status === item.status) {
      kept.set(summary.id, {
        ...item,
        completedAt: summary.completedAt,
        device: summary.device,
        startedAt: summary.startedAt,
      });
    } else {
      changed.push(summary.id);
    }
  }

  for (const item of changed.length > 0 ? await backend.readItemsById(changed, signal) : []) {
    readById.set(item.id, item);
  }

  // An open item without a summary is gone.
  return itemIds.flatMap((id) => {
    const item = kept.get(id) ?? readById.get(id);
    return item ? [item] : [];
  });
};

const withoutResults = (item: QueueItemReadModel, deleted: ReadonlySet<string>): QueueItemReadModel =>
  item.resultImageNames.some((name) => deleted.has(name))
    ? { ...item, resultImageNames: item.resultImageNames.filter((name) => !deleted.has(name)) }
    : item;

/** The same model when none of its items lists a deleted name, so an unrelated delete notifies no one. */
const withoutDeletedResults = (model: QueueReadModel, deleted: ReadonlySet<string>): QueueReadModel => {
  const current = model.current && withoutResults(model.current, deleted);
  const next = model.next && withoutResults(model.next, deleted);
  const items = model.items.map((item) => withoutResults(item, deleted));

  return current === model.current && next === model.next && items.every((item, index) => item === model.items[index])
    ? model
    : { ...model, current, items, next };
};

/** The Queue widget's list (`queueList.ts`), as far as a deleted result concerns it. */
interface QueueItemsById {
  items: Record<number, QueueItemReadModel>;
}

export const withoutDeletedItemResults = <List extends QueueItemsById>(
  list: List,
  deleted: ReadonlySet<string>
): List => {
  let changed = false;
  const items = Object.fromEntries(
    Object.entries(list.items).map(([id, item]) => {
      const stripped = withoutResults(item, deleted);

      changed ||= stripped !== item;

      return [id, stripped];
    })
  );

  return changed ? { ...list, items } : list;
};

/**
 * Changes the data alone (`setQueryData` would also mark the query read just now, without error and not invalidated):
 * a failed refresh stays shown, and a query due a read still gets it.
 */
const removeCachedResults = (queryClient: QueryClient, deleted: ReadonlySet<string>): void => {
  const apply = <T>(kind: 'list' | 'read-model', strip: (data: T, deleted: ReadonlySet<string>) => T): void => {
    for (const query of queryClient.getQueryCache().findAll({ queryKey: [...queueKeys.all, kind] })) {
      const data = query.state.data as T | undefined;
      const stripped = data === undefined ? data : strip(data, deleted);

      if (stripped !== data) {
        query.setState({ data: stripped });
      }
    }
  };

  apply<QueueReadModel>('read-model', withoutDeletedResults);
  apply<QueueItemsById>('list', withoutDeletedItemResults);
};

/** Per client, each read in flight with the results deleted since it started. */
const deletedDuringReads = new WeakMap<QueryClient, Set<ReadonlySet<string>[]>>();

/**
 * `read`'s result without the results deleted while it ran: it may have read an item before the delete, or kept one it
 * knew from before. Once it settles they are removed from the cache again: a read cancelled meanwhile (its last
 * observer left) put back the data from before it started.
 */
export const readWithoutDeletedResults = <T>(
  client: QueryClient,
  strip: (data: T, deleted: ReadonlySet<string>) => T,
  read: () => Promise<T>
): Promise<T> => {
  const reads = deletedDuringReads.get(client) ?? new Set();
  const deletions: ReadonlySet<string>[] = [];

  deletedDuringReads.set(client, reads);
  reads.add(deletions);

  return read()
    .then((data) => deletions.reduce((stripped, deleted) => strip(stripped, deleted), data))
    .finally(() => {
      reads.delete(deletions);
      for (const deleted of deletions) {
        removeCachedResults(client, deleted);
      }
    });
};

/**
 * Drops images the server confirmed deleted from the results of every cached item, as the server's own read does
 * (`strip_missing_image_results`), so no item is read again. Reads in flight drop them from what they return. A query
 * that lists none of them is left as it is.
 */
export const removeDeletedQueueResultImages = (queryClient: QueryClient, imageNames: Iterable<string>): void => {
  const deleted = new Set(imageNames);

  if (deleted.size === 0) {
    return;
  }

  for (const deletions of deletedDuringReads.get(queryClient) ?? []) {
    deletions.push(deleted);
  }
  removeCachedResults(queryClient, deleted);
};

const knownItems = (model: QueueReadModel | undefined): Map<number, QueueItemReadModel> =>
  new Map(
    (model ? [model.current, model.next, ...model.items] : []).flatMap((item) => (item ? [[item.id, item]] : []))
  );

export const queueReadModelOptions = (
  backend: QueueBackendPort,
  scope: QueueQueryScope,
  onRead?: (model: QueueReadModel) => void
) =>
  (() => {
    const owner = captureAccountScope();

    return queryOptions({
      queryFn: async ({ client, signal }): Promise<QueueReadModel> => {
        const model = await readWithoutDeletedResults(client, withoutDeletedResults, async () => {
          const requestSignal = AbortSignal.any([signal, owner.signal]);
          const previous = client.getQueryData<QueueReadModel>(queueKeys.readModel(scope));
          const [status, current, next, idsResult, activeIds] = await Promise.all([
            backend.readStatus(scope, requestSignal),
            backend.readCurrent(scope, requestSignal),
            backend.readNext(scope, requestSignal),
            backend.readItemIds('desc', scope, requestSignal, QUEUE_RECENT_WINDOW),
            // A second GPU can still run an old job after 50 newer ones enter the queue.
            backend.readActiveItemIds(scope, requestSignal),
          ]);

          assertAccountScopeCurrent(owner);
          requestSignal.throwIfAborted();
          // Preserve the server's recent order (including enqueue order within a batch).
          // Append only active ids outside that window; the endpoint bounds waiting parents separately.
          const itemIds = [...new Set([...idsResult.itemIds.slice(0, QUEUE_RECENT_WINDOW), ...activeIds.itemIds])];
          const items = await readItemsKeepingKnown(backend, itemIds, knownItems(previous), requestSignal);

          assertAccountScopeCurrent(owner);
          requestSignal.throwIfAborted();

          return { current, items, next, scope, status };
        });

        onRead?.(model);

        return model;
      },
      queryKey: queueKeys.readModel(scope),
      staleTime: 5_000,
    });
  })();

/** One item's saved execution data, read when a details view opens; an item's session changes only while it runs. */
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
      staleTime: 5_000,
    });
  })();

/**
 * Only active observers refetch; a finished item's open details are not re-read on every queue event. The Queue
 * widget's list read is joined, not restarted: it takes several requests, so frequent events would otherwise starve it,
 * and it reads again on its own when the read model moved on while it ran.
 */
export const invalidateQueueQueries = async (queryClient: QueryClient): Promise<void> => {
  await Promise.all([
    queryClient.invalidateQueries({
      predicate: ({ queryKey, state }) =>
        queryKey[0] === queueKeys.all[0] &&
        queryKey[1] !== 'list' &&
        (queryKey[1] !== 'item-detail' ||
          !isTerminalBackendStatus((state.data as QueueItemDetailReadModel | undefined)?.status ?? 'pending')),
    }),
    queryClient.invalidateQueries({ queryKey: [...queueKeys.all, 'list'] }, { cancelRefetch: false }),
  ]);
};

export interface QueueItemStatusChange {
  item: QueueItemReadModel;
  /** Null when unknown; own-item fields belong to the item's owner (admins receive every user's events). */
  queueCounts: QueueCounts | null;
}

/** The higher sequence wins, so a late event never undoes a read; without both, finished items stay finished. */
const isNewerReading = (known: QueueItemReadModel, change: QueueItemReadModel): boolean =>
  known.statusSequence !== null &&
  known.statusSequence !== undefined &&
  change.statusSequence !== null &&
  change.statusSequence !== undefined
    ? change.statusSequence > known.statusSequence
    : !isTerminalBackendStatus(known.status);

const withEventCounts = (counts: QueueCounts, event: QueueCounts, includePersonal: boolean): QueueCounts => ({
  ...counts,
  canceled: event.canceled,
  completed: event.completed,
  failed: event.failed,
  inProgress: event.inProgress,
  pending: event.pending,
  total: event.total,
  waiting: event.waiting,
  ...(includePersonal && typeof event.userInProgress === 'number' && typeof event.userPending === 'number'
    ? {
        userInProgress: event.userInProgress,
        userPending: event.userPending,
      }
    : {}),
});

/** Without an authoritative personal-count snapshot, shift only aggregate counts and reconcile personal counts via HTTP. */
const shiftCounts = (
  counts: QueueCounts,
  from: QueueItemReadModel['status'],
  to: QueueItemReadModel['status']
): QueueCounts =>
  from === to
    ? counts
    : {
        ...counts,
        [QUEUE_STATUS_COUNT_KEYS[from]]: Math.max(0, counts[QUEUE_STATUS_COUNT_KEYS[from]] - 1),
        [QUEUE_STATUS_COUNT_KEYS[to]]: counts[QUEUE_STATUS_COUNT_KEYS[to]] + 1,
      };

/** The status an event or guess reports, on what the item held; no longer as the server read it. */
const withStatusChange = (known: QueueItemReadModel, item: QueueItemReadModel): QueueItemReadModel => ({
  ...known,
  completedAt: item.completedAt ?? known.completedAt,
  errorMessage: item.errorMessage ?? known.errorMessage,
  errorType: item.errorType ?? known.errorType,
  hydration: undefined,
  startedAt: item.startedAt ?? known.startedAt,
  status: item.status,
  statusSequence: item.statusSequence ?? known.statusSequence,
  updatedAt: item.updatedAt,
});

/** Apply live item and queue counts, including personal counts for matching viewer events in the whole queue. */
export const applyQueueItemStatusChange = (
  model: QueueReadModel,
  { item, queueCounts }: QueueItemStatusChange,
  viewerUserId: string | null = null
): QueueReadModel => {
  const { originPrefix } = model.scope;

  if (originPrefix && !item.origin?.startsWith(originPrefix)) {
    return model;
  }

  const known = [model.current, model.next, ...model.items].find((candidate) => candidate?.id === item.id) ?? null;
  const includePersonal =
    viewerUserId !== null && item.userId === viewerUserId && (!known || isNewerReading(known, item));

  const eventCounts =
    queueCounts && !originPrefix ? withEventCounts(model.status.queue, queueCounts, includePersonal) : null;

  if (known && (known.status === item.status || !isNewerReading(known, item))) {
    return eventCounts && known.status === item.status
      ? { ...model, status: { ...model.status, queue: eventCounts } }
      : model;
  }

  const updated: QueueItemReadModel = known ? withStatusChange(known, item) : item;
  const items = model.items.map((candidate) => (candidate.id === item.id ? updated : candidate));
  const others = items.filter((candidate) => candidate.id !== item.id);
  const current =
    item.status === 'in_progress'
      ? (model.current ?? updated)
      : model.current?.id === item.id
        ? (others.filter((candidate) => candidate.status === 'in_progress').sort(compareQueuedItems)[0] ?? null)
        : model.current;
  const counts =
    eventCounts ?? (known ? shiftCounts(model.status.queue, known.status, item.status) : model.status.queue);
  // The window's first pending item stands in for the next only when the window holds exactly the counted pending ones.
  const pendingInWindow = items.filter((candidate) => candidate.status === 'pending');
  const standIn =
    (known || item.status !== 'pending') && pendingInWindow.length === counts.pending
      ? (pendingInWindow.sort(compareQueuedItems)[0] ?? null)
      : null;
  const next =
    model.next?.id === item.id
      ? item.status === 'pending'
        ? updated
        : standIn
      : model.next === null && item.status === 'pending'
        ? standIn
        : model.next;

  return { ...model, current, items, next, status: { ...model.status, queue: counts } };
};

/** A same-status report confirms a guess, though it may change nothing in the cache. */
const pendingGuesses = new Set<{ client: QueryClient; confirmed: boolean; item: QueueItemReadModel }>();

const readQueueReadModels = (queryClient: QueryClient) =>
  queryClient.getQueriesData<QueueReadModel>({ queryKey: [...queueKeys.all, 'read-model'] });

/** Only data already in the cache changes. */
export const applyQueueItemStatusToReadModels = (queryClient: QueryClient, change: QueueItemStatusChange): void => {
  for (const guess of pendingGuesses) {
    if (guess.client === queryClient && guess.item.id === change.item.id && guess.item.status === change.item.status) {
      guess.confirmed = true;
    }
  }

  // The local account lifecycle uses 'single-user', but the backend owns its queue items as 'system'.
  const accountId = captureAccountScope().accountId;
  const viewerUserId = accountId === 'single-user' ? 'system' : accountId;
  const knownItems = readQueueReadModels(queryClient)
    .flatMap(([, model]) => (model ? [model.current, model.next, ...model.items] : []))
    .filter((candidate): candidate is QueueItemReadModel => candidate?.id === change.item.id);
  const previous = knownItems[0]?.status;
  const includePersonal =
    viewerUserId !== null &&
    change.item.userId === viewerUserId &&
    knownItems.every((known) => isNewerReading(known, change.item));

  queryClient.setQueriesData<QueueReadModel>({ queryKey: [...queueKeys.all, 'read-model'] }, (model) =>
    model ? applyQueueItemStatusChange(model, change, viewerUserId) : model
  );
  queryClient.setQueryData<QueueStatusReadModel>(queueKeys.status({}), (status) =>
    status
      ? {
          ...status,
          queue: change.queueCounts
            ? withEventCounts(status.queue, change.queueCounts, includePersonal)
            : previous
              ? shiftCounts(status.queue, previous, change.item.status)
              : status.queue,
        }
      : status
  );
};

const readQueueItemStatusData = (queryClient: QueryClient): Array<[QueryKey, unknown]> => [
  ...readQueueReadModels(queryClient),
  [queueKeys.status({}), queryClient.getQueryData(queueKeys.status({}))],
];

export interface QueueItemStatusGuess {
  settle: () => void;
  /** Restores only data nothing changed since, and nothing once a report confirmed the guess; true when one did. */
  revert: () => boolean;
}

/** The caller settles or reverts it once its request ends. */
export const applyQueueItemStatusGuess = (
  queryClient: QueryClient,
  change: QueueItemStatusChange
): QueueItemStatusGuess => {
  const before = readQueueItemStatusData(queryClient);

  applyQueueItemStatusToReadModels(queryClient, change);

  const written = new Map(
    readQueueItemStatusData(queryClient).map(([queryKey, data]) => [JSON.stringify(queryKey), data])
  );
  const guess = { client: queryClient, confirmed: false, item: change.item };

  pendingGuesses.add(guess);

  return {
    revert: () => {
      pendingGuesses.delete(guess);
      if (guess.confirmed) {
        return true;
      }
      for (const [queryKey, data] of before) {
        const guessed = written.get(JSON.stringify(queryKey));
        if (guessed !== data && queryClient.getQueryData(queryKey) === guessed) {
          queryClient.setQueryData(queryKey, data);
        }
      }
      return false;
    },
    settle: () => {
      pendingGuesses.delete(guess);
    },
  };
};
