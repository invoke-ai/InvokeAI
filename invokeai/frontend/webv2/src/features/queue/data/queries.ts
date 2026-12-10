import type {
  QueueBackendPort,
  QueueCounts,
  QueueItemReadModel,
  QueueItemDetailReadModel,
  QueueQueryScope,
  QueueReadModel,
  QueueStatusReadModel,
} from '@features/queue/core/types';

import { isTerminalBackendStatus } from '@features/queue/data/events';
import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { queryOptions, type QueryClient, type QueryKey } from '@tanstack/react-query';

export const QUEUE_RECENT_WINDOW = 50;

export const queueKeys = {
  all: ['queue'] as const,
  itemDetail: (itemId: number) => [...queueKeys.all, 'item-detail', itemId] as const,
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

export const queueReadModelOptions = (
  backend: QueueBackendPort,
  scope: QueueQueryScope,
  onRead?: (model: QueueReadModel) => void
) =>
  (() => {
    const owner = captureAccountScope();

    return queryOptions({
      queryFn: async ({ signal }): Promise<QueueReadModel> => {
        const requestSignal = AbortSignal.any([signal, owner.signal]);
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
        const items = await backend.readItemsById(itemIds, requestSignal);

        assertAccountScopeCurrent(owner);
        requestSignal.throwIfAborted();
        const model = { current, items, next, scope, status };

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

/** Only active observers refetch; a finished item's open details are not re-read on every queue event. */
export const invalidateQueueQueries = async (queryClient: QueryClient): Promise<void> => {
  await queryClient.invalidateQueries({
    predicate: ({ queryKey, state }) =>
      queryKey[0] === queueKeys.all[0] &&
      (queryKey[1] !== 'item-detail' ||
        !isTerminalBackendStatus((state.data as QueueItemDetailReadModel | undefined)?.status ?? 'pending')),
  });
};

export interface QueueItemStatusChange {
  item: QueueItemReadModel;
  /** Null when unknown; own-item fields belong to the item's owner (admins receive every user's events). */
  queueCounts: QueueCounts | null;
}

const isFinished = (status: QueueItemReadModel['status']): boolean =>
  status === 'completed' || status === 'failed' || status === 'canceled';

/** The order the server runs pending items in: highest priority first, then oldest first. */
export const compareQueuedItems = (left: QueueItemReadModel, right: QueueItemReadModel): number =>
  (right.priority ?? 0) - (left.priority ?? 0) || left.id - right.id;

/** The higher sequence wins, so a late event never undoes a read; without both, finished items stay finished. */
const isNewerReading = (known: QueueItemReadModel, change: QueueItemReadModel): boolean =>
  known.statusSequence !== null &&
  known.statusSequence !== undefined &&
  change.statusSequence !== null &&
  change.statusSequence !== undefined
    ? change.statusSequence > known.statusSequence
    : !isFinished(known.status);

const COUNT_KEYS: Record<QueueItemReadModel['status'], keyof QueueCounts> = {
  canceled: 'canceled',
  completed: 'completed',
  failed: 'failed',
  in_progress: 'inProgress',
  pending: 'pending',
  waiting: 'waiting',
};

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
        [COUNT_KEYS[from]]: Math.max(0, (counts[COUNT_KEYS[from]] as number) - 1),
        [COUNT_KEYS[to]]: (counts[COUNT_KEYS[to]] as number) + 1,
      };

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

  const updated: QueueItemReadModel = known
    ? {
        ...known,
        completedAt: item.completedAt ?? known.completedAt,
        errorMessage: item.errorMessage ?? known.errorMessage,
        errorType: item.errorType ?? known.errorType,
        startedAt: item.startedAt ?? known.startedAt,
        status: item.status,
        statusSequence: item.statusSequence ?? known.statusSequence,
        updatedAt: item.updatedAt,
      }
    : item;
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
