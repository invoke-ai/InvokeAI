import type { QueueBatchOwner, QueueBatchPage, QueueBatchSummary, QueueLaneScope } from '@features/queue/core/lane';
import type { QueueStatusReadModel } from '@features/queue/core/types';
import type { InfiniteData, QueryClient, QueryKey } from '@tanstack/react-query';

import { getQueueOpenCounts } from '@features/queue/core/queueActivity';
import { readQueueBatchItems, readQueueBatches } from '@features/queue/data/batchApi';
import { QUEUE_BATCH_PAGE_SIZE, queueBatchKeys, readCurrentQueryData } from '@features/queue/data/batchQueries';
import { CANCEL_ITEM_TIMEOUT_MS, queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { queueKeys } from '@features/queue/data/queries';
import { getQueueRefresher } from '@features/queue/data/queueRefresh';
import { queueCommands } from '@features/queue/publicApi';
import { noteQueueCancelRequested } from '@features/queue/runtime/cancelRequests';
import { captureAccountScope, isAccountScopeCurrent, type AccountScope } from '@platform/state/accountLifecycle';
import { sleep, withRequestDeadline } from '@platform/transport/http';

/**
 * What a cancel-current press stops, from the scope's status alone: its running item, else in the gap between items
 * (processor started, no worker busy) the viewer's next one waiting. Every item in the scope is the viewer's to manage.
 */
export const getCancelCurrentKind = (
  status: QueueStatusReadModel | null | undefined,
  owner: QueueBatchOwner
): 'in_progress' | 'pending' | null => {
  if (!status) {
    return null;
  }

  const { queued, running } = getQueueOpenCounts(status.queue, owner);

  if (running > 0) {
    return 'in_progress';
  }

  // `isProcessing` reads every worker, so someone else's running item is no gap. Across users the server serves owners
  // in turn, which no Up next read shows, so the Everyone scope has no next item to name.
  return owner === 'me' && status.processor.isStarted && !status.processor.isProcessing && queued > 0
    ? 'pending'
    : null;
};

export interface CancelCurrentTarget {
  batch: QueueBatchSummary;
  itemId: number;
}

export type CancelCurrentOutcome =
  | { kind: 'busy' }
  | { kind: 'canceled'; target: CancelCurrentTarget }
  | { error: unknown; kind: 'failed' }
  /** The item it read as current had already finished, and what is current now could not be read: nothing stopped. */
  | { kind: 'finished'; target: CancelCurrentTarget }
  | { kind: 'nothing' }
  /** The account changed meanwhile; nothing is reported for the one that asked. */
  | { kind: 'superseded' };

/** Long enough to absorb a double click or double tap; it also waits for the reconciling read, up to the limit. */
export const CANCEL_CURRENT_SETTLE_MS = 400;
const CANCEL_CURRENT_SETTLE_LIMIT_MS = 2_000;

/** One at a time, so a held key, a double click or a double tap stops one item. */
let inFlightOwner: AccountScope | null = null;

const readFreshNow = async (scope: QueueLaneScope, signal?: AbortSignal): Promise<QueueBatchSummary[]> =>
  (await readQueueBatches({ cursor: null, limit: QUEUE_BATCH_PAGE_SIZE, scope, section: 'now' }, signal)).items;

/** The cached read only while the lane or peek keeps it current: one kept after it closed may predate any event. */
const readCurrent = <T>(client: QueryClient, queryKey: QueryKey): T | undefined =>
  readCurrentQueryData<T>(client, queryKey, getQueueRefresher(client).isRefreshDue);

/** The scope's running items, for a bulk cancel that keeps them. */
export const readRunningItemIds = async (client: QueryClient, scope: QueueLaneScope): Promise<number[]> =>
  (
    readCurrent<InfiniteData<QueueBatchPage>>(client, queueBatchKeys.section('now', scope))?.pages.flatMap(
      (page) => page.items
    ) ?? (await readFreshNow(scope))
  ).flatMap((batch) => batch.running.map(({ itemId }) => itemId));

const findRunning = (
  batches: readonly QueueBatchSummary[],
  skippedItemId: number | null
): CancelCurrentTarget | null => {
  for (const batch of batches) {
    const running = batch.running.find(({ itemId }) => itemId !== skippedItemId);

    if (running) {
      return { batch, itemId: running.itemId };
    }
  }

  return null;
};

/** `fresh` skips cached reads, after a cached one named an item that had already finished. */
const findTarget = async (
  client: QueryClient,
  scope: QueueLaneScope,
  { fresh, skippedItemId }: { fresh: boolean; skippedItemId: number | null },
  signal: AbortSignal
): Promise<CancelCurrentTarget | null> => {
  const cachedNow = fresh
    ? undefined
    : readCurrent<InfiniteData<QueueBatchPage>>(client, queueBatchKeys.section('now', scope));
  const running = findRunning(
    cachedNow?.pages.flatMap((page) => page.items) ?? (await readFreshNow(scope, signal)),
    skippedItemId
  );

  if (running) {
    return running;
  }

  const status =
    (fresh ? undefined : readCurrent<QueueStatusReadModel>(client, queueKeys.status(scope))) ??
    (await queueBackend.readStatus(scope, signal));
  const kind = getCancelCurrentKind(status, scope.owner);

  if (kind === 'in_progress' && cachedNow) {
    // The cached Now and the status disagree: read Now once before concluding nothing runs.
    return findRunning(await readFreshNow(scope, signal), skippedItemId);
  }

  if (kind !== 'pending') {
    return null;
  }

  const [batch] = (await readQueueBatches({ cursor: null, limit: 1, scope, section: 'next' }, signal)).items;

  if (!batch) {
    return null;
  }

  const { items } = await readQueueBatchItems(batch.batchId, { cursor: null, group: 'open', limit: 2 }, signal);
  const waiting = items.find((item) => item.status === 'pending' && item.id !== skippedItemId);

  return waiting ? { batch, itemId: waiting.id } : null;
};

/** False when the item had already finished. The note is dropped unless the server canceled it. */
const cancelItem = async (itemId: number): Promise<boolean> => {
  const dropNote = noteQueueCancelRequested({ itemId, kind: 'item' });

  try {
    const answer = await queueCommands.cancelItem(itemId);

    if (answer.status !== 'canceled') {
      dropNote();
    }

    return answer.status === 'canceled';
  } catch (error) {
    dropNote();
    throw error;
  }
};

const cancelCurrent = async (
  client: QueryClient,
  owner: AccountScope,
  scope: QueueLaneScope
): Promise<CancelCurrentOutcome> => {
  try {
    const target = await withRequestDeadline(
      (signal) => findTarget(client, scope, { fresh: false, skippedItemId: null }, signal),
      CANCEL_ITEM_TIMEOUT_MS
    );

    if (!isAccountScopeCurrent(owner)) {
      return { kind: 'superseded' };
    }
    if (!target) {
      return { kind: 'nothing' };
    }
    if (await cancelItem(target.itemId)) {
      return { kind: 'canceled', target };
    }
    if (!isAccountScopeCurrent(owner)) {
      return { kind: 'superseded' };
    }

    // Bounded so a stalled read cannot hold the command busy; a failed read reports the finished item instead.
    const retarget = await withRequestDeadline(
      (signal) => findTarget(client, scope, { fresh: true, skippedItemId: target.itemId }, signal),
      CANCEL_ITEM_TIMEOUT_MS
    ).catch(() => undefined);

    if (!isAccountScopeCurrent(owner)) {
      return { kind: 'superseded' };
    }
    if (retarget === undefined) {
      return { kind: 'finished', target };
    }

    return retarget && (await cancelItem(retarget.itemId))
      ? { kind: 'canceled', target: retarget }
      : { kind: 'nothing' };
  } catch (error) {
    return isAccountScopeCurrent(owner) ? { error, kind: 'failed' } : { kind: 'superseded' };
  }
};

/** Shared by every surface; picks its target when it runs. Calls while busy or settling return `busy` at once. */
export const cancelCurrentQueueItem = async ({
  client,
  scope,
}: {
  client: QueryClient;
  scope: QueueLaneScope;
}): Promise<CancelCurrentOutcome> => {
  if (inFlightOwner && isAccountScopeCurrent(inFlightOwner)) {
    return { kind: 'busy' };
  }

  const owner = captureAccountScope();
  inFlightOwner = owner;
  let outcome: CancelCurrentOutcome = { kind: 'nothing' };

  try {
    outcome = await cancelCurrent(client, owner, scope);
    return outcome;
  } finally {
    const reconcile = isAccountScopeCurrent(owner) ? getQueueRefresher(client).refreshAll() : Promise.resolve();
    const release = () => {
      if (inFlightOwner === owner) {
        inFlightOwner = null;
      }
    };

    if (outcome.kind === 'canceled') {
      void Promise.race([
        Promise.all([sleep(CANCEL_CURRENT_SETTLE_MS), reconcile.catch(() => undefined)]),
        sleep(CANCEL_CURRENT_SETTLE_LIMIT_MS),
      ]).then(release);
    } else {
      release();
    }
  }
};
