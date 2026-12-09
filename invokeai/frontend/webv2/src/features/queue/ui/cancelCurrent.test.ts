import type { QueueBatchPage, QueueBatchSummary, QueueLaneScope } from '@features/queue/core/lane';
import type { QueueBackendPort, QueueItemReadModel, QueueStatusReadModel } from '@features/queue/core/types';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { InfiniteQueryObserver, QueryClient } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const server = vi.hoisted(() => ({
  cancelItem: vi.fn<(id: number) => Promise<unknown>>(),
  /** Running item ids per Now batch, as a fresh read of the section finds them. */
  now: [] as number[][],
  nowReads: 0,
  status: null as QueueStatusReadModel | null,
}));

vi.mock('@features/queue/publicApi', () => ({
  getQueueItemDetailOptions: (itemId: number) => ({ queryFn: () => null, queryKey: ['queue', 'item-detail', itemId] }),
  queueCommands: { cancelItem: (id: number) => server.cancelItem(id) },
}));
vi.mock('@features/queue/data/httpRealtimeQueueBackend', async (importOriginal) => {
  const original = await importOriginal<{ queueBackend: QueueBackendPort }>();

  return { ...original, queueBackend: { ...original.queueBackend, readStatus: () => Promise.resolve(server.status) } };
});
vi.mock('@features/queue/data/batchApi', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  readQueueBatches: ({ section }: { section: string }) => {
    server.nowReads += section === 'now' ? 1 : 0;
    return Promise.resolve(nowPage(section === 'now' ? server.now : []));
  },
}));

const { CANCEL_CURRENT_SETTLE_MS, cancelCurrentQueueItem, getCancelCurrentKind } = await import('./cancelCurrent');
const { queueBatchSectionOptions } = await import('@features/queue/data/batchQueries');

const batch = (batchId: string, running: number[]): QueueBatchSummary =>
  ({ batchId, running: running.map((itemId) => ({ device: null, itemId, startedAt: null })) }) as QueueBatchSummary;
const nowPage = (batches: number[][]): QueueBatchPage => ({
  items: batches.map((running, index) => batch(`batch-${index}`, running)),
  nextCursor: null,
  totals: { all: batches.length, canceled: 0, failed: 0 },
});
const status = (
  { inProgress, pending, userInProgress }: { inProgress: number; pending: number; userInProgress?: number },
  processor: QueueStatusReadModel['processor']
): QueueStatusReadModel => ({
  processor,
  queue: {
    canceled: 0,
    completed: 0,
    failed: 0,
    inProgress,
    pending,
    queueId: 'default',
    total: inProgress + pending,
    userInProgress,
    userPending: pending,
    waiting: 0,
  },
});
const answer = (id: number, value: QueueItemReadModel['status']) => Promise.resolve({ id, status: value });

const SCOPE: QueueLaneScope = { owner: 'me' };
let client: QueryClient;
const cancelCurrent = () => cancelCurrentQueueItem({ client, scope: SCOPE });
const NOW_KEY = ['queue', 'batches', 'now', 'me', null, null];
/** The lane shows Now: its read is observed and current. */
const openLane = (batches: number[][]) => {
  client.setQueryData(NOW_KEY, { pageParams: [null], pages: [nowPage(batches)] });
  return new InfiniteQueryObserver(client, {
    ...queueBatchSectionOptions('now', SCOPE),
    staleTime: Infinity,
  }).subscribe(() => undefined);
};

beforeEach(() => {
  vi.useFakeTimers();
  accountLifecycle.activate('user-a');
  client = new QueryClient();
  server.cancelItem.mockReset();
  server.cancelItem.mockImplementation((id) => answer(id, 'canceled'));
  server.now = [[7]];
  server.nowReads = 0;
  server.status = null;
});

afterEach(async () => {
  // Every test leaves the command free: its settle window ends with its own timers.
  await vi.advanceTimersByTimeAsync(10_000);
  vi.useRealTimers();
});

describe('cancel-current kind', () => {
  it('stops the scope’s running item, else only in a real gap between items the next one waiting', () => {
    const working = { isProcessing: true, isStarted: true };
    const between = { isProcessing: false, isStarted: true };

    expect(getCancelCurrentKind(status({ inProgress: 1, pending: 3 }, working), 'me')).toBe('in_progress');
    expect(getCancelCurrentKind(status({ inProgress: 0, pending: 3 }, between), 'me')).toBe('pending');
    expect(getCancelCurrentKind(status({ inProgress: 0, pending: 3 }, between), 'all')).toBeNull();
    // Someone else's item runs: the worker is busy, so the viewer's next item is not "current".
    expect(getCancelCurrentKind(status({ inProgress: 1, pending: 3, userInProgress: 0 }, working), 'me')).toBeNull();
    expect(getCancelCurrentKind(status({ inProgress: 0, pending: 3 }, { ...between, isStarted: false }), 'me')).toBe(
      null
    );
    expect(getCancelCurrentKind(null, 'me')).toBeNull();
  });
});

describe('cancelCurrentQueueItem', () => {
  it('stops one item for a double click or held key, read from Now when the lane is closed, and the next later', async () => {
    let answerFirst!: (value: unknown) => void;
    server.cancelItem.mockReturnValueOnce(
      new Promise((resolve) => {
        answerFirst = resolve;
      })
    );

    const pressed = cancelCurrent();
    const repeats = await Promise.all([cancelCurrent(), cancelCurrent()]);
    answerFirst({ id: 7, status: 'canceled' });

    expect(repeats).toEqual([{ kind: 'busy' }, { kind: 'busy' }]);
    expect(await pressed).toMatchObject({ kind: 'canceled', target: { itemId: 7 } });
    expect(server.nowReads).toBe(1);

    await vi.advanceTimersByTimeAsync(150);
    await expect(cancelCurrent()).resolves.toEqual({ kind: 'busy' });

    // The lane opened meanwhile: its current Now read names the next running item, which no fresh read would.
    const closeLane = openLane([[8]]);
    await vi.advanceTimersByTimeAsync(CANCEL_CURRENT_SETTLE_MS);
    await expect(cancelCurrent()).resolves.toMatchObject({ kind: 'canceled', target: { itemId: 8 } });
    expect(server.cancelItem.mock.calls).toEqual([[7], [8]]);
    closeLane();
  });

  it('stops what runs now when the item it read had already finished, reading Now afresh past the cache', async () => {
    const closeLane = openLane([[7]]);
    server.cancelItem.mockImplementation((id) => answer(id, id === 7 ? 'completed' : 'canceled'));
    server.now = [[7, 9]];

    await expect(cancelCurrent()).resolves.toMatchObject({ kind: 'canceled', target: { itemId: 9 } });
    expect(server.cancelItem.mock.calls).toEqual([[7], [9]]);
    closeLane();
  });

  it('never trusts an empty Now kept from an idle lane while the status says an item runs', async () => {
    server.status = status({ inProgress: 1, pending: 0, userInProgress: 1 }, { isProcessing: true, isStarted: true });
    // Closed while idle: the empty read stays cached but nothing keeps it current.
    client.setQueryData(NOW_KEY, { pageParams: [null], pages: [nowPage([])] });

    await expect(cancelCurrent()).resolves.toMatchObject({ kind: 'canceled', target: { itemId: 7 } });

    // Open but behind the event that started the item: the status disagrees, so Now is read once more.
    await vi.advanceTimersByTimeAsync(CANCEL_CURRENT_SETTLE_MS * 5);
    server.now = [[11]];
    const closeLane = openLane([]);
    await expect(cancelCurrent()).resolves.toMatchObject({ kind: 'canceled', target: { itemId: 11 } });
    expect(server.cancelItem.mock.calls).toEqual([[7], [11]]);
    closeLane();
  });
});
