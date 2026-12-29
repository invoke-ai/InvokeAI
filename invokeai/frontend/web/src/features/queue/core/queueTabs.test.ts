import { describe, expect, it } from 'vitest';

import type { QueueListing } from './queueTabs';
import type { QueueItemReadModel } from './types';

import { getCurrentBatchItems, getFilterCount, getQueueTabRows, getQueueTabSequence, QUEUE_FILTERS } from './queueTabs';

const item = (
  id: number,
  batchId: string,
  status: QueueItemReadModel['status'],
  priority?: number
): QueueItemReadModel => ({
  batchId,
  createdAt: '2026-06-26T00:00:00Z',
  id,
  priority,
  resultImageNames: [],
  sessionId: `session-${id}`,
  status,
  updatedAt: '2026-06-26T00:00:00Z',
});

const listing = (
  items: QueueItemReadModel[],
  current: QueueItemReadModel | null,
  next: QueueItemReadModel | null,
  complete: boolean
): QueueListing => ({
  complete,
  counts: { canceled: 1, completed: 1, failed: 1, inProgress: 1, pending: 2, queueId: 'default', total: 8, waiting: 2 },
  current,
  items,
  next,
});

// A workflow-call parent (1) waits on its running child (5); 7 waits in another batch.
const running = item(5, 'batch-a', 'in_progress');
const every = [
  item(8, 'batch-c', 'canceled'),
  item(7, 'batch-c', 'waiting'),
  item(6, 'batch-b', 'pending'),
  running,
  item(4, 'batch-b', 'failed'),
  item(3, 'batch-b', 'completed'),
  item(2, 'batch-a', 'pending'),
  item(1, 'batch-a', 'waiting'),
];

describe('queue tabs', () => {
  it('lists every item a tab counts once the listing is fully loaded, unaccepted runs included', () => {
    const loaded = listing(every, running, every[6]!, true);
    const counts = QUEUE_FILTERS.map(({ id }) => getFilterCount(loaded.counts, id, 2));
    const listed = QUEUE_FILTERS.map(({ id }, index) => {
      const rows = getQueueTabRows(loaded, id, 1000, 2);

      expect(rows.hasMore).toBe(false);
      expect(rows.restCount).toBe(rows.rest.length);
      return (index < 2 ? 2 : 0) + rows.currentBatch.length + rows.rest.length;
    });

    expect(counts).toEqual([10, 7, 1, 1, 1]);
    expect(listed).toEqual(counts);
  });

  it('loads more while a tab shows fewer rows than it counts', () => {
    const windowed = listing(
      every.filter(({ id }) => id !== 3 && id !== 7),
      running,
      null,
      false
    );

    expect(QUEUE_FILTERS.map(({ id }) => getQueueTabRows(windowed, id, 1000, 0).hasMore)).toEqual([
      true,
      true,
      true,
      false,
      false,
    ]);
    // A page of four: the current batch's three, then the newest of the rest; the header counts the whole tab.
    const page = getQueueTabRows(windowed, 'all', 4, 0);

    expect(page).toMatchObject({ hasMore: true, restCount: 5 });
    expect(page.rest.map(({ id }) => id)).toEqual([8]);
    // A page shorter than the current batch: both headers still count their whole sections, which add up to the tab.
    expect(getQueueTabRows(windowed, 'all', 2, 0)).toMatchObject({ currentBatchCount: 3, restCount: 5 });
  });

  it("lists Active's queued work in run order: the server's next item, then priority, then oldest first", () => {
    const next = item(12, 'batch-c', 'pending');
    const queued = [
      next,
      item(11, 'batch-d', 'pending', 1),
      item(10, 'batch-c', 'pending'),
      item(9, 'batch-e', 'failed'),
    ];
    const { rest } = getQueueTabSequence(listing([...queued, running], running, next, true), 'active');

    expect(rest.map(({ id }) => id)).toEqual([12, 11, 10]);
  });

  it("puts a waiting parent with its batch's unfinished work, after everything running, in run order", () => {
    const remoteRunning = item(9, 'batch-b', 'in_progress');

    expect(
      getCurrentBatchItems({ current: running, items: [remoteRunning, ...every], next: null }).map(({ id }) => id)
    ).toEqual([5, 9, 1, 2]);
  });

  it("uses the next item's batch when nothing runs", () => {
    const next = item(6, 'batch-b', 'pending');

    expect(
      getCurrentBatchItems({ current: null, items: [item(10, 'batch-b', 'pending'), ...every.slice(0, 3)], next }).map(
        ({ id }) => id
      )
    ).toEqual([6, 10]);
  });
});
