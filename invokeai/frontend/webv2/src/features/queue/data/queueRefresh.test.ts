import type { QueueBatchPage } from '@features/queue/core/lane';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { InfiniteQueryObserver, QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const server = vi.hoisted(() => ({
  /** Batches that left their section: later ones move up a page. */
  gone: new Set<string>(),
  pages: { history: 1, next: 1, now: 1 } as Record<string, number>,
  reads: [] as string[],
  version: 0,
}));

vi.mock('./batchApi', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  readQueueBatches: async ({ cursor, section }: { cursor: string | null; section: string }) => {
    server.reads.push(`${section}:${cursor ?? 'first'}`);
    const version = server.version;
    await new Promise((resolve) => {
      setTimeout(resolve, 20);
    });
    const page = cursor === null ? 0 : Number(cursor);
    const batchIds = Array.from({ length: server.pages[section]! }, (_, index) => `${section}-${index}`).filter(
      (batchId) => !server.gone.has(batchId)
    );

    return {
      items: [{ batchId: batchIds[page], version }],
      nextCursor: page < batchIds.length - 1 ? String(page + 1) : null,
      totals: { all: batchIds.length, canceled: 0, failed: 0 },
    };
  },
}));

const { queueBatchSectionOptions } = await import('./batchQueries');
const { queueKeys } = await import('./queries');
const { createQueueRefresher } = await import('./queueRefresh');

const scope = { owner: 'me' } as const;
const sleep = (ms: number) =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });

describe('queue refresher', () => {
  let client: QueryClient;
  const stops: (() => void)[] = [];

  const observeSection = async (section: 'history' | 'next' | 'now') => {
    const observer = new InfiniteQueryObserver(client, queueBatchSectionOptions(section, scope));
    stops.push(observer.subscribe(() => undefined));
    await vi.waitFor(() => expect(observer.getCurrentResult().data?.pages.length).toBe(1));
    return observer;
  };

  beforeEach(async () => {
    accountLifecycle.activate('user-a');
    client = new QueryClient();
    server.gone.clear();
    server.pages = { history: 1, next: 1, now: 1 };
    server.version = 0;
    const status = new QueryObserver(client, {
      queryFn: () => {
        server.reads.push('status');
        return {};
      },
      queryKey: queueKeys.status({}),
    });
    stops.push(status.subscribe(() => undefined));
    await observeSection('now');
    await observeSection('next');
    server.reads = [];
  });

  afterEach(() => {
    vi.useRealTimers();
    for (const stop of stops.splice(0)) {
      stop();
    }
  });

  it('refreshes only the reads an item event can have changed', async () => {
    await observeSection('history');
    const refresher = createQueueRefresher(client, { leadMs: 5, throttleMs: 50 });
    server.reads = [];

    // An item of the running batch finishes with work left: if nothing of it starts next (a pause), it is in Up next.
    await refresher.refresh({ batchId: 'now-0', batchOpen: true, itemId: 1, kind: 'item', status: 'completed' });
    expect(server.reads.sort()).toEqual(['next:first', 'now:first', 'status']);

    server.reads = [];
    await refresher.refresh({ batchId: 'now-0', batchOpen: false, itemId: 2, kind: 'item', status: 'completed' });
    expect(server.reads.sort()).toEqual(['history:first', 'now:first', 'status']);

    // A batch's first item starting moves it out of Up next.
    server.reads = [];
    await refresher.refresh({ batchId: 'next-0', batchOpen: true, itemId: 3, kind: 'item', status: 'in_progress' });
    expect(server.reads.sort()).toEqual(['next:first', 'now:first', 'status']);

    // A pause-after mark set elsewhere shows on an Up next batch.
    server.reads = [];
    await refresher.refresh({ kind: 'processor' });
    expect(server.reads.sort()).toEqual(['next:first', 'now:first', 'status']);
  });

  it('keeps ten loaded History pages current under steady events with first-page reads only', async () => {
    server.pages.history = 10;
    const history = await observeSection('history');

    for (let page = 1; page < 10; page += 1) {
      await history.fetchNextPage();
    }

    const refresher = createQueueRefresher(client, { leadMs: 10, throttleMs: 200 });
    server.reads = [];
    vi.useFakeTimers();

    for (let event = 1; event <= 8; event += 1) {
      server.version = event;
      void refresher.refresh({ batchId: 'now-0', batchOpen: false, itemId: event, kind: 'item', status: 'completed' });
      await vi.advanceTimersByTimeAsync(80);
    }

    const updatedDuringEvents = (
      history.getCurrentResult().data?.pages[0]?.items[0] as { version?: number } | undefined
    )?.version;
    await vi.advanceTimersByTimeAsync(300);
    const historyReads = server.reads.filter((read) => read.startsWith('history'));

    expect(updatedDuringEvents).toBeGreaterThan(0);
    expect(historyReads.every((read) => read === 'history:first')).toBe(true);
    expect(historyReads.length).toBeLessThanOrEqual(5);
    expect(history.getCurrentResult().data?.pages).toHaveLength(10);
    expect(history.getCurrentResult().data?.pages[0]?.items[0]).toMatchObject({ version: 8 });
  });

  it('waits for an in-flight Load more, keeps its page, and then refreshes once', async () => {
    server.pages.history = 6;
    const history = await observeSection('history');
    const refresher = createQueueRefresher(client, { leadMs: 1, throttleMs: 50 });
    server.reads = [];

    const more = history.fetchNextPage();
    await sleep(5);
    const refreshed = refresher.refresh({ batchId: 'x', batchOpen: false, itemId: 1, kind: 'item', status: 'failed' });
    await more;
    await refreshed;

    expect(history.getCurrentResult().data?.pages.map((page: QueueBatchPage) => page.items[0]?.batchId)).toEqual([
      'history-0',
      'history-1',
    ]);
    expect(server.reads.filter((read) => read.startsWith('history'))).toEqual(['history:1', 'history:first']);
  });

  it('keeps a fresh first page when a Load more starts during the first-page read', async () => {
    server.pages.history = 6;
    const history = await observeSection('history');
    await history.fetchNextPage();
    const refresher = createQueueRefresher(client, { leadMs: 1, throttleMs: 50 });
    server.reads = [];
    server.version = 1;
    vi.useFakeTimers();

    const refreshed = refresher.refresh({ batchId: 'x', batchOpen: false, itemId: 1, kind: 'item', status: 'failed' });
    const historyReads = () => server.reads.filter((read) => read.startsWith('history'));
    await vi.advanceTimersByTimeAsync(8);
    expect(historyReads()).toEqual(['history:first']);
    const more = history.fetchNextPage({ cancelRefetch: false });
    await vi.advanceTimersByTimeAsync(200);
    await Promise.all([more, refreshed]);

    const pages = history.getCurrentResult().data?.pages ?? [];
    // The merge lost the race to the Load more, so History refetched its pages through the query.
    expect(historyReads()).toEqual(['history:first', 'history:2', 'history:first', 'history:1', 'history:2']);
    expect(pages.map((page) => page.items[0])).toEqual(
      [0, 1, 2].map((index) => ({ batchId: `history-${index}`, version: 1 }))
    );
  });

  it('refetches a short Up next whole, dropping a finished batch, and trims a long one to its first page', async () => {
    const pagesOf = (observer: Awaited<ReturnType<typeof observeSection>>) =>
      observer.getCurrentResult().data?.pages.map((page: QueueBatchPage) => page.items[0]?.batchId);
    server.pages.next = 6;
    const next = await observeSection('next');
    await next.refetch();
    await next.fetchNextPage();
    await next.fetchNextPage();
    const refresher = createQueueRefresher(client, { leadMs: 1, throttleMs: 1 });

    server.gone.add('next-1');
    await refresher.refresh({ batchId: 'next-1', batchOpen: false, itemId: 9, kind: 'item', status: 'canceled' });
    expect(pagesOf(next)).toEqual(['next-0', 'next-2', 'next-3']);

    await next.fetchNextPage();
    await next.fetchNextPage();
    expect(pagesOf(next)).toHaveLength(5);
    await refresher.refresh({ kind: 'order' });
    expect(pagesOf(next)).toEqual(['next-0']);
  });

  it('forgets settled groups, so per-item groups do not pile up', async () => {
    const refresher = createQueueRefresher(client, { leadMs: 1, throttleMs: 20 });

    for (let item = 1; item <= 40; item += 1) {
      await refresher.refresh({ batchId: `b${item}`, batchOpen: true, itemId: item, kind: 'item', status: 'pending' });
    }

    await sleep(30);
    await refresher.refresh({ kind: 'order' });
    expect(refresher.groupCount).toBeLessThanOrEqual(1);
  });
});
