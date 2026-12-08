import { getFilterCount, getQueueTabRows, QUEUE_FILTERS, QUEUE_TAB_PAGE } from '@features/queue/core/queueTabs';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { QueueServerItemDTO } from './serverTypes';

import { queueBackend } from './httpRealtimeQueueBackend';
import { queueKeys, queueReadModelOptions } from './queries';
import {
  getQueueListing,
  hasPendingQueueListRequest,
  queueListOptions,
  readQueueListExtension,
  requestQueueListPage,
  type QueueListExtension,
} from './queueList';
import { createQueueItemDTO, createQueueServer } from './queueServer.testing';

/** 100 finished items, one running, then 199 queued: the newest 50 are all queued, and the oldest of them runs next. */
const longQueue = (): QueueServerItemDTO[] =>
  Array.from({ length: 300 }, (_, index) => {
    const id = index + 1;
    const status =
      id <= 90 ? 'completed' : id <= 95 ? 'failed' : id <= 100 ? 'canceled' : id === 101 ? 'in_progress' : 'pending';

    return createQueueItemDTO(id, { batch_id: `batch-${String(id)}`, status });
  });

const readList = async (items: QueueServerItemDTO[]) => {
  accountLifecycle.activate('queue-list');
  const server = createQueueServer(items);
  vi.stubGlobal('fetch', server.fetch);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const signal = new AbortController().signal;
  const base = await client.fetchQuery(queueReadModelOptions(queueBackend, {}));
  const extension = await readQueueListExtension(queueBackend, {}, base, undefined, signal);

  return { base, client, extension, server, signal };
};

describe('queue list', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    accountLifecycle.invalidate();
  });

  it('lists a queue longer than the window in full, with the queued items that run next first under Active', async () => {
    const { base, extension } = await readList(longQueue());
    const listing = getQueueListing(base, extension);

    expect(listing.complete).toBe(true);
    for (const { id } of QUEUE_FILTERS) {
      const rows = getQueueTabRows(listing, id, 1_000, 0);

      expect(rows.hasMore).toBe(false);
      expect(rows.currentBatch.length + rows.rest.length).toBe(getFilterCount(listing.counts, id, 0));
    }

    const firstPage = getQueueTabRows(listing, 'active', QUEUE_TAB_PAGE, 0);
    expect([...firstPage.currentBatch, ...firstPage.rest].map(({ id }) => id)).toEqual(
      Array.from({ length: QUEUE_TAB_PAGE }, (_, index) => 101 + index)
    );
  });

  it('reads in full again only the items whose status changed', async () => {
    const items = longQueue();
    const { client, extension, server, signal } = await readList(items);
    // 150 is past the window, so the list holds its summary; 300 is in the read model's window.
    items[149]!.status = 'canceled';
    items[299]!.status = 'canceled';
    server.hydratedIds.length = 0;

    await client.invalidateQueries({ queryKey: queueKeys.readModel({}) });
    const base = await client.fetchQuery(queueReadModelOptions(queueBackend, {}));
    const refreshed = await readQueueListExtension(queueBackend, {}, base, extension, signal);
    const statusOf = (id: number) => getQueueListing(base, refreshed).items.find((item) => item.id === id)?.status;

    expect(server.hydratedIds).toEqual([[300]]);
    expect([statusOf(150), statusOf(300), statusOf(149)]).toEqual(['canceled', 'canceled', 'pending']);
  });

  it('refreshes a list paged past 1,000 ids with one head read, re-reading no covered id or finished item', async () => {
    const items = Array.from({ length: 1_500 }, (_, index) =>
      createQueueItemDTO(index + 1, { status: index === 1_499 ? 'in_progress' : 'completed' })
    );
    const { base, extension, server, signal } = await readList(items);
    const paged = await readQueueListExtension(queueBackend, {}, base, { ...extension, wantCovered: 1_100 }, signal);
    const requestsBefore = server.requests.length;

    const refreshed = await readQueueListExtension(queueBackend, {}, base, paged, signal);

    expect(server.requests.slice(requestsBefore)).toEqual(['GET item_ids?limit=100&order_dir=DESC']);
    expect(refreshed.covered).toBe(1_100);
  });

  it('stops loading pages on its own after a read fails, until a retry reads the page', async () => {
    accountLifecycle.activate('queue-list-page-failure');
    const server = createQueueServer(longQueue());
    let failFullReads = false;
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) =>
      failFullReads && String(input).includes('items_by_ids')
        ? Promise.resolve(new Response('{}', { status: 500 }))
        : server.fetch(input, init)
    );
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const options = queueListOptions(queueBackend, {}, queueReadModelOptions(queueBackend, {}));
    // The widget observes the list while it is open.
    const unsubscribe = new QueryObserver(client, options).subscribe(() => undefined);
    await vi.waitFor(() => expect(client.getQueryData(options.queryKey)).toBeDefined());
    const list = () => client.getQueryData<QueueListExtension>(options.queryKey);

    failFullReads = true;
    await expect(requestQueueListPage(client, {}, 'all', false)).rejects.toThrow();
    expect(hasPendingQueueListRequest(list())).toBe(true);

    const requestsAfterFailure = server.requests.length;
    await requestQueueListPage(client, {}, 'all', true);
    expect(server.requests.length).toBe(requestsAfterFailure);

    failFullReads = false;
    await requestQueueListPage(client, {}, 'all', false);
    expect(list()?.shown.all).toBe(2 * QUEUE_TAB_PAGE);
    expect(hasPendingQueueListRequest(list())).toBe(false);
    unsubscribe();
  });
});
