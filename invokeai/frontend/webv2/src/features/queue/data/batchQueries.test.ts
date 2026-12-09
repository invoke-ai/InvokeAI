import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient } from '@tanstack/react-query';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const transport = vi.hoisted(() => ({ apiFetchJson: vi.fn() }));

vi.mock('@platform/transport/http', () => transport);

import type { QueueBatchPage, QueueBatchSummary } from '@features/queue/core/lane';

import { pruneQueueHistory, retryQueueItemsBySelector } from './batchApi';
import {
  createQueueBatchSearchSource,
  mergeFirstBatchPage,
  queueBatchItemsOptions,
  queueBatchSectionOptions,
} from './batchQueries';

const page = (nextCursor: string | null) => ({
  items: [],
  next_cursor: nextCursor,
  totals: { all: 0, canceled: 0, failed: 0 },
});

describe('queue batch queries', () => {
  beforeEach(() => {
    accountLifecycle.activate('user-a');
    transport.apiFetchJson.mockReset();
  });

  it('keys each section by owner, origin prefix and, in history only, the status filter', () => {
    const mine = { owner: 'me' } as const;
    const keys = [
      queueBatchSectionOptions('history', mine).queryKey,
      queueBatchSectionOptions('history', mine, 'failed').queryKey,
      queueBatchSectionOptions('history', mine, 'canceled').queryKey,
      queueBatchSectionOptions('history', { owner: 'all' }).queryKey,
      queueBatchSectionOptions('history', { originPrefix: 'webv2:p:a:q:', owner: 'me' }).queryKey,
      queueBatchSectionOptions('next', mine).queryKey,
      queueBatchSectionOptions('now', mine).queryKey,
    ];

    expect(new Set(keys.map((key) => JSON.stringify(key))).size).toBe(keys.length);
    expect(queueBatchSectionOptions('next', mine, 'failed').queryKey).toEqual(keys[5]);
  });

  it('pages with the cursor the server returned', async () => {
    const client = new QueryClient();
    const options = queueBatchSectionOptions('history', { originPrefix: 'webv2:p:a:q:', owner: 'me' }, 'failed');

    transport.apiFetchJson.mockResolvedValueOnce(page('cursor-2')).mockResolvedValueOnce(page(null));

    const data = await client.fetchInfiniteQuery({ ...options, pages: 3 });
    const urls = transport.apiFetchJson.mock.calls.map(([url]) => new URL(String(url), 'http://localhost'));

    expect(data.pages).toHaveLength(2);
    expect(urls.map((url) => url.searchParams.get('cursor'))).toEqual([null, 'cursor-2']);
    expect(Object.fromEntries(urls[0]!.searchParams)).toEqual({
      limit: '30',
      origin_prefix: 'webv2:p:a:q:',
      owner: 'me',
      section: 'history',
      status: 'failed',
    });
  });

  it('keeps the shown rows across a History filter change, never across scopes', () => {
    const shown = { pageParams: [null], pages: [] };
    const placeholder = queueBatchSectionOptions('history', { owner: 'me' }, 'failed').placeholderData as (
      previous: unknown,
      previousQuery: { queryKey: readonly unknown[] }
    ) => unknown;

    expect(placeholder(shown, { queryKey: queueBatchSectionOptions('history', { owner: 'me' }).queryKey })).toBe(shown);
    expect(
      placeholder(shown, { queryKey: queueBatchSectionOptions('history', { owner: 'all' }, 'failed').queryKey })
    ).toBeUndefined();
  });

  it("names the row's owner in an item read only when asked: a legacy batch id can belong to two accounts", async () => {
    const client = new QueryClient();
    transport.apiFetchJson.mockResolvedValue({ items: [], next_cursor: null, total: 0 });

    await client.fetchInfiniteQuery(queueBatchItemsOptions('b1', 'user-2', 'open'));
    await client.fetchInfiniteQuery(queueBatchItemsOptions('b1', null, 'open'));

    const params = transport.apiFetchJson.mock.calls.map(([url]) =>
      Object.fromEntries(new URL(String(url), 'http://localhost').searchParams)
    );

    expect(params).toEqual([
      { group: 'open', limit: '50', user_id: 'user-2' },
      { group: 'open', limit: '50' },
    ]);
  });

  it('sends the history filter to history alone: the server refuses it for Now and Next', async () => {
    const client = new QueryClient();
    transport.apiFetchJson.mockResolvedValue(page(null));

    for (const section of ['now', 'next'] as const) {
      await client.fetchInfiniteQuery(queueBatchSectionOptions(section, { owner: 'me' }, 'failed'));
    }

    const urls = transport.apiFetchJson.mock.calls.map(([url]) => new URL(String(url), 'http://localhost'));

    expect(urls.map((url) => url.searchParams.get('section'))).toEqual(['now', 'next']);
    expect(urls.map((url) => url.searchParams.has('status'))).toEqual([false, false]);
  });

  it('leaves utility jobs out of every retry selector', async () => {
    transport.apiFetchJson.mockResolvedValue({ retried_item_ids: [] });

    await retryQueueItemsBySelector({ statuses: ['failed'] });

    const [, init] = transport.apiFetchJson.mock.calls[0] as [string, RequestInit];

    expect(JSON.parse(String(init.body))).toEqual({
      batch_id: null,
      except_origin_prefixes: ['webv2:util:'],
      origin_prefix: null,
      statuses: ['failed'],
    });
  });

  it('searches the loaded pages, reading only a section not loaded, once per source', async () => {
    const client = new QueryClient();
    const scope = { owner: 'me' } as const;
    const loaded = (batchId: string): QueueBatchPage => ({
      items: [{ batchId } as QueueBatchSummary],
      nextCursor: null,
      totals: { all: 1, canceled: 0, failed: 0 },
    });

    client.setQueryData(queueBatchSectionOptions('now', scope).queryKey, { pageParams: [null], pages: [loaded('n')] });
    client.setQueryData(queueBatchSectionOptions('history', scope).queryKey, {
      pageParams: [null, 'c'],
      pages: [loaded('h1'), loaded('h2')],
    });
    transport.apiFetchJson.mockResolvedValue({ ...page(null), items: [] });

    const search = createQueueBatchSearchSource(client, scope);
    const found = await search();
    await search();

    expect(found.map(({ batch, section }) => `${section}:${batch.batchId}`)).toEqual([
      'now:n',
      'history:h1',
      'history:h2',
    ]);
    expect(
      transport.apiFetchJson.mock.calls.map(([url]) =>
        new URL(String(url), 'http://localhost').searchParams.get('section')
      )
    ).toEqual(['next']);
  });

  it("clears history within the lane's scope: the viewer's own unless it is everyone's, in the project when scoped", async () => {
    transport.apiFetchJson.mockResolvedValue({});

    await pruneQueueHistory({ originPrefix: 'webv2:p:a:q:', owner: 'me' });
    await pruneQueueHistory({ owner: 'all' });

    const params = transport.apiFetchJson.mock.calls.map(([url, init]) => {
      const parsed = new URL(String(url), 'http://localhost');
      return [parsed.pathname.split('/').pop(), (init as RequestInit).method, Object.fromEntries(parsed.searchParams)];
    });

    expect(params).toEqual([
      ['prune', 'PUT', { origin_prefix: 'webv2:p:a:q:', owner: 'me' }],
      ['prune', 'PUT', { owner: 'all' }],
    ]);
  });
});

describe('first page merge', () => {
  const batches = (...ids: string[]) => ids.map((batchId) => ({ batchId }) as QueueBatchSummary);
  const pageOf = (items: QueueBatchSummary[], nextCursor: string | null): QueueBatchPage => ({
    items,
    nextCursor,
    totals: { all: 9, canceled: 0, failed: 0 },
  });
  const loaded = {
    pageParams: [null, 'after-d'],
    pages: [pageOf(batches('a', 'b', 'c', 'd'), 'after-d'), pageOf(batches('e', 'f'), 'after-f')],
  };
  const ids = (data: ReturnType<typeof mergeFirstBatchPage>) =>
    data.pages.map((merged) => merged.items.map(({ batchId }) => batchId));

  it('keeps the loaded batches below the last shared one, drops those that left above it, and pages on', () => {
    const merged = mergeFirstBatchPage(loaded, pageOf(batches('new', 'a', 'c', 'd'), 'after-d2'));

    expect(ids(merged)).toEqual([
      ['new', 'a', 'c', 'd'],
      ['e', 'f'],
    ]);
    expect(merged.pages.at(-1)?.nextCursor).toBe('after-f');
    // A batch pushed off the fresh first page stays rather than leaving a gap.
    expect(ids(mergeFirstBatchPage(loaded, pageOf(batches('x', 'y', 'a', 'b'), 'after-b')))).toEqual([
      ['x', 'y', 'a', 'b'],
      ['c', 'd'],
      ['e', 'f'],
    ]);
  });

  it('resets to the fresh page when nothing loaded can be placed after it', () => {
    expect(ids(mergeFirstBatchPage(loaded, pageOf(batches('p', 'q', 'r', 's'), 'after-s')))).toEqual([
      ['p', 'q', 'r', 's'],
    ]);
  });
});
