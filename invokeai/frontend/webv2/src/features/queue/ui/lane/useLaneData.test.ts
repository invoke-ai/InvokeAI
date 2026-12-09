import type { QueueBatchPage, QueueBatchSummary } from '@features/queue/core/lane';

import { queueBatchKeys } from '@features/queue/data/batchQueries';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient } from '@tanstack/react-query';
import { describe, expect, it } from 'vitest';

import { countRetryableFailed, getStickyNowStore } from './useLaneData';

const page = (origins: (string | null)[], failed: number): QueueBatchPage => ({
  items: origins.map((origin, index) => ({ batchId: `b${index}`, origin }) as QueueBatchSummary),
  nextCursor: null,
  totals: { all: origins.length, canceled: 0, failed },
});

describe('Retry all failed count', () => {
  it('counts only the failed batches a retry reaches, and nothing it cannot count whole', () => {
    const failed = [page(['webv2:p:a:q:1', 'webv2:util:upscale', null], 3)];

    expect(countRetryableFailed(failed, { hasNextPage: false, isProject: false })).toBe(2);
    expect(countRetryableFailed(failed, { hasNextPage: true, isProject: false })).toBeNull();
    expect(countRetryableFailed([page([], 4)], { hasNextPage: true, isProject: true })).toBe(4);
  });
});

describe('sticky Now store', () => {
  const scope = { owner: 'me' } as const;
  const castle = { batchId: 'castle', userId: 'ada' } as QueueBatchSummary;
  const setSection = (client: QueryClient, key: readonly unknown[], items: QueueBatchSummary[]) =>
    client.setQueryData(key, { pageParams: [null], pages: [{ items, nextCursor: null, totals: {} }] });
  const shownIds = (store: ReturnType<typeof getStickyNowStore>) =>
    store.getSnapshot().batches.map((batch) => batch.batchId);

  it('holds only while watched, lets go once any History read shows it, and forgets on an account change', () => {
    accountLifecycle.activate('ada');
    const client = new QueryClient();
    const store = getStickyNowStore(client, scope);
    const hold = () => {
      setSection(client, queueBatchKeys.section('now', scope), [castle]);
      setSection(client, queueBatchKeys.section('now', scope), []);
    };
    let stop = store.subscribe(() => undefined);

    hold();
    expect(shownIds(store)).toEqual(['castle']);
    // The lane shows a filtered History; that read counts.
    setSection(client, queueBatchKeys.section('history', scope, 'failed'), [castle]);
    expect(shownIds(store)).toEqual([]);

    client.removeQueries({ queryKey: queueBatchKeys.section('history', scope, 'failed') });
    hold();
    stop();
    expect(shownIds(store)).toEqual([]);

    stop = store.subscribe(() => undefined);
    hold();
    accountLifecycle.activate('grace');
    expect(shownIds(store)).toEqual([]);
    stop();
  });
});
