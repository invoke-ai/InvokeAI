import type { QueueBackendPort } from '@features/queue/core/types';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient } from '@tanstack/react-query';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { queueBackend } from './httpRealtimeQueueBackend';
import { queueKeys, queueStatusOptions } from './queries';
import { createQueueRefresher } from './queueRefresh';
import { createQueueItemDTO, createQueueServer } from './queueServer.testing';

const status = {
  processor: { isProcessing: false, isStarted: true },
  queue: { canceled: 0, completed: 0, failed: 0, inProgress: 0, pending: 0, queueId: 'default', total: 0, waiting: 0 },
};

describe('queue status query', () => {
  it('keys each origin prefix apart and is reached by a full refresh', async () => {
    const readStatus = vi.fn().mockResolvedValue(status);
    const backend = { readStatus } as unknown as QueueBackendPort;
    const client = new QueryClient();
    const scope = { originPrefix: 'webv2:p:one:q:' };

    await client.fetchQuery(queueStatusOptions(backend, scope));
    await client.fetchQuery(queueStatusOptions(backend, {}));
    await client.fetchQuery(queueStatusOptions(backend, {}));
    await createQueueRefresher(client).refreshAll();

    expect(readStatus).toHaveBeenCalledTimes(2);
    expect(client.getQueryState(queueKeys.status(scope))?.isInvalidated).toBe(true);
    expect(client.getQueryState(queueKeys.status({}))?.isInvalidated).toBe(true);
  });

  it('does not publish a read that lands after its account epoch expires', async () => {
    accountLifecycle.activate('user-a');
    let resolveStatus!: (value: typeof status) => void;
    const backend = {
      readStatus: () =>
        new Promise((resolve) => {
          resolveStatus = resolve;
        }),
    } as unknown as QueueBackendPort;
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const oldRead = client.fetchQuery(queueStatusOptions(backend, {}));

    accountLifecycle.invalidate();
    accountLifecycle.activate('user-b');
    resolveStatus(status);

    await expect(oldRead).rejects.toThrow('no longer active');
  });
});

describe('active item ids at the transport boundary', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    accountLifecycle.invalidate();
  });

  it.each([1, 55])('retains %s required waiting roots only in scoped active IDs', async (requiredCount) => {
    accountLifecycle.activate('queue-active-root-retention');
    const originPrefix = 'webv2:p:project-a:q:';
    const parents = Array.from({ length: 60 }, (_, index) => index + 1);
    const roots = parents.slice(0, requiredCount);
    const children = roots.map((id) => id + 60);
    const server = createQueueServer([
      ...parents.map((id) => createQueueItemDTO(id, { origin: `${originPrefix}run`, status: 'waiting' })),
      ...roots.map((id) =>
        createQueueItemDTO(id + 60, {
          origin: `${originPrefix}run`,
          parent_item_id: id,
          root_item_id: id,
          status: 'in_progress',
        })
      ),
    ]);
    vi.stubGlobal('fetch', server.fetch);

    const scoped = await queueBackend.readActiveItemIds({ originPrefix });
    const ordinary = parents
      .slice(requiredCount)
      .reverse()
      .slice(0, Math.max(0, 50 - requiredCount));
    expect(scoped.itemIds).toEqual([
      ...[...children].reverse(),
      ...[...roots, ...ordinary].sort((left, right) => right - left),
    ]);
    expect(scoped.executingRootItemIds).toEqual(roots);

    const unscoped = await queueBackend.readActiveItemIds({});
    expect(unscoped.itemIds).toEqual([...children.reverse(), ...parents.slice(-50).reverse()]);
    expect(unscoped.executingRootItemIds).toBeNull();
  });

  it.each([true, 'html'] as const)(
    'reads no active ids from an older backend without the route (%s), and asks again next time',
    async (legacyResponse) => {
      accountLifecycle.activate('queue-legacy-active-ids');
      const server = createQueueServer([createQueueItemDTO(1, { status: 'in_progress' })], {
        predatesActiveIdsEndpoint: legacyResponse,
      });
      vi.stubGlobal('fetch', server.fetch);

      expect((await queueBackend.readActiveItemIds({})).itemIds).toEqual([]);
      expect((await queueBackend.readActiveItemIds({ originPrefix: 'webv2:p:a:q:' })).itemIds).toEqual([]);
      expect(server.requests.filter((request) => request.startsWith('GET active_ids'))).toHaveLength(2);

      const controller = new AbortController();
      controller.abort();
      await expect(queueBackend.readActiveItemIds({}, controller.signal)).rejects.toMatchObject({
        name: 'AbortError',
      });
    }
  );

  it.each([403, 500])('does not hide HTTP %s errors from the active IDs endpoint', async (status) => {
    accountLifecycle.activate('queue-active-ids-error');
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve(
          new Response('{"detail":"Request failed"}', {
            headers: { 'content-type': 'application/json' },
            status,
          })
        )
      )
    );
    await expect(queueBackend.readActiveItemIds({}, undefined)).rejects.toMatchObject({ status });
    await expect(queueBackend.readActiveItemIds({}, undefined)).rejects.toMatchObject({ status });
  });

  it('does not treat malformed JSON from the active IDs endpoint as an unsupported route', async () => {
    accountLifecycle.activate('queue-active-ids-malformed');
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve(
          new Response('{', {
            headers: { 'content-type': 'application/json' },
            status: 200,
          })
        )
      )
    );
    await expect(queueBackend.readActiveItemIds({}, undefined)).rejects.toBeInstanceOf(SyntaxError);
    await expect(queueBackend.readActiveItemIds({}, undefined)).rejects.toBeInstanceOf(SyntaxError);
  });

  it('reads Home counts with a single status request and no item reads', async () => {
    accountLifecycle.activate('queue-transport-status');
    const server = createQueueServer(
      Array.from({ length: 1_000 }, (_, index) =>
        createQueueItemDTO(index + 1, { status: index === 999 ? 'in_progress' : 'completed' })
      )
    );
    vi.stubGlobal('fetch', server.fetch);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    const read = await client.fetchQuery(queueStatusOptions(queueBackend, {}));

    expect(server.requests).toEqual(['GET status']);
    expect(read.queue).toMatchObject({ completed: 999, inProgress: 1, total: 1_000 });
  });
});
