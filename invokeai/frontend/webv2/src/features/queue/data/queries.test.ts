import type { QueueBackendPort, QueueCounts, QueueItemReadModel, QueueReadModel } from '@features/queue/core/types';

import { getCurrentBatchItems } from '@features/queue/core/queueTabs';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { queueBackend } from './httpRealtimeQueueBackend';
import {
  applyQueueItemStatusChange,
  applyQueueItemStatusGuess,
  applyQueueItemStatusToReadModels,
  invalidateQueueQueries,
  QUEUE_RECENT_WINDOW,
  queueKeys,
  queueReadModelOptions,
  queueStatusOptions,
  removeDeletedQueueResultImages,
} from './queries';
import { createQueueItemDTO, createQueueServer } from './queueServer.testing';

const createBackend = (): QueueBackendPort => ({
  cancelQueueItems: vi.fn(),
  cancelQueueItemsByBatchIds: vi.fn(),
  cancelBatch: vi.fn(),
  clearFinishedItems: vi.fn(),
  readItemDetail: vi.fn(),
  cancelItem: vi.fn(),
  cancelScopedItems: vi.fn(),
  clearFailedItems: vi.fn(),
  clearItems: vi.fn(),
  emit: vi.fn(),
  enqueueGenerate: vi.fn(),
  enqueueWorkflow: vi.fn(),
  getItem: vi.fn(),
  getResultImages: vi.fn(),
  getResultVideoNames: vi.fn().mockResolvedValue([]),
  getResultVideos: vi.fn().mockResolvedValue([]),
  listItems: vi.fn(),
  on: vi.fn(),
  onConnectionChange: vi.fn(),
  pauseProcessor: vi.fn(),
  readCurrent: vi.fn().mockResolvedValue(null),
  readItemIds: vi.fn().mockResolvedValue({ itemIds: [2, 1] }),
  readActiveItemIds: vi.fn().mockResolvedValue({ itemIds: [] }),
  readItemsById: vi.fn().mockResolvedValue([
    { batchId: 'batch', createdAt: '', id: 2, resultImageNames: [], sessionId: 's2', status: 'pending', updatedAt: '' },
    {
      batchId: 'batch',
      createdAt: '',
      id: 1,
      resultImageNames: [],
      sessionId: 's1',
      status: 'completed',
      updatedAt: '',
    },
  ]),
  readNext: vi.fn().mockResolvedValue(null),
  readStatus: vi.fn().mockResolvedValue({
    processor: { isProcessing: false, isStarted: true },
    queue: { canceled: 0, completed: 1, failed: 0, inProgress: 0, pending: 1, queueId: 'default', total: 2 },
  }),
  retryItems: vi.fn(),
  resumeProcessor: vi.fn(),
  claimItemDelivery: vi.fn(),
});

describe('queue queries', () => {
  it('deduplicates concurrent reads and serves fresh cached data', async () => {
    const backend = createBackend();
    const client = new QueryClient();
    const options = queueReadModelOptions(backend, {});

    const [first, second] = await Promise.all([client.fetchQuery(options), client.fetchQuery(options)]);
    const cached = await client.fetchQuery(options);

    expect(first).toBe(second);
    expect(cached).toBe(first);
    expect(backend.readStatus).toHaveBeenCalledTimes(1);
    expect(backend.readItemsById).toHaveBeenCalledWith([2, 1], expect.any(AbortSignal));
  });

  it('keeps project-scoped queue reads in distinct cache entries', async () => {
    const backend = createBackend();
    const client = new QueryClient();

    await client.fetchQuery(queueReadModelOptions(backend, { originPrefix: 'webv2:p:one:q:' }));
    await client.fetchQuery(queueReadModelOptions(backend, { originPrefix: 'webv2:p:two:q:' }));

    expect(client.getQueryData(queueKeys.readModel({ originPrefix: 'webv2:p:one:q:' }))).toBeDefined();
    expect(client.getQueryData(queueKeys.readModel({ originPrefix: 'webv2:p:two:q:' }))).toBeDefined();
    expect(backend.readStatus).toHaveBeenCalledTimes(2);
  });

  it('invalidates every scoped read model and status read through the feature key', async () => {
    const backend = createBackend();
    const client = new QueryClient();
    const scope = { originPrefix: 'webv2:p:one:q:' };

    await client.fetchQuery(queueReadModelOptions(backend, scope));
    await client.fetchQuery(queueStatusOptions(backend, {}));
    await invalidateQueueQueries(client);

    expect(client.getQueryState(queueKeys.readModel(scope))?.isInvalidated).toBe(true);
    expect(client.getQueryState(queueKeys.status({}))?.isInvalidated).toBe(true);
  });

  it('does not continue or publish a read after its account epoch expires', async () => {
    accountLifecycle.activate('user-a');
    const backend = createBackend();
    const onRead = vi.fn();
    let resolveStatus: ((value: Awaited<ReturnType<QueueBackendPort['readStatus']>>) => void) | undefined;

    vi.mocked(backend.readStatus).mockReturnValueOnce(
      new Promise((resolve) => {
        resolveStatus = resolve;
      })
    );
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const oldRead = client.fetchQuery(queueReadModelOptions(backend, {}, onRead));

    accountLifecycle.invalidate();
    accountLifecycle.activate('user-b');
    resolveStatus?.({
      processor: { isProcessing: false, isStarted: true },
      queue: {
        canceled: 0,
        completed: 0,
        failed: 0,
        inProgress: 0,
        pending: 0,
        queueId: 'default',
        total: 0,
        waiting: 0,
      },
    });

    await expect(oldRead).rejects.toThrow('no longer active');
    expect(backend.readItemsById).not.toHaveBeenCalled();
    expect(onRead).not.toHaveBeenCalled();
  });
});

describe('queue reads at the transport boundary', () => {
  // Ids ascend with age; the newest item is the one running.
  const queueOf = (size: number) =>
    Array.from({ length: size }, (_, index) =>
      createQueueItemDTO(index + 1, { status: index === size - 1 ? 'in_progress' : 'completed' })
    );

  afterEach(() => {
    vi.unstubAllGlobals();
    accountLifecycle.invalidate();
  });

  it.each([
    { predatesItemIdsLimit: false, size: 60 },
    { predatesItemIdsLimit: false, size: 1_000 },
    // An older server ignores the limit and answers with every id.
    { predatesItemIdsLimit: true, size: 1_000 },
  ])(
    'refreshes a $size-item read model with one window-sized id read and one hydration of at most the window (server predates the limit: $predatesItemIdsLimit)',
    async ({ predatesItemIdsLimit, size }) => {
      accountLifecycle.activate('queue-transport-reads');
      const server = createQueueServer(queueOf(size), { predatesItemIdsLimit });
      vi.stubGlobal('fetch', server.fetch);
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      const window = Array.from({ length: QUEUE_RECENT_WINDOW }, (_, index) => size - index);

      const model = await client.fetchQuery(queueReadModelOptions(queueBackend, {}));

      expect([...server.requests].sort()).toEqual([
        'GET active_ids',
        'GET current',
        'GET item_ids?limit=50&order_dir=DESC',
        'GET next',
        'GET status',
        'POST items_by_ids',
      ]);
      expect(server.hydratedIds).toEqual([window]);
      expect(model.items.map((item) => item.id)).toEqual(window);
      expect(model.current?.id).toBe(size);
    }
  );

  it('preserves enqueue order within recent batches and appends older executing items', async () => {
    accountLifecycle.activate('queue-batch-order');
    const items = [
      createQueueItemDTO(1, { status: 'in_progress' }),
      ...[2, 3, 4].map((id) => createQueueItemDTO(id, { created_at: '2026-01-02T00:00:00Z' })),
      ...[5, 6, 7].map((id) => createQueueItemDTO(id, { created_at: '2026-01-03T00:00:00Z' })),
      ...Array.from({ length: 44 }, (_, index) =>
        createQueueItemDTO(index + 8, { created_at: '2026-01-04T00:00:00Z' })
      ),
    ];
    const server = createQueueServer(items);
    vi.stubGlobal('fetch', server.fetch);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const model = await client.fetchQuery(queueReadModelOptions(queueBackend, {}));
    const expected = [...Array.from({ length: 44 }, (_, index) => index + 8), 5, 6, 7, 2, 3, 4, 1];
    expect(server.hydratedIds).toEqual([expected]);
    expect(model.items.map((item) => item.id)).toEqual(expected);
  });

  it('bounds waiting-parent hydration without hiding older executing items', async () => {
    accountLifecycle.activate('queue-many-waiting');
    const items = [
      createQueueItemDTO(1, { status: 'in_progress' }),
      createQueueItemDTO(2, { status: 'in_progress' }),
      ...Array.from({ length: 2_500 }, (_, index) => createQueueItemDTO(index + 3, { status: 'waiting' })),
      ...Array.from({ length: 50 }, (_, index) => createQueueItemDTO(index + 2_503, { status: 'pending' })),
    ];
    const server = createQueueServer(items);
    vi.stubGlobal('fetch', server.fetch);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const model = await client.fetchQuery(queueReadModelOptions(queueBackend, {}));
    expect(server.hydratedIds).toHaveLength(1);
    expect(model.items).toHaveLength(102);
    expect(model.items.filter((item) => item.status === 'in_progress').map((item) => item.id)).toEqual([2, 1]);
    expect(model.items.filter((item) => item.status === 'waiting')).toHaveLength(50);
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

  it('recovers older running GPU jobs and waiting parents outside recent history', async () => {
    accountLifecycle.activate('queue-active-ids');
    const projectA = 'webv2:p:project-a:q:';
    const items = [
      createQueueItemDTO(1, { batch_id: 'batch-a', origin: `${projectA}run-a`, status: 'in_progress' }),
      createQueueItemDTO(2, { batch_id: 'batch-b', origin: `${projectA}run-b`, status: 'in_progress' }),
      createQueueItemDTO(3, { batch_id: 'batch-parent', origin: `${projectA}parent`, status: 'waiting' }),
      ...Array.from({ length: QUEUE_RECENT_WINDOW }, (_, index) =>
        createQueueItemDTO(index + 4, { batch_id: 'batch-new', origin: `${projectA}queued`, status: 'pending' })
      ),
      createQueueItemDTO(54, { batch_id: 'batch-foreign', origin: 'webv2:p:project-b:q:run', status: 'in_progress' }),
    ];
    const server = createQueueServer(items);
    vi.stubGlobal('fetch', server.fetch);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    const scoped = await client.fetchQuery(queueReadModelOptions(queueBackend, { originPrefix: projectA }));
    const running = getCurrentBatchItems(scoped).filter((item) => item.status === 'in_progress');

    expect(running.map((item) => item.id)).toEqual([1, 2]);
    expect(scoped.items.find((item) => item.id === 3)?.status).toBe('waiting');
    expect(scoped.items.some((item) => item.id === 54)).toBe(false);
    expect(server.requests).toContain(`GET active_ids?origin_prefix=${encodeURIComponent(projectA)}`);
    const expectedIds = [...Array.from({ length: 50 }, (_, index) => 53 - index), 2, 1, 3];
    expect(server.hydratedIds).toEqual([expectedIds]);
    expect(scoped.items.map((item) => item.id)).toEqual(expectedIds);
  });

  it.each([true, 'html'] as const)(
    'keeps the 50-item hydration bound when an older backend has no active_ids endpoint (%s)',
    async (legacyResponse) => {
      accountLifecycle.activate('queue-legacy-active-ids');
      const server = createQueueServer(queueOf(1_000), {
        predatesItemIdsLimit: true,
        predatesActiveIdsEndpoint: legacyResponse,
      });
      vi.stubGlobal('fetch', server.fetch);
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

      const model = await client.fetchQuery(queueReadModelOptions(queueBackend, {}));

      expect(server.requests).toContain('GET active_ids');
      expect(server.hydratedIds).toHaveLength(1);
      expect(server.hydratedIds[0]).toHaveLength(QUEUE_RECENT_WINDOW);
      expect(model.items).toHaveLength(QUEUE_RECENT_WINDOW);
      expect(model.current?.id).toBe(1_000);

      // Every read may retry the optional endpoint; a transient failure must not disable it.
      await client.invalidateQueries({ queryKey: queueKeys.all });
      await client.fetchQuery(queueReadModelOptions(queueBackend, {}));

      const scoped = await queueBackend.readActiveItemIds({ originPrefix: 'webv2:p:another-project:q:' }, undefined);
      expect(scoped.itemIds).toEqual([]);
      expect(server.requests.filter((request) => request.startsWith('GET active_ids'))).toHaveLength(3);
      // The refresh keeps the items it holds: none changed status.
      expect(server.hydratedIds).toHaveLength(1);

      // Fallback must still respect cancellation.
      const controller = new AbortController();
      controller.abort();
      await expect(queueBackend.readActiveItemIds({}, controller.signal)).rejects.toMatchObject({
        name: 'AbortError',
      });

      // Recover without requiring a logout or account change.
      const upgradedServer = createQueueServer(queueOf(1_000));
      vi.stubGlobal('fetch', upgradedServer.fetch);

      const upgraded = await queueBackend.readActiveItemIds({}, undefined);
      expect(upgraded.itemIds).toEqual([1_000]);
      expect(upgradedServer.requests).toContain('GET active_ids');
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
    const server = createQueueServer(queueOf(1_000));
    vi.stubGlobal('fetch', server.fetch);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    const status = await client.fetchQuery(queueStatusOptions(queueBackend, {}));

    expect(server.requests).toEqual(['GET status']);
    expect(status.queue).toMatchObject({ completed: 999, inProgress: 1, total: 1_000 });
  });
});

describe('refreshes after events and guesses', () => {
  const change = (status: QueueItemReadModel['status']) => ({
    item: {
      batchId: 'batch',
      createdAt: '',
      id: 1,
      resultImageNames: [],
      sessionId: 'session-1',
      status,
      updatedAt: '',
    },
    queueCounts: null,
  });
  const finishWithResult = (item: ReturnType<typeof createQueueItemDTO>) =>
    Object.assign(item, {
      session: { results: { output: { image: { image_name: 'done.png' } } } },
      status: 'completed',
    });

  const readRunningItem = async () => {
    accountLifecycle.activate('queue-refresh-provenance');
    const items = [createQueueItemDTO(1, { status: 'in_progress' })];
    const server = createQueueServer(items);
    vi.stubGlobal('fetch', server.fetch);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await client.fetchQuery(queueReadModelOptions(queueBackend, {}));
    const refresh = async () => {
      await invalidateQueueQueries(client);
      return (await client.fetchQuery(queueReadModelOptions(queueBackend, {}))).items[0];
    };

    return { client, item: items[0]!, refresh };
  };

  afterEach(() => {
    vi.unstubAllGlobals();
    accountLifecycle.invalidate();
  });

  it("reads a finished item's results after the event that finished it", async () => {
    const { client, item, refresh } = await readRunningItem();

    finishWithResult(item);
    applyQueueItemStatusToReadModels(client, change('completed'));

    expect(await refresh()).toMatchObject({ resultImageNames: ['done.png'], status: 'completed' });
  });

  it('takes what the server says over a cancel guess it contradicts', async () => {
    const { client, item, refresh } = await readRunningItem();
    const guess = applyQueueItemStatusGuess(client, change('canceled'));

    finishWithResult(item);

    expect(await refresh()).toMatchObject({ resultImageNames: ['done.png'], status: 'completed' });
    guess.settle();
  });

  it('reads in full an item an event introduced while the queue was idle, once', async () => {
    accountLifecycle.activate('queue-refresh-introduced');
    const items: ReturnType<typeof createQueueItemDTO>[] = [];
    const server = createQueueServer(items);
    vi.stubGlobal('fetch', server.fetch);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await client.fetchQuery(queueReadModelOptions(queueBackend, {}));

    items.push(createQueueItemDTO(1, { status: 'in_progress', user_display_name: 'Ada' }));
    applyQueueItemStatusToReadModels(client, change('in_progress'));
    await invalidateQueueQueries(client);
    const first = await client.fetchQuery(queueReadModelOptions(queueBackend, {}));
    await invalidateQueueQueries(client);
    await client.fetchQuery(queueReadModelOptions(queueBackend, {}));

    expect(first.items[0]).toMatchObject({ hydration: 'full', userDisplayName: 'Ada' });
    expect(server.hydratedIds).toEqual([[1]]);
  });

  it('shows an item still running after a failed cancel, though a read came between', async () => {
    const { client, refresh } = await readRunningItem();
    const guess = applyQueueItemStatusGuess(client, change('canceled'));

    expect((await refresh())?.status).toBe('in_progress');
    // The read replaced the guess, so there is nothing left to put back.
    expect(guess.revert()).toBe(false);
    expect(client.getQueryData<QueueReadModel>(queueKeys.readModel({}))?.items[0]?.status).toBe('in_progress');
  });
});

describe('deleted result images', () => {
  const project = { originPrefix: 'webv2:p:one:q:' };
  const key = queueKeys.readModel({});
  const resultsOf = (client: QueryClient, scope = {}) =>
    client.getQueryData<QueueReadModel>(queueKeys.readModel(scope))?.items[0]?.resultImageNames;
  // The server keeps answering with the result: a read from before the delete, or an item the refresh never reads again.
  const readFinishedItem = async () => {
    accountLifecycle.activate('queue-deleted-results');
    const server = createQueueServer([
      createQueueItemDTO(1, {
        origin: `${project.originPrefix}run`,
        session: { results: { output: { image: { image_name: 'done.png' } } } },
      }),
    ]);
    const reads = { failing: false, held: null as Promise<void> | null };
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      await reads.held;
      init?.signal?.throwIfAborted();
      return reads.failing ? new Response('{}', { status: 500 }) : server.fetch(input, init);
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const options = queueReadModelOptions(queueBackend, {});

    await client.fetchQuery(options);
    await client.fetchQuery(queueReadModelOptions(queueBackend, project));

    return {
      client,
      holdReads: () => {
        let release = () => {};
        reads.held = new Promise((resolve) => {
          release = resolve;
        });
        return release;
      },
      options,
      reads,
    };
  };

  afterEach(() => {
    vi.unstubAllGlobals();
    accountLifecycle.invalidate();
  });

  it('drops a deleted image from a finished item in every loaded read model, and a refresh does not restore it', async () => {
    const { client, options } = await readFinishedItem();
    const state = client.getQueryState(key);

    removeDeletedQueueResultImages(client, ['other.png']);
    expect(client.getQueryState(key)).toBe(state);

    removeDeletedQueueResultImages(client, ['done.png']);

    expect([resultsOf(client), resultsOf(client, project)]).toEqual([[], []]);
    await invalidateQueueQueries(client);
    await client.fetchQuery(options);
    expect(resultsOf(client)).toEqual([]);
  });

  it('stays dropped when a read that was in flight during the delete lands', async () => {
    const { client, holdReads, options } = await readFinishedItem();
    await invalidateQueueQueries(client);
    const release = holdReads();
    const reading = client.fetchQuery(options);

    removeDeletedQueueResultImages(client, ['done.png']);
    release();
    await reading;

    expect(resultsOf(client)).toEqual([]);
  });

  it('stays dropped when that read is cancelled instead, as its last observer leaving does', async () => {
    const { client, holdReads, options } = await readFinishedItem();
    const release = holdReads();
    const leave = new QueryObserver(client, options).subscribe(() => undefined);
    // Refetches the observed read model, which waits on the held reads.
    void invalidateQueueQueries(client);

    removeDeletedQueueResultImages(client, ['done.png']);
    leave();
    release();

    await vi.waitFor(() => expect(resultsOf(client)).toEqual([]));
  });

  it('changes the data alone: a query whose refresh failed keeps its error and stays due a read', async () => {
    const { client, options, reads } = await readFinishedItem();
    reads.failing = true;
    await invalidateQueueQueries(client);
    await client.fetchQuery(options).catch(() => undefined);
    const { dataUpdatedAt, error } = client.getQueryState(key)!;

    removeDeletedQueueResultImages(client, ['done.png']);

    expect(resultsOf(client)).toEqual([]);
    expect(client.getQueryState(key)).toMatchObject({ dataUpdatedAt, error, isInvalidated: true, status: 'error' });
  });
});

describe('applyQueueItemStatusChange', () => {
  const PROJECT = 'webv2:p:project-1:q:';
  const item = (
    id: number,
    status: QueueItemReadModel['status'],
    overrides: Partial<QueueItemReadModel> = {}
  ): QueueItemReadModel => ({
    batchId: 'batch-1',
    createdAt: '2026-11-14T00:00:00.000Z',
    id,
    origin: `${PROJECT}run-1`,
    resultImageNames: [],
    sessionId: `session-${id}`,
    status,
    statusSequence: 1,
    updatedAt: '2026-11-14T00:00:00.000Z',
    ...overrides,
  });
  const counts = (overrides: Partial<QueueCounts>): QueueCounts => ({
    canceled: 0,
    completed: 0,
    failed: 0,
    inProgress: 0,
    pending: 0,
    queueId: 'default',
    total: 0,
    waiting: 0,
    ...overrides,
  });
  /** A reading whose counts are its window's unless `queue` says otherwise (more waiting than it lists). */
  const model = (
    overrides: Partial<Omit<QueueReadModel, 'status'>>,
    queue: Partial<QueueCounts> = {}
  ): QueueReadModel => {
    const items = overrides.items ?? [];
    return {
      current: null,
      items,
      next: null,
      scope: { originPrefix: PROJECT },
      ...overrides,
      status: {
        processor: { isProcessing: true, isStarted: true },
        queue: counts({
          inProgress: items.filter((candidate) => candidate.status === 'in_progress').length,
          pending: items.filter((candidate) => candidate.status === 'pending').length,
          ...queue,
        }),
      },
    };
  };

  it("takes only the whole queue's counts, never the owner's own counts an administrator also receives", () => {
    const before = model({ scope: {} }, { userInProgress: 0, userPending: 4 });

    // Another user's item started; the event carries that user's own counts.
    const after = applyQueueItemStatusChange(before, {
      item: item(7, 'in_progress', { origin: 'webv2:p:other:q:run-9', statusSequence: 2, userId: 'someone' }),
      queueCounts: counts({ inProgress: 1, pending: 5, total: 6, userInProgress: 1, userPending: 2 }),
    });

    // An item the model did not list still becomes the current one.
    expect(after.current?.id).toBe(7);
    expect(after.status.queue).toMatchObject({ inProgress: 1, pending: 5, userInProgress: 0, userPending: 4 });
  });

  it("moves a scoped model's known item between its buckets, never taking the whole queue's counts", () => {
    const running = item(1, 'in_progress');
    const before = model({ current: running, items: [running] });
    const wholeQueue = counts({ canceled: 1, inProgress: 3, pending: 9, total: 13 });

    const after = applyQueueItemStatusChange(before, {
      item: { ...running, status: 'canceled', statusSequence: 2 },
      queueCounts: wholeQueue,
    });

    expect(after.current).toBeNull();
    expect(after.status.queue).toMatchObject({ canceled: 1, inProgress: 0, pending: 0 });
    expect(
      applyQueueItemStatusChange(before, {
        item: item(9, 'in_progress', { origin: 'webv2:p:other:q:run-9' }),
        queueCounts: null,
      })
    ).toBe(before);
  });

  it.each([
    { viewer: 'viewer', owner: 'viewer', pending: 5 },
    { viewer: 'viewer', owner: 'viewer', pending: 0 },
    { viewer: 'single-user', owner: 'system', pending: 5 },
    { viewer: 'single-user', owner: 'system', pending: 0 },
  ])('updates personal counts for $viewer with $pending pending on completion', ({ viewer, owner, pending }) => {
    accountLifecycle.activate(viewer);

    try {
      const client = new QueryClient();
      const scope = {};
      const running = item(1, 'in_progress', { userId: owner });
      const before = model(
        { current: running, items: [running], scope },
        {
          inProgress: 1,
          pending,
          total: pending + 1,
          userInProgress: 1,
          userPending: pending,
        }
      );

      client.setQueryData(queueKeys.readModel(scope), before);
      client.setQueryData(queueKeys.status(scope), before.status);

      applyQueueItemStatusToReadModels(client, {
        item: { ...running, status: 'completed', statusSequence: 2 },
        queueCounts: counts({
          completed: 1,
          inProgress: 0,
          pending,
          total: pending + 1,
          userInProgress: 0,
          userPending: pending,
        }),
      });

      expect(client.getQueryData<QueueReadModel>(queueKeys.readModel(scope))?.status.queue).toMatchObject({
        inProgress: 0,
        pending,
        userInProgress: 0,
        userPending: pending,
      });

      expect(client.getQueryData(queueKeys.status(scope))).toMatchObject({
        queue: {
          inProgress: 0,
          pending,
          userInProgress: 0,
          userPending: pending,
        },
      });
    } finally {
      accountLifecycle.invalidate();
    }
  });

  it.each([
    {
      reason: 'another user',
      viewer: 'viewer',
      owner: 'someone-else',
      sequence: 3,
      personal: { userInProgress: 0, userPending: 2 },
    },
    {
      reason: 'non-system owner in single-user mode',
      viewer: 'single-user',
      owner: 'someone-else',
      sequence: 3,
      personal: { userInProgress: 0, userPending: 2 },
    },
    {
      reason: 'system owner in multi-user mode',
      viewer: 'viewer',
      owner: 'system',
      sequence: 3,
      personal: { userInProgress: 0, userPending: 2 },
    },
    {
      reason: 'unknown viewer',
      viewer: null,
      owner: 'viewer',
      sequence: 3,
      personal: { userInProgress: 0, userPending: 2 },
    },
    {
      reason: 'missing personal counts',
      viewer: 'viewer',
      owner: 'viewer',
      sequence: 3,
      personal: {},
    },
    {
      reason: 'incomplete personal counts',
      viewer: 'viewer',
      owner: 'viewer',
      sequence: 3,
      personal: { userInProgress: 0 },
    },
    {
      reason: 'older event',
      viewer: 'viewer',
      owner: 'viewer',
      sequence: 1,
      personal: { userInProgress: 0, userPending: 2 },
    },
    {
      reason: 'duplicate event',
      viewer: 'viewer',
      owner: 'viewer',
      sequence: 2,
      personal: { userInProgress: 0, userPending: 2 },
    },
  ])('preserves personal counts for $reason', ({ viewer, owner, sequence, personal }) => {
    accountLifecycle.invalidate();

    if (viewer !== null) {
      accountLifecycle.activate(viewer);
    }

    try {
      const client = new QueryClient();
      const scope = {};
      const running = item(1, 'in_progress', { userId: owner, statusSequence: 2 });
      const before = model(
        { current: running, items: [running], scope },
        {
          inProgress: 2,
          pending: 4,
          total: 6,
          userInProgress: 1,
          userPending: 3,
        }
      );

      client.setQueryData(queueKeys.readModel(scope), before);
      client.setQueryData(queueKeys.status(scope), before.status);

      applyQueueItemStatusToReadModels(client, {
        item: {
          ...running,
          status: sequence > 2 ? 'completed' : running.status,
          statusSequence: sequence,
        },
        queueCounts: counts({
          inProgress: 1,
          pending: 4,
          completed: 1,
          total: 6,
          ...personal,
        }),
      });

      const expected = { userInProgress: 1, userPending: 3 };

      expect(client.getQueryData<QueueReadModel>(queueKeys.readModel(scope))?.status.queue).toMatchObject(expected);
      expect(client.getQueryData(queueKeys.status(scope))).toMatchObject({ queue: expected });
    } finally {
      accountLifecycle.invalidate();
    }
  });

  describe('the window standing in for the next item', () => {
    // Item 2 is next; it starts, and the window's next pending item in run order would stand in.
    const window = () => [item(4, 'pending'), item(3, 'pending'), item(2, 'pending')];
    const start2 = (before: QueueReadModel) =>
      applyQueueItemStatusChange(before, { item: item(2, 'in_progress', { statusSequence: 2 }), queueCounts: null });

    it('stands in when the window holds every pending item the counts report', () => {
      expect(start2(model({ items: window(), next: item(2, 'pending') })).next?.id).toBe(3);
    });
  });

  it('keeps a read newer than the event, and follows sequences again once a read brings in restarted ones', () => {
    const fetched = model({ current: item(5, 'in_progress', { statusSequence: 3 }), items: [] });

    // A late event from before the read.
    expect(
      applyQueueItemStatusChange(fetched, { item: item(5, 'pending', { statusSequence: 2 }), queueCounts: null })
    ).toBe(fetched);
    // A change this tab assumes, with no sequence, never revives a finished item.
    const finished = model({ items: [item(6, 'completed', { statusSequence: 4 })] });
    expect(
      applyQueueItemStatusChange(finished, { item: item(6, 'canceled', { statusSequence: null }), queueCounts: null })
    ).toBe(finished);
    // An event with a higher sequence does correct it: the item had finished, not been canceled.
    const assumedCanceled = model({ items: [item(6, 'canceled', { statusSequence: 4 })] });
    expect(
      applyQueueItemStatusChange(assumedCanceled, {
        item: item(6, 'completed', { statusSequence: 5 }),
        queueCounts: null,
      }).items[0]?.status
    ).toBe('completed');
  });
});
