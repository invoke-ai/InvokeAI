import type { GalleryBoard } from '@features/gallery/contracts';
import type { GenerationUiAdapter } from '@features/generation/react';
import type { BatchSummaryDTO } from '@features/queue/data/serverTypes';
import type { Project } from '@workbench/projectContracts';
import type { ReactNode } from 'react';

import { galleryBoardsOptions } from '@features/gallery/queries';
import { buildProjectQueueItemOriginPrefix } from '@features/queue/contracts';
import { queueBatchSectionOptions } from '@features/queue/queries';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { shallowEqual, useExternalStoreSelector } from '@platform/state/selectors';
import { QueryClient, QueryClientProvider, QueryObserver } from '@tanstack/react-query';
import { getWorkbenchPreferences, patchWorkbenchPreferences } from '@workbench/settings/store';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { GenerationUiAdapterProvider } from './GenerationUiAdapter';

type Insights = ReturnType<GenerationUiAdapter['queueInsights']['getSnapshot']>;

let store: ReturnType<typeof createWorkbenchStore>;
let adapter: GenerationUiAdapter;
let historyBatches: BatchSummaryDTO[];
let requests: URL[];
let queryClient: QueryClient;
let host: HTMLDivElement;
let root: Root;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

vi.mock('@features/generation/react', () => ({
  clearGenerateModelSwitchConfirmation: () => undefined,
  GenerationUiProvider: ({ adapter: next, children }: { adapter: GenerationUiAdapter; children: ReactNode }) => {
    adapter = next;
    return children;
  },
}));
vi.mock('@workbench/image-actions/useFindGalleryItem', () => ({ useFindGalleryItem: () => () => undefined }));
vi.mock('@workbench/WorkbenchContext', () => ({
  useActiveProjectSelector: (selector: (project: Project) => unknown) =>
    useExternalStoreSelector(
      store.subscribe,
      store.getSnapshot,
      (snapshot) => selector(snapshot.activeProject),
      shallowEqual
    ),
  useOptionalWorkbenchCommands: () => store.commands,
  useWorkbenchCommands: () => store.commands,
  useWorkbenchInternalStore: () => store,
}));

const selectSeeds = (insights: Insights) => insights.seedHistory;
const selectSecondsPerRun = (insights: Insights) => insights.secondsPerRun;

/** Read like Generate's seed field and run-time estimate: each subscribes to its own slice. */
const SeedsConsumer = () => {
  const seeds = useExternalStoreSelector(
    adapter.queueInsights.subscribe,
    adapter.queueInsights.getSnapshot,
    selectSeeds
  );
  return <output data-testid="seeds">{seeds.map((item) => item.seed).join(',')}</output>;
};
const DurationConsumer = () => {
  const seconds = useExternalStoreSelector(
    adapter.queueInsights.subscribe,
    adapter.queueInsights.getSnapshot,
    selectSecondsPerRun
  );
  return <output data-testid="duration">{String(seconds)}</output>;
};

const rendered = (testId: string) => host.querySelector(`[data-testid="${testId}"]`)?.textContent;

const LOCAL_RUN_ID = 'local-generate-run';

const finishedBatch = (
  batchId: string,
  { avg, completed, origin, seed }: { avg: number; completed: number; origin: string | null; seed: number }
): BatchSummaryDTO => ({
  avg_duration_s: avg,
  batch_id: batchId,
  completed_at: '2026-01-01T00:00:12',
  counts: { canceled: 0, completed, failed: 0, in_progress: 0, pending: 0, total: completed, waiting: 0 },
  created_at: '2026-01-01T00:00:00',
  destination: null,
  first_error: null,
  origin,
  pause_after: false,
  priority: 0,
  project_id: null,
  queue_id: 'default',
  result_preview: { refs: [{ kind: 'image', name: `${batchId}.png` }], total: completed },
  running: [],
  runs: 1,
  sample_field_values: [{ field_name: 'value', node_path: 'seed', value: seed }],
  started_at: '2026-01-01T00:00:00',
  user_display_name: null,
  user_email: null,
  user_id: 'user-1',
  variations: null,
  workflow_name: null,
});

const projectOrigin = () => `${buildProjectQueueItemOriginPrefix(store.getSnapshot().activeProject.id)}${LOCAL_RUN_ID}`;

const render = async (children: ReactNode) => {
  await act(async () => {
    root.render(
      <QueryClientProvider client={queryClient}>
        <GenerationUiAdapterProvider>{children}</GenerationUiAdapterProvider>
      </QueryClientProvider>
    );
    await Promise.resolve();
  });
};

const settleQueries = () => act(() => vi.waitFor(() => expect(queryClient.isFetching()).toBe(0)));
const invalidateQueue = async () => {
  await act(() => queryClient.invalidateQueries({ queryKey: ['queue'] }));
  await settleQueries();
};

beforeEach(() => {
  accountLifecycle.activate('generation-queue-insights');
  const state = createInitialWorkbenchState();
  const project = state.projects[0]!;
  project.queue = {
    items: [
      {
        backendItemIds: [51],
        cancellable: false,
        id: LOCAL_RUN_ID,
        snapshot: { sourceId: 'generate' } as Project['queue']['items'][number]['snapshot'],
        status: 'completed',
      },
    ],
  };
  store = createWorkbenchStore(state);
  requests = [];
  // Newest first: this project's Generate run of four, then a batch from elsewhere the server would not send here.
  historyBatches = [
    finishedBatch('generate', { avg: 2, completed: 4, origin: projectOrigin(), seed: 1234 }),
    finishedBatch('other', { avg: 9, completed: 1, origin: 'webv2:p:other:q:run', seed: 77 }),
  ];
  queryClient = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: false } } });
  vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
    const url = new URL(String(input), window.location.origin);
    requests.push(url);
    return Response.json({ items: historyBatches, next_cursor: null, totals: { all: 2, canceled: 0, failed: 0 } });
  });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  queryClient.clear();
  vi.unstubAllGlobals();
  accountLifecycle.invalidate();
});

describe('Generation adapter queue insights', () => {
  it('does not read or refetch the queue while no Generate control shows insights', async () => {
    await render(null);
    await invalidateQueue();

    // Nor anything else: the board listing Save to Uploads is judged from is read as an upload starts, not observed.
    expect(requests).toEqual([]);
  });

  it("reads the project's own history while a control is mounted, and only its Generate runs count", async () => {
    await render(
      <>
        <SeedsConsumer />
        <DurationConsumer />
      </>
    );
    await settleQueries();

    expect([rendered('seeds'), rendered('duration')]).toEqual(['1234', '2']);
    expect(Object.fromEntries(requests[0]!.searchParams)).toEqual({
      limit: '30',
      origin_prefix: buildProjectQueueItemOriginPrefix(store.getSnapshot().activeProject.id),
      owner: 'me',
      section: 'history',
    });
  });

  it('keeps refetching for the remaining control and stops once the last one unmounts', async () => {
    await render(
      <>
        <SeedsConsumer />
        <DurationConsumer />
      </>
    );
    await settleQueries();

    await render(<SeedsConsumer />);
    historyBatches[0] = finishedBatch('generate', { avg: 2, completed: 4, origin: projectOrigin(), seed: 5678 });
    await invalidateQueue();

    expect(rendered('seeds')).toBe('5678');
    expect(requests).toHaveLength(2);

    await render(null);
    await invalidateQueue();

    expect(requests).toHaveLength(2);
  });

  it('re-targets the read to the new project on a project switch and releases the old one', async () => {
    await render(<SeedsConsumer />);
    await settleQueries();

    let secondProjectId = '';
    await act(() => {
      secondProjectId = store.commands.projects.create().id;
    });
    await settleQueries();
    requests.length = 0;
    await invalidateQueue();

    // The new project has no local Generate runs, so nothing the server sends counts.
    expect(rendered('seeds')).toBe('');
    expect(requests.map((url) => url.searchParams.get('origin_prefix'))).toEqual([
      buildProjectQueueItemOriginPrefix(secondProjectId),
    ]);
  });

  it('updates every control even when the new data is read before its observer notifies', async () => {
    const { queryKey } = queueBatchSectionOptions('history', {
      originPrefix: buildProjectQueueItemOriginPrefix(store.getSnapshot().activeProject.id),
      owner: 'me',
    });
    // Another observer of the same query is notified first and reads the insights store in its callback, as a render
    // driven by that observer would, before the store's own observer delivers the change.
    const stopEarlierReader = new QueryObserver(queryClient, { enabled: false, queryKey }).subscribe(() => {
      adapter.queueInsights.getSnapshot();
    });
    await render(<SeedsConsumer />);
    await settleQueries();
    expect(rendered('seeds')).toBe('1234');

    historyBatches[0] = finishedBatch('generate', { avg: 2, completed: 4, origin: projectOrigin(), seed: 4321 });
    await invalidateQueue();
    stopEarlierReader();

    expect(rendered('seeds')).toBe('4321');
  });

  it('keeps the seed history identical across a refetch that changes nothing', async () => {
    await render(<SeedsConsumer />);
    await settleQueries();
    const before = adapter.queueInsights.getSnapshot();

    await invalidateQueue();

    expect(requests).toHaveLength(2);
    expect(adapter.queueInsights.getSnapshot().seedHistory).toBe(before.seedHistory);
  });
});

describe('Generation adapter upload board', () => {
  const board = (id: string, canAdd: boolean): GalleryBoard => ({
    access: {
      actions: canAdd ? ['read', 'add_media'] : ['read'],
      adminOverride: false,
      generalAccess: 'viewer',
      role: 'viewer',
    },
    archived: false,
    assetCount: 0,
    assetVideoCount: 0,
    id,
    imageCount: 0,
    isInbox: id === 'inbox',
    kind: 'board',
    name: id,
    projectId: null,
    videoCount: 0,
  });
  const listBoards = (sharedCanAdd: boolean) =>
    queryClient.setQueryData(galleryBoardsOptions({ includeArchived: true }).queryKey, [
      board('inbox', true),
      board('shared', sharedCanAdd),
    ]);

  it('sends Save to Uploads to the auto-add board while its listing allows it, else to the project inbox', async () => {
    const state = createInitialWorkbenchState();
    state.projects[0]!.widgetInstances.gallery!.state.values = { autoAddBoardId: 'shared', projectBoardId: 'inbox' };
    store = createWorkbenchStore(state);
    listBoards(true);

    await render(null);
    await expect(adapter.gallery.getUploadBoardId()).resolves.toBe('shared');

    // Access revoked: the next listing read says so, and the next upload follows it without a project change.
    listBoards(false);
    await expect(adapter.gallery.getUploadBoardId()).resolves.toBe('inbox');
    // Both were judged from the cached listing: nothing was read for them.
    expect(requests).toEqual([]);
  });
});

describe('Generation adapter presets', () => {
  const preset = (id: string) => ({ id, label: id, values: { steps: 12 } });
  const savedIds = () => getWorkbenchPreferences().generatePresets.map((saved) => saved.id);

  afterEach(() => patchWorkbenchPreferences({ generatePresets: [] }));

  it('restores a deleted preset at its old position, appends past the end, and ignores one still saved', async () => {
    await patchWorkbenchPreferences({ generatePresets: [preset('a'), preset('c')] });
    await render(null);

    act(() => adapter.presets.restore(preset('b'), 1));
    expect(savedIds()).toEqual(['a', 'b', 'c']);

    // Still saved (an Undo after it came back another way): nothing moves or doubles.
    act(() => adapter.presets.restore({ ...preset('b'), label: 'stale' }, 0));
    expect(getWorkbenchPreferences().generatePresets.map((saved) => saved.label)).toEqual(['a', 'b', 'c']);

    // Presets deleted since leave its old index past the end.
    act(() => adapter.presets.restore(preset('d'), 9));
    expect(savedIds()).toEqual(['a', 'b', 'c', 'd']);

    // Labels are not keys: a preset saved since under the same name keeps it, and the deleted one comes back too.
    act(() => adapter.presets.restore({ ...preset('e'), label: 'a' }, 1));
    expect(getWorkbenchPreferences().generatePresets.map((saved) => `${saved.id}:${saved.label}`)).toEqual([
      'a:a',
      'e:a',
      'b:b',
      'c:c',
      'd:d',
    ]);
  });
});
