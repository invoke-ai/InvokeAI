import type { GalleryBoard } from '@features/gallery/contracts';
import type { GenerationUiAdapter } from '@features/generation/react';
import type { QueueServerItemDTO } from '@features/queue/data/serverTypes';
import type { Project } from '@workbench/projectContracts';
import type { ReactNode } from 'react';

import { galleryBoardsOptions } from '@features/gallery/queries';
import { getQueueReadModelOptions } from '@features/queue';
import { buildProjectQueueItemOriginPrefix } from '@features/queue/contracts';
import { createQueueItemDTO, createQueueServer } from '@features/queue/data/queueServer.testing';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';
import { shallowEqual, useExternalStoreSelector } from '@platform/state/selectors';
import { QueryClient, QueryClientProvider, QueryObserver } from '@tanstack/react-query';
import { createLiveCanvasEngines } from '@workbench/projects/projectAssets';
import { getWorkbenchPreferences, patchWorkbenchPreferences } from '@workbench/settings/store';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { GenerationUiAdapterProvider } from './GenerationUiAdapter';

type Insights = ReturnType<GenerationUiAdapter['queueInsights']['getSnapshot']>;

let store: ReturnType<typeof createWorkbenchStore>;
let liveCanvasEngines: ReturnType<typeof createLiveCanvasEngines>;
let adapter: GenerationUiAdapter;
let server: ReturnType<typeof createQueueServer>;
let backendItems: QueueServerItemDTO[];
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
  useActiveProjectSettingsSelector: () => false,
  useOptionalWorkbenchCommands: () => store.commands,
  useWorkbenchCommands: () => store.commands,
  useWorkbenchInternalStore: () => store,
  useWorkbenchLiveCanvasEngines: () => liveCanvasEngines,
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

const GENERATE_ID = 51;
const LOCAL_RUN_ID = 'local-generate-run';

const completedRun = (itemId: number, seed: number): QueueServerItemDTO =>
  createQueueItemDTO(itemId, {
    completed_at: '2026-01-01T00:00:12',
    field_values: [{ field_name: 'value', node_path: 'seed', value: seed }],
    started_at: '2026-01-01T00:00:10',
  });

const setGenerateSeed = (seed: number) => {
  // Replacing the backend result must not discard the submitting project's origin.
  backendItems[GENERATE_ID - 1] = {
    ...completedRun(GENERATE_ID, seed),
    origin: backendItems[GENERATE_ID - 1]?.origin,
  };
};

const itemIdReads = () => server.requests.filter((request) => request.startsWith('GET item_ids'));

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

const projectScopeQuery = (projectId: string) =>
  `GET item_ids?${new URLSearchParams({
    limit: '50',
    order_dir: 'DESC',
    origin_prefix: buildProjectQueueItemOriginPrefix(projectId),
  }).toString()}`;

beforeEach(() => {
  accountLifecycle.activate('generation-queue-insights');
  const state = createInitialWorkbenchState();
  const project = state.projects[0]!;
  // The newest item is this project's Generate run; the 50 before it came from elsewhere.
  backendItems = Array.from({ length: GENERATE_ID }, (_, index) => completedRun(index + 1, 900 + index));
  // Queue reads now honor origin_prefix, as the real backend does.
  backendItems[GENERATE_ID - 1] = {
    ...backendItems[GENERATE_ID - 1]!,
    origin: `${buildProjectQueueItemOriginPrefix(project.id)}${LOCAL_RUN_ID}`,
  };
  setGenerateSeed(1234);
  project.queue = {
    items: [
      {
        backendItemIds: [GENERATE_ID],
        cancellable: false,
        id: LOCAL_RUN_ID,
        snapshot: { sourceId: 'generate' } as Project['queue']['items'][number]['snapshot'],
        status: 'completed',
      },
    ],
  };
  store = createWorkbenchStore(state);
  liveCanvasEngines = createLiveCanvasEngines();
  server = createQueueServer(backendItems);
  queryClient = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: false } } });
  vi.stubGlobal('fetch', server.fetch);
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

describe('Generation adapter frame link', () => {
  it('exposes the active project’s override only with a linked canvas and drops it on engine removal', async () => {
    await render(null);
    const projectId = store.getSnapshot().activeProject.id;
    const frameAspectOverride = createExternalStoreCore({ inverted: false });
    expect(adapter.frameAspectOverride).toBeUndefined();

    const unsubscribe = liveCanvasEngines.register(projectId, {
      commitFrame: () => false,
      flushPendingPixels: () => Promise.resolve(),
      frameAspectOverride: {
        getSnapshot: () => frameAspectOverride.getSnapshot().inverted,
        subscribe: frameAspectOverride.subscribe,
      },
      heldAssets: () => ({ images: [], videos: [] }),
      subscribe: () => () => undefined,
    });
    expect(adapter.frameAspectOverride).toBeUndefined();
    await act(() => store.commands.generation.setSource('canvas'));
    expect(adapter.frameAspectOverride?.getSnapshot()).toBe(false);

    const onOverride = vi.fn();
    const unsubscribeOverride = adapter.frameAspectOverride?.subscribe(onOverride);
    frameAspectOverride.setSnapshot({ inverted: true });
    expect(onOverride).toHaveBeenCalledOnce();
    expect(adapter.frameAspectOverride?.getSnapshot()).toBe(true);
    unsubscribeOverride?.();

    await act(unsubscribe);
    expect(adapter.frameAspectOverride).toBeUndefined();
  });
});

describe('Generation adapter queue insights', () => {
  it('does not read or refetch the queue while no Generate control shows insights', async () => {
    await render(null);
    await invalidateQueue();

    // Nor anything else: the board listing Save to Uploads is judged from is read as an upload starts, not observed.
    expect(server.requests).toEqual([]);
  });

  it("reads the project's recent window while a control is mounted", async () => {
    await render(<SeedsConsumer />);
    await settleQueries();

    // Only the run this project submitted from Generate contributes, with its executed seed.
    expect(rendered('seeds')).toBe('1234');
    expect(itemIdReads()).toEqual([projectScopeQuery(store.getSnapshot().activeProject.id)]);
  });

  it('keeps refetching for the remaining control and stops once the last one unmounts', async () => {
    // The submission's second item is still queued. A finished item never changes, so what a refetch can bring is
    // this one finishing.
    const nextRun = {
      ...completedRun(GENERATE_ID + 1, 5678),
      completed_at: null,
      origin: backendItems[GENERATE_ID - 1]!.origin,
      status: 'pending' as const,
    };
    backendItems.push(nextRun);
    await act(() =>
      store.commands.queue.markBackendSubmitted({
        backendItemIds: [GENERATE_ID, GENERATE_ID + 1],
        projectId: store.getSnapshot().activeProject.id,
        queueItemId: LOCAL_RUN_ID,
      })
    );
    await render(
      <>
        <SeedsConsumer />
        <DurationConsumer />
      </>
    );
    await settleQueries();
    expect([rendered('seeds'), rendered('duration')]).toEqual(['1234', '2']);

    await render(<SeedsConsumer />);
    Object.assign(nextRun, { completed_at: '2026-01-01T00:00:20', status: 'completed' });
    await invalidateQueue();

    expect(rendered('seeds')).toBe('5678,1234');
    expect(itemIdReads()).toHaveLength(2);

    await render(null);
    await invalidateQueue();

    expect(itemIdReads()).toHaveLength(2);
  });

  it('re-targets the read to the new project on a project switch and releases the old one', async () => {
    const firstProjectId = store.getSnapshot().activeProject.id;
    await render(<SeedsConsumer />);
    await settleQueries();

    let secondProjectId = '';
    await act(() => {
      secondProjectId = store.commands.projects.create().id;
    });
    await settleQueries();
    server.requests.length = 0;
    await invalidateQueue();

    // The new project has no local Generate runs, so nothing in the shared window is its own.
    expect(rendered('seeds')).toBe('');
    expect(itemIdReads()).toEqual([projectScopeQuery(secondProjectId)]);
    expect(secondProjectId).not.toBe(firstProjectId);
  });

  it('updates when the local queue learns its backend ids, without another queue read', async () => {
    await act(() => {
      store.commands.queue.markBackendSubmitted({
        backendItemIds: [],
        projectId: store.getSnapshot().activeProject.id,
        queueItemId: LOCAL_RUN_ID,
      });
    });
    await render(<SeedsConsumer />);
    await settleQueries();
    expect(rendered('seeds')).toBe('');
    const requestCount = server.requests.length;

    await act(() => {
      store.commands.queue.markBackendSubmitted({
        backendItemIds: [GENERATE_ID],
        projectId: store.getSnapshot().activeProject.id,
        queueItemId: LOCAL_RUN_ID,
      });
    });

    expect(rendered('seeds')).toBe('1234');
    expect(server.requests).toHaveLength(requestCount);
  });

  it('updates every control even when the new data is read before its observer notifies', async () => {
    const { queryKey } = getQueueReadModelOptions({
      originPrefix: buildProjectQueueItemOriginPrefix(store.getSnapshot().activeProject.id),
    });
    // Another observer of the same query is notified first and reads the insights store in its callback, as a render
    // driven by that observer would, before the store's own observer delivers the change.
    const stopEarlierReader = new QueryObserver(queryClient, { enabled: false, queryKey }).subscribe(() => {
      adapter.queueInsights.getSnapshot();
    });
    await render(
      <>
        <SeedsConsumer />
        <DurationConsumer />
      </>
    );
    await settleQueries();
    expect(rendered('seeds')).toBe('1234');

    await act(() => {
      queryClient.setQueryData(queryKey, (model) =>
        model
          ? {
              ...model,
              items: model.items.map((item) =>
                item.id === GENERATE_ID
                  ? { ...item, fieldValues: [{ fieldName: 'value', nodePath: 'seed', value: 4321 }] }
                  : item
              ),
            }
          : model
      );
    });
    stopEarlierReader();

    expect(rendered('seeds')).toBe('4321');
  });

  it('keeps the seed history identical across a status-only refetch', async () => {
    await render(<SeedsConsumer />);
    await settleQueries();
    const before = adapter.queueInsights.getSnapshot();

    // An item outside the 50-item window fails: counts change, the window's items do not.
    backendItems[0] = { ...backendItems[0]!, status: 'failed' };
    await invalidateQueue();

    expect(itemIdReads()).toHaveLength(2);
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
    expect(server.requests).toEqual([]);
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
