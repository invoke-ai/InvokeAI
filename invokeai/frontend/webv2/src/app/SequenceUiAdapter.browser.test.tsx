import type { SequenceGenerationPort, SequenceRenderPort } from '@features/sequence';
import type { ReactNode } from 'react';

import { modelLoadActivitySink } from '@features/models/data/modelLoadStore';
import { itemProgressStore } from '@features/queue/data/itemProgressStore';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { SequenceUiAdapterProvider } from './SequenceUiAdapter';

let renderPort: SequenceRenderPort;
let generationPort: SequenceGenerationPort;
const submitPrebuiltGraph = vi.fn();
const galleryQueries = vi.hoisted(() => ({
  destinations: [] as string[],
  ensureGalleryBoardDestinations: vi.fn((): Promise<void> | null => null),
}));

vi.mock('@features/gallery/queries', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGalleryBoardDestinations: galleryQueries.ensureGalleryBoardDestinations,
  getCachedGalleryBoard: () => null,
  getGalleryBoardDestinationIds: () => galleryQueries.destinations,
}));
vi.mock('@features/sequence', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  SequenceRenderProvider: ({ children, value }: { children: ReactNode; value: SequenceRenderPort }) => {
    renderPort = value;
    return children;
  },
  SequenceGenerationProvider: ({ children, value }: { children: ReactNode; value: SequenceGenerationPort }) => {
    generationPort = value;
    return children;
  },
}));
const project = {
  id: 'project-1',
  widgetInstances: {
    'gallery-1': { state: { values: { autoAddBoardId: 'shared', projectBoardId: 'inbox' } }, typeId: 'gallery' },
  },
  queue: {
    items: [
      {
        backendItemIds: [11, 12, 14],
        completedBackendItemIds: [14],
        id: 'run-1',
        snapshot: { sequenceTarget: { segmentId: 's1' } },
        status: 'running',
      },
      { backendItemIds: [], id: 'run-2', snapshot: { sequenceTarget: { segmentId: 's2' } }, status: 'pending' },
      { backendItemIds: [13], id: 'run-3', snapshot: { sequenceTarget: { segmentId: 's3' } }, status: 'completed' },
    ],
  },
  workflows: { entries: [] },
};
vi.mock('@workbench/WorkbenchContext', () => ({
  useActiveProjectId: () => 'project-1',
  useActiveProjectSelector: <Selected,>(selector: (value: never) => Selected) => selector(project as never),
  useWorkbenchInternalStore: () => ({
    commands: { generation: { submitPrebuiltGraph } },
    getSnapshot: () => ({ activeProject: snapshotProject.current, scopedDefaults: {} }),
    queries: { getProject: () => project },
    subscribe: () => () => {},
  }),
}));

const snapshotProject: { current: { id: string } } = { current: project };

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let host: HTMLDivElement;
let root: Root;

beforeEach(async () => {
  submitPrebuiltGraph.mockClear();
  galleryQueries.ensureGalleryBoardDestinations.mockReset().mockReturnValue(null);
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() => root.render(<SequenceUiAdapterProvider>{null}</SequenceUiAdapterProvider>));
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const request = {
  buildGraph: (boardId: string | null) => ({ edges: [], id: `graph-for-${boardId}`, nodes: {} }),
  height: 360,
  label: 'Sequence render',
  width: 640,
};

describe('submitRender', () => {
  it('queues to the auto-add board once the board listing allows it', async () => {
    galleryQueries.destinations = ['shared'];
    let settleListing!: () => void;
    galleryQueries.ensureGalleryBoardDestinations.mockReturnValueOnce(
      new Promise<void>((resolve) => {
        settleListing = resolve;
      })
    );

    renderPort.submitRender(request);
    await Promise.resolve();
    // Judged only once the listing is in.
    expect(submitPrebuiltGraph).not.toHaveBeenCalled();

    settleListing();
    await vi.waitFor(() =>
      expect(submitPrebuiltGraph).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({
          galleryBoardId: 'shared',
          graph: expect.objectContaining({ id: 'graph-for-shared' }),
        })
      )
    );
  });

  it('falls back to the project board when the listing no longer lets the account add to the auto-add board', async () => {
    galleryQueries.destinations = [];

    renderPort.submitRender(request);

    await vi.waitFor(() =>
      expect(submitPrebuiltGraph).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ galleryBoardId: 'inbox', graph: expect.objectContaining({ id: 'graph-for-inbox' }) })
      )
    );
  });
});

describe('runProgress', () => {
  it('follows the backend item of the run that is running, says a queued run waits, and forgets finished ones', async () => {
    const image = { dataUrl: 'data:image/png;base64,AA==', height: 9, width: 16 };
    const progress = () => generationPort.runProgress;
    expect(progress().get('run-1')).toEqual({ fraction: null, image: null, message: null, waiting: false });
    expect(progress().get('run-2')).toEqual({ fraction: null, image: null, message: null, waiting: true });
    expect(progress().get('run-3')).toBeUndefined();

    const heard = vi.fn();
    const unsubscribe = progress().subscribe(heard);
    // Item 14 finished first, on another GPU; its last progress lingers while 12 runs.
    await act(() => itemProgressStore.set(14, { image: null, message: 'Saving video', percentage: null }));
    await act(() => itemProgressStore.set(11, { image: null, message: 'Saving video', percentage: 1 }));
    // Until 12 reports, 11 is the one with progress.
    expect(progress().get('run-1')?.message).toBe('Saving video');
    await act(() => itemProgressStore.set(12, { image, message: 'Denoising 3/30', percentage: 0.1 }));
    expect(progress().get('run-1')).toEqual({ fraction: 0.1, image, message: 'Denoising 3/30', waiting: false });
    // A model loading between steps stops the count.
    await act(() => modelLoadActivitySink.started({}));
    expect(progress().get('run-1')).toMatchObject({ fraction: null });
    await act(() => modelLoadActivitySink.completed({}));
    expect(progress().get('run-1')).toMatchObject({ fraction: 0.1 });
    // As everywhere, zero is a step that cannot say how far it is.
    await act(() => itemProgressStore.set(12, { image, message: 'Loading', percentage: 0 }));
    expect(progress().get('run-1')).toMatchObject({ fraction: null });
    expect(heard).toHaveBeenCalled();
    // Equal reads are the same value, as useSyncExternalStore needs.
    expect(progress().get('run-1')).toBe(progress().get('run-1'));
    unsubscribe();
    itemProgressStore.clearAll();
  });
});

describe('readPending', () => {
  it('reads the queue as it is now, without a render', () => {
    const read = generationPort.readPending;
    expect(read()).toEqual([
      { queueItemId: 'run-1', segmentId: 's1' },
      { queueItemId: 'run-2', segmentId: 's2' },
    ]);
    const added = {
      backendItemIds: [],
      id: 'run-4',
      snapshot: { sequenceTarget: { segmentId: 's4' } },
      status: 'pending',
    };
    project.queue.items.push(added);
    try {
      expect(read()).toContainEqual({ queueItemId: 'run-4', segmentId: 's4' });
    } finally {
      project.queue.items.pop();
    }
  });

  it('reads nothing once another project is active', () => {
    snapshotProject.current = { id: 'project-2' };
    try {
      expect(generationPort.readPending()).toEqual([]);
    } finally {
      snapshotProject.current = project;
    }
  });
});
