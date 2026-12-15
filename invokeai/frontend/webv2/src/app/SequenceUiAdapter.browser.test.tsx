import type { SequenceRenderPort } from '@features/sequence';
import type { ReactNode } from 'react';

import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { SequenceUiAdapterProvider } from './SequenceUiAdapter';

let renderPort: SequenceRenderPort;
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
}));
const project = {
  widgetInstances: {
    'gallery-1': { state: { values: { autoAddBoardId: 'shared', projectBoardId: 'inbox' } }, typeId: 'gallery' },
  },
  queue: { items: [] },
  workflows: { entries: [] },
};
vi.mock('@workbench/WorkbenchContext', () => ({
  useActiveProjectId: () => 'project-1',
  useActiveProjectSelector: <Selected,>(selector: (value: never) => Selected) => selector(project as never),
  useWorkbenchInternalStore: () => ({
    commands: { generation: { submitPrebuiltGraph } },
    getSnapshot: () => ({ scopedDefaults: {} }),
    queries: { getProject: () => project },
    subscribe: () => () => {},
  }),
}));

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
