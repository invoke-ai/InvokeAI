import type * as QueuePublicApi from '@features/queue';
import type { Project } from '@workbench/projectContracts';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, it, vi } from 'vitest';

import { GalleryRealtimeRuntime } from './GalleryRealtimeRuntime';

const mocks = vi.hoisted(() => ({
  applyWithoutSaving: vi.fn((_getProjects: () => unknown, change: () => void) => change()),
  handlers: new Map<string, (payload: unknown) => void>(),
  removeDeletedQueueResultImages: vi.fn(),
}));
let store: ReturnType<typeof createWorkbenchStore>;

vi.mock('@features/queue', async (importOriginal) => ({
  ...(await importOriginal<typeof QueuePublicApi>()),
  removeDeletedQueueResultImages: mocks.removeDeletedQueueResultImages,
}));
vi.mock('@platform/transport/socketHub', () => ({
  socketHub: {
    on: (event: string, handler: (payload: unknown) => void) => {
      mocks.handlers.set(event, handler);
      return () => mocks.handlers.delete(event);
    },
    onConnectionChange: () => () => undefined,
  },
}));
vi.mock('@workbench/image-actions/recallParametersBridge', () => ({
  attachExternalGenerationReveal: () => ({ dispose: () => undefined, request: () => undefined }),
}));
vi.mock('@workbench/WorkbenchContext', () => ({
  useWorkbenchCommands: () => store.commands,
  useWorkbenchInternalStore: () => store,
  useWorkbenchPersistenceService: () => ({ applyWithoutSaving: mocks.applyWithoutSaving }),
  useWorkbenchQueries: () => store.queries,
}));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

it('clears what the server says was deleted from the open project and the queue results, without saving', () => {
  accountLifecycle.activate('gallery-realtime-runtime');
  store = createWorkbenchStore();
  store.commands.widgets.patchValues('upscale', { inputImage: { height: 64, image_name: 'gone.png', width: 64 } });
  const queryClient = new QueryClient();
  const root = createRoot(document.createElement('div'));
  act(() =>
    root.render(
      <QueryClientProvider client={queryClient}>
        <GalleryRealtimeRuntime />
      </QueryClientProvider>
    )
  );
  const inputImage = () => getProjectWidgetValues(store.getSnapshot().activeProject as Project, 'upscale').inputImage;
  expect(inputImage()).toMatchObject({ image_name: 'gone.png' });

  act(() => mocks.handlers.get('gallery_changed')!({ board_ids: ['b1'], deleted_image_names: ['gone.png'] }));

  expect(inputImage()).toBeNull();
  expect(mocks.removeDeletedQueueResultImages).toHaveBeenCalledWith(queryClient, ['gone.png']);
  expect(mocks.applyWithoutSaving).toHaveBeenCalledOnce();
  act(() => root.unmount());
  expect(mocks.handlers.size).toBe(0);
});
