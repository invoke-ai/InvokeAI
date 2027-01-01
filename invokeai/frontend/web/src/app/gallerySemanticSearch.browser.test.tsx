/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type { ImageIndexAvailability } from '@features/gallery/data/backend';
import type { GalleryUiAdapter } from '@features/gallery/react';
import type { ReactNode } from 'react';

import { Box, ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { imageIndexAvailabilityOptions } from '@features/gallery/queries';
import { GalleryItemActionsProvider, GalleryUiProvider } from '@features/gallery/react';
import { GalleryWidgetView } from '@features/gallery/widget';
import { resolvedValues } from '@platform/core/resolvedValues.testing';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { shallowEqual, useExternalStoreSelector } from '@platform/state/selectors';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

const backend = vi.hoisted(() => ({
  availability: { modelName: null, state: 'ready' } as ImageIndexAvailability,
  availabilityGate: Promise.resolve(),
  list: vi.fn((_request: { searchTerm: string }) => Promise.resolve({ items: [], total: 0 })),
  rank: vi.fn((_request: { query: unknown }) => Promise.resolve({ items: [], total: 0 })),
}));

vi.mock('@features/gallery/data/backend', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchImageIndexAvailability: () => backend.availabilityGate.then(() => backend.availability),
  listGalleryBoards: () => Promise.resolve([]),
  listGalleryDateBoards: () => Promise.resolve([]),
  listGalleryItems: backend.list,
  listSemanticGalleryItemNames: backend.rank,
}));
vi.mock('@features/queue/react', () => ({ useItemProgress: () => null, useQueueItemProgressImage: () => null }));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({ i18n: { language: 'en' }, t: (key: string) => key }),
}));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const MISSING: ImageIndexAvailability = { modelName: 'DFN2B-CLIP', state: 'model_missing' };
const READY: ImageIndexAvailability = { modelName: null, state: 'ready' };
/** Longer than the field's typing pause. */
const TYPING_PAUSE_MS = 500;
const noop = () => undefined;
const runtime = { commands: { register: () => noop }, hotkeys: { register: () => noop } };
const ItemActionsProvider = ({ children }: { children: ReactNode }) => (
  <GalleryItemActionsProvider actions={{} as never}>{children}</GalleryItemActionsProvider>
);

let store: ReturnType<typeof createWorkbenchStore>;
let queryClient: QueryClient;
let host: HTMLDivElement;
let root: Root;

const galleryValues = () => getProjectWidgetValues(store.getSnapshot().activeProject, 'gallery');

const Harness = () => {
  const values = useExternalStoreSelector(store.subscribe, store.getSnapshot, galleryValues, shallowEqual);
  const adapter = {
    ItemActionsProvider,
    ImageContextMenu: () => null,
    exportProject: noop,
    followProgressSession: noop,
    gallery: store.commands.gallery,
    galleryValues: resolvedValues(values),
    getItemLabel: () => Promise.resolve(null),
    notifications: { add: noop, reportError: noop },
    openItemContextMenu: noop,
    progressSessions: [],
    projectId: 'project-1',
    projectName: 'Project',
    projects: [],
    widgets: {
      openGallery: () => true,
      patchGalleryValues: (patch: Record<string, unknown>) => store.commands.widgets.patchValues('gallery', patch),
    },
  } as unknown as GalleryUiAdapter;

  return (
    <GalleryUiProvider adapter={adapter}>
      <GalleryWidgetView presentation="compact" region="center" runtime={runtime} />
    </GalleryUiProvider>
  );
};

const renderGallery = () =>
  act(() =>
    root.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={queryClient}>
          <DndContext>
            <Box h="520px" w="960px">
              <Harness />
            </Box>
          </DndContext>
        </QueryClientProvider>
      </ChakraProvider>
    )
  );

const pause = () =>
  act(
    () =>
      new Promise<void>((resolve) => {
        setTimeout(resolve, TYPING_PAUSE_MS);
      })
  );

const installModel = async () => {
  backend.availability = READY;
  await act(() => queryClient.refetchQueries({ queryKey: imageIndexAvailabilityOptions().queryKey }));
};

/** A cold start: nothing is known about the index until the returned function answers. */
const delayAvailability = () => {
  let settle: (answer: ImageIndexAvailability | Error) => void = noop;

  queryClient.clear();
  backend.availabilityGate = new Promise((resolve, reject) => {
    settle = (answer) => {
      if (answer instanceof Error) {
        reject(answer);
      } else {
        backend.availability = answer;
        resolve();
      }
    };
  });

  return (answer: ImageIndexAvailability | Error) => act(() => settle(answer));
};

beforeEach(async () => {
  accountLifecycle.activate('gallery-semantic-search');
  vi.clearAllMocks();
  backend.availability = MISSING;
  backend.availabilityGate = Promise.resolve();
  store = createWorkbenchStore(createInitialWorkbenchState());
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  // The server has said the model is missing before the Gallery mounts.
  await queryClient.fetchQuery(imageIndexAvailabilityOptions());
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  queryClient.clear();
  host.remove();
  accountLifecycle.invalidate();
});

it.each(['Enter', 'the typing pause', 'a remount'])(
  'holds a ranking committed by %s while the model is missing, and runs it when the model arrives',
  async (path) => {
    await renderGallery();
    const field = page.getByRole('textbox', { name: 'widgets.gallery.searchImagesAriaLabel' });
    await field.fill('semantic:dog red');
    if (path === 'Enter') {
      await userEvent.keyboard('{Enter}');
    } else if (path === 'a remount') {
      await act(() => root.render(null));
      await renderGallery();
    }
    await pause();

    expect(backend.rank).not.toHaveBeenCalled();
    // Selections record the committed ranking, so an unranked grid must not carry one.
    expect(galleryValues().semanticImageQuery ?? null).toBeNull();
    await expect.element(field).toHaveValue('semantic:dog red');
    expect(host.textContent).toContain('widgets.gallery.semanticSearchModelMissing');
    // The grid lists what the ordinary filters match.
    expect(backend.list.mock.calls.at(-1)?.[0].searchTerm).toBe('red');

    await installModel();

    await vi.waitFor(() => expect(backend.rank).toHaveBeenCalled());
    expect(backend.rank.mock.calls[0]?.[0]).toMatchObject({ query: { kind: 'text', query: 'dog' }, searchTerm: 'red' });
  }
);

it.each([
  { label: 'with its field text', text: 'semantic:dog red' },
  { label: 'from before field text was saved', text: null },
])('holds a saved text ranking $label until the model arrives', async ({ text }) => {
  store.commands.widgets.patchValues('gallery', {
    searchTerm: 'red',
    semanticImageQuery: { kind: 'text', query: 'dog' },
    semanticSearchText: text,
  });
  await renderGallery();
  await pause();

  expect(backend.rank).not.toHaveBeenCalled();
  expect(host.textContent).toContain('widgets.gallery.semanticSearchModelMissing');

  await installModel();

  await vi.waitFor(() => expect(backend.rank).toHaveBeenCalled());
  expect(backend.rank.mock.calls[0]?.[0]).toMatchObject({ query: { kind: 'text', query: 'dog' }, searchTerm: 'red' });
});

it('sends nothing for a saved image reference while the model is missing', async () => {
  store.commands.widgets.patchValues('gallery', { semanticImageQuery: { imageName: 'ref.png', kind: 'image' } });
  await renderGallery();
  await pause();

  expect(backend.rank).not.toHaveBeenCalled();
  expect(galleryValues().semanticImageQuery).toBeNull();
});

it.each([
  { availability: MISSING, label: 'a missing model', rankings: 0 },
  { availability: READY, label: 'a ready index', rankings: 1 },
  { availability: new Error('Service Unavailable'), label: 'an error', rankings: 1 },
])(
  'sends $rankings rankings for a saved search on a cold start answered by $label',
  async ({ availability, rankings }) => {
    const answer = delayAvailability();
    store.commands.widgets.patchValues('gallery', {
      semanticImageQuery: { kind: 'text', query: 'dog' },
      semanticSearchText: 'semantic:dog',
    });
    await renderGallery();
    await pause();

    // Neither ranked nor shown unranked until the server answers.
    expect(backend.rank).not.toHaveBeenCalled();
    expect(backend.list).not.toHaveBeenCalled();

    await answer(availability);
    await pause();

    expect(backend.rank).toHaveBeenCalledTimes(rankings);
    expect(backend.list.mock.calls.length > 0).toBe(rankings === 0);
    expect(host.querySelector('[role="alert"]')).toBeNull();
    expect(galleryValues().semanticSearchText).toBe('semantic:dog');
    expect(galleryValues().semanticImageQuery).toEqual(rankings === 0 ? null : { kind: 'text', query: 'dog' });
  }
);

it('runs a search typed before the server answers, once it does', async () => {
  const answer = delayAvailability();
  await renderGallery();
  await page.getByRole('textbox', { name: 'widgets.gallery.searchImagesAriaLabel' }).fill('semantic:dog');
  await userEvent.keyboard('{Enter}');
  await pause();
  expect(backend.rank).not.toHaveBeenCalled();

  await answer(READY);

  await vi.waitFor(() => expect(backend.rank).toHaveBeenCalledOnce());
});
