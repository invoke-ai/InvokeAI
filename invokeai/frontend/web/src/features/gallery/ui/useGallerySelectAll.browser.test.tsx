import type { GalleryItem, GalleryItemKey, GalleryItemRef } from '@features/gallery/core/items';
import type { GalleryItemNames } from '@features/gallery/data/backend';
import type { GalleryItemsFilter } from '@features/gallery/data/queries';

import { GALLERY_SELECTION_MAX_ITEMS, getGallerySelectionIntent } from '@features/gallery/core/selection';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { GalleryActions } from './GalleryWidgetContext';

import { useGallerySelectAll, type GallerySelectAll } from './useGallerySelectAll';

const names = vi.hoisted(() => ({
  pending: new Map<boolean | undefined, { reject: (error: Error) => void; resolve: (names: unknown) => void }>(),
}));

vi.mock('@features/gallery/data/backend', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  listGalleryItemNames: vi.fn(
    ({ signal, starred }: { signal: AbortSignal; starred?: boolean }) =>
      new Promise((resolve, reject) => {
        signal.addEventListener('abort', () => reject(signal.reason));
        names.pending.set(starred, { reject, resolve });
      })
  ),
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

const createItem = (name: string): GalleryItem => ({
  boardId: 'dogs',
  category: 'general',
  createdAt: '2026-07-30T00:00:00.000Z',
  fullUrl: `/full/${name}`,
  height: 64,
  isIntermediate: false,
  kind: 'image',
  name,
  starred: false,
  thumbnailUrl: `/thumb/${name}`,
  width: 64,
});
const toRefs = (...itemNames: string[]): GalleryItemRef[] => itemNames.map((name) => ({ kind: 'image', name }));

const boardFilter: GalleryItemsFilter = { boardId: 'dogs', galleryView: 'images', searchTerm: '', starred: false };
const starredOnly = { filter: { ...boardFilter, starred: true }, showsStarredStrip: false };
const firstView = { filter: boardFilter };
const otherView = { filter: { ...boardFilter, searchTerm: 'cat' } };
const rawActions = {
  clearSelection: vi.fn(),
  selectItem: vi.fn(),
  selectItemRange: vi.fn(),
  toggleItemInSelection: vi.fn(),
};
const notifications = { add: vi.fn(), reportError: vi.fn() };
let hook: { actions: GalleryActions; selectAll: GallerySelectAll } | null = null;
let props = {
  filter: boardFilter,
  grid: true,
  loadedItems: [createItem('b.png'), createItem('c.png')],
  primaryItemKey: 'image:c.png' as GalleryItemKey | null,
  showsStarredStrip: true,
};

const getSelectionPage = (item: GalleryItem) => (item.name === 'c.png' ? 3 : 0);
const publish = (value: typeof hook) => {
  hook = value;
};

// Stands in for the grid, which commits what a landing run reads.
const Grid = ({ sync }: { sync: GallerySelectAll['syncCommitted'] }) => <div ref={sync} />;

const Probe = ({ grid, ...current }: typeof props) => {
  const { actions, selectAll } = useGallerySelectAll({
    actions: rawActions as unknown as GalleryActions,
    getSelectionPage,
    notifications,
    projectId: 'p1',
    ...current,
  });
  publish({ actions, selectAll });

  return grid ? <Grid sync={selectAll.syncCommitted} /> : null;
};

let host: HTMLDivElement | null = null;
let root: Root | null = null;
let queryClient: QueryClient | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const render = (next: Partial<typeof props> = {}) => {
  props = { ...props, ...next };

  return act(() =>
    root?.render(
      <QueryClientProvider client={queryClient!}>
        <Probe {...props} />
      </QueryClientProvider>
    )
  );
};

const leaveAndReturn = async (away: Partial<typeof props>) => {
  await render(away);
  await render({ ...firstView, grid: true });
  expect(hook?.selectAll.pending).toBe(false);
};

const run = () => act(() => hook?.selectAll.run());

const answer = (starred: boolean | undefined, result: GalleryItemNames | Error) =>
  act(async () => {
    await vi.waitFor(() => expect(names.pending.has(starred)).toBe(true));
    const request = names.pending.get(starred)!;

    if (result instanceof Error) {
      request.reject(result);
    } else {
      request.resolve(result);
    }
  });

beforeEach(async () => {
  accountLifecycle.activate('select-all-test');
  names.pending.clear();
  vi.clearAllMocks();
  props = {
    filter: boardFilter,
    grid: true,
    loadedItems: [createItem('b.png'), createItem('c.png')],
    primaryItemKey: 'image:c.png',
    showsStarredStrip: true,
  };
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  await render();
});

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  queryClient?.clear();
  host = null;
  root = null;
  queryClient = null;
});

describe('useGallerySelectAll', () => {
  it('selects every item the view lists, starred strip first, keeping the loaded primary where it sits', async () => {
    await run();
    expect(hook?.selectAll.pending).toBe(true);

    await answer(true, { items: toRefs('s.png', 'c.png'), total: 2 });
    await answer(false, { items: toRefs('a.png', 'b.png', 'c.png', 'z.png'), total: 4 });

    expect(rawActions.selectItemRange).toHaveBeenCalledExactlyOnceWith(
      toRefs('s.png', 'c.png', 'a.png', 'b.png', 'z.png'),
      props.loadedItems[1],
      3
    );
    expect(hook?.selectAll.pending).toBe(false);
    expect(notifications.add).not.toHaveBeenCalled();
  });

  it('lists no starred item where the view shows no starred strip', async () => {
    await render({ showsStarredStrip: false });
    await run();
    await answer(false, { items: toRefs('a.png', 'b.png'), total: 2 });

    expect(names.pending.has(true)).toBe(false);
    expect(rawActions.selectItemRange).toHaveBeenCalledExactlyOnceWith(
      toRefs('a.png', 'b.png', 'c.png'),
      props.loadedItems[1],
      3
    );
  });

  it('lands over a result Auto-switch selected meanwhile, which stays primary', async () => {
    const landed = createItem('new.png');
    await run();
    await render({ loadedItems: [landed, ...props.loadedItems], primaryItemKey: 'image:new.png' });
    await answer(true, { items: [], total: 0 });
    await answer(false, { items: toRefs('b.png', 'c.png'), total: 2 });

    expect(rawActions.selectItemRange).toHaveBeenCalledExactlyOnceWith(toRefs('b.png', 'c.png', 'new.png'), landed, 0);
  });

  it('stops at the most a selection may hold, the primary included, and says so', async () => {
    const listed = Array.from({ length: GALLERY_SELECTION_MAX_ITEMS + 1 }, (_, index) => `${index}.png`);
    await render(starredOnly);

    await run();
    await answer(true, { items: toRefs(...listed), total: listed.length });

    // The loaded primary sits past the limit, so it takes the last place.
    expect(rawActions.selectItemRange.mock.calls[0]?.[0]).toEqual(
      toRefs(...listed.slice(0, GALLERY_SELECTION_MAX_ITEMS - 1), 'c.png')
    );
    expect(notifications.add).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'widgets.gallery.selectAllCapped' })
    );
  });

  it('signals each selection the user makes, the selected item included, and not a landing run', async () => {
    const [first, selected] = props.loadedItems as [GalleryItem, GalleryItem];
    const before = getGallerySelectionIntent();

    act(() => hook?.actions.selectItem(selected));
    act(() => hook?.actions.selectItemRange(toRefs(first.name, selected.name), selected, 0));
    act(() => hook?.actions.toggleItemInSelection(first, selected));
    expect(getGallerySelectionIntent()).toBe(before + 3);

    await run();
    await answer(true, { items: [], total: 0 });
    await answer(false, { items: toRefs('b.png', 'c.png'), total: 2 });
    expect(rawActions.selectItemRange).toHaveBeenCalledTimes(2);
    expect(getGallerySelectionIntent()).toBe(before + 3);
  });

  it.each([
    ['the names cannot be read', new Error('offline'), [createItem('b.png')]],
    ['no page holds an item to lead the selection', { items: toRefs('b.png'), total: 1 }, []],
  ])('leaves the selection unchanged and says so when %s', async (_, result, loadedItems) => {
    await render({ ...starredOnly, loadedItems, primaryItemKey: null });
    await run();
    await answer(true, result);

    expect(rawActions.selectItemRange).not.toHaveBeenCalled();
    expect(notifications.reportError).toHaveBeenCalledWith(
      expect.objectContaining({ message: 'widgets.gallery.selectAllFailed' })
    );
    expect(hook?.selectAll.pending).toBe(false);
  });

  it.each([
    ['the view changes, though it changes back', 0, () => leaveAndReturn(otherView)],
    ['the view drops its starred strip', 0, () => render({ showsStarredStrip: false })],
    ['the view changes where no grid shows it', 0, () => render({ ...otherView, grid: false })],
    [
      'the view changes where no grid shows it, though it changes back',
      0,
      () => leaveAndReturn({ ...otherView, grid: false }),
    ],
    ['the user selects an item', 0, () => act(() => hook?.actions.selectItem(createItem('b.png')))],
    ['the user clears the selection', 0, () => act(() => hook?.actions.clearSelection())],
    ['the account changes', 0, () => act(() => accountLifecycle.activate('other-account'))],
    // The later run shares the in-flight request and lands once.
    ['a later run supersedes it', 1, run],
  ])('ends a run when %s', async (_, landedRuns, interrupt) => {
    await run();
    await vi.waitFor(() => expect(names.pending.size).toBe(2));
    await interrupt();

    await act(async () => {
      names.pending.get(true)?.resolve({ items: toRefs('c.png'), total: 1 });
      names.pending.get(false)?.resolve({ items: toRefs('b.png'), total: 1 });
      await Promise.resolve();
    });

    expect(rawActions.selectItemRange).toHaveBeenCalledTimes(landedRuns);
    expect(notifications.reportError).not.toHaveBeenCalled();
    expect(hook?.selectAll.pending).toBe(false);
  });
});
