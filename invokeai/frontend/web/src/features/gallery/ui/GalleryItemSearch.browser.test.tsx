/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type { GallerySemanticReference } from '@features/gallery/core/semanticImageQuery';
import type { GallerySearchScope } from '@features/gallery/core/settings';
import type { GalleryBoard } from '@features/gallery/core/types';
import type { ImageIndexAvailability } from '@features/gallery/data/backend';
import type { GalleryUiAdapter } from '@features/gallery/react';

import { ChakraProvider } from '@chakra-ui/react';
import { GalleryUiProvider } from '@features/gallery/react';
import { resolvedValues } from '@platform/core/resolvedValues.testing';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act, useMemo, useState, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import type { GalleryModelInstallStep, GalleryModelInstallStepProps } from './GalleryUiContext';
import type { GalleryWidgetContextValue } from './GalleryWidgetContext';

import { GalleryItemSearch, SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS } from './GalleryItemSearch';
import { isGallerySearchActive } from './galleryStateView';
import { GalleryWidgetContext } from './GalleryWidgetContext';

const mocks = vi.hoisted(() => ({
  fetchImageIndexAvailability: vi.fn<() => Promise<ImageIndexAvailability>>(),
}));

vi.mock('@features/gallery/data/backend', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchImageIndexAvailability: () => mocks.fetchImageIndexAvailability(),
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    i18n: { language: 'en' },
    t: (key: string, options?: Record<string, string>) => (options?.model ? `${key}:${options.model}` : key),
  }),
}));

let host: HTMLDivElement | null = null;
let root: Root | null = null;
let queryClient: QueryClient | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const noop = vi.fn();
const NoopProvider = ({ children }: { children: ReactNode }) => children;
const openAddModelsSearch = vi.fn();
let installStepKind: GalleryModelInstallStep['kind'] = 'install';
const ModelInstallStep = ({ children, modelName }: GalleryModelInstallStepProps) =>
  children(
    installStepKind === 'install'
      ? { kind: 'install', open: () => openAddModelsSearch(modelName) }
      : { kind: installStepKind }
  );
const adapter: GalleryUiAdapter = {
  ItemActionsProvider: NoopProvider,
  ImageContextMenu: () => null,
  antialiasProgressImages: false,
  exportProject: noop,
  getBoardMediaUsage: vi.fn(),
  gallery: {
    clearSelection: noop,
    reconcileDeletedBoardOutcome: noop,
    selectBoard: noop,
    selectImage: noop,
    selectItem: noop,
    setCompareImage: noop,
    setCompareItem: noop,
    setItemMultiSelection: noop,
    setPage: noop,
    setPageInfo: noop,
    setSearchTerm: noop,
    setStarredOnly: noop,
    setSemanticSearchText: noop,
    commitSemanticSearch: noop,
    clearSearch: noop,
    setView: noop,
    toggleItemSelection: noop,
    updateSettings: noop,
  },
  galleryValues: resolvedValues(),
  getItemLabel: () => Promise.resolve(null),
  liveFollowEnabled: false,
  ModelInstallStep,
  progressSessions: [],
  pinnedProgressSessionId: null,
  followedProgressSessionId: null,
  followProgressSession: noop,
  notifications: { add: noop, reportError: noop },
  openItemContextMenu: noop,
  projectId: 'project-1',
  projectName: 'Project',
  projects: [],
  widgets: { openGallery: () => true, patchGalleryValues: noop },
};

const actions = {
  clearSearch: vi.fn(),
  commitSemanticSearch: vi.fn(),
  setSearchScope: vi.fn(),
  setSearchTerm: vi.fn(),
  setSemanticImageQuery: vi.fn(),
  setSemanticSearchText: vi.fn(),
};

const archivedBoards = [{ archived: true, id: 'old-board' }];

type HarnessGallery = {
  boards: Array<Pick<GalleryBoard, 'archived' | 'id'>>;
  searchScope: GallerySearchScope;
  searchTerm: string;
  selectedBoardId: string;
  semanticImageQuery: GallerySemanticReference | null;
  semanticSearchText: string | null;
};

/** Write text intents back into controlled values to model the workbench while recording calls. */
const Harness = ({ initial }: { initial: Partial<HarnessGallery> }) => {
  const [gallery, setGallery] = useState<HarnessGallery>({
    boards: [],
    searchScope: 'board',
    searchTerm: '',
    selectedBoardId: 'none',
    semanticImageQuery: null,
    semanticSearchText: null,
    ...initial,
  });
  const contextValue = useMemo(
    () =>
      ({
        actions: {
          ...actions,
          // As the Gallery's actions do: clearing the search clears its scope too.
          clearSearch: () => {
            actions.clearSearch();
            setGallery((current) => ({
              ...current,
              searchScope: 'board',
              searchTerm: '',
              semanticImageQuery: null,
              semanticSearchText: null,
            }));
          },
          setSearchScope: (searchScope: GallerySearchScope) => {
            actions.setSearchScope(searchScope);
            setGallery((current) => ({ ...current, searchScope }));
          },
          setSearchTerm: (searchTerm: string) => {
            actions.setSearchTerm(searchTerm);
            setGallery((current) => ({ ...current, searchTerm, semanticSearchText: null, semanticImageQuery: null }));
          },
          setSemanticSearchText: (semanticSearchText: string) => {
            actions.setSemanticSearchText(semanticSearchText);
            setGallery((current) => ({ ...current, semanticSearchText }));
          },
        },
        gallery: {
          ...gallery,
          isSearchActive: isGallerySearchActive(gallery),
        },
      }) as unknown as GalleryWidgetContextValue,
    [gallery]
  );

  return (
    <GalleryWidgetContext value={contextValue}>
      <GalleryItemSearch />
    </GalleryWidgetContext>
  );
};

const renderSearch = async (
  gallery: Partial<HarnessGallery> = {},
  availability: ImageIndexAvailability | 'unresolved' = { modelName: null, state: 'ready' }
) => {
  if (availability === 'unresolved') {
    mocks.fetchImageIndexAvailability.mockReturnValue(
      new Promise(() => {
        // Never settles: the field renders before availability is known.
      })
    );
  } else {
    mocks.fetchImageIndexAvailability.mockResolvedValue(availability);
  }

  await act(() => {
    root?.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={queryClient ?? new QueryClient()}>
          <GalleryUiProvider adapter={adapter}>
            <Harness initial={gallery} />
          </GalleryUiProvider>
        </QueryClientProvider>
      </ChakraProvider>
    );
  });

  if (availability !== 'unresolved') {
    // The availability query settles after render; the toggle follows it.
    await vi.waitFor(() => expect(queryClient?.getQueryCache().findAll()[0]?.state.status).toBe('success'));
    await act(async () => {
      await Promise.resolve();
    });
  }
};

const getSemanticButton = () =>
  host?.querySelector<HTMLButtonElement>('button[aria-label="widgets.gallery.semanticSearchAriaLabel"]') ?? null;

const getInput = (): HTMLInputElement => {
  const input = host?.querySelector('input');

  if (!input) {
    throw new Error('search input did not render');
  }

  return input;
};

const typeInto = async (value: string) => {
  await page.getByRole('textbox').fill(value);
};

beforeEach(() => {
  host = document.createElement('div');
  host.style.cssText = 'left:0;position:fixed;top:0;width:320px;';
  document.body.append(host);
  root = createRoot(host);
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  Object.values(actions).forEach((action) => action.mockClear());
  openAddModelsSearch.mockClear();
  installStepKind = 'install';
  mocks.fetchImageIndexAvailability.mockReset();
});

afterEach(async () => {
  vi.useRealTimers();
  await act(() => root?.unmount());
  document.querySelectorAll('[data-scope="popover"][data-part="positioner"]').forEach((element) => element.remove());
  queryClient?.clear();
  queryClient = null;
  host?.remove();
  host = null;
  root = null;
});

describe('GalleryItemSearch help', () => {
  it('shows the relative value in a valid prefixed token', async () => {
    await renderSearch();
    const trigger = host?.querySelector<HTMLButtonElement>('button[aria-label="widgets.gallery.searchHelpTitle"]');

    await act(async () => {
      trigger?.click();
      await Promise.resolve();
    });

    const examples = Array.from(document.querySelectorAll('code')).map((element) => element.textContent);

    expect(examples).toContain('from:7d');
    expect(examples).toContain('semantic:dog');
    expect(examples).toContain('semantic:"red fox"');
    expect(examples).not.toContain('7d');
  });
});

describe('GalleryItemSearch semantic filters', () => {
  it('explains disabled indexing for a typed semantic filter while hiding the shortcut', async () => {
    await renderSearch({}, { modelName: null, state: 'disabled' });
    expect(getSemanticButton()).toBeNull();
    expect(getInput().hasAttribute('aria-describedby')).toBe(false);

    await typeInto('semantic:dog');
    const hint = host?.querySelector('[role="status"]');
    expect(hint?.textContent).toBe('widgets.gallery.semanticSearchDisabled');
    expect(getInput().getAttribute('aria-describedby')).toBe(hint?.id);
    expect(getInput().hasAttribute('aria-invalid')).toBe(false);
  });

  it('flags a space after the prefix only outside a quoted description', async () => {
    await renderSearch();
    await typeInto('red semantic: dog');
    const hint = host?.querySelector('[role="status"]');
    expect(hint?.textContent).toBe('widgets.gallery.semanticSearchSpacing');
    expect(getInput().getAttribute('aria-describedby')).toBe(hint?.id);
    expect(getInput().getAttribute('aria-invalid')).toBe('true');

    await typeInto('semantic:"a sign reading semantic: dog"');
    expect(getInput().hasAttribute('aria-invalid')).toBe(false);
    expect(getInput().hasAttribute('aria-describedby')).toBe(false);
  });

  it('inserts a description beside existing filters with the caret inside, then selects it for editing', async () => {
    await renderSearch({ searchTerm: 'from:7d' });

    await act(() => getSemanticButton()?.click());

    const input = getInput();
    expect(input.value).toBe('from:7d semantic:""');
    expect(document.activeElement).toBe(input);
    expect(input.selectionStart).toBe(input.value.length - 1);
    expect(input.selectionEnd).toBe(input.selectionStart);

    await typeInto('from:7d semantic:"red fox"');
    await act(() => getSemanticButton()?.click());
    expect(input.value.slice(input.selectionStart!, input.selectionEnd!)).toBe('red fox');
    expect(input.value).toBe('from:7d semantic:"red fox"');
  });

  it('explains a missing model under a typed filter, and still permits a search', async () => {
    await renderSearch({}, { modelName: 'DFN2B-CLIP', state: 'model_missing' });
    await typeInto('semantic:dog');

    const hint = host?.querySelector('[role="status"]');
    expect(hint?.textContent).toBe('widgets.gallery.semanticSearchModelMissing:DFN2B-CLIP');
    expect(getInput().getAttribute('aria-describedby')).toBe(hint?.id);
    await act(() => getInput().dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Enter' })));
    expect(actions.commitSemanticSearch).toHaveBeenCalledWith('semantic:dog');
  });

  it('keeps mixed input live and commits the entire search only after the typing pause', async () => {
    await renderSearch();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    await typeInto('semantic:su');
    await typeInto('semantic:sun date:today');

    expect(getInput().value).toBe('semantic:sun date:today');
    expect(host?.querySelector('button[aria-label="widgets.gallery.searchHelpTitle"]')).not.toBeNull();
    expect(actions.setSearchTerm).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTime(SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS - 1));
    expect(actions.commitSemanticSearch).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTime(1));
    expect(actions.commitSemanticSearch.mock.calls).toEqual([['semantic:sun date:today']]);
  });

  it('resumes an interrupted date edit on remount without repeating an applied ranking', async () => {
    const initial = {
      searchTerm: 'from:7d',
      semanticImageQuery: { kind: 'text', query: 'fox' },
      semanticSearchText: 'semantic:fox from:7d',
    } as const;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await renderSearch(initial, 'unresolved');
    await act(() => vi.advanceTimersByTime(SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS));
    expect(actions.commitSemanticSearch).not.toHaveBeenCalled();

    const draft = 'semantic:fox date:today';
    await typeInto(draft);
    await act(() => root?.render(null));
    await act(() => vi.advanceTimersByTime(SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS));
    expect(actions.commitSemanticSearch).not.toHaveBeenCalled();

    await renderSearch({ ...initial, semanticSearchText: draft }, 'unresolved');
    expect(getInput().value).toBe(draft);
    await act(() =>
      getInput().dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, isComposing: true, key: 'Enter' }))
    );
    expect(actions.commitSemanticSearch).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTime(SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS));
    expect(actions.commitSemanticSearch.mock.calls).toEqual([[draft]]);
  });

  it('commits at once on Enter and drops the pending timer', async () => {
    await renderSearch();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await typeInto('semantic:"red fox" from:7d');
    await act(() => getInput().dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Enter' })));
    expect(actions.commitSemanticSearch.mock.calls).toEqual([['semantic:"red fox" from:7d']]);
    await act(() => vi.advanceTimersByTime(SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS));
    expect(actions.commitSemanticSearch).toHaveBeenCalledOnce();
  });

  it('cancels a pending ranking on removing the token or clearing the field', async () => {
    await renderSearch();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    await typeInto('semantic:dog date:today');
    await typeInto('date:today');
    expect(actions.setSearchTerm).toHaveBeenCalledWith('date:today');
    await act(() => vi.advanceTimersByTime(SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS));
    await typeInto('semantic:dog');
    await act(() => host?.querySelector<HTMLButtonElement>('button[aria-label="common.clearSearch"]')?.click());
    await act(() => vi.advanceTimersByTime(SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS));
    expect(getInput().value).toBe('');
    expect(actions.commitSemanticSearch).not.toHaveBeenCalled();
  });

  // A semantic search in an archived board finds nothing, so the field says why; a cluster lists its members and a
  // metadata search still matches, so neither needs explaining.
  it.each<{ gallery: Partial<HarnessGallery>; hint: string | null; label: string }>([
    {
      gallery: { boards: archivedBoards, selectedBoardId: 'old-board', semanticSearchText: 'sun' },
      hint: 'widgets.gallery.semanticSearchArchivedBoard',
      label: 'a semantic search in an archived board',
    },
    {
      gallery: {
        boards: archivedBoards,
        selectedBoardId: 'old-board',
        semanticImageQuery: { imageName: 'ref.png', kind: 'image' },
      },
      hint: 'widgets.gallery.semanticSearchArchivedBoard',
      label: 'an image similarity search in an archived board',
    },
    {
      gallery: {
        boards: archivedBoards,
        selectedBoardId: 'old-board',
        semanticImageQuery: { clusterId: 'c1', kind: 'cluster', label: 'Boats' },
      },
      hint: null,
      label: 'a cluster in an archived board',
    },
    {
      gallery: { boards: archivedBoards, searchTerm: 'sun', selectedBoardId: 'old-board' },
      hint: null,
      label: 'a metadata search in an archived board',
    },
    { gallery: { semanticSearchText: 'sun' }, hint: null, label: 'a semantic search on a ready index' },
  ])('shows the hint $hint for $label', async ({ gallery, hint }) => {
    await renderSearch(gallery);

    expect(host?.querySelector('[role="status"]')?.textContent ?? null).toBe(hint);
  });

  it('keeps image references in a chip', async () => {
    await renderSearch({ semanticImageQuery: { imageName: 'ref.png', kind: 'image' } });
    expect(host?.querySelector('input')).toBeNull();
    expect(host?.textContent).toContain('widgets.gallery.semanticSimilarTo');
  });

  it.each(['red fox', null])(
    'shows a saved text ranking with draft %s as an editable token',
    async (semanticSearchText) => {
      await renderSearch({ semanticImageQuery: { kind: 'text', query: 'red fox' }, semanticSearchText }, 'unresolved');
      expect(getInput().value).toBe('semantic:"red fox"');
      await typeInto('semantic:dog');
      expect(getInput().value).toBe('semantic:dog');
    }
  );
});

describe('GalleryItemSearch without the index model', () => {
  const MISSING: ImageIndexAvailability = { modelName: 'DFN2B-CLIP', state: 'model_missing' };
  const popoverText = () =>
    document.querySelector('[data-scope="popover"][data-part="content"][data-state="open"]')?.textContent ?? '';

  it('stays focusable without adding a filter, and opens Add Models on the model from its note', async () => {
    await renderSearch({}, MISSING);
    const button = getSemanticButton();

    expect(button?.getAttribute('aria-disabled')).toBe('true');

    button?.focus();
    await userEvent.keyboard('{Enter}');

    expect(getInput().value).toBe('');
    await vi.waitFor(() => expect(popoverText()).toContain('widgets.gallery.semanticSearchModelMissing:DFN2B-CLIP'));

    await page.getByRole('button', { name: 'widgets.gallery.semanticSearchOpenAddModels' }).click();

    expect(openAddModelsSearch).toHaveBeenCalledExactlyOnceWith('DFN2B-CLIP');
  });

  it.each<{ kind: Exclude<GalleryModelInstallStep['kind'], 'install'>; note: string }>([
    { kind: 'ask-admin', note: 'widgets.gallery.semanticSearchModelAskAdmin' },
    { kind: 'installing', note: 'widgets.gallery.semanticSearchModelInstalling' },
  ])('says what to do next when the step is $kind', async ({ kind, note }) => {
    installStepKind = kind;
    await renderSearch({}, MISSING);

    await act(() => getSemanticButton()?.click());

    await vi.waitFor(() => expect(popoverText()).toContain(note));
    expect(popoverText()).not.toContain('widgets.gallery.semanticSearchOpenAddModels');
  });

  it('keeps focus on the same button when the model arrives with its note open, and then adds the filter', async () => {
    await renderSearch({}, MISSING);
    const button = getSemanticButton();

    button?.focus();
    await userEvent.keyboard('{Enter}');
    await vi.waitFor(() => expect(popoverText()).not.toBe(''));

    mocks.fetchImageIndexAvailability.mockResolvedValue({ modelName: null, state: 'ready' });
    await act(() => queryClient?.refetchQueries());
    await vi.waitFor(() => expect(button?.hasAttribute('aria-disabled')).toBe(false));

    expect(getSemanticButton()).toBe(button);
    expect(popoverText()).toBe('');
    // Focus was in the note; the popover hands it back on the next frame.
    await vi.waitFor(() => expect(document.activeElement).toBe(button));

    await userEvent.keyboard('{Enter}');

    expect(getInput().value).toBe('semantic:""');
  });

  it.each([
    { availability: { modelName: null, state: 'ready' } as const, searches: true },
    { availability: MISSING, searches: false },
  ])('searches by a dropped file only with the model ($availability.state)', async ({ availability, searches }) => {
    await renderSearch({}, availability);
    const transfer = new DataTransfer();

    transfer.items.add(new File(['x'], 'ref.png', { type: 'image/png' }));
    await act(() => getInput().dispatchEvent(new DragEvent('drop', { bubbles: true, dataTransfer: transfer })));

    expect(actions.setSemanticImageQuery.mock.calls.length > 0).toBe(searches);
  });
});

describe('GalleryItemSearch scope', () => {
  const getScope = () => host?.querySelector<HTMLButtonElement>('button[data-gallery-search-scope]') ?? null;

  it('offers no scope for an empty semantic filter until another term or a description is entered', async () => {
    await renderSearch();
    await act(() => getSemanticButton()?.click());
    expect(getScope()).toBeNull();
    expect(getInput().hasAttribute('aria-invalid')).toBe(false);

    await typeInto('semantic:"" from:7d');
    expect(getScope()).not.toBeNull();
    await typeInto('semantic:"   "');
    expect(getScope()).toBeNull();
    await typeInto('semantic:dog');
    expect(getScope()).not.toBeNull();
  });

  it('offers a scope only while a search is active, inside the search row', async () => {
    await renderSearch();
    const height = host!.getBoundingClientRect().height;

    expect(getScope()).toBeNull();

    await typeInto('cat');

    expect(page.getByRole('button', { name: 'widgets.gallery.searchScopeAll' }).element()).toBe(getScope());
    expect(getScope()?.getAttribute('aria-pressed')).toBe('false');
    // Typing never grows the header row, so the grid below stays put.
    expect(host!.getBoundingClientRect().height).toBe(height);
  });

  it('offers it for a semantic search, and for an image similarity search', async () => {
    await renderSearch({ semanticSearchText: 'sunset' });
    expect(getScope()).not.toBeNull();

    await act(() => root?.unmount());
    root = createRoot(host!);
    await renderSearch({ semanticImageQuery: { imageName: 'ref.png', kind: 'image' } });
    expect(getScope()).not.toBeNull();
  });

  it('switches to every board by keyboard', async () => {
    await renderSearch({ searchTerm: 'cat' });

    getScope()?.focus();
    await userEvent.keyboard('{Enter}');

    expect(actions.setSearchScope).toHaveBeenCalledExactlyOnceWith('all');
    expect(getScope()?.getAttribute('aria-pressed')).toBe('true');
  });

  it('leaves with the search when it is cleared', async () => {
    await renderSearch({ searchScope: 'all', searchTerm: 'cat' });

    await act(() => host?.querySelector<HTMLButtonElement>('button[aria-label="common.clearSearch"]')?.click());

    expect(actions.clearSearch).toHaveBeenCalledOnce();
    expect(getScope()).toBeNull();
  });

  it('does not blame an archived selected board for an empty search of every board', async () => {
    await renderSearch({
      boards: archivedBoards,
      searchScope: 'all',
      selectedBoardId: 'old-board',
      semanticSearchText: 'sunset',
    });

    expect(host?.textContent).not.toContain('widgets.gallery.semanticSearchArchivedBoard');
  });
});
