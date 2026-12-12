import type { FoundModel, ModelTaxonomyType } from '@features/models/core/types';

import { DEFAULT_LIBRARY_FILTERS, type ModelLibraryFilters } from '@features/models/core/library';
import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';

/**
 * Preserve manager selection, filters, and forms across view unmounts for the session; intentionally reset on page
 * reload.
 */

export type ModelManagerTab = 'details' | 'add' | 'keys';

/** A resolved HuggingFace checkpoint-repo lookup, kept across tab switches. */
export interface HFLookupState {
  repo: string;
  urls: string[];
  sizes?: Record<string, number>;
}

export interface ModelsUiSnapshot {
  activeTab: ModelManagerTab;
  /** Add Models' search / URL / path box, kept while the manager is closed or another tab shows. */
  addModelsQuery: string;
  /** A new destination cancels any scan, repo lookup or token belonging to the previous field. */
  addModelsRequest: number;
  /** One-shot starter type filter for links identifying a missing model kind rather than a name. */
  addModelsTypeSeed: ModelTaxonomyType | null;
  activeModelKey: string | null;
  /**
   * Whether the detail, not the library, is the pane shown when the manager is too narrow for both; null until the user
   * opens or leaves one, when the manager decides from whether the library is empty.
   */
  detailOpen: boolean | null;
  /** Consume provider reveal once so returning to Keys does not replay an old highlight. */
  highlightProviderId: string | null;
  selectedKeys: ReadonlySet<string>;
  filters: ModelLibraryFilters;
  /** Last folder-scan query and its results, kept across tab switches. */
  scan: { path: string; results: FoundModel[] } | null;
  /** Last HuggingFace repo lookup, kept across tab switches. */
  hfLookup: HFLookupState | null;
  addModelsScope: 'models' | 'addons' | 'components' | 'hosted';
  firstImageOpen: boolean | null;
  queueExpanded: boolean;
  /** Whether the expanded queue fills the detail pane instead of docking as a footer. */
  queueMaximized: boolean;
  /** Scroll offsets per library-list instance, restored on remount. */
  libraryScrollOffsets: Record<string, number>;
  /** Compact/full row density per picker id, remembered across opens. */
  pickerCompactViews: Record<string, boolean>;
  /** Base-architecture chips toggled on per picker id, remembered across opens. */
  pickerBaseFilters: Record<string, readonly string[]>;
}

const createInitialModelsUiSnapshot = (): ModelsUiSnapshot => ({
  activeModelKey: null,
  activeTab: 'add',
  addModelsQuery: '',
  addModelsRequest: 0,
  addModelsTypeSeed: null,
  detailOpen: null,
  firstImageOpen: null,
  filters: { ...DEFAULT_LIBRARY_FILTERS },
  hfLookup: null,
  highlightProviderId: null,
  libraryScrollOffsets: {},
  pickerBaseFilters: {},
  pickerCompactViews: {},
  queueExpanded: false,
  queueMaximized: false,
  scan: null,
  addModelsScope: 'models',
  selectedKeys: new Set(),
});

const store = createExternalStore<ModelsUiSnapshot>(createInitialModelsUiSnapshot());

registerAccountOwnedResource({
  clear: () => store.setSnapshot(createInitialModelsUiSnapshot()),
  name: 'models-ui',
});

/**
 * Every opener reveals the detail and every clear returns to the library, so no caller has to remember the single-pane
 * state: setting a tab or a different model opens the detail; clearing the open model while its Details tab shows
 * closes it. An explicit `detailOpen` wins.
 */
const withDetailOpen = (current: ModelsUiSnapshot, next: Partial<ModelsUiSnapshot>): Partial<ModelsUiSnapshot> => {
  if (next.detailOpen !== undefined) {
    return next;
  }

  if (
    next.activeTab !== undefined ||
    (typeof next.activeModelKey === 'string' && next.activeModelKey !== current.activeModelKey)
  ) {
    return { ...next, detailOpen: true };
  }

  if (next.activeModelKey === null && current.activeModelKey !== null && current.activeTab === 'details') {
    return { ...next, detailOpen: false };
  }

  return next;
};

export const updateModelsUi = (next: Partial<ModelsUiSnapshot>): void => {
  store.patchSnapshot(withDetailOpen(store.getSnapshot(), next));
};

export const toggleModelSelection = (key: string): void => {
  const selectedKeys = new Set(store.getSnapshot().selectedKeys);

  if (selectedKeys.has(key)) {
    selectedKeys.delete(key);
  } else {
    selectedKeys.add(key);
  }

  updateModelsUi({ selectedKeys });
};

/** Drop deleted models from selection/active slots so stale keys never linger. */
export const pruneModelsUiKeys = (deletedKeys: string[]): void => {
  const { activeModelKey, selectedKeys } = store.getSnapshot();
  const deleted = new Set(deletedKeys);

  updateModelsUi({
    activeModelKey: activeModelKey !== null && deleted.has(activeModelKey) ? null : activeModelKey,
    selectedKeys: new Set([...selectedKeys].filter((key) => !deleted.has(key))),
  });
};

// Revealing a tab must also restore the pane a maximized queue is covering.

export const openModelManagerTab = (activeTab: ModelManagerTab): void => {
  updateModelsUi({ activeTab, queueMaximized: false });
};

export const openModelDetail = (modelKey: string): void => {
  updateModelsUi({ activeModelKey: modelKey, activeTab: 'details', queueMaximized: false });
};

/** Return a single-pane manager to its library; side by side nothing changes. */
export const closeModelDetail = (): void => {
  updateModelsUi({ detailOpen: false });
};

/**
 * Decide the starting pane once, when the library first loads: an empty library opens on Add Models, any other on the
 * list. Later installs and deletes never move the user; only openers and Back do.
 */
export const settleInitialModelsPane = (isLibraryEmpty: boolean): void => {
  if (store.getSnapshot().detailOpen === null) {
    updateModelsUi({ detailOpen: isLibraryEmpty });
  }
};

/** Name the requested provider so its possibly offscreen key card can reveal itself. */
export const openExternalProviderKeys = (providerId: string): void => {
  updateModelsUi({ activeTab: 'keys', highlightProviderId: providerId, queueMaximized: false });
};

/** Consumes the pending highlight so it fires once per request. */
export const clearHighlightedProvider = (): void => {
  updateModelsUi({ highlightProviderId: null });
};

// A new Generate draft keeps this setup separate from the user's open projects.
export const openStarterInGenerate = (modelKey: string): void => {
  updateModelsUi({ firstImageOpen: false });
  window.location.hash = `#/app?new=true&intent=generate&starter=${encodeURIComponent(modelKey)}`;
};

/**
 * Search Add Models for external requirement links, replacing whatever the box held, and clear scan/repo results that
 * would hide the starter catalog.
 */
export const requestAddModelsSearch = (query: string): void => {
  updateModelsUi({
    activeTab: 'add',
    addModelsRequest: store.getSnapshot().addModelsRequest + 1,
    addModelsQuery: query,
    addModelsTypeSeed: null,
    hfLookup: null,
    queueMaximized: false,
    scan: null,
    addModelsScope: 'models',
  });
};

/** Seed the starter catalog's type filter for external links identifying a missing model kind. */
export const requestAddModelsTypeFilter = (typeFilter: ModelTaxonomyType): void => {
  updateModelsUi({
    activeTab: 'add',
    addModelsRequest: store.getSnapshot().addModelsRequest + 1,
    // Old search text would hide the very models the link asks for.
    addModelsQuery: '',
    addModelsTypeSeed: typeFilter,
    hfLookup: null,
    queueMaximized: false,
    scan: null,
    addModelsScope: 'models',
  });
};

export const setAddModelsQuery = (addModelsQuery: string): void => {
  updateModelsUi({ addModelsQuery, hfLookup: null, scan: null });
};

/** Reads the pending type seed without consuming it, so a `useState` initializer StrictMode runs twice sees it. */
export const getAddModelsTypeSeed = (): ModelTaxonomyType | null => store.getSnapshot().addModelsTypeSeed;

/** Consume the type seed silently; subscribers do not read it and the mounting reader already captured it. */
export const clearAddModelsTypeSeed = (): void => {
  const snapshot = store.getSnapshot();

  if (snapshot.addModelsTypeSeed !== null) {
    store.setSnapshotSilently({ ...snapshot, addModelsTypeSeed: null });
  }
};

export const openInstallQueue = (): void => {
  updateModelsUi({ queueExpanded: true });
};

export const setQueueExpanded = (queueExpanded: boolean): void => {
  updateModelsUi({ queueExpanded });
};

export const setQueueMaximized = (queueMaximized: boolean): void => {
  updateModelsUi({ queueMaximized });
};

export const saveLibraryScrollOffset = (instanceId: string, offset: number): void => {
  const snapshot = store.getSnapshot();

  // Silent: scroll offsets are read on mount, never subscribed to.
  store.setSnapshotSilently({
    ...snapshot,
    libraryScrollOffsets: { ...snapshot.libraryScrollOffsets, [instanceId]: offset },
  });
};

export const getLibraryScrollOffset = (instanceId: string): number =>
  store.getSnapshot().libraryScrollOffsets[instanceId] ?? 0;

/** Row density is a per-picker preference, so sibling pickers of a kind agree. */
export const setPickerCompactView = (pickerId: string, isCompact: boolean): void => {
  const snapshot = store.getSnapshot();

  updateModelsUi({ pickerCompactViews: { ...snapshot.pickerCompactViews, [pickerId]: isCompact } });
};

/** Base filters are a per-picker preference too; an empty list means "every base". */
export const setPickerBaseFilters = (pickerId: string, bases: readonly string[]): void => {
  const snapshot = store.getSnapshot();

  updateModelsUi({ pickerBaseFilters: { ...snapshot.pickerBaseFilters, [pickerId]: bases } });
};

export const getModelsUiSnapshotForTests = (): ModelsUiSnapshot => store.getSnapshot();

export const useModelsUiSelector = store.useSelector;

export const useModelsUi = (): ModelsUiSnapshot => store.useSnapshot();
