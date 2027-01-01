import type {
  GalleryImageItem,
  GalleryItem,
  GalleryItemKey,
  GalleryItemKind,
  GalleryItemRef,
  GalleryView,
} from '@features/gallery';
import type {
  GalleryItemsPage,
  GalleryNavigationEntry,
  GalleryNavigationPlace,
  GallerySemanticReference,
  getGallerySelectedImageQuery,
} from '@features/gallery/contracts';
import type { GalleryItemsFilter } from '@features/gallery/queries';
import type { QueueItem, QueueProgressSession } from '@features/queue/contracts';

import {
  compareGalleryItems,
  gallerySemanticReferenceKey,
  getGalleryItemView,
  getGalleryNavigationStep,
  getGallerySelectionIntent,
  getGallerySessionNavigationKey,
  resolveGalleryNavigationPlace,
  subscribeGallerySelectionIntents,
  toGalleryItemKey,
  toGalleryItemRef,
} from '@features/gallery/contracts';
import {
  GALLERY_MAX_ROWS,
  GALLERY_PAGE_SIZE,
  fetchGalleryItemsPage,
  fetchVerifiedGalleryItemPage,
  isDateBoardId,
  galleryItemNamesOptions,
  galleryItemsPageOptions,
  galleryStarredStripOptions,
} from '@features/gallery/queries';
import { useMountEffect } from '@platform/react/useMountEffect';
import { parseDateTokens } from '@platform/search/dateTokens';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { useQueries, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';

/** Query merging, cursor, boundary fetches and prefetch over shared absolute pages. */

const EMPTY_PREVIEW_ITEMS: GalleryItem[] = [];

/** A ranked filmstrip reuses the stamped page only while ranking, board and kind still match. */
export const getPreviewSelectedPage = ({
  galleryPage,
  navigationBoardId,
  navigationMediaKind,
  navigationSemanticKey,
  navigationSearchTerm,
  navigationStarredOnly,
  selectedImageQuery,
}: {
  galleryPage: number;
  navigationBoardId: string;
  /** The media kind Preview navigates; null lists both. */
  navigationMediaKind: GalleryItemKind | null;
  navigationSemanticKey: string;
  navigationSearchTerm: string;
  navigationStarredOnly: boolean;
  selectedImageQuery: ReturnType<typeof getGallerySelectedImageQuery>;
}): number =>
  navigationSemanticKey === ''
    ? selectedImageQuery.semanticKey === null
      ? selectedImageQuery.page
      : 0
    : selectedImageQuery.boardId === navigationBoardId &&
        selectedImageQuery.semanticKey === navigationSemanticKey &&
        selectedImageQuery.mediaKind === navigationMediaKind &&
        selectedImageQuery.searchTerm === navigationSearchTerm &&
        selectedImageQuery.starredOnly === navigationStarredOnly
      ? selectedImageQuery.page
      : galleryPage;

const getOrderedPreviewItems = (
  items: GalleryItem[],
  imageOrderDir: 'ASC' | 'DESC',
  inputOrder: 'display' | 'newest-first'
): GalleryItem[] =>
  items
    .map((item, index) => ({ index, item }))
    .sort((a, b) => {
      const canonicalOrder = compareGalleryItems(a.item, b.item, { orderDir: imageOrderDir });

      if (canonicalOrder !== 0) {
        return canonicalOrder;
      }

      return inputOrder === 'newest-first' && imageOrderDir === 'ASC' ? b.index - a.index : a.index - b.index;
    })
    .map(({ item }) => item);

const getOrderedLocalItems = ({
  boardId,
  galleryView,
  items,
  imageOrderDir,
  mediaKind,
}: {
  boardId: string;
  galleryView: GalleryView;
  items: GalleryItem[];
  imageOrderDir: 'ASC' | 'DESC';
  /** The listing's media-kind restriction; null lists both. */
  mediaKind: GalleryItemKind | null;
}): GalleryItem[] =>
  getOrderedPreviewItems(
    items.filter(
      (item) =>
        item.boardId === boardId &&
        getGalleryItemView(item) === galleryView &&
        (mediaKind === null || item.kind === mediaKind)
    ),
    imageOrderDir,
    'newest-first'
  );

export const mergePreviewBoardItems = (
  backendItems: GalleryItem[],
  localItems: GalleryItem[],
  imageOrderDir: 'ASC' | 'DESC',
  { isRanked = false }: { isRanked?: boolean } = {}
): GalleryItem[] => {
  const backendKeys = new Set(backendItems.map(toGalleryItemKey));

  // Preserve ranking order and exclude local generations; retain out-of-ranking selection as a cursor anchor so arrows
  // remain usable.
  if (isRanked) {
    const anchors = localItems.filter((item) => !backendKeys.has(toGalleryItemKey(item)));

    return [...anchors, ...backendItems].slice(0, GALLERY_MAX_ROWS);
  }

  const missingLocalItems = localItems.filter((item) => !backendKeys.has(toGalleryItemKey(item)));

  if (missingLocalItems.length === 0) {
    return backendItems.slice(0, GALLERY_MAX_ROWS);
  }

  return getOrderedPreviewItems([...backendItems, ...missingLocalItems], imageOrderDir, 'display').slice(
    0,
    GALLERY_MAX_ROWS
  );
};

const toItemEntries = (items: readonly GalleryItem[]): GalleryNavigationEntry[] =>
  items.map((item) => ({ item, kind: 'item' }));

type NavigationSections = readonly (readonly GalleryNavigationEntry[])[];

const findItemSection = (sections: NavigationSections, key: GalleryItemKey): number =>
  sections.findIndex((section) =>
    section.some((entry) => entry.kind === 'item' && toGalleryItemKey(entry.item) === key)
  );

const getEntryKey = (entry: GalleryNavigationEntry): string =>
  entry.kind === 'item' ? toGalleryItemKey(entry.item) : `${entry.kind}:${entry.id}`;

const isSameOrder = (a: NavigationSections, b: NavigationSections): boolean =>
  a === b ||
  (a.length === b.length &&
    a.every((section, index) => {
      const other = b[index]!;

      return (
        section.length === other.length && section.every((entry, at) => getEntryKey(entry) === getEntryKey(other[at]!))
      );
    }));

interface PreviewNavigationPlace extends GalleryNavigationPlace {
  listingKey: string;
  selectionIntent: number;
}

/** A step's destination: a saved item, a running session, a page not loaded yet (`more`), or nothing (null). */
export type PreviewNeighbor =
  | { kind: 'item'; item: GalleryItem }
  | { kind: 'more' }
  | { kind: 'session'; id: string }
  | null;

export interface PreviewNeighbors {
  next: PreviewNeighbor;
  previous: PreviewNeighbor;
}

const NO_NEIGHBORS: PreviewNeighbors = { next: null, previous: null };

const toNeighbor = (entry: GalleryNavigationEntry | null): PreviewNeighbor =>
  entry === null
    ? null
    : entry.kind === 'item'
      ? { item: entry.item, kind: 'item' }
      : entry.kind === 'session'
        ? { id: entry.id, kind: 'session' }
        : null;

export interface PreviewNavigationState {
  /** Every saved item the arrows can reach, in order: the starred strip, then the listing. */
  boardItems: GalleryItem[];
  isLoadingBoard: boolean;
  /** Resolves true once a step was dispatched; false when there was nowhere to go or the step went stale. */
  navigate: (offset: -1 | 1) => Promise<boolean>;
  /** What each step would land on, so a swipe can show it before committing. */
  neighbors: PreviewNeighbors;
  /** The selection's place in the whole strip-then-listing order (-1 while following live or off the list), and that
   * order's length. */
  position: { index: number; total: number };
  /** Identity of the backing query — the action context's filter identity. */
  navigationQueryKey: string;
  /** The page a selection of `item` is stamped with — see the action context's `getItemSelectionPage`. */
  getSelectionPage: (item: GalleryItem) => number;
  /** The loaded page of `item`, else the opening page; unloaded items never read as the top. */
  getNavigatedPage: (item: GalleryItem) => number;
  /** Lazily fetch the full ordered listing when an action needs an item beyond the sparse loaded pages. */
  loadOrderedRefs: (signal: AbortSignal) => Promise<GalleryItemRef[]>;
  /** `unloadedPage` stamps an item no loaded page holds, in place of the listing's first page. */
  selectPreviewItem: (item: GalleryItem, unloadedPage?: number) => void;
  /** How many of `boardItems` lead as the starred strip, ahead of the in-progress sessions. */
  stripItemCount: number;
}

export const usePreviewNavigation = ({
  followedSessionId,
  followSession,
  isComparing,
  localItems,
  progressSessions,
  queueItems,
  galleryBoardId,
  galleryMediaKind,
  galleryPage,
  galleryPaginationMode,
  gallerySearchTerm,
  galleryStarredOnly,
  selectGalleryItem,
  selectedImageQuery,
  selectedItem,
  selectedItemKey,
  semanticQuery,
}: {
  /** The live session on screen, when the preview is following one; the cursor sits on it. */
  followedSessionId: string | null;
  followSession: (sessionId: string) => void;
  /** The board the gallery grid shows; a ranked list ranks within it, as the grid does. */
  galleryBoardId: string;
  /** The kinds the gallery grid lists (null for both); a ranked list follows it like the board. */
  galleryMediaKind: GalleryItemKind | null;
  /** The page the gallery grid is on; a ranked list mirrors it (see below). */
  galleryPage: number;
  /** The gallery's own pagination mode, likewise mirrored by a ranked list. */
  galleryPaginationMode: 'infinite' | 'paginated';
  gallerySearchTerm: string;
  galleryStarredOnly: boolean;
  isComparing: boolean;
  /** Recent local generations, already normalized to gallery items. */
  localItems: GalleryImageItem[];
  /** The gallery's in-progress tiles, in its order; only running ones can be stepped onto. */
  progressSessions: readonly QueueProgressSession[];
  queueItems: QueueItem[];
  selectGalleryItem: (item: GalleryItem, selectionPage: number, absoluteIndex?: number) => void;
  selectedImageQuery: ReturnType<typeof getGallerySelectedImageQuery>;
  selectedItem: GalleryItem | null;
  selectedItemKey: GalleryItemKey | null;
  /** The gallery's active similarity search, or null for the board listing. */
  semanticQuery: GallerySemanticReference | null;
}): PreviewNavigationState => {
  const accountScope = captureAccountScope();
  // A ranked filmstrip follows the gallery's current search, board and paging; a listing follows the selection's.
  const navigationSemanticQuery = selectedImageQuery.itemBoard ? null : semanticQuery;
  const navigationBoardId = navigationSemanticQuery ? galleryBoardId : selectedImageQuery.boardId;
  const navigationGalleryView = selectedImageQuery.galleryView;
  const navigationOrderDir = selectedImageQuery.imageOrderDir;
  // Media kind follows the same rule as the ranking: a ranked filmstrip navigates the Gallery's live kind, a listing
  // the stamp's. Host steps stamp exactly what was navigated (see the reducer's getRankingStampFields).
  const navigationMediaKind = navigationSemanticQuery ? galleryMediaKind : selectedImageQuery.mediaKind;
  // The grid partitions: its listing is unstarred-only, with the starred items in the strip above it, unless the
  // starred filter is on.
  const navigationStarredOnly = navigationSemanticQuery ? galleryStarredOnly : selectedImageQuery.starredOnly;
  const navigationSearchTerm = navigationSemanticQuery ? gallerySearchTerm : selectedImageQuery.searchTerm;
  const selectedImageSearch = useMemo(() => parseDateTokens(navigationSearchTerm), [navigationSearchTerm]);
  const navigationSemanticKey = gallerySemanticReferenceKey(navigationSemanticQuery);
  const navigationPaginationMode =
    navigationSemanticQuery === null ? selectedImageQuery.paginationMode : galleryPaginationMode;
  const selectedPage = getPreviewSelectedPage({
    galleryPage,
    navigationBoardId,
    navigationMediaKind,
    navigationSemanticKey,
    navigationSearchTerm,
    navigationStarredOnly,
    selectedImageQuery,
  });
  // Following live has a cursor too, so the listing loads for the step off it.
  const hasNavigationContext = selectedItem !== null || followedSessionId !== null;
  const navigationContextKey = `${accountScope.epoch}:${followedSessionId ?? ''}:${selectedItemKey ?? ''}:${navigationBoardId}:${navigationGalleryView}:${navigationOrderDir}:${navigationMediaKind ?? ''}:${navigationPaginationMode}:${selectedPage}:${navigationSearchTerm}:${navigationStarredOnly}:${navigationSemanticKey}`;
  const navigationQueryKey = `${accountScope.epoch}:${navigationBoardId}:${navigationGalleryView}:${navigationOrderDir}:${navigationMediaKind ?? ''}:${navigationPaginationMode}:${navigationSearchTerm}:${navigationStarredOnly}:${navigationSemanticKey}`;
  const queryClient = useQueryClient();

  // Publish navigation context in layout effect so boundary-fetch continuations cannot observe new UI with a stale
  // fence.
  const navigationContextKeyRef = useRef(navigationContextKey);
  const navigationQueryKeyRef = useRef(navigationQueryKey);
  const pendingNavigationContextRef = useRef<string | null>(null);
  const pageFetchRequestRef = useRef<{ contextKey: string; controller: AbortController } | null>(null);

  useLayoutEffect(() => {
    navigationContextKeyRef.current = navigationContextKey;
    navigationQueryKeyRef.current = navigationQueryKey;
    const pageFetchRequest = pageFetchRequestRef.current;

    if (pageFetchRequest && pageFetchRequest.contextKey !== navigationContextKey) {
      pageFetchRequest.controller.abort();
      pageFetchRequestRef.current = null;
    }

    if (pendingNavigationContextRef.current !== navigationContextKey) {
      pendingNavigationContextRef.current = null;
    }
  }, [navigationContextKey, navigationQueryKey]);

  useMountEffect(() => () => pageFetchRequestRef.current?.controller.abort());

  const isPaginatedWindow = navigationPaginationMode === 'paginated';
  const selectedPageOffset = Math.max(0, selectedPage) * GALLERY_PAGE_SIZE;
  const isDeepPageWindow =
    !isPaginatedWindow && navigationSemanticQuery === null && selectedPageOffset >= GALLERY_MAX_ROWS;

  const listingFilter = useMemo(
    (): GalleryItemsFilter => ({
      boardId: navigationBoardId,
      createdFrom: selectedImageSearch.range?.from,
      createdTo: selectedImageSearch.range?.to,
      galleryView: navigationGalleryView,
      ...(navigationMediaKind ? { mediaKind: navigationMediaKind } : {}),
      orderDir: navigationOrderDir,
      searchTerm: selectedImageSearch.text,
      ...(navigationSemanticQuery ? { semanticQuery: navigationSemanticQuery } : {}),
    }),
    [
      navigationBoardId,
      navigationGalleryView,
      navigationMediaKind,
      navigationOrderDir,
      navigationSemanticQuery,
      selectedImageSearch,
    ]
  );

  const listingFilterWithStarred = useMemo(
    () => ({ ...listingFilter, starred: navigationStarredOnly }),
    [listingFilter, navigationStarredOnly]
  );
  const selectedPageQuery = useQuery({
    ...galleryItemsPageOptions(listingFilterWithStarred, selectedPageOffset),
    enabled: hasNavigationContext,
  });
  const adjacentPageOffsets = useMemo(() => {
    const offsets: number[] = [];

    if (selectedPageOffset >= GALLERY_PAGE_SIZE) {
      offsets.push(selectedPageOffset - GALLERY_PAGE_SIZE);
    }

    if (selectedPageQuery.data === undefined || selectedPageOffset + GALLERY_PAGE_SIZE < selectedPageQuery.data.total) {
      offsets.push(selectedPageOffset + GALLERY_PAGE_SIZE);
    }

    return offsets;
  }, [selectedPageOffset, selectedPageQuery.data]);
  const adjacentPageQueries = useQueries({
    queries: adjacentPageOffsets.map((offset) => ({
      ...galleryItemsPageOptions(listingFilterWithStarred, offset),
      enabled: hasNavigationContext,
    })),
  });
  const boardPageResults = useMemo(
    () =>
      [
        { offset: selectedPageOffset, data: selectedPageQuery.data },
        ...adjacentPageOffsets.map((offset, index) => ({
          offset,
          data: adjacentPageQueries[index]?.data,
        })),
      ]
        .filter((page): page is { offset: number; data: GalleryItemsPage } => page.data !== undefined)
        .sort((a, b) => a.offset - b.offset),
    [adjacentPageOffsets, adjacentPageQueries, selectedPageOffset, selectedPageQuery.data]
  );
  const backendBoardItems = useMemo(() => boardPageResults.flatMap(({ data }) => data.items), [boardPageResults]);
  const listingTotal = selectedPageQuery.data?.total ?? boardPageResults[0]?.data.total;
  const isFetchingBoardItems = selectedPageQuery.isFetching || adjacentPageQueries.some((query) => query.isFetching);

  // Share Gallery's bounded starred strip except for ranked, starred-only, or deep windows.
  const hasStrip =
    hasNavigationContext && !navigationStarredOnly && navigationSemanticQuery === null && !isDeepPageWindow;
  const { data: stripData } = useQuery({ ...galleryStarredStripOptions(listingFilter), enabled: hasStrip });
  const stripItems = useMemo(() => {
    if (!hasStrip) {
      return EMPTY_PREVIEW_ITEMS;
    }

    const items = stripData?.items ?? EMPTY_PREVIEW_ITEMS;

    // A starred selection beyond the strip's bound (the grid hides it behind "Show all") still belongs to the starred
    // partition: it joins the strip section so the arrows have somewhere to step from.
    return selectedItem?.starred && !items.some((item) => toGalleryItemKey(item) === selectedItemKey)
      ? [...items, selectedItem]
      : items;
  }, [hasStrip, selectedItem, selectedItemKey, stripData]);

  const getSelectionPageIn = useCallback(
    (item: GalleryItem, pages: typeof boardPageResults, unloadedPage?: number): number => {
      const itemKey = toGalleryItemKey(item);
      const page = pages.find(({ data }) => data.items.some((candidate) => toGalleryItemKey(candidate) === itemKey));

      // Ranked picks retain their exact result page.
      if (navigationSemanticQuery !== null) {
        return page === undefined ? selectedPage : page.offset / GALLERY_PAGE_SIZE;
      }

      return page === undefined
        ? (unloadedPage ?? (isPaginatedWindow && !isDeepPageWindow ? selectedPage : 0))
        : page.offset / GALLERY_PAGE_SIZE;
    },
    [isDeepPageWindow, isPaginatedWindow, navigationSemanticQuery, selectedPage]
  );
  const stampSelection = useCallback(
    (item: GalleryItem, pages: typeof boardPageResults, unloadedPage?: number) => {
      if (isAccountScopeCurrent(accountScope)) {
        const page = pages.find(({ data }) =>
          data.items.some((candidate) => toGalleryItemKey(candidate) === toGalleryItemKey(item))
        );
        const itemIndex = page?.data.items.findIndex(
          (candidate) => toGalleryItemKey(candidate) === toGalleryItemKey(item)
        );
        const pageItemIndex = itemIndex !== undefined && itemIndex >= 0 ? itemIndex : undefined;
        const candidateAbsoluteIndex =
          page && pageItemIndex !== undefined
            ? (page.data.itemIndices?.[pageItemIndex] ?? page.offset + pageItemIndex)
            : undefined;
        const absoluteIndex =
          candidateAbsoluteIndex !== undefined &&
          Number.isInteger(candidateAbsoluteIndex) &&
          candidateAbsoluteIndex >= 0
            ? candidateAbsoluteIndex
            : undefined;

        selectGalleryItem(item, getSelectionPageIn(item, pages, unloadedPage), absoluteIndex);
      }
    },
    [accountScope, getSelectionPageIn, selectGalleryItem]
  );
  const getSelectionPage = useCallback(
    (item: GalleryItem) => getSelectionPageIn(item, boardPageResults),
    [boardPageResults, getSelectionPageIn]
  );
  const getNavigatedPage = useCallback(
    (item: GalleryItem) => {
      const itemKey = toGalleryItemKey(item);
      const page = boardPageResults.find(({ data }) =>
        data.items.some((candidate) => toGalleryItemKey(candidate) === itemKey)
      );

      return page === undefined ? selectedPage : page.offset / GALLERY_PAGE_SIZE;
    },
    [boardPageResults, selectedPage]
  );
  const [selectionPlace, setSelectionPlace] = useState<PreviewNavigationPlace | null>(null);
  // An explicit pick, even of the shown item, is a new selection: it no longer holds a place it left.
  const selectPreviewItem = useCallback(
    (item: GalleryItem, unloadedPage?: number) => {
      setSelectionPlace(null);
      stampSelection(item, boardPageResults, unloadedPage);
    },
    [boardPageResults, stampSelection]
  );

  const optimisticQueueItemIds = useMemo(
    () =>
      new Set(
        queueItems.filter((item) => item.status === 'pending' || item.status === 'running').map((item) => item.id)
      ),
    [queueItems]
  );
  const navigationLocalItems = useMemo(() => {
    // Keep recent results until listings catch up, except in filtered or deep windows where they do not belong.
    const hasActiveSearch =
      navigationStarredOnly || selectedImageSearch.text.trim() !== '' || selectedImageSearch.range !== undefined;

    if (!hasActiveSearch && !isPaginatedWindow && !isDeepPageWindow) {
      return localItems;
    }

    const refreshingSelectedSourceId =
      isFetchingBoardItems && selectedItem?.kind === 'image' ? selectedItem.sourceQueueItemId : null;

    return localItems.filter(
      (item) =>
        (item.sourceQueueItemId !== undefined && optimisticQueueItemIds.has(item.sourceQueueItemId)) ||
        item.sourceQueueItemId === refreshingSelectedSourceId
    );
  }, [
    isDeepPageWindow,
    isFetchingBoardItems,
    isPaginatedWindow,
    localItems,
    navigationStarredOnly,
    optimisticQueueItemIds,
    selectedImageSearch,
    selectedItem,
  ]);
  const localBoardItems = useMemo(
    () =>
      getOrderedLocalItems({
        boardId: navigationBoardId,
        galleryView: navigationGalleryView,
        items: navigationLocalItems,
        imageOrderDir: navigationOrderDir,
        mediaKind: navigationMediaKind,
      }),
    [navigationBoardId, navigationGalleryView, navigationLocalItems, navigationMediaKind, navigationOrderDir]
  );
  const previewLocalBoardItems = useMemo(() => {
    // A recent starred since it landed has moved to the strip.
    const listingLocalItems = hasStrip ? localBoardItems.filter((item) => !item.starred) : localBoardItems;

    if (
      !selectedItem ||
      (hasStrip && selectedItem.starred) ||
      listingLocalItems.some((item) => toGalleryItemKey(item) === selectedItemKey)
    ) {
      return listingLocalItems;
    }

    return [selectedItem, ...listingLocalItems];
  }, [hasStrip, localBoardItems, selectedItem, selectedItemKey]);
  // Rankings accept only selection as cursor anchor, never board recents.
  const previewMergeItems = useMemo(
    () =>
      navigationSemanticQuery === null ? previewLocalBoardItems : selectedItem ? [selectedItem] : EMPTY_PREVIEW_ITEMS,
    [navigationSemanticQuery, previewLocalBoardItems, selectedItem]
  );
  // The listing and the strip refetch independently, so an item just starred can sit on both sides for a moment; the
  // strip keeps it.
  const stripKeys = useMemo(() => new Set(stripItems.map(toGalleryItemKey)), [stripItems]);
  const mergeListingItems = useCallback(
    (backendItems: GalleryItem[]) =>
      mergePreviewBoardItems(backendItems, previewMergeItems, navigationOrderDir, {
        isRanked: navigationSemanticQuery !== null,
      }).filter((item) => !stripKeys.has(toGalleryItemKey(item))),
    [navigationOrderDir, navigationSemanticQuery, previewMergeItems, stripKeys]
  );
  const listingItems = useMemo(
    () => (hasNavigationContext ? mergeListingItems(backendBoardItems) : EMPTY_PREVIEW_ITEMS),
    [backendBoardItems, hasNavigationContext, mergeListingItems]
  );
  const boardItems = useMemo(
    () => (stripItems.length === 0 ? listingItems : [...stripItems, ...listingItems]),
    [listingItems, stripItems]
  );
  const loadOrderedRefs = useCallback(
    async (signal: AbortSignal): Promise<GalleryItemRef[]> => {
      const requestSignal = AbortSignal.any([signal, accountScope.signal]);
      requestSignal.throwIfAborted();
      const namesPromise = queryClient.fetchQuery(galleryItemNamesOptions(listingFilterWithStarred));
      let abortListener: (() => void) | undefined;

      try {
        const names = await Promise.race([
          namesPromise,
          new Promise<never>((_resolve, reject) => {
            abortListener = () =>
              reject(requestSignal.reason ?? new DOMException('The operation was aborted.', 'AbortError'));
            requestSignal.addEventListener('abort', abortListener, { once: true });
            if (requestSignal.aborted) {
              abortListener();
            }
          }),
        ]);

        requestSignal.throwIfAborted();
        // Fenced on the listing, not the selection: a deletion clears the selection before it asks for this order.
        if (!isAccountScopeCurrent(accountScope) || navigationQueryKeyRef.current !== navigationQueryKey) {
          throw new DOMException('The Preview listing changed.', 'AbortError');
        }

        return [...stripItems.map(toGalleryItemRef), ...names.items];
      } finally {
        if (abortListener) {
          requestSignal.removeEventListener('abort', abortListener);
        }
      }
    },
    [accountScope, listingFilterWithStarred, navigationQueryKey, queryClient, stripItems]
  );
  const isLoadingBoard = hasNavigationContext && isFetchingBoardItems;
  const sessionEntries = useMemo(
    (): GalleryNavigationEntry[] =>
      progressSessions.map((session) => ({ id: session.id, kind: 'session', navigable: session.state === 'running' })),
    [progressSessions]
  );
  const stripEntries = useMemo(() => toItemEntries(stripItems), [stripItems]);
  // The grid's order: the starred strip it pins at the top, its In progress section, then the listing.
  const navigationSections = useMemo(
    () => [stripEntries, sessionEntries, toItemEntries(listingItems)],
    [listingItems, sessionEntries, stripEntries]
  );
  // The live session while following it, else the selection; a session that has just gone gives way to the selection.
  const cursorKeys = useMemo(
    () => [followedSessionId === null ? null : getGallerySessionNavigationKey(followedSessionId), selectedItemKey],
    [followedSessionId, selectedItemKey]
  );
  // Starring or unstarring the shown item moves it between the strip and the listing. Until the selection changes, the
  // arrows step from the place it left, as the grid's do. The order is kept current while the item stays in its section,
  // so pages loaded after the selection count.
  const placeListingKey = `${navigationQueryKey}:${hasStrip}`;
  const selectionIntent = useSyncExternalStore(subscribeGallerySelectionIntents, getGallerySelectionIntent);
  const isPlaceStale = (place: PreviewNavigationPlace, key: GalleryItemKey): boolean => {
    // By content: inputs that leave the order unchanged still rebuild the sections.
    if (isSameOrder(place.order, navigationSections)) {
      return false;
    }

    const recordedSection = findItemSection(place.order, key);

    return recordedSection === -1 || recordedSection === findItemSection(navigationSections, key);
  };

  // Selecting the item again, after clearing or from Gallery, is a new selection: it starts from where the item is now.
  if (selectedItemKey === null && selectionPlace !== null) {
    setSelectionPlace(null);
  } else if (
    selectedItemKey !== null &&
    (selectionPlace?.key !== selectedItemKey ||
      selectionPlace.listingKey !== placeListingKey ||
      selectionPlace.selectionIntent !== selectionIntent ||
      isPlaceStale(selectionPlace, selectedItemKey))
  ) {
    setSelectionPlace({
      key: selectedItemKey,
      listingKey: placeListingKey,
      order: navigationSections,
      selectionIntent,
    });
  }

  const vacatedCursor = useMemo(() => {
    if (
      followedSessionId !== null ||
      selectionPlace === null ||
      selectionPlace.key !== selectedItemKey ||
      selectionPlace.listingKey !== placeListingKey
    ) {
      return null;
    }

    const cursor = resolveGalleryNavigationPlace(navigationSections, selectionPlace);

    return cursor?.vacated ? cursor : null;
  }, [followedSessionId, navigationSections, placeListingKey, selectedItemKey, selectionPlace]);
  // Without the shown item, which now stands elsewhere in the order, so a step never lands back on it.
  const getStep = useCallback(
    (sections: NavigationSections, direction: 'left' | 'right') =>
      vacatedCursor === null
        ? getGalleryNavigationStep(sections, cursorKeys, direction)
        : getGalleryNavigationStep(
            sections.map((section) =>
              section.filter((entry) => entry.kind !== 'item' || toGalleryItemKey(entry.item) !== selectedItemKey)
            ),
            [vacatedCursor.key],
            direction,
            1,
            { vacated: vacatedCursor.vacated }
          ),
    [cursorKeys, selectedItemKey, vacatedCursor]
  );
  const cursorItemKey = vacatedCursor?.key ?? selectedItemKey;
  const navigationCursor =
    followedSessionId !== null || selectedItemKey === null
      ? -1
      : boardItems.findIndex((item) => toGalleryItemKey(item) === selectedItemKey);
  const cursorListingPage = boardPageResults.find(({ data }) =>
    data.items.some((item) => toGalleryItemKey(item) === cursorItemKey)
  );
  const cursorPageOffset = cursorListingPage?.offset ?? selectedPageOffset;
  const cursorListingPageItems =
    vacatedCursor === null
      ? (cursorListingPage?.data.items ?? EMPTY_PREVIEW_ITEMS)
      : (cursorListingPage?.data.items ?? EMPTY_PREVIEW_ITEMS).filter(
          (item) => toGalleryItemKey(item) !== selectedItemKey
        );
  const isCursorListingItem = (item: GalleryItem | undefined): boolean =>
    item !== undefined && toGalleryItemKey(item) === cursorItemKey;
  const cursorStartsPage = isCursorListingItem(cursorListingPageItems[0]);
  const cursorEndsPage = isCursorListingItem(cursorListingPageItems.at(-1));
  // A recent local item or another section can sit just past a page edge; while the neighboring page is missing,
  // loading, or failed, a loaded step would skip that page's items.
  const isListingPageUnresolved = (pageOffset: number): boolean => {
    if (pageOffset < 0 || (listingTotal !== undefined && pageOffset >= listingTotal)) {
      return false;
    }

    const pageQuery =
      pageOffset === selectedPageOffset
        ? selectedPageQuery
        : adjacentPageQueries[adjacentPageOffsets.indexOf(pageOffset)];

    return (
      !boardPageResults.some(({ offset }) => offset === pageOffset) ||
      pageQuery?.isFetching === true ||
      pageQuery?.isError === true
    );
  };
  // A vacated cursor's step toward its own entry lands on that entry.
  const hasUnresolvedPreviousListingPage =
    vacatedCursor?.vacated !== 'after' &&
    cursorStartsPage &&
    isListingPageUnresolved(cursorPageOffset - GALLERY_PAGE_SIZE);
  const hasUnresolvedNextListingPage =
    vacatedCursor?.vacated !== 'before' &&
    cursorEndsPage &&
    isListingPageUnresolved(cursorPageOffset + GALLERY_PAGE_SIZE);
  const selectedItemIsMissingFromStampedPage =
    selectedItem !== null &&
    selectedItemKey !== null &&
    navigationSemanticQuery === null &&
    !isDateBoardId(navigationBoardId) &&
    selectedPageQuery.data !== undefined &&
    !selectedPageQuery.isFetching &&
    !stripItems.some((item) => toGalleryItemKey(item) === selectedItemKey) &&
    !navigationLocalItems.some((item) => toGalleryItemKey(item) === selectedItemKey) &&
    !boardPageResults
      .find(({ offset }) => offset === selectedPageOffset)
      ?.data.items.some((item) => toGalleryItemKey(item) === selectedItemKey);
  const selectedItemNeedsLocation = selectedItemIsMissingFromStampedPage;
  // A vacated cursor stands on a loaded item; where the shown item went does not matter to the step.
  const cursorNeedsLocation = selectedItemNeedsLocation && vacatedCursor === null;
  // `boardItems` holds only the pages around the selection; the listing part of the cursor is offset by where that
  // window starts, and the total adds the listing items outside it. A selection not yet located in its listing sits in
  // the window only as an anchor, so it has no position until a step locates it.
  const windowStartIndex = boardPageResults[0]?.offset ?? 0;
  const isSelectionInLoadedPage = boardPageResults.some(({ data }) =>
    data.items.some((item) => toGalleryItemKey(item) === selectedItemKey)
  );
  const positionIndex =
    selectedItemNeedsLocation && !isSelectionInLoadedPage
      ? -1
      : navigationCursor < stripItems.length
        ? navigationCursor
        : navigationCursor + windowStartIndex;
  const positionTotal =
    selectedItemNeedsLocation && !isSelectionInLoadedPage
      ? stripItems.length + (listingTotal ?? backendBoardItems.length)
      : Math.max(positionIndex + 1, boardItems.length + Math.max(0, (listingTotal ?? 0) - backendBoardItems.length));
  const position = useMemo(() => ({ index: positionIndex, total: positionTotal }), [positionIndex, positionTotal]);
  const getSectionsFor = useCallback(
    (pages: typeof boardPageResults) => [
      stripEntries,
      sessionEntries,
      toItemEntries(mergeListingItems(pages.flatMap(({ data }) => data.items))),
    ],
    [mergeListingItems, sessionEntries, stripEntries]
  );
  // A step right onto the listing comes from the strip or the sessions, and enters it where the grid's listing starts:
  // the board's top, or the page's in paginated mode. A window anchored lower would otherwise land mid-board. Returns
  // the pages to step within, 'unloaded' while the start page is not loaded, or null for an ordinary step.
  const listingStartOffset = isPaginatedWindow ? selectedPageOffset : 0;
  // In the view `getStep` steps through, which leaves out the shown item while it holds a vacated place.
  const firstListingItem =
    vacatedCursor === null ? listingItems[0] : listingItems.find((item) => toGalleryItemKey(item) !== selectedItemKey);
  const getListingStartPages = useCallback(
    (entry: GalleryNavigationEntry | null): typeof boardPageResults | 'unloaded' | null => {
      // A cursor standing before the entry that took its place steps onto that entry, not into the listing.
      if (vacatedCursor?.vacated === 'before' || entry?.kind !== 'item' || entry.item !== firstListingItem) {
        return null;
      }

      const entryKey = toGalleryItemKey(entry.item);
      const entryPage = boardPageResults.find(({ data }) =>
        data.items.some((item) => toGalleryItemKey(item) === entryKey)
      );

      if (entryPage === undefined || entryPage.offset === listingStartOffset) {
        return null;
      }

      const startPages = boardPageResults.filter(({ offset }) => offset >= listingStartOffset);

      return startPages[0]?.offset === listingStartOffset ? startPages : 'unloaded';
    },
    [boardPageResults, firstListingItem, listingStartOffset, vacatedCursor]
  );

  // Share navigation between keyboard, footer, and swipe; comparison does not step saved images.
  const navigate = useCallback(
    (offset: -1 | 1): Promise<boolean> => {
      if (isComparing || !isAccountScopeCurrent(accountScope)) {
        return Promise.resolve(false);
      }

      const direction = offset === 1 ? 'right' : 'left';
      const isCurrentNavigation = (): boolean =>
        isAccountScopeCurrent(accountScope) && navigationContextKeyRef.current === navigationContextKey;
      const stepTo = (entry: GalleryNavigationEntry | null, pages: typeof boardPageResults): boolean => {
        if (entry?.kind === 'session') {
          followSession(entry.id);
        } else if (entry?.kind === 'item') {
          stampSelection(entry.item, pages);
        } else {
          return false;
        }

        return true;
      };

      const loadedEntry = getStep(navigationSections, direction);
      const listingStartPages = offset === 1 ? getListingStartPages(loadedEntry) : null;

      if (Array.isArray(listingStartPages)) {
        pageFetchRequestRef.current?.controller.abort();
        pageFetchRequestRef.current = null;
        pendingNavigationContextRef.current = null;
        return Promise.resolve(stepTo(getStep(getSectionsFor(listingStartPages), direction), listingStartPages));
      }

      if (
        listingStartPages === null &&
        loadedEntry !== null &&
        !cursorNeedsLocation &&
        !(offset === 1 ? hasUnresolvedNextListingPage : hasUnresolvedPreviousListingPage)
      ) {
        pageFetchRequestRef.current?.controller.abort();
        pageFetchRequestRef.current = null;
        pendingNavigationContextRef.current = null;
        return Promise.resolve(stepTo(loadedEntry, boardPageResults));
      }

      if (pendingNavigationContextRef.current === navigationContextKey) {
        return Promise.resolve(false);
      }

      pendingNavigationContextRef.current = navigationContextKey;
      const controller = new AbortController();
      const requestSignal = AbortSignal.any([controller.signal, accountScope.signal]);
      pageFetchRequestRef.current = { contextKey: navigationContextKey, controller };

      const pages = [...boardPageResults];
      let pageOffset = cursorPageOffset;
      let total = listingTotal ?? pages[0]?.data.total;
      const updatePage = (offset: number, data: GalleryItemsPage) => {
        const index = pages.findIndex((page) => page.offset === offset);
        const page = { offset, data };

        if (index === -1) {
          pages.push(page);
        } else {
          pages[index] = page;
        }

        pages.sort((a, b) => a.offset - b.offset);
      };

      return (async () => {
        try {
          if (listingStartPages === 'unloaded') {
            const startPage = await fetchGalleryItemsPage(queryClient, listingFilterWithStarred, listingStartOffset, {
              signal: requestSignal,
            });

            if (!isCurrentNavigation()) {
              return false;
            }

            const startPages = [{ offset: listingStartOffset, data: startPage }];

            return stepTo(getStep(getSectionsFor(startPages), direction), startPages);
          }

          if (cursorNeedsLocation && selectedItem) {
            // The server answers 404 for an image no listing holds (an intermediate); step from where it was shown.
            const located = await fetchVerifiedGalleryItemPage(
              queryClient,
              listingFilterWithStarred,
              toGalleryItemRef(selectedItem),
              accountScope,
              requestSignal
            ).catch((error: unknown) => {
              if (error instanceof ApiError && error.status === 404) {
                return null;
              }

              throw error;
            });

            if (!isCurrentNavigation()) {
              return false;
            }

            if (located !== null) {
              pages.splice(0, pages.length, { offset: located.offset, data: located.page });
              pageOffset = located.offset;
              total = located.total;

              // At the located page's edge, its neighbor page comes first: a recent or another section could otherwise
              // sit just past the edge and take the step.
              const adjacentOffset =
                direction === 'left'
                  ? located.index === located.offset && located.offset > 0
                    ? located.offset - GALLERY_PAGE_SIZE
                    : null
                  : located.page.items.at(-1) !== undefined &&
                      toGalleryItemKey(located.page.items.at(-1)!) === toGalleryItemKey(selectedItem) &&
                      located.offset + GALLERY_PAGE_SIZE < located.total
                    ? located.offset + GALLERY_PAGE_SIZE
                    : null;

              if (adjacentOffset !== null) {
                const adjacentPage = await fetchGalleryItemsPage(
                  queryClient,
                  listingFilterWithStarred,
                  adjacentOffset,
                  { signal: requestSignal, staleTime: 0 }
                );

                if (!isCurrentNavigation()) {
                  return false;
                }

                updatePage(adjacentOffset, adjacentPage);
              }

              const sections = [
                stripEntries,
                sessionEntries,
                toItemEntries(
                  mergePreviewBoardItems(
                    pages.flatMap(({ data }) => data.items),
                    previewMergeItems,
                    navigationOrderDir,
                    { isRanked: navigationSemanticQuery !== null }
                  ).filter((item) => !stripKeys.has(toGalleryItemKey(item)))
                ),
              ];
              const entry = getStep(sections, direction);

              if (entry !== null) {
                return stepTo(entry, pages);
              }
            } else if (selectedPageOffset >= (listingTotal ?? total ?? 0)) {
              return false;
            } else if (loadedEntry !== null) {
              return stepTo(loadedEntry, boardPageResults);
            }
          }

          if (total === undefined) {
            const currentPage = await fetchGalleryItemsPage(queryClient, listingFilterWithStarred, selectedPageOffset, {
              signal: requestSignal,
            });

            if (!isCurrentNavigation()) {
              return false;
            }

            updatePage(selectedPageOffset, currentPage);
            total = currentPage.total;

            const currentSections = [
              stripEntries,
              sessionEntries,
              toItemEntries(
                mergePreviewBoardItems(
                  pages.flatMap(({ data }) => data.items),
                  previewMergeItems,
                  navigationOrderDir,
                  { isRanked: navigationSemanticQuery !== null }
                ).filter((item) => !stripKeys.has(toGalleryItemKey(item)))
              ),
            ];
            const currentEntry = getStep(currentSections, direction);

            if (currentEntry !== null) {
              return stepTo(currentEntry, pages);
            }
          }

          while (true) {
            pageOffset += offset * GALLERY_PAGE_SIZE;

            if (pageOffset < 0 || pageOffset >= (total ?? 0) || !isCurrentNavigation()) {
              return false;
            }

            try {
              // Query deduplicates with the adjacent observer if it is already loading this page.
              const page = await fetchGalleryItemsPage(queryClient, listingFilterWithStarred, pageOffset, {
                signal: requestSignal,
              });

              if (!isCurrentNavigation()) {
                return false;
              }

              updatePage(pageOffset, page);
              total = page.total;
              const pageItems = pages.flatMap(({ data }) => data.items);
              const sections = [
                stripEntries,
                sessionEntries,
                toItemEntries(
                  mergePreviewBoardItems(pageItems, previewMergeItems, navigationOrderDir, {
                    isRanked: navigationSemanticQuery !== null,
                  }).filter((item) => !stripKeys.has(toGalleryItemKey(item)))
                ),
              ];
              const entry = getStep(sections, direction);

              if (entry !== null) {
                return stepTo(entry, pages);
              }
            } catch {
              return false;
            }
          }
        } catch {
          return false;
        } finally {
          if (pageFetchRequestRef.current?.controller === controller) {
            pageFetchRequestRef.current = null;
            if (pendingNavigationContextRef.current === navigationContextKey) {
              pendingNavigationContextRef.current = null;
            }
          }
        }
      })();
    },
    [
      boardPageResults,
      cursorNeedsLocation,
      cursorPageOffset,
      followSession,
      getListingStartPages,
      getSectionsFor,
      getStep,
      isComparing,
      listingStartOffset,
      accountScope,
      listingFilterWithStarred,
      listingTotal,
      navigationContextKey,
      navigationSections,
      navigationOrderDir,
      selectedPageOffset,
      selectedItem,
      hasUnresolvedNextListingPage,
      hasUnresolvedPreviousListingPage,
      navigationSemanticQuery,
      pendingNavigationContextRef,
      pageFetchRequestRef,
      previewMergeItems,
      queryClient,
      sessionEntries,
      stripKeys,
      stampSelection,
      stripEntries,
    ]
  );

  // The same resolution navigate() makes, so a swipe reveals what committing it will select.
  const neighbors = useMemo((): PreviewNeighbors => {
    if (isComparing) {
      return NO_NEIGHBORS;
    }

    const resolve = (offset: -1 | 1): PreviewNeighbor => {
      const neighbor = getStep(navigationSections, offset === 1 ? 'right' : 'left');
      const listingStartPages = offset === 1 ? getListingStartPages(neighbor) : null;

      if (listingStartPages !== null) {
        return listingStartPages === 'unloaded'
          ? { kind: 'more' }
          : toNeighbor(getStep(getSectionsFor(listingStartPages), 'right'));
      }

      // A selection that must be relocated first steps from wherever it is found, not from the loaded guess.
      if (cursorNeedsLocation || (offset === 1 ? hasUnresolvedNextListingPage : hasUnresolvedPreviousListingPage)) {
        return { kind: 'more' };
      }

      if (neighbor !== null) {
        return toNeighbor(neighbor);
      }

      const targetOffset = cursorPageOffset + offset * GALLERY_PAGE_SIZE;

      return targetOffset >= 0 && (listingTotal === undefined || targetOffset < listingTotal) ? { kind: 'more' } : null;
    };

    return { next: resolve(1), previous: resolve(-1) };
  }, [
    cursorNeedsLocation,
    cursorPageOffset,
    getListingStartPages,
    getSectionsFor,
    getStep,
    hasUnresolvedNextListingPage,
    hasUnresolvedPreviousListingPage,
    isComparing,
    listingTotal,
    navigationSections,
  ]);

  // Prefetch the images a step would land on to avoid decode flashes during navigation.
  const previousNeighborUrl =
    neighbors.previous?.kind === 'item' && neighbors.previous.item.kind === 'image'
      ? neighbors.previous.item.fullUrl
      : null;
  const nextNeighborUrl =
    neighbors.next?.kind === 'item' && neighbors.next.item.kind === 'image' ? neighbors.next.item.fullUrl : null;

  useEffect(() => {
    [previousNeighborUrl, nextNeighborUrl].forEach((url) => {
      if (url) {
        new Image().src = url;
      }
    });
  }, [nextNeighborUrl, previousNeighborUrl]);

  return {
    boardItems,
    isLoadingBoard,
    navigate,
    neighbors,
    navigationQueryKey,
    getNavigatedPage,
    getSelectionPage,
    position,
    loadOrderedRefs,
    selectPreviewItem,
    stripItemCount: stripItems.length,
  };
};
