import type { GalleryItem, GalleryItemKey, GalleryItemRef } from '@features/gallery/core/items';

import {
  isGalleryImageItem,
  parseGalleryItemKey,
  toGalleryItemKey,
  toGalleryItemRef,
} from '@features/gallery/core/items';
import { getGalleryItemByRef, isDateBoardId, type GalleryItemNames } from '@features/gallery/data/backend';
import { galleryItemNamesOptions } from '@features/gallery/data/queries';
import { useMountEffect } from '@platform/react/useMountEffect';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useMemo, useRef, useState, type MouseEvent } from 'react';

import type { GalleryItemContextMenuTarget } from './GalleryUiContext';

import { useGalleryActionSelection, useGallerySelectionStarred, useGalleryWidget } from './GalleryWidgetContext';

const getGalleryItemRange = (
  orderedRefs: readonly GalleryItemRef[],
  anchorItemKey: string,
  targetItemKey: string
): GalleryItemRef[] | null => {
  const anchorIndex = orderedRefs.findIndex((ref) => toGalleryItemKey(ref) === anchorItemKey);
  const targetIndex = orderedRefs.findIndex((ref) => toGalleryItemKey(ref) === targetItemKey);

  if (anchorIndex === -1 || targetIndex === -1) {
    return null;
  }

  const start = Math.min(anchorIndex, targetIndex);
  const end = Math.max(anchorIndex, targetIndex);

  return orderedRefs.slice(start, end + 1);
};

// Compared only when a lookup lands, so a large selection costs nothing per render.
const haveSameKeys = (left: readonly string[], right: readonly string[]): boolean =>
  left === right || (left.length === right.length && left.every((key, index) => key === right[index]));

/** Async range selection fetches past the loaded window; apply only if account, filter and anchor still match. */
export const useGalleryGridSelection = ({
  getItemReturnFocus,
  getSelectionPage,
}: {
  /** Where focus returns from a dialog the item's context menu opens; see `GalleryItemContextMenuTarget`. */
  getItemReturnFocus?: (item: GalleryItem) => () => HTMLElement | null;
  /** The sparse page stamp for a loaded listing item; selections without one stamp the grid's page. */
  getSelectionPage?: (item: GalleryItem) => number | undefined;
} = {}) => {
  // `loadedItems` includes the strip, whose starred items the listing window may not hold; the context menu and
  // ctrl-toggle must resolve those too.
  const { actions, filter, gallery, loadedItems, selectAll, starredStrip } = useGalleryWidget();
  const queryClient = useQueryClient();
  const [contextMenuTarget, setContextMenuTarget] = useState<GalleryItemContextMenuTarget | null>(null);

  const selectedItemKeys = useMemo(() => new Set(gallery.selectedItemKeys), [gallery.selectedItemKeys]);
  const { itemRefs: actionSelectionRefs } = useGalleryActionSelection();

  const filterIdentity = useMemo(() => JSON.stringify(filter), [filter]);
  const rangeInteractionContextRef = useRef({
    filterIdentity,
    selectedItemKey: gallery.primarySelectedItemKey,
    selectedItemKeys: gallery.selectedItemKeys,
  });

  // Next-primary lookups end with the grid; a late result could otherwise toggle a selection changed elsewhere.
  const nextPrimaryLookupsRef = useRef(new Set<AbortController>());
  useMountEffect(() => () => {
    nextPrimaryLookupsRef.current.forEach((controller) => controller.abort());
  });

  const shouldStarSelection = useGallerySelectionStarred(actionSelectionRefs, loadedItems);
  // Tile handlers read the selection as committed instead of closing over it, so they keep their identity across
  // selection changes and a click re-renders only the tiles whose own state changed.
  const committedSelectionRef = useRef({
    actionSelectionRefs,
    getItemReturnFocus,
    getSelectionPage,
    listingBoardId: gallery.listingBoardId,
    loadedItems,
    selectedItemKey: gallery.selectedItemKey,
    selectedItemKeySet: selectedItemKeys,
    selectedItemKeys: gallery.selectedItemKeys,
    shouldStarSelection,
  });

  /** Callback ref for the grid: what async range, toggle and Select all runs check when they land, as committed. */
  const syncCommittedSelection = useCallback(
    (node: HTMLDivElement | null) => {
      if (node) {
        rangeInteractionContextRef.current = {
          filterIdentity,
          selectedItemKey: gallery.primarySelectedItemKey,
          selectedItemKeys: gallery.selectedItemKeys,
        };
        committedSelectionRef.current = {
          actionSelectionRefs,
          getItemReturnFocus,
          getSelectionPage,
          listingBoardId: gallery.listingBoardId,
          loadedItems,
          selectedItemKey: gallery.selectedItemKey,
          selectedItemKeySet: selectedItemKeys,
          selectedItemKeys: gallery.selectedItemKeys,
          shouldStarSelection,
        };
      }

      selectAll.syncCommitted(node);
    },
    [
      actionSelectionRefs,
      filterIdentity,
      gallery.listingBoardId,
      gallery.primarySelectedItemKey,
      gallery.selectedItemKey,
      gallery.selectedItemKeys,
      getItemReturnFocus,
      getSelectionPage,
      loadedItems,
      selectAll,
      selectedItemKeys,
      shouldStarSelection,
    ]
  );

  const activeContextMenuTarget = useMemo(() => {
    const primaryTargetItem = contextMenuTarget?.items[0];

    if (!primaryTargetItem) {
      return contextMenuTarget;
    }

    const primaryTargetItemKey = toGalleryItemKey(primaryTargetItem);

    return loadedItems.some((item) => toGalleryItemKey(item) === primaryTargetItemKey) ? contextMenuTarget : null;
  }, [contextMenuTarget, loadedItems]);
  /** Built once per open menu: tiles look their key up on every grid render. */
  const contextMenuItemKeys = useMemo(
    () => (activeContextMenuTarget ? new Set(activeContextMenuTarget.itemRefs.map(toGalleryItemKey)) : null),
    [activeContextMenuTarget]
  );

  /** Selects from the anchor (the primary selection unless a keyboard range names its own) through `item`. */
  const selectItemRange = useCallback(
    async (
      item: GalleryItem,
      {
        anchorKey,
        isFocusCurrent,
        isNavigationCurrent,
        selectionPage,
      }: {
        anchorKey?: GalleryItemKey | null;
        isFocusCurrent?: () => boolean;
        isNavigationCurrent?: () => boolean;
        selectionPage?: number;
      } = {}
    ) => {
      const owner = captureAccountScope();
      const capturedContext = rangeInteractionContextRef.current;
      const anchorItemKey = anchorKey ?? capturedContext.selectedItemKey;
      const targetItemKey = toGalleryItemKey(item);
      const isInteractionContextCurrent = () =>
        isAccountScopeCurrent(owner) &&
        rangeInteractionContextRef.current.filterIdentity === capturedContext.filterIdentity &&
        rangeInteractionContextRef.current.selectedItemKey === capturedContext.selectedItemKey;
      const isInteractionCurrent = (requireFocusedTarget = false) =>
        isNavigationCurrent?.() !== false &&
        (!requireFocusedTarget || isFocusCurrent?.() !== false) &&
        isInteractionContextCurrent();
      const selectSingleItem = () => {
        if (selectionPage === undefined) {
          actions.selectItem(item);
        } else {
          actions.selectItem(item, selectionPage);
        }
      };

      if (!isInteractionContextCurrent()) {
        return;
      }

      if (!anchorItemKey) {
        selectSingleItem();
        return;
      }

      const selectFromRefs = (refs: readonly GalleryItemRef[]): boolean => {
        const range = getGalleryItemRange(refs, anchorItemKey, targetItemKey);

        if (!range) {
          return false;
        }

        if (selectionPage === undefined) {
          actions.selectItemRange(range, item);
        } else {
          actions.selectItemRange(range, item, selectionPage);
        }
        return true;
      };
      const materializedRefs = gallery.items.map(toGalleryItemRef);
      const namesOptions = galleryItemNamesOptions(filter);
      const usesSynchronousNames = isDateBoardId(filter.boardId);
      let hasAwaitedNames = false;

      try {
        let orderedRefs: readonly GalleryItemRef[] | undefined;
        if (usesSynchronousNames) {
          orderedRefs = queryClient.getQueryData<GalleryItemNames>(namesOptions.queryKey)?.items;
        } else {
          const namesPromise = queryClient.fetchQuery(namesOptions);
          hasAwaitedNames = true;
          orderedRefs = (await namesPromise).items;
        }

        if (!isInteractionCurrent(hasAwaitedNames)) {
          return;
        }

        if (orderedRefs && selectFromRefs(orderedRefs)) {
          return;
        }
      } catch {
        if (!isInteractionCurrent(hasAwaitedNames)) {
          return;
        }
      }

      // The names list describes the listing only; a range inside the strip resolves against the strip's own order.
      if (!isInteractionCurrent(hasAwaitedNames)) {
        return;
      }

      if (!selectFromRefs(materializedRefs) && !selectFromRefs(starredStrip.items.map(toGalleryItemRef))) {
        selectSingleItem();
      }
    },
    [actions, filter, gallery.items, queryClient, starredStrip.items]
  );

  const toggleItem = useCallback(
    (item: GalleryItem, itemSelectionPage = committedSelectionRef.current.getSelectionPage?.(item)) => {
      const { getSelectionPage, loadedItems, selectedItemKey, selectedItemKeys } = committedSelectionRef.current;
      const itemKey = toGalleryItemKey(item);
      const remainingItemKeys = selectedItemKeys.filter((key) => key !== itemKey);
      const isPrimary = selectedItemKey === itemKey;
      const nextPrimaryKey = isPrimary ? (remainingItemKeys.at(-1) ?? null) : null;
      const loadedNextPrimary =
        nextPrimaryKey === null
          ? null
          : (loadedItems.find((candidate) => toGalleryItemKey(candidate) === nextPrimaryKey) ?? null);
      const toggle = (nextPrimaryItem: GalleryItem | null) => {
        // Stamp whichever item becomes primary where it sits, as a click or range does.
        const selectionPage = isPrimary
          ? nextPrimaryItem
            ? getSelectionPage?.(nextPrimaryItem)
            : undefined
          : itemSelectionPage;

        if (selectionPage === undefined) {
          actions.toggleItemInSelection(item, nextPrimaryItem);
        } else {
          actions.toggleItemInSelection(item, nextPrimaryItem, selectionPage);
        }
      };

      if (nextPrimaryKey === null || loadedNextPrimary) {
        toggle(loadedNextPrimary);
        return;
      }

      // The next primary's page left the viewport, and without its item the toggle clears the selection: resolve it
      // first. A failed lookup (deleted elsewhere, or the request failed) still toggles instead of ignoring the click.
      const owner = captureAccountScope();
      const capturedContext = rangeInteractionContextRef.current;
      const controller = new AbortController();
      const signal = AbortSignal.any([owner.signal, controller.signal]);
      const toggleIfCurrent = (nextPrimaryItem: GalleryItem | null) => {
        const current = rangeInteractionContextRef.current;

        if (
          !signal.aborted &&
          isAccountScopeCurrent(owner) &&
          current.filterIdentity === capturedContext.filterIdentity &&
          current.selectedItemKey === capturedContext.selectedItemKey &&
          haveSameKeys(current.selectedItemKeys, capturedContext.selectedItemKeys)
        ) {
          toggle(nextPrimaryItem);
        }
      };

      nextPrimaryLookupsRef.current.add(controller);
      void getGalleryItemByRef(parseGalleryItemKey(nextPrimaryKey), signal)
        .then(toggleIfCurrent, () => toggleIfCurrent(null))
        .finally(() => nextPrimaryLookupsRef.current.delete(controller));
    },
    [actions]
  );

  const handleThumbnailClick = useCallback(
    (item: GalleryItem, event: MouseEvent, selectionPage?: number) => {
      if (event.shiftKey) {
        void selectItemRange(item, { selectionPage });
        return;
      }

      if (event.altKey && isGalleryImageItem(item)) {
        actions.setCompareItem(item);
        return;
      }

      if (event.ctrlKey || event.metaKey) {
        toggleItem(item, selectionPage);
      } else {
        if (selectionPage === undefined) {
          actions.selectItem(item);
        } else {
          actions.selectItem(item, selectionPage);
        }
      }
    },
    [actions, selectItemRange, toggleItem]
  );

  const handleThumbnailContextMenu = useCallback((item: GalleryItem, x: number, y: number) => {
    const {
      actionSelectionRefs,
      getItemReturnFocus,
      listingBoardId,
      loadedItems,
      selectedItemKeySet: selectedItemKeys,
      shouldStarSelection,
    } = committedSelectionRef.current;
    const itemKey = toGalleryItemKey(item);
    const returnFocus = getItemReturnFocus?.(item);

    if (actionSelectionRefs.length > 1 && selectedItemKeys.has(itemKey)) {
      const selectionItems = [
        item,
        ...loadedItems.filter(
          (candidate) => toGalleryItemKey(candidate) !== itemKey && selectedItemKeys.has(toGalleryItemKey(candidate))
        ),
      ];

      // The menu sees only loaded items; the star answer also covers selected items no page holds.
      setContextMenuTarget({
        allStarred: !shouldStarSelection,
        itemRefs: actionSelectionRefs,
        items: selectionItems,
        listingBoardId,
        returnFocus,
        x,
        y,
      });
      return;
    }

    setContextMenuTarget({ itemRefs: [toGalleryItemRef(item)], items: [item], returnFocus, x, y });
  }, []);

  const handleCloseContextMenu = useCallback(() => setContextMenuTarget(null), []);

  return {
    actionSelectionRefs,
    activeContextMenuTarget,
    contextMenuItemKeys,
    handleCloseContextMenu,
    handleThumbnailClick,
    handleThumbnailContextMenu,
    loadedItems,
    selectedItemKeys,
    selectItemRange,
    shouldStarSelection,
    syncCommittedSelection,
    toggleItem,
  };
};
