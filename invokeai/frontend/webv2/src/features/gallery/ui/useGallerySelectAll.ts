import type { GalleryItem, GalleryItemKey } from '@features/gallery/core/items';
import type { GalleryItemsFilter } from '@features/gallery/data/queries';

import { parseGalleryItemKey, toGalleryItemKey } from '@features/gallery/core/items';
import { GALLERY_SELECTION_MAX_ITEMS } from '@features/gallery/core/selection';
import { galleryItemNamesOptions } from '@features/gallery/data/queries';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { GalleryNotificationsPort } from './GalleryUiContext';
import type { GalleryActions } from './GalleryWidgetContext';

export interface GallerySelectAll {
  /** A run for the view on screen has not landed yet. */
  pending: boolean;
  run: () => void;
  /** Callback ref for the grid, so a run that lands reads the view and items of the latest commit. */
  syncCommitted: (node: HTMLElement | null) => void;
}

interface CommittedView {
  getSelectionPage: (item: GalleryItem) => number;
  identity: string;
  loadedItems: readonly GalleryItem[];
  primaryItemKey: GalleryItemKey | null;
}

/** The listings the view shows, in its order: a grid that leaves starred items to the strip lists them first. */
const getViewFilters = (filter: GalleryItemsFilter): GalleryItemsFilter[] =>
  filter.semanticQuery === undefined && filter.starred === false ? [{ ...filter, starred: true }, filter] : [filter];

/**
 * Selects every item the view lists, loaded or not: the server's ordered names, plus anything loaded since they were
 * read. The user's own selection actions (the returned `actions`), a later run, and a change of view, project or
 * account end a run; a result Auto-switch selects meanwhile does not, and stays primary. A run never ends unseen: a
 * failure leaves the selection as it was and says so.
 */
export const useGallerySelectAll = ({
  actions,
  filter,
  getSelectionPage,
  loadedItems,
  notifications,
  primaryItemKey,
  projectId,
}: {
  actions: GalleryActions;
  filter: GalleryItemsFilter;
  getSelectionPage: (item: GalleryItem) => number;
  loadedItems: readonly GalleryItem[];
  notifications: GalleryNotificationsPort;
  primaryItemKey: GalleryItemKey | null;
  projectId: string;
}): { actions: GalleryActions; selectAll: GallerySelectAll } => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const runTokenRef = useRef(0);
  const [pendingRun, setPendingRun] = useState<{ identity: string; token: number } | null>(null);
  const identity = useMemo(() => JSON.stringify([projectId, filter]), [filter, projectId]);
  const committedRef = useRef<CommittedView>({ getSelectionPage, identity, loadedItems, primaryItemKey });

  const syncCommitted = useCallback(
    (node: HTMLElement | null) => {
      if (node) {
        committedRef.current = { getSelectionPage, identity, loadedItems, primaryItemKey };
      }
    },
    [getSelectionPage, identity, loadedItems, primaryItemKey]
  );

  const cancel = useCallback(() => {
    runTokenRef.current += 1;
    setPendingRun(null);
  }, []);

  const run = useCallback(() => {
    const owner = captureAccountScope();
    const token = ++runTokenRef.current;
    const isCurrent = () =>
      isAccountScopeCurrent(owner) && token === runTokenRef.current && committedRef.current.identity === identity;
    const reportFailure = () =>
      notifications.reportError({
        area: 'gallery-select-all',
        message: t('widgets.gallery.selectAllFailed'),
        namespace: 'gallery',
      });

    setPendingRun({ identity, token });
    void Promise.all(
      getViewFilters(filter).map((viewFilter) => queryClient.fetchQuery(galleryItemNamesOptions(viewFilter)))
    )
      .then(
        (listings) => {
          if (!isCurrent()) {
            return;
          }

          const committed = committedRef.current;
          const loadedKeys = committed.loadedItems.map(toGalleryItemKey);
          const itemKeys = [
            ...new Set([...listings.flatMap((listing) => listing.items.map(toGalleryItemKey)), ...loadedKeys]),
          ];
          // Preview keeps what it shows, an Auto-switch pick made meanwhile included, while a page holds it.
          const primaryItem =
            committed.loadedItems.find((item) => toGalleryItemKey(item) === committed.primaryItemKey) ??
            committed.loadedItems[0];

          if (itemKeys.length === 0) {
            return;
          }

          if (!primaryItem) {
            reportFailure();
            return;
          }

          actions.selectItemRange(
            itemKeys.map(parseGalleryItemKey),
            primaryItem,
            committed.getSelectionPage(primaryItem)
          );

          if (itemKeys.length > GALLERY_SELECTION_MAX_ITEMS) {
            notifications.add({
              kind: 'info',
              message: t('widgets.gallery.selectAllCappedMessage'),
              title: t('widgets.gallery.selectAllCapped', { limit: GALLERY_SELECTION_MAX_ITEMS }),
            });
          }
        },
        () => {
          if (isCurrent()) {
            reportFailure();
          }
        }
      )
      .finally(() => {
        if (token === runTokenRef.current) {
          setPendingRun(null);
        }
      });
  }, [actions, filter, identity, notifications, queryClient, t]);

  const pending = pendingRun !== null && pendingRun.identity === identity;
  const selectAll = useMemo(() => ({ pending, run, syncCommitted }), [pending, run, syncCommitted]);
  const userActions = useMemo<GalleryActions>(
    () => ({
      ...actions,
      clearSelection: () => {
        cancel();
        actions.clearSelection();
      },
      selectItem: (...args) => {
        cancel();
        actions.selectItem(...args);
      },
      selectItemRange: (...args) => {
        cancel();
        actions.selectItemRange(...args);
      },
      toggleItemInSelection: (...args) => {
        cancel();
        actions.toggleItemInSelection(...args);
      },
    }),
    [actions, cancel]
  );

  return { actions: userActions, selectAll };
};
