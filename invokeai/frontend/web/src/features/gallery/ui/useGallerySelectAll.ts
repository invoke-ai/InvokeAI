import type { GalleryItem, GalleryItemKey } from '@features/gallery/core/items';
import type { GalleryItemsFilter } from '@features/gallery/data/queries';

import { parseGalleryItemKey, toGalleryItemKey } from '@features/gallery/core/items';
import { GALLERY_SELECTION_MAX_ITEMS, noteGallerySelectionIntent } from '@features/gallery/core/selection';
import { galleryItemNamesOptions } from '@features/gallery/data/queries';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { GalleryNotificationsPort } from './GalleryUiContext';
import type { GalleryActions } from './GalleryWidgetContext';

import { trimGallerySelection } from './galleryStateView';

export interface GallerySelectAll {
  /** A run for the view on screen has not landed yet. */
  pending: boolean;
  run: () => void;
  /** Callback ref for the grid: a run lands only while a grid shows its view, on the items of the latest commit. */
  syncCommitted: (node: HTMLElement | null) => void;
}

interface CommittedView {
  epoch: number;
  getSelectionPage: (item: GalleryItem) => number;
  loadedItems: readonly GalleryItem[];
  primaryItemKey: GalleryItemKey | null;
}

/**
 * Selects every item the view lists, loaded or not: the server's ordered names, plus anything loaded since they were
 * read. Starred items are listed, first, only where the view shows its starred strip; elsewhere the listing is all the
 * view holds. The user's own selection actions (the returned `actions`), a later run, and a change of view (listing,
 * starred strip, project) or account end a run for good: the view coming back does not revive it. A result Auto-switch
 * selects meanwhile does not end it, and stays primary. A run never ends unseen: a failure leaves the selection as it
 * was and says so.
 */
export const useGallerySelectAll = ({
  actions,
  filter,
  getSelectionPage,
  loadedItems,
  notifications,
  primaryItemKey,
  projectId,
  showsStarredStrip,
}: {
  actions: GalleryActions;
  filter: GalleryItemsFilter;
  getSelectionPage: (item: GalleryItem) => number;
  loadedItems: readonly GalleryItem[];
  notifications: GalleryNotificationsPort;
  primaryItemKey: GalleryItemKey | null;
  projectId: string;
  /** The grid leaves starred items to the strip above it. */
  showsStarredStrip: boolean;
}): { actions: GalleryActions; selectAll: GallerySelectAll } => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const runTokenRef = useRef(0);
  const identity = useMemo(
    () => JSON.stringify([projectId, filter, showsStarredStrip]),
    [filter, projectId, showsStarredStrip]
  );
  const [view, setView] = useState({ epoch: 0, identity });

  // Counted here, not where the grid commits, so a change no grid showed still ends the run; a view that comes back
  // has a new epoch.
  if (view.identity !== identity) {
    setView({ epoch: view.epoch + 1, identity });
  }

  const { epoch } = view;
  const [pendingRun, setPendingRun] = useState<{ epoch: number; token: number } | null>(null);
  const committedRef = useRef<CommittedView | null>(null);

  const syncCommitted = useCallback(
    (node: HTMLElement | null) => {
      committedRef.current = node ? { epoch, getSelectionPage, loadedItems, primaryItemKey } : null;
    },
    [epoch, getSelectionPage, loadedItems, primaryItemKey]
  );

  const cancel = useCallback(() => {
    runTokenRef.current += 1;
    setPendingRun(null);
  }, []);

  const run = useCallback(() => {
    const owner = captureAccountScope();
    const token = ++runTokenRef.current;
    const getCommittedView = () => {
      const committed = committedRef.current;

      return isAccountScopeCurrent(owner) && token === runTokenRef.current && committed?.epoch === epoch
        ? committed
        : null;
    };
    const reportFailure = () =>
      notifications.reportError({
        area: 'gallery-select-all',
        message: t('widgets.gallery.selectAllFailed'),
        namespace: 'gallery',
      });
    const viewFilters = showsStarredStrip ? [{ ...filter, starred: true }, filter] : [filter];

    setPendingRun({ epoch, token });
    void Promise.all(viewFilters.map((viewFilter) => queryClient.fetchQuery(galleryItemNamesOptions(viewFilter))))
      .then(
        (listings) => {
          const committed = getCommittedView();

          if (!committed) {
            return;
          }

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

          // Cut here to what the selection's writer would keep, so no more is parsed, dispatched and persisted.
          const isCapped = itemKeys.length > GALLERY_SELECTION_MAX_ITEMS;
          const selectedKeys = isCapped ? trimGallerySelection(itemKeys, toGalleryItemKey(primaryItem)) : itemKeys;

          actions.selectItemRange(
            selectedKeys.map(parseGalleryItemKey),
            primaryItem,
            committed.getSelectionPage(primaryItem)
          );

          if (isCapped) {
            notifications.add({
              kind: 'info',
              message: t('widgets.gallery.selectAllCappedMessage'),
              title: t('widgets.gallery.selectAllCapped', { limit: GALLERY_SELECTION_MAX_ITEMS }),
            });
          }
        },
        () => {
          if (getCommittedView()) {
            reportFailure();
          }
        }
      )
      .finally(() => setPendingRun((current) => (current?.token === token ? null : current)));
  }, [actions, epoch, filter, notifications, queryClient, showsStarredStrip, t]);

  const pending = pendingRun?.epoch === epoch;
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
        noteGallerySelectionIntent();
        actions.selectItem(...args);
      },
      selectItemRange: (...args) => {
        cancel();
        noteGallerySelectionIntent();
        actions.selectItemRange(...args);
      },
      toggleItemInSelection: (...args) => {
        cancel();
        noteGallerySelectionIntent();
        actions.toggleItemInSelection(...args);
      },
    }),
    [actions, cancel]
  );

  return { actions: userActions, selectAll };
};
