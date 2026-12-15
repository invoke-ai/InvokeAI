import type { GalleryBoard, GalleryView } from '@features/gallery/core/types';

import { getGalleryBoardLabel } from '@features/gallery/core/boardLabels';
import { ALL_READABLE_BOARDS_ID, toGalleryItemKey } from '@features/gallery/core/items';
import { formatGalleryMediaCounts } from '@features/gallery/core/mediaCounts';
import { getGallerySettings } from '@features/gallery/core/settings';
import { downloadGalleryArchive } from '@features/gallery/data/archives';
import { createGalleryBoard, deleteGalleryBoard, updateGalleryBoard } from '@features/gallery/data/backend';
import { addGalleryBoardToCaches, invalidateGallery, patchGalleryBoardCaches } from '@features/gallery/data/queryCache';
import { downloadBlob } from '@platform/browser/downloadBlob';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { ApiError, getApiErrorCode, getApiErrorMessage } from '@platform/transport/http';
import { toaster } from '@platform/ui/toaster';
import { useQueryClient } from '@tanstack/react-query';
import { useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import type { GalleryActions } from './GalleryWidgetContext';

import { getGalleryRawSelectedBoardId, getGallerySearchScope } from './galleryStateView';
import { useGalleryUi } from './GalleryUiContext';
import { useGalleryUploadAction } from './useGalleryUploadAction';

const toErrorMessage = (error: unknown): string =>
  getApiErrorMessage(error, error instanceof Error ? error.message : String(error));

/** The server's 403 code for a board that exists but the caller may not read; other 403s refuse an action. */
const BOARD_UNREADABLE_CODE = 'board_unreadable';

export const useGalleryActions = ({
  boards,
  getCurrentGalleryLocation,
  loadMore,
  selectedBoardId,
}: {
  boards: GalleryBoard[];
  /** The latest rendered gallery, for settling an action the user may have moved on from while it ran. */
  getCurrentGalleryLocation: () => { autoAddBoardId: string | null; galleryView: GalleryView; selectedBoardId: string };
  loadMore: () => void;
  selectedBoardId: string;
}): GalleryActions => {
  const {
    ensureProjectOnServer,
    exportProject,
    gallery,
    galleryValues,
    getBoardMediaUsage,
    getProjectGalleryValues,
    notifications,
    projectId,
    widgets,
  } = useGalleryUi();
  const { autoAddBoardId, showOtherProjectBoards } = getGallerySettings(galleryValues);
  const isSearchingAllBoards = getGallerySearchScope(galleryValues) === 'all';
  const queryClient = useQueryClient();
  const { t } = useTranslation();
  // The project on screen now, for an Undo that can only select a board in the open project.
  const openProjectIdRef = useRef(projectId);

  // eslint-disable-next-line react/refs
  openProjectIdRef.current = projectId;
  // A search of every board has no board to upload to; the upload action refuses it.
  const uploadFiles = useGalleryUploadAction({
    boards,
    getCurrentGalleryLocation,
    revealInReceivingTab: true,
    selectedBoardId: isSearchingAllBoards ? ALL_READABLE_BOARDS_ID : selectedBoardId,
  });

  return useMemo<GalleryActions>(() => {
    const recordError = (error: unknown) =>
      notifications.reportError({ area: 'gallery-actions', message: toErrorMessage(error), namespace: 'gallery' });
    /**
     * A board action the server refuses (403: the board exists but the caller may no longer read it, or their role no
     * longer allows the action) or answers as missing (404: deleted) means the listing's view of the board is stale:
     * say so plainly and refetch, so the board's menu and place in the list follow what the server says now.
     * `missingIsBoard` is false where a 404 can name something else, such as a move's destination project.
     */
    const recordBoardError = (boardId: string, error: unknown, { missingIsBoard = true } = {}) => {
      const status = error instanceof ApiError ? error.status : null;
      if (status === 403 || (status === 404 && missingIsBoard)) {
        notifications.add({
          kind: 'info',
          message: getBoardName(boardId),
          title: t(
            status === 404
              ? 'widgets.gallery.boardAccess.gone'
              : getApiErrorCode(error) === BOARD_UNREADABLE_CODE
                ? 'widgets.gallery.boardAccess.lost'
                : 'widgets.gallery.boardAccess.stale'
          ),
        });
        refresh();
        return;
      }
      recordError(error);
      // Whichever was missing, the board or where it was going, the listing may be out of date.
      if (status === 404) {
        refresh();
      }
    };
    const recordSuccess = (title: string, message?: string) => notifications.add({ kind: 'success', message, title });
    const refresh = () => void invalidateGallery(queryClient);
    const getBoard = (boardId: string) => boards.find((board) => board.id === boardId);
    const getBoardName = (boardId: string) => {
      const board = getBoard(boardId);

      return board ? getGalleryBoardLabel(board, t) : t('widgets.gallery.uncategorized');
    };

    /** Resolves whether the server took the change, for an Undo to restore only what it can stand behind. */
    const setBoardArchived = async (boardId: string, archived: boolean): Promise<boolean> => {
      const owner = captureAccountScope();
      const rollback = patchGalleryBoardCaches(queryClient, boardId, { archived });
      const movedSelectionAway = archived && boardId === selectedBoardId;
      // An archived board is out of the way, as a deleted one is: results stop going to a board no screen shows.
      const stoppedAutoAdding = archived && autoAddBoardId === boardId;

      if (movedSelectionAway) {
        gallery.selectBoard('none');
      }
      if (stoppedAutoAdding) {
        gallery.updateSettings({ autoAddBoardId: null });
      }

      try {
        await updateGalleryBoard(boardId, { archived }, owner.signal);

        assertAccountScopeCurrent(owner);
        const title = t(archived ? 'widgets.gallery.boardArchived' : 'widgets.gallery.boardUnarchived', {
          name: getBoardName(boardId),
        });

        const undoArchive = async () => {
          if (!(await setBoardArchived(boardId, false))) {
            return;
          }
          // Back to what the archive changed, in the project it changed them in (the toast outlives a project switch),
          // each only while that project still has what the archive left: no destination, Uncategorized on screen.
          const values = movedSelectionAway || stoppedAutoAdding ? getProjectGalleryValues?.(projectId) : null;

          if (!values) {
            return;
          }
          if (stoppedAutoAdding && getGallerySettings(values).autoAddBoardId === null) {
            gallery.updateSettings({ autoAddBoardId: boardId }, projectId);
          }
          // Selecting acts on the open project only.
          if (
            movedSelectionAway &&
            openProjectIdRef.current === projectId &&
            getGalleryRawSelectedBoardId(values) === 'none'
          ) {
            gallery.selectBoard(boardId);
          }
        };

        if (archived && notifications.undoable) {
          notifications.undoable(title, {
            onUndo: () => void undoArchive(),
            // Archiving the board again (after an unarchive) withdraws this Undo: the newer one now speaks for it.
            supersedes: `gallery-board-archive:${boardId}`,
          });
        } else {
          recordSuccess(title);
        }
        refresh();

        return true;
      } catch (error: unknown) {
        if (!isAccountScopeCurrent(owner)) {
          return false;
        }

        rollback();

        // Each only while the user has not chosen again since.
        const current = getCurrentGalleryLocation();
        if (movedSelectionAway && current.selectedBoardId === 'none') {
          gallery.selectBoard(boardId);
        }
        if (stoppedAutoAdding && current.autoAddBoardId === null) {
          gallery.updateSettings({ autoAddBoardId: boardId });
        }

        recordBoardError(boardId, error);

        return false;
      }
    };

    return {
      archiveBoard: async (boardId, archived) => {
        await setBoardArchived(boardId, archived);
      },
      createBoard: async (boardName, projectId) => {
        const owner = captureAccountScope();

        try {
          if (projectId !== null) {
            await ensureProjectOnServer?.();
            assertAccountScopeCurrent(owner);
          }

          const board = await createGalleryBoard(boardName, projectId, owner.signal);

          assertAccountScopeCurrent(owner);
          await addGalleryBoardToCaches(queryClient, board);
          assertAccountScopeCurrent(owner);
          gallery.selectBoard(board.id);
          recordSuccess(t('widgets.gallery.boardCreated', { name: board.name }));
          refresh();

          return true;
        } catch (error: unknown) {
          if (isAccountScopeCurrent(owner)) {
            recordError(error);
          }

          return false;
        }
      },
      deleteBoard: async (boardId, includeImages) => {
        const owner = captureAccountScope();
        const boardName = getBoardName(boardId);

        // Deleting media can take a while and the dialog has closed: a progress toast says it is under way until the
        // outcome replaces it. Only the outcome is recorded in the notification center.
        const progressToastId = includeImages
          ? toaster.create({
              duration: Number.POSITIVE_INFINITY,
              title: t('widgets.gallery.deleteBoardInProgress', { name: boardName }),
              type: 'loading',
            })
          : null;

        try {
          const outcome = await deleteGalleryBoard(boardId, includeImages, owner.signal);

          assertAccountScopeCurrent(owner);
          const failedCount = outcome.failedImageNames.length + outcome.failedVideoNames.length;
          const title = t(
            failedCount > 0 ? 'widgets.gallery.deleteBoardPartialTitle' : 'widgets.gallery.deleteBoardSuccessTitle',
            { name: boardName }
          );
          const formatMedia = (images: readonly string[], videos: readonly string[]) =>
            formatGalleryMediaCounts(t, { images: images.length, videos: videos.length });
          const deleted = formatMedia(outcome.deletedImageNames, outcome.deletedVideoNames);
          const failed = formatMedia(outcome.failedImageNames, outcome.failedVideoNames);
          const moved = formatMedia(outcome.deletedBoardImageNames, outcome.deletedBoardVideoNames);
          // Only what happened: nothing about media that was not there, and no failure clause without a failure.
          const message = (
            includeImages
              ? [
                  deleted ? t('widgets.gallery.deleteBoardMediaDeleted', { media: deleted }) : '',
                  failed ? t('widgets.gallery.deleteBoardMediaFailed', { media: failed }) : '',
                ]
              : [moved ? t('widgets.gallery.deleteBoardMoveOutcome', { media: moved }) : '']
          )
            .filter(Boolean)
            .join(' ');
          notifications.add({ kind: failedCount > 0 ? 'info' : 'success', message: message || undefined, title });

          gallery.reconcileDeletedBoardOutcome(outcome);
          refresh();
        } catch (error: unknown) {
          if (!isAccountScopeCurrent(owner)) {
            return;
          }

          recordBoardError(boardId, error);
        } finally {
          if (progressToastId !== null) {
            toaster.dismiss(progressToastId);
          }
        }
      },
      downloadBoard: async (boardId, options = {}) => {
        const owner = captureAccountScope();

        try {
          const board = getBoard(boardId);
          const videoCount = board?.videoCount ?? 0;
          // The omission sentence appears only when videos are actually left out.
          const preparingKey = `boardArchivePreparing${options.exportFormat === 'png16' ? 'Png16' : ''}${
            videoCount > 0 ? 'WithOmission' : ''
          }`;

          notifications.add({
            kind: 'info',
            message: t(`widgets.gallery.${preparingKey}`, { count: videoCount, name: getBoardName(boardId) }),
            title: t('widgets.gallery.preparingDownload'),
          });

          const { blob, fileName } = await downloadGalleryArchive({
            boardId,
            exportFormat: options.exportFormat,
            signal: owner.signal,
          });

          assertAccountScopeCurrent(owner);
          downloadBlob(blob, fileName);
          recordSuccess(t('widgets.gallery.downloadReady'));
        } catch (error: unknown) {
          if (!isAccountScopeCurrent(owner)) {
            return;
          }

          // Only the 16-bit archive answers 503: another one is being built.
          if (error instanceof ApiError && error.status === 503) {
            recordError(new Error(t('widgets.gallery.archiveBusy')));
            return;
          }

          recordBoardError(boardId, error);
        }
      },
      exportProject,
      getBoardMediaUsage,
      loadMore,
      moveBoard: async (boardId, destinationProjectId, destinationLabel) => {
        const owner = captureAccountScope();
        const rollback = patchGalleryBoardCaches(queryClient, boardId, { projectId: destinationProjectId });
        // Into another project while other projects are hidden, the board leaves the panel as an archived one does: it
        // stops being the selection and the auto-add target rather than take results nothing on screen shows.
        const leavesView =
          destinationProjectId !== null && destinationProjectId !== projectId && !showOtherProjectBoards;
        const movedSelectionAway = leavesView && boardId === selectedBoardId;
        const stoppedAutoAdding = leavesView && boardId === autoAddBoardId;

        if (movedSelectionAway) {
          gallery.selectBoard('none');
        }
        if (stoppedAutoAdding) {
          gallery.updateSettings({ autoAddBoardId: null });
        }

        try {
          if (destinationProjectId !== null) {
            await ensureProjectOnServer?.();
            assertAccountScopeCurrent(owner);
          }

          await updateGalleryBoard(boardId, { projectId: destinationProjectId }, owner.signal);

          assertAccountScopeCurrent(owner);
          recordSuccess(
            t('widgets.gallery.boardMoved', { destination: destinationLabel, name: getBoardName(boardId) })
          );
          refresh();
        } catch (error: unknown) {
          if (!isAccountScopeCurrent(owner)) {
            return;
          }

          rollback();

          // Each only while the user has not chosen again since.
          const current = getCurrentGalleryLocation();
          if (movedSelectionAway && current.selectedBoardId === 'none') {
            gallery.selectBoard(boardId);
          }
          if (stoppedAutoAdding && current.autoAddBoardId === null) {
            gallery.updateSettings({ autoAddBoardId: boardId });
          }

          recordBoardError(boardId, error, { missingIsBoard: false });
        }
      },
      clearSelection: gallery.clearSelection,
      refresh,
      renameBoard: async (boardId, boardName) => {
        const owner = captureAccountScope();
        const rollback = patchGalleryBoardCaches(queryClient, boardId, { name: boardName });

        try {
          await updateGalleryBoard(boardId, { name: boardName }, owner.signal);

          assertAccountScopeCurrent(owner);
          recordSuccess(t('widgets.gallery.boardRenamed', { name: boardName }));
          refresh();
        } catch (error: unknown) {
          if (!isAccountScopeCurrent(owner)) {
            return;
          }

          rollback();
          recordBoardError(boardId, error);
        }
      },
      setBoardGeneralAccess: async (boardId, generalAccess) => {
        const owner = captureAccountScope();
        const rollback = patchGalleryBoardCaches(queryClient, boardId, { generalAccess });

        try {
          await updateGalleryBoard(boardId, { generalAccess }, owner.signal);

          assertAccountScopeCurrent(owner);
          recordSuccess(
            t('widgets.gallery.boardAccess.changed', {
              access: t(`widgets.gallery.boardAccess.general.${generalAccess}`),
            }),
            getBoardName(boardId)
          );
          refresh();
        } catch (error: unknown) {
          if (!isAccountScopeCurrent(owner)) {
            return;
          }

          rollback();
          recordBoardError(boardId, error);
        }
      },
      selectBoard: gallery.selectBoard,
      selectItem: gallery.selectItem,
      selectItemRange: (items, primaryItem, selectionPage) =>
        selectionPage === undefined
          ? gallery.setItemMultiSelection(items.map(toGalleryItemKey), primaryItem)
          : gallery.setItemMultiSelection(items.map(toGalleryItemKey), primaryItem, selectionPage),
      setCompareItem: gallery.setCompareItem,
      setSearchScope: (scope) => widgets.patchGalleryValues({ galleryPage: 0, searchScope: scope }),
      // Clearing the search returns its scope to the selected board; the gallery values' writer keeps that rule.
      setSearchTerm: gallery.setSearchTerm,
      setStarredOnly: gallery.setStarredOnly,
      setSemanticSearchMode: gallery.setSemanticSearchMode,
      setSemanticSearchText: gallery.setSemanticSearchText,
      commitSemanticSearch: gallery.commitSemanticSearch,
      clearSearch: gallery.clearSearch,
      // Store references in widget values, reset pagination, and clear replaced text/mode so hidden filters cannot
      // affect listing or Preview navigation.
      setSemanticImageQuery: (reference) => {
        widgets.patchGalleryValues({
          galleryPage: 0,
          searchTerm: '',
          semanticImageQuery: reference,
          semanticSearchText: null,
        });
      },
      setView: gallery.setView,
      toggleItemInSelection: gallery.toggleItemSelection,
      updateSettings: gallery.updateSettings,
      uploadFiles,
    };
  }, [
    autoAddBoardId,
    boards,
    ensureProjectOnServer,
    exportProject,
    gallery,
    getBoardMediaUsage,
    getCurrentGalleryLocation,
    getProjectGalleryValues,
    loadMore,
    notifications,
    projectId,
    queryClient,
    selectedBoardId,
    showOtherProjectBoards,
    t,
    uploadFiles,
    widgets,
  ]);
};
