import type {
  GalleryMediaUsageCheck,
  GalleryMediaUsageReport,
  GalleryMediaUsageSettledCheck,
} from '@features/gallery/core/mediaUsage';
import type { GalleryBoard, GalleryBoardAction } from '@features/gallery/core/types';

import { chakra, Checkbox, HStack, Icon, Input, Menu, Portal, Stack, Text } from '@chakra-ui/react';
import { canOnBoard, isOwnGalleryBoard } from '@features/gallery/core/boardAccess';
import { getGalleryBoardLabel } from '@features/gallery/core/boardLabels';
import { formatGalleryMediaCounts } from '@features/gallery/core/mediaCounts';
import { galleryBoardMediaUsageQueryOptions } from '@features/gallery/data/queries';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { Button } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { MenuContent } from '@platform/ui/Menu';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { ScrollableMenuContent } from '@platform/ui/ScrollableMenuContent';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  ArchiveIcon,
  ChevronRightIcon,
  DownloadIcon,
  FileDownIcon,
  FolderInputIcon,
  PencilIcon,
  SquareArrowDownIcon,
  Trash2Icon,
  UserPlusIcon,
  UsersIcon,
  type LucideIcon,
} from 'lucide-react';
import {
  Component,
  Suspense,
  use,
  useCallback,
  useId,
  useMemo,
  useRef,
  useState,
  type ComponentProps,
  type ReactNode,
} from 'react';
import { useTranslation } from 'react-i18next';

import type * as ShareDialogModule from './sharing/BoardShareDialog';

import { isManagedGalleryBoard, isMovableGalleryBoard } from './galleryBoardGroups';
import { GalleryMediaUsagePanel } from './GalleryMediaUsagePanel';
import { getBoardCounts, getGalleryIntendedDestinationId } from './galleryStateView';
import { useGalleryWidget } from './GalleryWidgetContext';

type ShareDialogProps = ComponentProps<typeof ShareDialogModule.BoardShareDialog>;

interface TrackedPromise<T> extends Promise<T> {
  reason?: unknown;
  status?: 'fulfilled' | 'pending' | 'rejected';
  value?: T;
}

export interface ShareDialogLoader {
  hasFailed(): boolean;
  /** The current load, started on first use. A rejection stays until `retry`, so every read of it throws the same. */
  load(): Promise<typeof ShareDialogModule>;
  retry(): Promise<typeof ShareDialogModule>;
}

/** Settled loads are marked as React's `use` reads them, so a read after loading renders without suspending. */
export const createShareDialogLoader = (importModule: () => Promise<typeof ShareDialogModule>): ShareDialogLoader => {
  let current: TrackedPromise<typeof ShareDialogModule> | null = null;
  const start = () => {
    const promise: TrackedPromise<typeof ShareDialogModule> = importModule();
    promise.status = 'pending';
    // Block bodies: returning the promise itself from a handler would chain an unhandled copy of its rejection.
    void promise.then(
      (value) => {
        Object.assign(promise, { status: 'fulfilled', value });
      },
      (reason: unknown) => {
        Object.assign(promise, { reason, status: 'rejected' });
      }
    );
    current = promise;
    return promise;
  };
  return {
    hasFailed: () => current?.status === 'rejected',
    load: () => current ?? start(),
    retry: start,
  };
};

// Loaded the first time someone opens it: sharing is rare next to the board menu's everyday actions.
const defaultShareDialogLoader = createShareDialogLoader(() => import('./sharing/BoardShareDialog'));

const LoadedBoardShareDialog = ({ loader, ...props }: ShareDialogProps & { loader: ShareDialogLoader }) => {
  const { BoardShareDialog } = use(loader.load());
  return <BoardShareDialog {...props} />;
};

/**
 * Keeps a dialog that failed to load or crashed beside the board list instead of taking the Gallery down. A failed load
 * offers Retry for the board it was asked for; a crash offers none, since rendering again would crash again. Dismiss
 * forgets the request, so nothing opens later unasked.
 */
class ShareDialogBoundary extends Component<
  { children: ReactNode; loader: ShareDialogLoader; onDismiss: () => void },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  reset = () => this.setState({ failed: false });
  render() {
    return this.state.failed ? (
      <ShareDialogFailure
        loader={this.props.loader}
        retryable={this.props.loader.hasFailed()}
        onDismiss={this.props.onDismiss}
        onRetried={this.reset}
      />
    ) : (
      this.props.children
    );
  }
}

const ShareDialogFailure = ({
  loader,
  onDismiss,
  onRetried,
  retryable,
}: {
  loader: ShareDialogLoader;
  onDismiss: () => void;
  onRetried: () => void;
  retryable: boolean;
}) => {
  const { t } = useTranslation();
  const [isRetrying, setIsRetrying] = useState(false);
  const handleRetry = useCallback(() => {
    setIsRetrying(true);
    loader.retry().then(onRetried, () => setIsRetrying(false));
  }, [loader, onRetried]);

  return (
    <HStack gap="2" px="2" py="1.5" role="alert" wrap="wrap">
      <Text color="fg.error" flex="1" fontSize="md" minW="0">
        {t('widgets.gallery.sharing.dialogLoadFailed')}
      </Text>
      {retryable ? (
        <Button loading={isRetrying} size="md" variant="outline" onClick={handleRetry}>
          {t('common.retry')}
        </Button>
      ) : null}
      <Button disabled={isRetrying} size="md" variant="ghost" onClick={onDismiss}>
        {t('common.close')}
      </Button>
    </HStack>
  );
};
// Modal from the request onward: while the dialog's module is still on its way, shortcuts must already be off.
const PENDING_DIALOG = <Dialog.Pending />;

export interface GalleryBoardMenuTarget {
  board: GalleryBoard;
  x: number;
  y: number;
}

/** Actions need not select the board. */
export const GalleryBoardMenu = ({
  target,
  onBoardRelocated,
  onClose,
  shareDialogLoader = defaultShareDialogLoader,
}: {
  target: GalleryBoardMenuTarget | null;
  onBoardRelocated?: (boardId: string) => void;
  onClose: () => void;
  shareDialogLoader?: ShareDialogLoader;
}) => {
  const { t } = useTranslation();
  const { actions, boardSharing = false, gallery } = useGalleryWidget();
  const [renameTarget, setRenameTarget] = useState<GalleryBoard | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<GalleryBoard | null>(null);
  const [shareBoardId, setShareBoardId] = useState<string | null>(null);
  // Once mounted the dialog stays, so its close animation and its module are paid for once.
  const [hasRequestedShare, setHasRequestedShare] = useState(false);
  // Each request starts a fresh boundary: a failure shown for an earlier one does not stand in for it.
  const [shareRequest, setShareRequest] = useState(0);
  const [renameValue, setRenameValue] = useState('');
  const accessHeaderId = useId();
  const targetRef = useRef(target);

  // eslint-disable-next-line react/refs
  targetRef.current = target;

  const board = target?.board ?? null;
  const isManagedBoard = board !== null && isManagedGalleryBoard(board, gallery.projectBoardId);
  const can = (action: GalleryBoardAction) => board !== null && isManagedBoard && canOnBoard(board, action);
  // Close for good once the board is unlisted or its action revoked, rather than keep a change that would be refused.
  const isStillAllowed = (dialogBoard: GalleryBoard, action: GalleryBoardAction) => {
    const listed = gallery.boards.find((candidate) => candidate.id === dialogBoard.id);
    return Boolean(listed && canOnBoard(listed, action));
  };
  if (renameTarget !== null && !isStillAllowed(renameTarget, 'rename')) {
    setRenameTarget(null);
  }
  if (deleteTarget !== null && !isStillAllowed(deleteTarget, 'delete')) {
    setDeleteTarget(null);
  }
  // The dialog follows the listing: changes made in it show at once, and a board the caller can no longer read closes it.
  const shareBoard = gallery.boards.find((candidate) => candidate.id === shareBoardId) ?? null;
  if (shareBoardId !== null && shareBoard === null) {
    setShareBoardId(null);
  }
  const canShare = boardSharing && isManagedBoard && board?.access !== undefined;
  const positioning = useMemo(
    () => ({
      getAnchorRect: () => {
        const currentTarget = targetRef.current;

        return currentTarget ? { height: 1, width: 1, x: currentTarget.x, y: currentTarget.y } : null;
      },
      placement: 'bottom-start' as const,
    }),
    []
  );
  const handleOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open) {
        onClose();
      }
    },
    [onClose]
  );

  const submitRename = useCallback(() => {
    const trimmedName = renameValue.trim();

    if (renameTarget && trimmedName && trimmedName !== renameTarget.name) {
      void actions.renameBoard(renameTarget.id, trimmedName);
    }

    setRenameTarget(null);
  }, [actions, renameTarget, renameValue]);

  const handleRenameDialogOpenChange = useCallback((event: { open: boolean }) => {
    if (!event.open) {
      setRenameTarget(null);
    }
  }, []);

  const handleRenameValueChange = useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
    setRenameValue(event.currentTarget.value);
  }, []);

  const handleRenameKeyDown = useCallback(
    (event: React.KeyboardEvent<HTMLInputElement>) => {
      if (event.key === 'Enter') {
        event.preventDefault();
        submitRename();
      }
    },
    [submitRename]
  );

  const handleCancelRename = useCallback(() => setRenameTarget(null), []);

  const handleDeleteDialogOpenChange = useCallback((event: { open: boolean }) => {
    if (!event.open) {
      setDeleteTarget(null);
    }
  }, []);

  const handleCancelDelete = useCallback(() => setDeleteTarget(null), []);

  const openShare = useCallback(
    (boardId: string) => {
      // Asking again is a fresh attempt at a load that failed before.
      if (shareDialogLoader.hasFailed()) {
        void shareDialogLoader.retry().catch(() => {});
      }
      setHasRequestedShare(true);
      setShareRequest((current) => current + 1);
      setShareBoardId(boardId);
    },
    [shareDialogLoader]
  );
  const closeShare = useCallback(() => setShareBoardId(null), []);
  const dismissShareFailure = useCallback(() => {
    setShareBoardId(null);
    setHasRequestedShare(false);
  }, []);

  const handleDelete = useCallback(
    (includeMedia: boolean) => {
      if (deleteTarget) {
        void actions.deleteBoard(deleteTarget.id, includeMedia);
      }

      setDeleteTarget(null);
    },
    [actions, deleteTarget]
  );

  return (
    <>
      <Menu.Root
        key={board ? `menu:${board.id}` : 'menu:closed'}
        lazyMount
        open={target !== null}
        positioning={positioning}
        unmountOnExit
        onOpenChange={handleOpenChange}
      >
        <Portal>
          <Menu.Positioner>
            {board && (
              <MenuContent
                // The header describes the menu, so whose board it is is announced as the menu opens.
                aria-describedby={hasAccessHeader(board) ? accessHeaderId : undefined}
                minW="12rem"
              >
                <BoardAccessHeader board={board} id={accessHeaderId} />
                {board.isInbox && board.projectId !== null && isOwnGalleryBoard(board) && (
                  <>
                    <BoardExportProjectMenuItem board={board} />
                    <Menu.Separator />
                  </>
                )}
                {!gallery.settings.followSelectedBoard && board.id === gallery.settings.autoAddBoardId ? (
                  <BoardAutoAddMenuItem boardId={null} label={t('widgets.gallery.stopAutoAdd')} />
                ) : (gallery.settings.followSelectedBoard || board.id !== getGalleryIntendedDestinationId(gallery)) &&
                  board.kind !== 'date' &&
                  !board.archived &&
                  canOnBoard(board, 'add_media') ? (
                  <BoardAutoAddMenuItem boardId={board.id} label={t('widgets.gallery.autoAddToBoard')} />
                ) : null}
                <BoardDownloadMenuItem board={board} />
                {can('rename') && (
                  <BoardRenameMenuItem board={board} onRename={setRenameTarget} onRenameValue={setRenameValue} />
                )}
                {canShare && <BoardShareMenuItem board={board} onShare={openShare} />}
                {isMovableGalleryBoard(board, gallery.projectBoardId) && (
                  <BoardMoveSubMenu board={board} onBoardMoved={onBoardRelocated} />
                )}
                {can('archive') && (
                  <BoardArchiveMenuItem archived={board.archived} boardId={board.id} onArchive={onBoardRelocated} />
                )}
                {can('delete') && (
                  <>
                    <Menu.Separator />
                    <BoardDeleteMenuItem board={board} onDelete={setDeleteTarget} />
                  </>
                )}
              </MenuContent>
            )}
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
      <Dialog.Root
        initialFocusEl={undefined}
        open={renameTarget !== null}
        onOpenChange={handleRenameDialogOpenChange}
        size="sm"
      >
        <Portal>
          <Dialog.Backdrop />
          <Dialog.Positioner>
            <Dialog.Content>
              <Dialog.Header>
                <Dialog.Title>{t('widgets.gallery.renameBoard')}</Dialog.Title>
              </Dialog.Header>
              <Dialog.Body>
                <Input
                  aria-label={t('widgets.gallery.boardName')}
                  autoFocus
                  size="lg"
                  value={renameValue}
                  onChange={handleRenameValueChange}
                  onKeyDown={handleRenameKeyDown}
                />
              </Dialog.Body>
              <Dialog.Footer>
                <Button variant="ghost" onClick={handleCancelRename}>
                  {t('common.cancel')}
                </Button>
                <Button disabled={renameValue.trim().length === 0} onClick={submitRename}>
                  {t('common.rename')}
                </Button>
              </Dialog.Footer>
            </Dialog.Content>
          </Dialog.Positioner>
        </Portal>
      </Dialog.Root>
      <BoardDeleteDialog
        board={deleteTarget}
        getMediaUsage={actions.getBoardMediaUsage}
        onCancel={handleCancelDelete}
        onDelete={handleDelete}
        onOpenChange={handleDeleteDialogOpenChange}
      />
      {hasRequestedShare ? (
        <ShareDialogBoundary key={shareRequest} loader={shareDialogLoader} onDismiss={dismissShareFailure}>
          <Suspense fallback={shareBoard ? PENDING_DIALOG : null}>
            <LoadedBoardShareDialog board={shareBoard} loader={shareDialogLoader} onClose={closeShare} />
          </Suspense>
        </ShareDialogBoundary>
      ) : null}
    </>
  );
};

export const BOARD_DELETE_TYPED_CONFIRMATION_MIN_ITEMS = 50;

/** Deleting a board keeps its media by default (moved to Uncategorized); deleting the media too is the opt-in. */
const BoardDeleteDialog = ({
  board,
  getMediaUsage,
  onCancel,
  onDelete,
  onOpenChange,
}: {
  board: GalleryBoard | null;
  getMediaUsage: (boardId: string, signal: AbortSignal) => Promise<GalleryMediaUsageReport>;
  onCancel: () => void;
  onDelete: (includeMedia: boolean) => void;
  onOpenChange: (event: { open: boolean }) => void;
}) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  // Not remounted per opening, which would cut the exit animation; the choices still reset each opening.
  const [shownBoard, setShownBoard] = useState(board);
  const [openedBoardId, setOpenedBoardId] = useState(board?.id ?? null);
  // `hasTyped` stays once set this opening (see `needsTypedName`).
  const [choices, setChoices] = useState({ hasTyped: false, includeMedia: false, typedName: '' });
  const [opening, setOpening] = useState(0);
  if (board !== null && board !== shownBoard) {
    setShownBoard(board);
  }
  if ((board?.id ?? null) !== openedBoardId) {
    setOpenedBoardId(board?.id ?? null);
    if (board !== null) {
      setChoices({ hasTyped: false, includeMedia: false, typedName: '' });
      setOpening((current) => current + 1);
    }
  }
  const { hasTyped, includeMedia, typedName } = choices;
  const isOpen = board !== null;
  const checksUsage = includeMedia && shownBoard !== null;
  const boardId = shownBoard?.id ?? '';
  const owner = captureAccountScope();
  // Each opening's check has its own key; however the dialog closes, Query stops a check still running there.
  const usageOptions = useMemo(
    () => galleryBoardMediaUsageQueryOptions({ boardId, load: getMediaUsage, opening: isOpen ? opening : null, owner }),
    [boardId, getMediaUsage, isOpen, opening, owner]
  );
  const { queryKey: usageQueryKey } = usageOptions;
  const usageQuery = useQuery({ ...usageOptions, enabled: isOpen && checksUsage });
  const { data: usageReport, isFetching: isCheckingUsage, refetch: refetchUsage, status: usageStatus } = usageQuery;
  // Kept while unticked and as the dialog closes, so the report and counts do not come and go.
  const [keptAnswer, setKeptAnswer] = useState<{ check: GalleryMediaUsageSettledCheck; opening: number } | null>(null);
  const answer: GalleryMediaUsageSettledCheck | null =
    usageStatus === 'success' && usageReport
      ? { report: usageReport, status: 'ready' }
      : usageStatus === 'error'
        ? { status: 'failed' }
        : null;
  const keptCheck = keptAnswer?.opening === opening ? keptAnswer.check : null;
  if (
    isOpen &&
    answer &&
    (answer.status === 'ready'
      ? keptCheck?.status !== 'ready' || keptCheck.report !== answer.report
      : keptCheck?.status !== 'failed')
  ) {
    setKeptAnswer({ check: answer, opening });
  }
  // Unticking stops a running check too; an answer stays for the opening.
  const cancelUsageCheck = useCallback(
    () => void queryClient.cancelQueries({ exact: true, queryKey: usageQueryKey }),
    [queryClient, usageQueryKey]
  );
  const usageCheck = useMemo<GalleryMediaUsageCheck | null>(() => {
    if (!checksUsage) {
      return null;
    }

    return isCheckingUsage || !keptCheck ? { previous: keptCheck ?? undefined, status: 'checking' } : keptCheck;
  }, [checksUsage, isCheckingUsage, keptCheck]);
  // A closing dialog's Retry stays disabled: running it would ask on the closed key, which nothing stops.
  const handleRetryUsage = useCallback(() => {
    if (isOpen) {
      void refetchUsage();
    }
  }, [isOpen, refetchUsage]);
  const cancelRef = useRef<HTMLButtonElement | null>(null);
  const mediaHintId = useId();
  const nameInputId = useId();
  const boardName = shownBoard ? getGalleryBoardLabel(shownBoard, t) : '';
  const counts = shownBoard ? getBoardCounts(shownBoard) : null;
  const itemCount = counts?.items ?? 0;
  const media = formatGalleryMediaCounts(t, {
    images: counts?.images ?? 0,
    uploads: counts?.uploads ?? 0,
    videos: counts?.videos ?? 0,
  });
  // On a shared board only the caller's own items go; an administrator override takes everything.
  const keptReport = keptCheck?.status === 'ready' ? keptCheck.report : undefined;
  const deletedCount = keptReport?.checkedCount ?? itemCount;
  const deletesOwnMedia = deletedCount < itemCount && shownBoard?.access?.adminOverride !== true;
  const deletesNoMedia = deletesOwnMedia && deletedCount === 0;
  const deletedMedia =
    deletedCount === itemCount || !keptReport
      ? media
      : t(keptReport.onlyImages ? 'widgets.gallery.imageCount' : 'widgets.gallery.deleteInUse.itemCount', {
          count: deletedCount,
        });
  const includeMediaLabel = deletesNoMedia
    ? t('widgets.gallery.deleteBoardIncludeOwnMediaNone')
    : t(deletesOwnMedia ? 'widgets.gallery.deleteBoardIncludeOwnMedia' : 'widgets.gallery.deleteBoardIncludeMedia', {
        count: deletedCount,
      });
  const withMediaDescription = deletesNoMedia
    ? t('widgets.gallery.deleteBoardWithNoOwnMediaDescription')
    : t(
        deletesOwnMedia
          ? 'widgets.gallery.deleteBoardWithOwnMediaDescription'
          : 'widgets.gallery.deleteBoardWithMediaDescription',
        { count: deletedCount, media: deletedMedia }
      );
  const deleteLabel =
    !includeMedia || deletesNoMedia
      ? t('widgets.gallery.deleteBoard')
      : t(deletesOwnMedia ? 'widgets.gallery.deleteBoardAndOwnMedia' : 'widgets.gallery.deleteBoardAndMedia', {
          count: deletedCount,
        });
  // Once the user has typed, the requirement stays: an answer arriving mid-typing never takes their text.
  const needsTypedName = includeMedia && (hasTyped || deletedCount >= BOARD_DELETE_TYPED_CONFIRMATION_MIN_ITEMS);
  const canDelete = !needsTypedName || typedName.trim() === boardName.trim();
  const handleIncludeMediaChange = useCallback(
    (details: { checked: boolean | 'indeterminate' }) => {
      if (details.checked !== true) {
        cancelUsageCheck();
      }
      setChoices((current) => ({ ...current, includeMedia: details.checked === true }));
    },
    [cancelUsageCheck]
  );
  const handleTypedNameChange = useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
    const typed = event.currentTarget.value;

    setChoices((current) => ({ ...current, hasTyped: current.hasTyped || typed !== '', typedName: typed }));
  }, []);
  const getInitialFocus = useCallback(() => cancelRef.current, []);
  const deletesMedia = includeMedia && !deletesNoMedia;
  const handleConfirm = useCallback(() => onDelete(deletesMedia), [deletesMedia, onDelete]);

  return (
    // Cancel takes focus, not the checkbox that would delete the media.
    <Dialog.Root initialFocusEl={getInitialFocus} open={board !== null} role="alertdialog" onOpenChange={onOpenChange}>
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header>
              <Dialog.Title>{t('widgets.gallery.deleteBoardQuestion', { name: boardName })}</Dialog.Title>
            </Dialog.Header>
            <Dialog.Body>
              <Stack gap="3">
                <Dialog.Description color="fg" fontSize="md" lineHeight="inherit">
                  {itemCount === 0
                    ? t('widgets.gallery.deleteBoardEmptyDescription')
                    : includeMedia
                      ? withMediaDescription
                      : t('widgets.gallery.deleteBoardDescription', { count: itemCount, media })}
                </Dialog.Description>
                {itemCount > 0 ? (
                  <Stack gap="1">
                    <Checkbox.Root
                      checked={includeMedia}
                      colorPalette="red"
                      size="sm"
                      onCheckedChange={handleIncludeMediaChange}
                    >
                      <Checkbox.HiddenInput aria-describedby={mediaHintId} />
                      <Checkbox.Control>
                        <Checkbox.Indicator />
                      </Checkbox.Control>
                      <Checkbox.Label fontSize="md">{includeMediaLabel}</Checkbox.Label>
                    </Checkbox.Root>
                    <Text color="fg.muted" fontSize="sm" id={mediaHintId} ps="5">
                      {t('widgets.gallery.deleteBoardIncludeMediaHint')}
                    </Text>
                  </Stack>
                ) : null}
                {itemCount > 0 && usageCheck ? (
                  <GalleryMediaUsagePanel
                    announcement={deletesNoMedia ? withMediaDescription : undefined}
                    check={usageCheck}
                    isRetryDisabled={!isOpen}
                    onRetry={handleRetryUsage}
                  />
                ) : null}
                {needsTypedName ? (
                  <Stack gap="1">
                    <chakra.label fontSize="md" htmlFor={nameInputId}>
                      {t('widgets.gallery.deleteBoardTypeName', { name: boardName })}
                    </chakra.label>
                    <Input
                      autoComplete="off"
                      id={nameInputId}
                      spellCheck={false}
                      value={typedName}
                      onChange={handleTypedNameChange}
                    />
                  </Stack>
                ) : null}
              </Stack>
            </Dialog.Body>
            <Dialog.Footer>
              <Button ref={cancelRef} variant="ghost" onClick={onCancel}>
                {t('common.cancel')}
              </Button>
              <Button colorPalette="red" disabled={!canDelete} onClick={handleConfirm}>
                {deleteLabel}
              </Button>
            </Dialog.Footer>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};

/** The separate media-only download keeps its video-omission warning. */
const BoardExportProjectMenuItem = ({ board }: { board: GalleryBoard }) => {
  const { t } = useTranslation();
  const { actions } = useGalleryWidget();
  const projectId = board.projectId;
  const handleClick = useCallback(() => {
    if (projectId !== null) {
      actions.exportProject(projectId, board.name);
    }
  }, [actions, board.name, projectId]);

  return (
    <BoardMenuItem
      icon={FileDownIcon}
      label={t('widgets.gallery.exportProjectFromBoard')}
      value="export-project"
      onClick={handleClick}
    />
  );
};

const SUBMENU_POSITIONING = { gutter: 2, placement: 'right-start' } as const;

/** Nested so the board menu keeps its one-level shape for the common actions. */
const BoardMoveSubMenu = ({
  board,
  onBoardMoved,
}: {
  board: GalleryBoard;
  onBoardMoved?: (boardId: string) => void;
}) => {
  const { t } = useTranslation();
  const { actions, projectId, projectName, projectNames } = useGalleryWidget();
  const handleMove = useCallback(
    (boardId: string, destinationId: string | null, label: string) => {
      onBoardMoved?.(boardId);

      return actions.moveBoard(boardId, destinationId, label);
    },
    [actions, onBoardMoved]
  );
  const projects = useMemo(() => {
    const others = [...projectNames]
      .filter(([id]) => id !== projectId && id !== board.projectId)
      .map(([id, name]) => ({ id, label: name }))
      .sort((left, right) => left.label.localeCompare(right.label));

    return [...(board.projectId !== projectId ? [{ id: projectId, label: projectName }] : []), ...others];
  }, [board.projectId, projectId, projectName, projectNames]);
  const canMoveToLibrary = board.projectId !== null;

  if (!canMoveToLibrary && projects.length === 0) {
    return null;
  }

  return (
    <Menu.Root positioning={SUBMENU_POSITIONING}>
      <Menu.TriggerItem>
        <HStack gap="2" minW="0" w="full">
          <Icon as={FolderInputIcon} boxSize="3.5" color="fg.subtle" flexShrink={0} />
          <Text flex="1" fontSize="md">
            {t('widgets.gallery.moveBoard')}
          </Text>
          <Icon as={ChevronRightIcon} boxSize="3" color="fg.subtle" flexShrink={0} />
        </HStack>
      </Menu.TriggerItem>
      <Portal>
        <Menu.Positioner>
          <ScrollableMenuContent minW="12rem">
            {canMoveToLibrary ? (
              <BoardMoveMenuItem
                boardId={board.id}
                destinationId={null}
                label={t('widgets.gallery.boardGroups.library')}
                onMove={handleMove}
              />
            ) : null}
            {canMoveToLibrary && projects.length > 0 ? <Menu.Separator /> : null}
            {projects.length > 0 ? (
              <Menu.ItemGroup>
                <Menu.ItemGroupLabel>{t('widgets.gallery.boardGroups.projects')}</Menu.ItemGroupLabel>
                {projects.map((destination) => (
                  <BoardMoveMenuItem
                    key={destination.id}
                    boardId={board.id}
                    destinationId={destination.id}
                    label={destination.label}
                    onMove={handleMove}
                  />
                ))}
              </Menu.ItemGroup>
            ) : null}
          </ScrollableMenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const BoardMoveMenuItem = ({
  boardId,
  destinationId,
  label,
  onMove,
}: {
  boardId: string;
  destinationId: string | null;
  label: string;
  onMove: (boardId: string, projectId: string | null, destinationLabel: string) => Promise<void>;
}) => {
  const handleClick = useCallback(
    () => void onMove(boardId, destinationId, label),
    [boardId, destinationId, label, onMove]
  );

  return (
    <Menu.Item value={`move-board-to-${destinationId ?? 'library'}`} onClick={handleClick}>
      <MiddleTruncate fontSize="md" minW="0" text={label} />
    </Menu.Item>
  );
};

/** Stops following the selected board; null returns results to the default. */
const BoardAutoAddMenuItem = ({ boardId, label }: { boardId: string | null; label: string }) => {
  const { actions } = useGalleryWidget();
  const handleClick = useCallback(
    () => actions.updateSettings({ autoAddBoardId: boardId, followSelectedBoard: false }),
    [actions, boardId]
  );

  return <BoardMenuItem icon={SquareArrowDownIcon} label={label} value="auto-add-board" onClick={handleClick} />;
};

const BoardDownloadMenuItem = ({ board }: { board: GalleryBoard }) => {
  const { t } = useTranslation();
  const { actions } = useGalleryWidget();
  const handleClick = useCallback(() => void actions.downloadBoard(board.id), [actions, board.id]);

  return (
    <BoardMenuItem
      icon={DownloadIcon}
      label={
        board.videoCount > 0
          ? t('widgets.gallery.downloadBoardWithOmission', { count: board.videoCount })
          : t('widgets.gallery.downloadBoard')
      }
      value="download-board"
      onClick={handleClick}
    />
  );
};

const BoardRenameMenuItem = ({
  board,
  onRename,
  onRenameValue,
}: {
  board: GalleryBoard;
  onRename: React.Dispatch<React.SetStateAction<GalleryBoard | null>>;
  onRenameValue: React.Dispatch<React.SetStateAction<string>>;
}) => {
  const { t } = useTranslation();
  const handleClick = useCallback(() => {
    onRenameValue(board.name);
    onRename(board);
  }, [board, onRename, onRenameValue]);

  return (
    <BoardMenuItem
      icon={PencilIcon}
      label={t('widgets.gallery.renameBoard')}
      value="rename-board"
      onClick={handleClick}
    />
  );
};

/** Whoever may manage the board's people shares it; everyone else sees who has access. */
const BoardShareMenuItem = ({ board, onShare }: { board: GalleryBoard; onShare: (boardId: string) => void }) => {
  const { t } = useTranslation();
  const handleClick = useCallback(() => onShare(board.id), [board.id, onShare]);

  return canOnBoard(board, 'manage_members') ? (
    <BoardMenuItem
      icon={UserPlusIcon}
      label={t('widgets.gallery.sharing.share')}
      value="share-board"
      onClick={handleClick}
    />
  ) : (
    <BoardMenuItem
      icon={UsersIcon}
      label={t('widgets.gallery.sharing.peopleWithAccess')}
      value="board-people"
      onClick={handleClick}
    />
  );
};

const BoardArchiveMenuItem = ({
  archived,
  boardId,
  onArchive,
}: {
  archived: boolean;
  boardId: string;
  onArchive?: (boardId: string) => void;
}) => {
  const { t } = useTranslation();
  const { actions } = useGalleryWidget();
  const handleClick = useCallback(() => {
    onArchive?.(boardId);
    void actions.archiveBoard(boardId, !archived);
  }, [actions, archived, boardId, onArchive]);

  return (
    <BoardMenuItem
      icon={ArchiveIcon}
      label={archived ? t('widgets.gallery.unarchiveBoard') : t('widgets.gallery.archiveBoard')}
      value="toggle-archived"
      onClick={handleClick}
    />
  );
};

const BoardDeleteMenuItem = ({
  board,
  onDelete,
}: {
  board: GalleryBoard;
  onDelete: React.Dispatch<React.SetStateAction<GalleryBoard | null>>;
}) => {
  const { t } = useTranslation();
  const handleClick = useCallback(() => onDelete(board), [board, onDelete]);

  return (
    <BoardMenuItem
      icon={Trash2Icon}
      isDanger
      label={t('widgets.gallery.deleteBoard')}
      value="delete-board"
      onClick={handleClick}
    />
  );
};

const BoardMenuItem = ({
  icon,
  isDanger,
  label,
  value,
  onClick,
}: {
  icon: LucideIcon;
  isDanger?: boolean;
  label: string;
  value: string;
  onClick: () => void;
}) => (
  <Menu.Item data-danger={isDanger ? '' : undefined} value={value} onClick={onClick}>
    <HStack gap="2" minW="0" w="full">
      <Icon as={icon} boxSize="3.5" color={isDanger ? undefined : 'fg.subtle'} flexShrink={0} />
      <Text flex="1" fontSize="md">
        {label}
      </Text>
    </HStack>
  </Menu.Item>
);

/** On someone else's board, says why missing actions are missing and whom to ask. */
const hasAccessHeader = (board: GalleryBoard) => board.access !== undefined && board.access.role !== 'owner';

const BoardAccessHeader = ({ board, id }: { board: GalleryBoard; id: string }) => {
  const { t } = useTranslation();
  const { access } = board;

  if (access === undefined || !hasAccessHeader(board)) {
    return null;
  }

  const owner = board.ownerName ?? t('widgets.gallery.boardAccess.deletedOwner');
  const level = access.adminOverride || access.role === null ? 'admin' : access.role;

  return (
    <Menu.ItemGroup>
      <Menu.ItemGroupLabel color="fg.muted" fontSize="sm" fontWeight="normal" maxW="18rem" textTransform="none">
        <Stack gap="0.5" id={id}>
          <Text>{t(`widgets.gallery.boardAccess.header.${level}`, { owner })}</Text>
          {level === 'viewer' ? <Text>{t('widgets.gallery.boardAccess.askToAdd', { owner })}</Text> : null}
        </Stack>
      </Menu.ItemGroupLabel>
      <Menu.Separator />
    </Menu.ItemGroup>
  );
};
