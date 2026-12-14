import type { GalleryBoard } from '@features/gallery/core/types';

import { HStack, Icon, Menu, Portal, Spinner, Text } from '@chakra-ui/react';
import {
  getGalleryBoardDestinationGroups,
  getGalleryBoardLabel,
  getGalleryMoveTargets,
} from '@features/gallery/core/boardLabels';
import { toGalleryItemKey } from '@features/gallery/core/items';
import { IconButton } from '@platform/ui/Button';
import { ScrollableMenuContent } from '@platform/ui/ScrollableMenuContent';
import { Tooltip } from '@platform/ui/Tooltip';
import { DownloadIcon, FolderInputIcon, FolderMinusIcon, StarIcon, Trash2Icon, XIcon } from 'lucide-react';
import { useCallback, useMemo, type MouseEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { BoardCover, BoardCoverIcon } from './GalleryBoardCover';
import { focusVisibleOperable } from './GalleryLoadError';
import { useMenuTriggerIds } from './galleryMenuIds';
import { GALLERY_TAB_STOP_SELECTOR } from './GalleryThumbnail';
import { useGalleryActionSelection, useGallerySelectionStarred, useGalleryWidget } from './GalleryWidgetContext';

const MOVE_MENU_POSITIONING = { placement: 'top-end' } as const;
const GALLERY_TILE_SELECTOR = 'button[data-gallery-item-key]';

export const GallerySelectionBar = () => {
  const { t } = useTranslation();
  const { actions, gallery, itemActions, loadedItems, projectId, projectName, projectNames } = useGalleryWidget();
  const { isReplacing, itemRefs } = useGalleryActionSelection();
  const moveTriggerIds = useMenuTriggerIds();
  const selectedItemKeys = gallery.selectedItemKeys;
  const selectionCount = selectedItemKeys.length;

  // The selection is this listing's; a member no page holds is still off screen, which deletion must not skip past.
  const loadedSelection = useMemo(() => {
    const selected = new Set(selectedItemKeys);

    return loadedItems.filter((item) => selected.has(toGalleryItemKey(item)));
  }, [loadedItems, selectedItemKeys]);
  const hasUnloadedMembers = loadedSelection.length < selectionCount;

  // Star acts on the whole selection: "unstar all" only when every selected item is starred, matching the `.` hotkey.
  const shouldStar = useGallerySelectionStarred(itemRefs, loadedItems);

  const moveTargets = useMemo(
    () =>
      getGalleryMoveTargets(gallery.boards, {
        itemBoardIds: loadedSelection.map((item) => item.boardId),
        listingBoardId: gallery.listingBoardId,
        unloadedCount: selectionCount - loadedSelection.length,
      }),
    [gallery.boards, gallery.listingBoardId, loadedSelection, selectionCount]
  );
  const moveGroups = useMemo(
    () => getGalleryBoardDestinationGroups({ boards: moveTargets.boards, projectId, projectName, projectNames, t }),
    [moveTargets.boards, projectId, projectName, projectNames, t]
  );

  const handleToggleStarred = useCallback(
    () => void itemActions.setItemsStarred(itemRefs, shouldStar),
    [itemActions, itemRefs, shouldStar]
  );

  const handleDownload = useCallback(
    () => void itemActions.downloadItems(itemRefs, loadedItems),
    [itemActions, itemRefs, loadedItems]
  );

  const handleDelete = useCallback(
    () => void itemActions.deleteItems(itemRefs, { targetsOffScreen: hasUnloadedMembers }),
    [hasUnloadedMembers, itemActions, itemRefs]
  );

  const handleMoveToBoard = useCallback(
    (boardId: string) => void itemActions.moveItemsToBoard(itemRefs, boardId),
    [itemActions, itemRefs]
  );
  const handleRemoveFromBoard = useCallback(() => handleMoveToBoard('none'), [handleMoveToBoard]);
  const primaryItemKey = gallery.primarySelectedItemKey;
  // The bar leaves with the selection, taking the focused Clear button along: focus goes to the grid first, to the tile
  // that was primary where it is listed, else the grid's tab stop, else its first tile in view. Not the click handler
  // itself: the command takes an optional project, which the click event would fill.
  const handleClear = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      let scope = event.currentTarget.parentElement;

      while (scope && !scope.querySelector(GALLERY_TILE_SELECTOR)) {
        scope = scope.parentElement;
      }

      const tile =
        (primaryItemKey
          ? scope?.querySelector<HTMLElement>(`button[data-gallery-item-key="${CSS.escape(primaryItemKey)}"]`)
          : null) ?? scope?.querySelector<HTMLElement>(GALLERY_TAB_STOP_SELECTOR);

      actions.clearSelection();

      if (tile) {
        tile.focus({ preventScroll: true });
      } else {
        focusVisibleOperable(scope ?? null, { selector: GALLERY_TILE_SELECTOR });
      }
    },
    [actions, primaryItemKey]
  );

  if (selectionCount === 0 && !isReplacing) {
    return null;
  }

  const busyReason = isReplacing ? t('widgets.gallery.selectAllBusy') : undefined;

  const starLabel =
    shouldStar || isReplacing ? t('widgets.gallery.starSelection') : t('widgets.gallery.unstarSelection');
  // The move menu also opens from the keyboard, which an unavailable reason does not stop: it stays plainly disabled.
  const canMove = !isReplacing && (moveTargets.canRemoveFromBoard || moveGroups.length > 0);

  return (
    <HStack
      bg="bg.subtle"
      borderColor="border.subtle"
      borderTopWidth="1px"
      gap="1"
      flexShrink={0}
      minH="8"
      px="2"
      py="1"
      role="toolbar"
      aria-label={t('widgets.gallery.selectionActions')}
      w="full"
    >
      <Tooltip content={t('widgets.gallery.commands.clearSelection')}>
        <IconButton
          aria-label={t('widgets.gallery.commands.clearSelection')}
          size="sm"
          variant="ghost"
          onClick={handleClear}
        >
          <Icon as={XIcon} boxSize="3.5" />
        </IconButton>
      </Tooltip>
      <HStack color="fg.muted" gap="1.5" me="auto" role="status">
        {isReplacing ? <Spinner aria-hidden="true" boxSize="3.5" /> : null}
        <Text fontSize="md" fontVariantNumeric="tabular-nums">
          {isReplacing
            ? t('widgets.gallery.selectingAll')
            : t('widgets.gallery.selectionCount', { count: selectionCount })}
        </Text>
      </HStack>
      <IconButton
        aria-label={starLabel}
        size="sm"
        tooltip={starLabel}
        unavailableReason={busyReason}
        variant="ghost"
        onClick={handleToggleStarred}
      >
        <Icon as={StarIcon} boxSize="3.5" fill={shouldStar || isReplacing ? 'none' : 'currentColor'} />
      </IconButton>
      <Menu.Root ids={moveTriggerIds} positioning={MOVE_MENU_POSITIONING}>
        <Tooltip content={t('widgets.gallery.moveSelectionToBoard')} ids={moveTriggerIds}>
          <Menu.Trigger asChild>
            <IconButton
              aria-label={t('widgets.gallery.moveSelectionToBoard')}
              disabled={!canMove}
              size="sm"
              variant="ghost"
            >
              <Icon as={FolderInputIcon} boxSize="3.5" />
            </IconButton>
          </Menu.Trigger>
        </Tooltip>
        <Portal>
          <Menu.Positioner>
            <ScrollableMenuContent minW="12rem">
              {moveTargets.canRemoveFromBoard ? (
                <>
                  <Menu.Item value="remove-from-board" onClick={handleRemoveFromBoard}>
                    <BoardCoverIcon icon={FolderMinusIcon} />
                    <Menu.ItemText>{t('widgets.gallery.removeFromBoard')}</Menu.ItemText>
                  </Menu.Item>
                  {moveGroups.length > 0 ? <Menu.Separator /> : null}
                </>
              ) : null}
              {moveGroups.map((group) => (
                <Menu.ItemGroup key={group.id}>
                  <Menu.ItemGroupLabel>{group.label}</Menu.ItemGroupLabel>
                  {group.boards.map((board) => (
                    <MoveTargetItem key={board.id} board={board} onSelect={handleMoveToBoard} />
                  ))}
                </Menu.ItemGroup>
              ))}
            </ScrollableMenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
      <IconButton
        aria-label={t('widgets.gallery.downloadSelection')}
        size="sm"
        tooltip={t('widgets.gallery.downloadSelection')}
        unavailableReason={busyReason}
        variant="ghost"
        onClick={handleDownload}
      >
        <Icon as={DownloadIcon} boxSize="3.5" />
      </IconButton>
      <IconButton
        aria-label={t('widgets.gallery.deleteSelection')}
        colorPalette="red"
        size="sm"
        tooltip={t('widgets.gallery.deleteSelection')}
        unavailableReason={busyReason}
        variant="ghost"
        onClick={handleDelete}
      >
        <Icon as={Trash2Icon} boxSize="3.5" />
      </IconButton>
    </HStack>
  );
};

const MoveTargetItem = ({ board, onSelect }: { board: GalleryBoard; onSelect: (boardId: string) => void }) => {
  const { t } = useTranslation();
  const handleClick = useCallback(() => onSelect(board.id), [board.id, onSelect]);

  return (
    <Menu.Item value={board.id} onClick={handleClick}>
      <BoardCover board={board} />
      <Menu.ItemText>{getGalleryBoardLabel(board, t)}</Menu.ItemText>
    </Menu.Item>
  );
};
