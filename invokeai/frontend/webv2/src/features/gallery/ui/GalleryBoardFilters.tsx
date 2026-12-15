import type { GalleryBoardOrderBy, GalleryOrderDir } from '@features/gallery/core/types';

import { chakra, HStack, Icon, Input, Menu, useSlotRecipe } from '@chakra-ui/react';
import { DEFAULT_GALLERY_SETTINGS } from '@features/gallery/core/settings';
import { CloseButton, INSET_BUTTON_PROPS } from '@platform/ui/Button';
import { InputShell } from '@platform/ui/InputShell';
import { CheckIcon, SearchIcon } from 'lucide-react';
import { useCallback, useMemo, type ChangeEvent, type KeyboardEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { GalleryFilterMenu } from './GalleryFilterMenu';
import { useGalleryWidget } from './GalleryWidgetContext';

const SEARCH_START_ELEMENT = <Icon as={SearchIcon} boxSize="3.5" color="fg.subtle" flexShrink={0} />;

export const GalleryBoardFilters = ({
  searchTerm,
  onSearchChange,
  onSubmitSearch,
}: {
  searchTerm: string;
  onSearchChange: (searchTerm: string) => void;
  /** Enter on the field; the panel decides whether that means "create". */
  onSubmitSearch: () => void;
}) => {
  const { t } = useTranslation();
  const { actions, gallery } = useGalleryWidget();
  const { boardOrderBy, boardOrderDir, showArchivedBoards, showDateBoards, showOtherProjectBoards } = gallery.settings;
  const isVisibilityFiltered =
    showArchivedBoards !== DEFAULT_GALLERY_SETTINGS.showArchivedBoards ||
    showDateBoards !== DEFAULT_GALLERY_SETTINGS.showDateBoards ||
    showOtherProjectBoards !== DEFAULT_GALLERY_SETTINGS.showOtherProjectBoards;

  const handleSearchChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => onSearchChange(event.currentTarget.value),
    [onSearchChange]
  );

  const handleClearSearch = useCallback(() => onSearchChange(''), [onSearchChange]);

  const handleSearchKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      event.stopPropagation();

      if (event.key === 'Enter') {
        event.preventDefault();
        onSubmitSearch();
      }
    },
    [onSubmitSearch]
  );

  const handleToggleDateBoards = useCallback(
    () => actions.updateSettings({ showDateBoards: !showDateBoards }),
    [actions, showDateBoards]
  );

  const handleToggleArchivedBoards = useCallback(
    () => actions.updateSettings({ showArchivedBoards: !showArchivedBoards }),
    [actions, showArchivedBoards]
  );

  const handleToggleOtherProjectBoards = useCallback(
    () => actions.updateSettings({ showOtherProjectBoards: !showOtherProjectBoards }),
    [actions, showOtherProjectBoards]
  );

  const handleOrderByChange = useCallback(
    (event: { value: string }) => actions.updateSettings({ boardOrderBy: event.value as GalleryBoardOrderBy }),
    [actions]
  );

  const handleOrderDirChange = useCallback(
    (event: { value: string }) => actions.updateSettings({ boardOrderDir: event.value as GalleryOrderDir }),
    [actions]
  );

  const clearSearchButton = useMemo(
    () =>
      searchTerm ? (
        <CloseButton {...INSET_BUTTON_PROPS} aria-label={t('common.clearSearch')} onClick={handleClearSearch} />
      ) : null,
    [searchTerm, handleClearSearch, t]
  );

  return (
    <HStack gap="1">
      <InputShell endElement={clearSearchButton} flex="1" startElement={SEARCH_START_ELEMENT}>
        <Input
          aria-label={t('widgets.gallery.searchOrCreateBoards')}
          bg="transparent"
          border="0"
          borderRadius="0"
          h="control.md"
          minW="0"
          px="0"
          placeholder={t('widgets.gallery.searchOrCreateBoards')}
          value={searchTerm}
          onChange={handleSearchChange}
          onKeyDown={handleSearchKeyDown}
        />
      </InputShell>
      <GalleryFilterMenu isFiltered={isVisibilityFiltered} label={t('widgets.gallery.filterAndSortBoards')}>
        <Menu.ItemGroup>
          <Menu.ItemGroupLabel>{t('widgets.gallery.boardVisibility')}</Menu.ItemGroupLabel>
          <BoardVisibilityItem
            isChecked={showDateBoards}
            label={t('widgets.gallery.dateBoards')}
            value="date-boards"
            onSelect={handleToggleDateBoards}
          />
          <BoardVisibilityItem
            isChecked={showArchivedBoards}
            label={t('widgets.gallery.archivedBoards')}
            value="archived-boards"
            onSelect={handleToggleArchivedBoards}
          />
          <BoardVisibilityItem
            isChecked={showOtherProjectBoards}
            label={t('widgets.gallery.otherProjectBoards')}
            value="other-project-boards"
            onSelect={handleToggleOtherProjectBoards}
          />
        </Menu.ItemGroup>
        <Menu.Separator />
        <Menu.ItemGroup>
          <Menu.ItemGroupLabel>{t('widgets.gallery.sortBoardsBy')}</Menu.ItemGroupLabel>
          <Menu.RadioItemGroup value={boardOrderBy} onValueChange={handleOrderByChange}>
            <Menu.RadioItem value="created_at">
              <Menu.ItemIndicator />
              <Menu.ItemText>{t('common.created')}</Menu.ItemText>
            </Menu.RadioItem>
            <Menu.RadioItem value="board_name">
              <Menu.ItemIndicator />
              <Menu.ItemText>{t('common.name')}</Menu.ItemText>
            </Menu.RadioItem>
          </Menu.RadioItemGroup>
        </Menu.ItemGroup>
        <Menu.Separator />
        <Menu.ItemGroup>
          <Menu.RadioItemGroup value={boardOrderDir} onValueChange={handleOrderDirChange}>
            <Menu.RadioItem value="DESC">
              <Menu.ItemIndicator />
              <Menu.ItemText>{t('widgets.gallery.sortBoardsDescending')}</Menu.ItemText>
            </Menu.RadioItem>
            <Menu.RadioItem value="ASC">
              <Menu.ItemIndicator />
              <Menu.ItemText>{t('widgets.gallery.sortBoardsAscending')}</Menu.ItemText>
            </Menu.RadioItem>
          </Menu.RadioItemGroup>
        </Menu.ItemGroup>
      </GalleryFilterMenu>
    </HStack>
  );
};

/**
 * Independent toggles, drawn as checkboxes so an off toggle does not read as a plain label beside the sort choices,
 * which show a mark only on the chosen one. The box is decoration: the item itself is the menuitemcheckbox.
 */
const BoardVisibilityItem = ({
  isChecked,
  label,
  onSelect,
  value,
}: {
  isChecked: boolean;
  label: string;
  onSelect: () => void;
  value: string;
}) => {
  const styles = useSlotRecipe({ key: 'checkbox' })({ size: 'sm' });

  return (
    <Menu.CheckboxItem checked={isChecked} closeOnSelect={false} value={value} onCheckedChange={onSelect}>
      {/* In the gutter the sort choices' indicator uses, so every label lines up. */}
      <chakra.span
        alignItems="center"
        aria-hidden="true"
        boxSize="4"
        display="flex"
        insetStart="2"
        justifyContent="center"
        position="absolute"
        top="50%"
        transform="translateY(-50%)"
      >
        <chakra.span colorPalette="accent" css={styles.control} data-state={isChecked ? 'checked' : 'unchecked'}>
          {isChecked ? <Icon as={CheckIcon} boxSize="full" strokeWidth="3" /> : null}
        </chakra.span>
      </chakra.span>
      <Menu.ItemText>{label}</Menu.ItemText>
    </Menu.CheckboxItem>
  );
};
