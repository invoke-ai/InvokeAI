import type { GallerySemanticReference } from '@features/gallery/core/semanticImageQuery';

import { Box, HStack, Icon, Stack, Text } from '@chakra-ui/react';
import { parseSemanticTokens, semanticReferenceFromDataTransfer } from '@features/gallery/core/semanticImageQuery';
import { imageIndexAvailabilityOptions } from '@features/gallery/data/queries';
import { isImeComposing } from '@platform/browser/imeComposition';
import { useMountEffect } from '@platform/react/useMountEffect';
import { describeDateRange, findInvalidDateToken, formatIsoDate, parseDateTokens } from '@platform/search/dateTokens';
import { CloseButton, INSET_BUTTON_PROPS, ToggleIconButton } from '@platform/ui/Button';
import { InputShell } from '@platform/ui/InputShell';
import { useQuery } from '@tanstack/react-query';
import { ImageIcon, LibraryBigIcon, MapIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

import { GALLERY_SEMANTIC_SEARCH_DROP_ID, useGalleryImageDroppable } from './galleryDnd';
import { GallerySearchField } from './GallerySearchField';
import { GallerySearchHelp } from './GallerySearchHelp';
import { GallerySemanticSearchButton } from './GallerySemanticSearchButton';
import { useGalleryWidget, type GalleryWidgetContextValue } from './GalleryWidgetContext';

const SEARCH_HINT_ID = 'gallery-search-hint';
/** Each semantic commit embeds and reranks on the server. */
export const SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS = 300;

type ReferenceChip = Exclude<GallerySemanticReference, { kind: 'text' }>;

const getSemanticReferenceTitle = (reference: ReferenceChip): string => {
  switch (reference.kind) {
    case 'image':
      return reference.imageName;
    case 'url':
      return reference.url;
    case 'file':
      return reference.label;
    case 'cluster':
      return reference.label;
  }
};

const getSemanticReferenceName = (reference: ReferenceChip): string => {
  switch (reference.kind) {
    case 'image':
      return reference.imageName;
    case 'file':
      return reference.label;
    case 'cluster':
      return reference.label;
    case 'url': {
      try {
        const parsed = new URL(reference.url);

        return decodeURIComponent(parsed.pathname.split('/').pop() || parsed.hostname);
      } catch {
        return '';
      }
    }
  }
};

export const GalleryItemSearch = () => {
  const { actions, gallery, projectId } = useGalleryWidget();

  return <GalleryProjectSearch key={projectId} actions={actions} gallery={gallery} />;
};

const GalleryProjectSearch = ({ actions, gallery }: Pick<GalleryWidgetContextValue, 'actions' | 'gallery'>) => {
  const { i18n, t } = useTranslation();
  const { data: indexAvailability } = useQuery(imageIndexAvailabilityOptions());
  const { searchTerm, semanticImageQuery, semanticSearchText } = gallery;
  const reference = semanticImageQuery?.kind === 'text' ? null : semanticImageQuery;
  const isIndexConfigured = indexAvailability !== undefined && indexAvailability.state !== 'disabled';
  const missingModelName = indexAvailability?.state === 'model_missing' ? (indexAvailability.modelName ?? '') : null;
  const semanticText = semanticSearchText ?? (semanticImageQuery?.kind === 'text' ? semanticImageQuery.query : null);
  const { input, parsed } = useMemo(() => {
    if (!semanticText?.trim()) {
      return { input: searchTerm, parsed: parseSemanticTokens(searchTerm) };
    }

    const parsed = parseSemanticTokens(semanticText);
    if (parsed.tokens.length) {
      return { input: semanticText, parsed };
    }

    // Saved text rankings may have only the description, without the token syntax.
    const input = `semantic:${JSON.stringify(semanticText)}`;
    return { input, parsed: parseSemanticTokens(input) };
  }, [searchTerm, semanticText]);
  const semanticToken = parsed.tokens[0];
  const dateParse = useMemo(() => parseDateTokens(parsed.searchTerm), [parsed.searchTerm]);

  // A timer that outlives the field is cleared; one that outlives its text is refused by the reducer.
  const inputRef = useRef<HTMLInputElement>(null);
  const commitTimerRef = useRef<number | null>(null);
  const cancelPendingCommit = useCallback(() => {
    if (commitTimerRef.current !== null) {
      window.clearTimeout(commitTimerRef.current);
      commitTimerRef.current = null;
    }
  }, []);

  const scheduleCommit = useCallback(
    (value: string) => {
      commitTimerRef.current = window.setTimeout(() => {
        commitTimerRef.current = null;
        if (inputRef.current?.value === value) {
          actions.commitSemanticSearch(value);
        }
      }, SEMANTIC_SEARCH_COMMIT_DEBOUNCE_MS);
    },
    [actions]
  );

  useMountEffect(() => {
    // Switching layout or project can unmount the field between typing and the commit.
    const appliedQuery = semanticImageQuery?.kind === 'text' ? semanticImageQuery.query : '';
    if (semanticSearchText === input && (parsed.query !== appliedQuery || parsed.searchTerm !== searchTerm)) {
      scheduleCommit(input);
    }

    return cancelPendingCommit;
  });

  const handleChange = useCallback(
    (value: string) => {
      cancelPendingCommit();
      if (!parseSemanticTokens(value).tokens.length) {
        actions.setSearchTerm(value);
        return;
      }

      actions.setSemanticSearchText(value);
      scheduleCommit(value);
    },
    [actions, cancelPendingCommit, scheduleCommit]
  );

  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (!semanticToken || event.key !== 'Enter' || isImeComposing(event.nativeEvent)) {
        return;
      }

      event.preventDefault();
      cancelPendingCommit();
      actions.commitSemanticSearch(event.currentTarget.value);
    },
    [actions, cancelPendingCommit, semanticToken]
  );

  const handleSemanticFilter = useCallback(() => {
    const next = semanticToken ? input : `${input}${input && !/\s$/.test(input) ? ' ' : ''}semantic:""`;
    if (!semanticToken) {
      flushSync(() => {
        if (reference) {
          actions.setSemanticImageQuery(null);
        }
        handleChange(next);
      });
    }

    inputRef.current?.focus();
    inputRef.current?.setSelectionRange(
      semanticToken?.valueStart ?? next.length - 1,
      semanticToken?.valueEnd ?? next.length - 1
    );
  }, [actions, handleChange, input, reference, semanticToken]);

  const handleClearSearch = useCallback(() => {
    cancelPendingCommit();
    actions.clearSearch();
  }, [actions, cancelPendingCommit]);
  const handleClearSemantic = useCallback(() => actions.setSemanticImageQuery(null), [actions]);
  const handleSearchScopeChange = useCallback(
    (searchAllBoards: boolean) => actions.setSearchScope(searchAllBoards ? 'all' : 'board'),
    [actions]
  );
  const isSearchingAllBoards = gallery.searchScope === 'all';
  // Inside the search row, so choosing a scope never moves the grid.
  const scopeToggle = useMemo(
    () =>
      gallery.isSearchActive ? (
        <ToggleIconButton
          {...INSET_BUTTON_PROPS}
          checked={isSearchingAllBoards}
          color={isSearchingAllBoards ? 'accent.fg' : 'fg.muted'}
          data-gallery-search-scope=""
          icon={LibraryBigIcon}
          label={t('widgets.gallery.searchScopeAll')}
          tooltip={t('widgets.gallery.searchScopeCurrent', {
            scope: isSearchingAllBoards ? t('widgets.gallery.searchScopeAll') : t('widgets.gallery.searchScopeBoard'),
          })}
          variant="ghost"
          onCheckedChange={handleSearchScopeChange}
        />
      ) : null,
    [gallery.isSearchActive, handleSearchScopeChange, isSearchingAllBoards, t]
  );

  // Similarity search needs the model too, so neither kind of drop is taken without it.
  const acceptsSemanticDrop = missingModelName === null;
  // In-app drags resolve through GalleryBoardDragMonitor; this only registers the target and reports hover.
  const { isOver: isItemDragOver, setNodeRef: setSemanticDropRef } = useGalleryImageDroppable({
    disabled: !acceptsSemanticDrop,
    id: GALLERY_SEMANTIC_SEARCH_DROP_ID,
  });

  // Native drops handle OS files and external image URLs outside dnd-kit.
  const [isNativeDropOver, setIsNativeDropOver] = useState(false);

  const handleNativeDragOver = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      const types = event.dataTransfer.types;

      if (!types.includes('Files') && !types.includes('text/uri-list')) {
        return;
      }

      event.preventDefault();

      if (acceptsSemanticDrop) {
        setIsNativeDropOver(true);
      } else {
        // Refused, not left to the browser, which would open a dropped file in place of the app.
        event.dataTransfer.dropEffect = 'none';
      }
    },
    [acceptsSemanticDrop]
  );

  const handleNativeDragLeave = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setIsNativeDropOver(false);
    }
  }, []);

  const handleNativeDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      const types = event.dataTransfer.types;

      // Plain text falls through to the browser's default input insertion.
      if (!types.includes('Files') && !types.includes('text/uri-list')) {
        setIsNativeDropOver(false);
        return;
      }

      event.preventDefault();
      setIsNativeDropOver(false);

      const reference = acceptsSemanticDrop ? semanticReferenceFromDataTransfer(event.dataTransfer) : null;

      if (reference) {
        actions.setSemanticImageQuery(reference);
      }
    },
    [acceptsSemanticDrop, actions]
  );

  const isDropTargetActive = isItemDragOver || isNativeDropOver;

  // Out of flow so it cannot enlarge or misalign the search row.
  const invalid = findInvalidDateToken(parsed.searchTerm, dateParse);
  const invalidHint = parsed.tokens.some((token) => token.isInvalid)
    ? t('widgets.gallery.semanticSearchSpacing')
    : invalid
      ? t('widgets.gallery.dateFilterInvalid', { value: invalid.raw })
      : null;

  // The index leaves archived boards out, so a ranked search there can only come back empty; clusters are exempt.
  const isRankedSearch = parsed.query !== '' || (reference !== null && reference.kind !== 'cluster');
  const isArchivedBoard =
    gallery.searchScope === 'board' &&
    gallery.boards.some((board) => board.id === gallery.selectedBoardId && board.archived);
  const semanticHint =
    semanticToken && missingModelName !== null
      ? t('widgets.gallery.semanticSearchModelMissing', { model: missingModelName })
      : parsed.query && indexAvailability?.state === 'disabled'
        ? t('widgets.gallery.semanticSearchDisabled')
        : isRankedSearch && isArchivedBoard
          ? t('widgets.gallery.semanticSearchArchivedBoard')
          : null;

  const hint = invalidHint ?? semanticHint;

  // The chips show the filter text; assistive tech gets the resolved range.
  const appliedRange = useMemo(() => {
    const shape = dateParse.range ? describeDateRange(dateParse.range) : null;

    if (!shape) {
      return null;
    }

    const locale = i18n.language;

    switch (shape.kind) {
      case 'day':
        return t('widgets.gallery.dateFilterDay', { date: formatIsoDate(shape.date, locale) });
      case 'range':
        return t('widgets.gallery.dateFilterRange', {
          from: formatIsoDate(shape.from, locale),
          to: formatIsoDate(shape.to, locale),
        });
      case 'from':
        return t('widgets.gallery.dateFilterFrom', { date: formatIsoDate(shape.date, locale) });
      case 'through':
        return t('widgets.gallery.dateFilterThrough', { date: formatIsoDate(shape.date, locale) });
    }
  }, [dateParse.range, i18n.language, t]);

  const searchControls = useMemo(
    () => (
      <>
        {scopeToggle}
        {isIndexConfigured ? (
          <GallerySemanticSearchButton missingModelName={missingModelName} onClick={handleSemanticFilter} />
        ) : null}
      </>
    ),
    [handleSemanticFilter, isIndexConfigured, missingModelName, scopeToggle]
  );

  const endElement = useMemo(
    () => (
      <HStack flexShrink={0} gap="0">
        {searchControls}
        {input ? (
          <CloseButton {...INSET_BUTTON_PROPS} aria-label={t('common.clearSearch')} onClick={handleClearSearch} />
        ) : null}
        <GallerySearchHelp semantic />
      </HStack>
    ),
    [handleClearSearch, input, searchControls, t]
  );

  return (
    <Box
      ref={setSemanticDropRef}
      minW="0"
      outline={isDropTargetActive ? '2px solid' : undefined}
      outlineColor={isDropTargetActive ? 'accent.solid' : undefined}
      position="relative"
      rounded="sm"
      w="full"
      onDragLeave={handleNativeDragLeave}
      onDragOver={handleNativeDragOver}
      onDrop={handleNativeDrop}
    >
      <Stack gap="1" minW="0">
        {reference ? (
          <GallerySemanticChip reference={reference} toggle={searchControls} onClear={handleClearSemantic} />
        ) : (
          <GallerySearchField
            ref={inputRef}
            ariaLabel={t('widgets.gallery.searchImagesAriaLabel')}
            describedById={hint ? SEARCH_HINT_ID : undefined}
            endElement={endElement}
            isInvalid={invalidHint !== null}
            placeholder={t('widgets.gallery.searchImagesPlaceholder')}
            semanticTokens={parsed.tokens}
            value={input}
            onChange={handleChange}
            onKeyDown={handleKeyDown}
          />
        )}
        {/* A lasting state, so it takes its own wrapped lines; it would run under the grid if overlaid. */}
        {hint && !invalidHint ? (
          <Text color="fg.warning" fontSize="xs" id={SEARCH_HINT_ID} role="status">
            {hint}
          </Text>
        ) : null}
      </Stack>
      {invalidHint ? (
        <Text
          color="fg.error"
          fontSize="xs"
          id={SEARCH_HINT_ID}
          insetInlineStart="0"
          // Inert, and overlaid while it is typed: never shift the header row or swallow clicks meant for the grid.
          pointerEvents="none"
          position="absolute"
          role="status"
          top="100%"
        >
          {invalidHint}
        </Text>
      ) : null}
      {appliedRange ? (
        <Text role="status" srOnly>
          {appliedRange}
        </Text>
      ) : null}
    </Box>
  );
};

const GallerySemanticChip = ({
  onClear,
  reference,
  toggle,
}: {
  onClear: () => void;
  reference: ReferenceChip;
  toggle: ReactNode;
}) => {
  const { t } = useTranslation();
  const isCluster = reference.kind === 'cluster';
  const name = getSemanticReferenceName(reference) || t('widgets.gallery.semanticWebImage');
  const endElement = useMemo(
    () => (
      <HStack flexShrink={0} gap="0">
        {toggle}
        <CloseButton
          {...INSET_BUTTON_PROPS}
          aria-label={isCluster ? t('widgets.gallery.clearClusterSearch') : t('widgets.gallery.clearImageSearch')}
          onClick={onClear}
        />
      </HStack>
    ),
    [isCluster, onClear, t, toggle]
  );
  const kindIcon = useMemo(
    () => <Icon as={isCluster ? MapIcon : ImageIcon} boxSize="3.5" color="fg.subtle" flexShrink={0} />,
    [isCluster]
  );

  return (
    <InputShell endElement={endElement} startElement={kindIcon} title={getSemanticReferenceTitle(reference)}>
      <Text color="fg.muted" flex="1" fontSize="md" minW="0" truncate>
        {isCluster ? t('widgets.gallery.semanticCluster', { name }) : t('widgets.gallery.semanticSimilarTo', { name })}
      </Text>
    </InputShell>
  );
};
