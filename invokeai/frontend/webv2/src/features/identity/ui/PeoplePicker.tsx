import type { UserRef } from '@features/identity/data/directory';

import { Combobox, createListCollection, HStack, Spinner, Stack, Text } from '@chakra-ui/react';
import { DIRECTORY_MIN_SEARCH_LENGTH, userDirectoryQueryOptions } from '@features/identity/data/directory';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { Avatar } from '@platform/ui/Avatar';
import { Button } from '@platform/ui/Button';
import { Scrollable } from '@platform/ui/Scrollable';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { SearchIcon } from 'lucide-react';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

// In place rather than portalled, so a dialog's focus scope and dismiss layer keep the list; fixed, so no scroll area clips it.
const POSITIONING = { placement: 'bottom-start', sameWidth: true, strategy: 'fixed' } as const;
const NO_VALUE: string[] = [];
const NO_IDS: readonly string[] = [];
const NO_PEOPLE: UserRef[] = [];
/** Good enough to tell a finished address from one still being typed; the server decides whether it matches. */
const COMPLETE_EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

/** What the typed text asks the server, or '' while it cannot find anyone yet. */
const toDirectoryQuery = (text: string, exactEmailOnly: boolean | undefined): string => {
  const trimmed = text.trim();

  if (exactEmailOnly === undefined) {
    return '';
  }
  if (exactEmailOnly) {
    return COMPLETE_EMAIL.test(trimmed) ? trimmed : '';
  }
  return trimmed.length >= DIRECTORY_MIN_SEARCH_LENGTH ? trimmed : '';
};

export interface PeoplePickerProps {
  'aria-label': string;
  /** For a step that exists to pick someone. */
  focusOnMount?: boolean;
  disabled?: boolean;
  /** Shown, but not offered: they already have a place. */
  excludedIds?: readonly string[];
  /** Why an excluded person cannot be picked; defaults to "Already has access". */
  excludedLabel?: string;
  onSelect: (person: UserRef) => void;
}

/**
 * Finds another signed-in account in the server's directory. When the server finds people only by their exact email,
 * it asks for one instead of offering search.
 */
export const PeoplePicker = ({
  'aria-label': ariaLabel,
  disabled,
  excludedIds = NO_IDS,
  excludedLabel,
  focusOnMount,
  onSelect,
}: PeoplePickerProps) => {
  const { t } = useTranslation();
  const [text, setText] = useState('');
  const [isOpen, setIsOpen] = useState(false);
  const [highlighted, setHighlighted] = useState<string | null>(null);
  const owner = captureAccountScope();
  const modeQuery = useQuery(userDirectoryQueryOptions('', owner));
  const exactEmailOnly = modeQuery.data?.exactEmailOnly;
  const directoryQuery = toDirectoryQuery(text, exactEmailOnly);
  const searchQuery = useQuery({
    ...userDirectoryQueryOptions(directoryQuery, owner),
    enabled: directoryQuery !== '',
    // The last answer stays (dimmed) while the next is on its way, rather than the list blinking per keystroke.
    placeholderData: keepPreviousData,
  });
  const people = directoryQuery === '' ? NO_PEOPLE : (searchQuery.data?.users ?? NO_PEOPLE);
  // An earlier text's answer stays visible while this text's is on its way, but nobody in it can be picked: a pick
  // acts at once, and Enter must never add someone the typed text no longer asks for.
  const isStale = searchQuery.isPlaceholderData;
  const isSearching = directoryQuery !== '' && searchQuery.isFetching;
  const excluded = useMemo(() => new Set(excludedIds), [excludedIds]);
  const collection = useMemo(
    () =>
      createListCollection({
        isItemDisabled: (person: UserRef) => isStale || excluded.has(person.userId),
        items: people,
        itemToString: (person) => person.displayName,
        itemToValue: (person) => person.userId,
      }),
    [excluded, isStale, people]
  );
  const isPickable = (userId: string) => !isStale && !excluded.has(userId);
  // The first person who can be picked stays highlighted, so Enter adds them as soon as they appear.
  const firstPickable = people.find((person) => isPickable(person.userId))?.userId ?? null;
  const highlightedValue =
    highlighted !== null && people.some((person) => person.userId === highlighted) && isPickable(highlighted)
      ? highlighted
      : firstPickable;
  const failedQuery =
    modeQuery.isError && exactEmailOnly === undefined ? modeQuery : searchQuery.isError ? searchQuery : null;

  // A failed read is told once, beside the field with its Retry; the list stays closed meanwhile.
  const status = (() => {
    if (exactEmailOnly === undefined) {
      return t('common.loading');
    }
    if (directoryQuery === '') {
      return exactEmailOnly ? t('people.exactHint') : t('people.searchHint');
    }
    if (searchQuery.data === undefined) {
      return t('people.searching');
    }
    return exactEmailOnly ? t('people.noExactMatch') : t('people.noMatches');
  })();

  const handleInputValueChange = useCallback((details: { inputValue: string }) => setText(details.inputValue), []);
  const handleOpenChange = useCallback((details: { open: boolean }) => setIsOpen(details.open), []);
  const handleHighlightChange = useCallback(
    (details: { highlightedValue: string | null }) => setHighlighted(details.highlightedValue),
    []
  );
  const handleValueChange = useCallback(
    (details: { items: UserRef[] }) => {
      const [person] = details.items;

      if (person && !isStale && !excluded.has(person.userId)) {
        onSelect(person);
      }
    },
    [excluded, isStale, onSelect]
  );
  const handleRetry = useCallback(() => void failedQuery?.refetch(), [failedQuery]);
  // Focused once the combobox is listening: focused any earlier, it would not hear the first keystrokes.
  const inputRef = useCallback(
    (input: HTMLInputElement | null) => {
      if (input && focusOnMount) {
        requestAnimationFrame(() => input.focus());
      }
    },
    [focusOnMount]
  );
  const translations = useMemo(
    () => ({
      loading: t('people.searching'),
      noResults: status,
      resultsCount: (count: number) => t('common.matchCount', { count }),
    }),
    [status, t]
  );

  return (
    <Stack flex="1" gap="1" minW="0">
      <Combobox.Root
        allowCustomValue
        collection={collection}
        disabled={disabled}
        highlightedValue={highlightedValue}
        inputBehavior="none"
        inputValue={text}
        lazyMount
        loading={isSearching}
        open={isOpen && failedQuery === null}
        openOnClick
        positioning={POSITIONING}
        selectionBehavior="clear"
        translations={translations}
        unmountOnExit
        value={NO_VALUE}
        onHighlightChange={handleHighlightChange}
        onInputValueChange={handleInputValueChange}
        onOpenChange={handleOpenChange}
        onValueChange={handleValueChange}
      >
        <Combobox.Control pos="relative">
          <Combobox.Input
            ref={inputRef}
            aria-label={ariaLabel}
            autoComplete="off"
            placeholder={exactEmailOnly ? t('people.exactPlaceholder') : t('people.searchPlaceholder')}
            ps="7"
            spellCheck={false}
            type={exactEmailOnly ? 'email' : 'text'}
          />
          <HStack color="fg.subtle" insetStart="2" pointerEvents="none" pos="absolute" top="50%" translate="0 -50%">
            {isSearching ? <Spinner size="md" /> : <SearchIcon aria-hidden size={14} />}
          </HStack>
        </Combobox.Control>
        <Combobox.Positioner>
          <Combobox.Content aria-busy={isSearching || undefined}>
            <Scrollable maxH="16rem">
              <Combobox.List opacity={isStale ? 0.6 : undefined}>
                {collection.items.map((person) => (
                  <Combobox.Item key={person.userId} item={person}>
                    <HStack gap="2" minW="0" w="full">
                      <Avatar colorKey={person.userId} name={person.displayName} size="sm" />
                      <Stack flex="1" gap="0" minW="0">
                        <Combobox.ItemText fontSize="md" truncate>
                          {person.displayName}
                        </Combobox.ItemText>
                        {person.email && person.email !== person.displayName ? (
                          <Text color="fg.muted" fontSize="sm" truncate>
                            {person.email}
                          </Text>
                        ) : null}
                      </Stack>
                      {excluded.has(person.userId) ? (
                        <Text color="fg.muted" flexShrink={0} fontSize="sm">
                          {excludedLabel ?? t('people.alreadyHasAccess')}
                        </Text>
                      ) : null}
                    </HStack>
                  </Combobox.Item>
                ))}
                <Combobox.Empty color="fg.muted" fontSize="md" px="3" py="2">
                  {status}
                </Combobox.Empty>
              </Combobox.List>
            </Scrollable>
          </Combobox.Content>
        </Combobox.Positioner>
      </Combobox.Root>
      {failedQuery ? (
        <HStack gap="2">
          <Text color="fg.error" fontSize="md" role="alert">
            {t('people.failed')}
          </Text>
          <Button size="md" variant="outline" onClick={handleRetry}>
            {t('common.retry')}
          </Button>
        </HStack>
      ) : null}
    </Stack>
  );
};
