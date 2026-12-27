import type { ChangeEvent, KeyboardEvent, RefObject } from 'react';

import { Box, Input, InputGroup } from '@chakra-ui/react';
import { IconButton, INSET_BUTTON_PROPS, ToggleIconButton } from '@platform/ui/Button';
import { SearchIcon, XIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** The tab strip's filter toggle and the row it reveals; the row also shows for a filter saved with the project. */
export const useLayersNameFilter = (
  filter: string,
  onFilterChange: (filter: string) => void,
  toggleRef: RefObject<HTMLButtonElement | null>
) => {
  // Opened by the toggle or by focus entering the row, so the row then outlives an emptied filter.
  const [isOpen, setIsOpen] = useState(false);
  // One focus per toggle press: a row remounting for a tab switch or a saved filter leaves focus where it is.
  const focusRequested = useRef(false);
  const toggle = useCallback(
    (checked: boolean) => {
      focusRequested.current = checked;
      setIsOpen(checked);
      if (!checked) {
        onFilterChange('');
      }
    },
    [onFilterChange]
  );
  const dismiss = useCallback(() => {
    setIsOpen(false);
    onFilterChange('');
    toggleRef.current?.focus();
  }, [onFilterChange, toggleRef]);
  const keepOpen = useCallback(() => setIsOpen(true), []);
  const takeFocusRequest = useCallback(() => {
    const requested = focusRequested.current;
    focusRequested.current = false;
    return requested;
  }, []);

  return { dismiss, keepOpen, shown: isOpen || filter !== '', takeFocusRequest, toggle };
};

export const LayersNameFilterToggle = ({
  checked,
  ref,
  onCheckedChange,
}: {
  checked: boolean;
  ref: RefObject<HTMLButtonElement | null>;
  onCheckedChange: (checked: boolean) => void;
}) => {
  const { t } = useTranslation();
  return (
    <ToggleIconButton
      ref={ref}
      checked={checked}
      icon={SearchIcon}
      label={t('widgets.layers.nameFilter.label')}
      onCheckedChange={onCheckedChange}
    />
  );
};

export const LayersNameFilterRow = ({
  filter,
  takeFocusRequest,
  onDismiss,
  onFilterChange,
  onFocusWithin,
}: {
  filter: string;
  takeFocusRequest: () => boolean;
  onDismiss: () => void;
  onFilterChange: (filter: string) => void;
  onFocusWithin: () => void;
}) => {
  const { t } = useTranslation();
  const label = t('widgets.layers.nameFilter.label');
  const clearLabel = t('widgets.layers.nameFilter.clear');
  const inputRef = useRef<HTMLInputElement | null>(null);
  const attachInput = useCallback(
    (input: HTMLInputElement | null) => {
      inputRef.current = input;
      if (input && takeFocusRequest()) {
        input.focus();
      }
    },
    [takeFocusRequest]
  );
  const handleChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => onFilterChange(event.currentTarget.value),
    [onFilterChange]
  );
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        onDismiss();
      }
    },
    [onDismiss]
  );
  const clear = useCallback(() => {
    onFilterChange('');
    inputRef.current?.focus();
  }, [onFilterChange]);
  const clearButton = useMemo(
    () =>
      filter ? (
        <IconButton
          {...INSET_BUTTON_PROPS}
          aria-label={clearLabel}
          me="-2.5"
          tooltip={clearLabel}
          variant="ghost"
          onClick={clear}
        >
          <XIcon />
        </IconButton>
      ) : undefined,
    [clear, clearLabel, filter]
  );

  return (
    <Box flexShrink={0} mx="1.5" onFocusCapture={onFocusWithin}>
      <InputGroup endElement={clearButton}>
        <Input
          ref={attachInput}
          aria-label={label}
          placeholder={label}
          value={filter}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
        />
      </InputGroup>
    </Box>
  );
};
