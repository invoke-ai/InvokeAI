import type { Dispatch, KeyboardEvent, SetStateAction } from 'react';

import { createListCollection } from '@chakra-ui/react';
import { useCallback, useMemo } from 'react';

import type { NavigablePaletteRow, PaletteEntry, PaletteRow, PaletteStage } from './entries';
import type { PaletteState } from './paletteState';

import { getNavigablePaletteRows, hasPaletteActions, resolveActivePaletteRow, STAGE_ENTRY_ID_PREFIX } from './entries';
import { changePaletteSelection, enterPaletteStage } from './paletteState';
import { recordRecentEntry } from './recents';

const PAGE_JUMP_ROWS = 8;

const getRowText = (row: NavigablePaletteRow): string => (row.kind === 'entry' ? row.entry.title : row.label);

// Keys that compose IME text belong to the composition; 229 is how some engines report them.
const isCompositionKey = (event: KeyboardEvent<HTMLElement>) => event.nativeEvent.isComposing || event.keyCode === 229;

const moveCaretToEdge = (input: HTMLInputElement, key: 'End' | 'Home') => {
  const position = key === 'Home' ? 0 : input.value.length;

  input.setSelectionRange(position, position);
};

const hasModifier = (event: KeyboardEvent<HTMLElement>) =>
  event.altKey || event.ctrlKey || event.metaKey || event.shiftKey;

export const usePaletteNavigation = ({
  actionTarget,
  activeRowId,
  clearDebounce,
  enterScope,
  focusInput,
  onClose,
  openActions,
  popOverlay,
  previewRow,
  query,
  rows,
  scopeProviderKey,
  setPaletteState,
  stage,
}: {
  actionTarget: PaletteEntry | null;
  activeRowId: string | null;
  clearDebounce: () => void;
  enterScope: (providerKey: string) => void;
  focusInput: () => void;
  onClose: () => void;
  openActions: (entry: PaletteEntry, rowId: string) => void;
  popOverlay: () => void;
  previewRow: (row: PaletteRow | undefined) => void;
  query: string;
  rows: PaletteRow[];
  scopeProviderKey: string | null;
  setPaletteState: Dispatch<SetStateAction<PaletteState>>;
  stage: PaletteStage | null;
}) => {
  const navigableRows = useMemo(() => getNavigablePaletteRows(rows), [rows]);
  const collection = useMemo(
    () =>
      createListCollection({
        itemToString: getRowText,
        itemToValue: (row: NavigablePaletteRow) => row.id,
        items: navigableRows.map((candidate) => candidate.row),
      }),
    [navigableRows]
  );
  const effectiveActive = useMemo(
    () => resolveActivePaletteRow(navigableRows, activeRowId),
    [activeRowId, navigableRows]
  );
  const activeRow = effectiveActive?.row;

  /**
   * Runs `action` on behalf of `target`, whose use is what recents record: the target's own primary, an action list row,
   * or the mod+Enter action. A kept-open run hands back to `afterKeepOpen`.
   */
  const runAction = useCallback(
    (target: PaletteEntry, action: Pick<PaletteEntry, 'keepOpen' | 'run' | 'stage'>, afterKeepOpen: () => void) => {
      recordRecentEntry(target);

      if (action.stage) {
        const nextStage = action.stage;
        const currentOption = nextStage.options.find((option) => option.isCurrent);

        clearDebounce();
        setPaletteState(
          enterPaletteStage(nextStage, currentOption ? `${STAGE_ENTRY_ID_PREFIX}${currentOption.id}` : null)
        );
        focusInput();
        return;
      }

      if (action.keepOpen) {
        void action.run();
        afterKeepOpen();
        return;
      }

      onClose();
      void action.run();
    },
    [clearDebounce, focusInput, onClose, setPaletteState]
  );

  const runRow = useCallback(
    (row: NavigablePaletteRow) => {
      if (row.kind === 'scope') {
        enterScope(row.providerKey);
        return;
      }

      if (row.kind === 'retry') {
        row.retry();
        focusInput();
        return;
      }

      if (row.entry.disabled) {
        return;
      }

      // A kept-open action returns to the results, whose rows show what it changed.
      if (actionTarget) {
        runAction(actionTarget, row.entry, popOverlay);
        return;
      }

      runAction(row.entry, row.entry, focusInput);
    },
    [actionTarget, enterScope, focusInput, popOverlay, runAction]
  );

  const openRowActions = useCallback(
    (rowId: string): boolean => {
      const row = navigableRows.find((candidate) => candidate.row.id === rowId)?.row;

      if (row?.kind !== 'entry' || !hasPaletteActions(row.entry)) {
        return false;
      }

      openActions(row.entry, row.id);
      return true;
    },
    [navigableRows, openActions]
  );

  /** Enter or a click on a row runs its primary action, whatever modifiers are held. */
  const onSelectRow = useCallback(
    (rowId: string) => {
      const row = navigableRows.find((candidate) => candidate.row.id === rowId)?.row;

      if (row) {
        runRow(row);
      }
    },
    [navigableRows, runRow]
  );

  const onRowActive = useCallback(
    (rowId: string) => {
      if (rowId === effectiveActive?.row.id) {
        return;
      }

      const row = rows.find((candidate) => candidate.id === rowId);
      setPaletteState((current) => changePaletteSelection(current, rowId));
      previewRow(row);
    },
    [effectiveActive, previewRow, rows, setPaletteState]
  );

  const jumpActive = useCallback(
    (offset: number) => {
      const position = effectiveActive
        ? navigableRows.findIndex((candidate) => candidate.row.id === effectiveActive.row.id)
        : -1;
      const next = navigableRows[Math.min(Math.max(position + offset, 0), navigableRows.length - 1)];

      if (next) {
        onRowActive(next.row.id);
      }
    },
    [effectiveActive, navigableRows, onRowActive]
  );

  const isOverlayOpen = Boolean(stage || scopeProviderKey || actionTarget);

  const onEscape = useCallback(() => {
    if (isOverlayOpen) {
      popOverlay();
      return;
    }

    onClose();
  }, [isOverlayOpen, onClose, popOverlay]);

  const onContentKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.key !== 'Escape') {
        return;
      }
      // An Escape that cancels IME composition stays inside the palette but neither pops nor closes it.
      event.stopPropagation();
      if (!isCompositionKey(event)) {
        event.preventDefault();
        onEscape();
      }
    },
    [onEscape]
  );

  /**
   * Keys the combobox does not own; it handles arrows, plain Enter and pointer highlight. It runs after this handler
   * and skips prevented events, so Home/End, with Alt too, are prevented here and move the caret by hand: the combobox
   * would move the highlight instead. It leaves Ctrl, ⌘ and Shift with Home/End to the input. Mod+Enter is the
   * keyboard's shortcut to a result's first action; a modified click stays primary. Tab opens a result's action list
   * and enters a scope; elsewhere, and with any modifier, it moves focus as usual.
   */
  const onSearchKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (isCompositionKey(event)) {
        return;
      }

      const firstAction = activeRow?.kind === 'entry' ? activeRow.entry.actions?.[0] : undefined;

      if (event.key === 'Enter' && (event.metaKey || event.ctrlKey) && activeRow?.kind === 'entry' && firstAction) {
        event.preventDefault();
        runAction(activeRow.entry, firstAction, focusInput);
      } else if (event.key === 'PageDown' || event.key === 'PageUp') {
        event.preventDefault();
        jumpActive(event.key === 'PageDown' ? PAGE_JUMP_ROWS : -PAGE_JUMP_ROWS);
      } else if ((event.key === 'Home' || event.key === 'End') && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
        event.preventDefault();
        moveCaretToEdge(event.currentTarget, event.key);
      } else if (event.key === 'Tab' && !hasModifier(event) && activeRow?.kind === 'scope') {
        event.preventDefault();
        enterScope(activeRow.providerKey);
      } else if (
        event.key === 'Tab' &&
        !hasModifier(event) &&
        activeRow?.kind === 'entry' &&
        hasPaletteActions(activeRow.entry)
      ) {
        event.preventDefault();
        openActions(activeRow.entry, activeRow.id);
      } else if (event.key === 'Backspace' && query.length === 0 && isOverlayOpen) {
        event.preventDefault();
        popOverlay();
      }
    },
    [activeRow, enterScope, focusInput, isOverlayOpen, jumpActive, openActions, popOverlay, query.length, runAction]
  );

  return {
    activeRow,
    activeRowId: effectiveActive?.row.id ?? null,
    collection,
    onContentKeyDown,
    onRowActive,
    onSearchKeyDown,
    onSelectRow,
    openRowActions,
    secondaryHint: activeRow?.kind === 'entry' ? activeRow.entry.actions?.[0]?.label : undefined,
  };
};
