import type { LucideIcon } from 'lucide-react';
import type { FocusEvent, FormEvent, KeyboardEvent, MouseEvent, PointerEvent, ReactNode } from 'react';

import { Checkbox, chakra, HStack, Icon, Menu, Portal, Stack, useSlotRecipe } from '@chakra-ui/react';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { useMountEffect } from '@platform/react/useMountEffect';
import { type AccountScope, captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { Button, IconButton, INSET_BUTTON_PROPS } from '@platform/ui/Button';
import { MenuActionItem, MenuContent, useContextMenu } from '@platform/ui/Menu';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { ACTION_TOAST_DURATION_MS } from '@platform/ui/toaster';
import { listItemSlotRecipe } from '@theme/recipes';
import { CheckIcon, PencilIcon, Trash2Icon, XIcon } from 'lucide-react';
import { useCallback, useId, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

export type ListDensity = 'compact' | 'regular' | 'comfortable' | 'snug';

export interface ListContextMenuAnchor {
  x: number;
  y: number;
  /** Resolved late because virtualization or the action can unmount the row; suits a Dialog's `finalFocusEl`. */
  focusTarget: () => HTMLElement | null;
  restoreFocus: () => void;
}

/** A row action beyond Edit and Delete; it is always in the row's menu. */
export interface ListItemAction {
  value: string;
  /** Menu item text and tooltip; the button's accessible name adds the row title. */
  label: string;
  icon: LucideIcon;
  disabled?: boolean;
  /** Also a hover-revealed button beside Edit and Delete. */
  inRow?: boolean;
  onSelect: () => void;
}

export interface ListItemProps {
  title: string;
  /** While set, the primary area is no button and the row opens no context menu; the caller ends the edit. */
  titleEditor?: ReactNode;
  /** Identifiers keep their tail visible; prose keeps its start. */
  titleTruncate?: 'middle' | 'end';
  /** Media or icon before the text; size it for the density (36px at comfortable and snug). */
  leading?: ReactNode;
  badges?: ReactNode;
  description?: ReactNode;
  /** A short value on the right (a ratio, a count), muted and monospaced. */
  meta?: string;
  trailing?: ReactNode;
  actions?: ReactNode;
  /** Sits outside the primary button, so it may hold controls; its own context menu takes precedence. */
  detail?: ReactNode;
  density?: ListDensity;
  isActive?: boolean;
  isChecked?: boolean;
  /** Shown but inert while its page is being replaced; focus is kept so paging does not lose it. */
  isBusy?: boolean;
  /** Only the primary button stays focusable, so arrows reach it and the reason is read; all else is off. */
  isDisabled?: boolean;
  isExpanded?: boolean;
  isMenuOpen?: boolean;
  checkLabel?: string;
  itemKey?: string;
  id?: string;
  /** Named only while expanded: a modal's focus trap admits portalled content only an expanded control names. */
  controls?: string;
  /** `presentation` when a caller's own list item wraps this row together with content that belongs to it. */
  role?: 'listitem' | 'presentation';
  tabIndex?: number;
  positionInSet?: number;
  setSize?: number;
  onPress?: (event: MouseEvent<HTMLButtonElement>) => void;
  pressLabel?: string;
  onIntent?: () => void;
  onCheckedChange?: (checked: boolean) => void;
  /** Without onPress, activation also opens it, except from a mouse click (right-click is that path). */
  onContextMenu?: (anchor: ListContextMenuAnchor) => void;
  /**
   * Edit, Delete and extra actions show as buttons revealed on hover, focus within, an open menu, or touch, and in a
   * right-click menu unless `onContextMenu` is set. F2 edits and Delete or Backspace deletes from the focused row.
   */
  onEdit?: () => void;
  /** Receives the row, from which a pending delete finds the list to move focus in. */
  onDelete?: (row: HTMLElement | null) => void;
  extraActions?: readonly ListItemAction[];
  /** A check beside the trailing meta while active, for rows that pick the current item. */
  marksActive?: boolean;
}

const PRIMARY_SELECTOR = '[data-list-primary]';
const TRUNCATE_CSS = { display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' } as const;

const PRIMARY_IN_ROW = (key: string) => `[data-list-row="${CSS.escape(key)}"] ${PRIMARY_SELECTOR}`;

/** Focuses the primary control (a row's button, an Undo row's Undo) of the row keyed `key` inside `scope`. */
export const focusListRow = (scope: ParentNode | null | undefined, key: string): boolean => {
  const target = scope?.querySelector<HTMLElement>(PRIMARY_IN_ROW(key));

  target?.focus();
  return target !== null && target !== undefined;
};

// Inset icon buttons are 24px, 2px apart; the slot ends 4px in from the row, the primary's meta 8px in.
const INSET_BUTTON_PX = 24;
const ACTION_GAP_PX = 2;
const ACTIONS_END_PX = 4;
const PRIMARY_END_PX = 8;
const REVEALED = '&:is(:hover, :focus-within, [data-menu-open])';
/** Revealed actions sit over the trailing meta, which keeps their width, so neither the title nor the meta moves. */
const REVEAL_CSS = {
  '& [data-list-reveal]': {
    bottom: 0,
    insetInlineEnd: 0,
    opacity: 0,
    position: 'absolute',
    top: 0,
    transitionDuration: 'fast',
    transitionProperty: 'opacity',
  },
  [`${REVEALED} [data-list-reveal]`]: { opacity: 1 },
  [`${REVEALED} [data-list-meta]`]: { visibility: 'hidden' },
  '@media (hover: none)': {
    '& [data-list-reveal]': { opacity: 1 },
    '& [data-list-meta]': { visibility: 'hidden' },
  },
} as const;
const META_CSS = { justifyContent: 'flex-end' } as const;
const META_TEXT_CSS = { fontFamily: 'mono', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' } as const;
const DELETE_BUTTON_CSS = [INSET_BUTTON_PROPS.css, { _hover: { color: 'fg.error' } }];

const isEditKey = (event: KeyboardEvent<HTMLElement>) => event.key === 'F2';
const isDeleteKey = (event: KeyboardEvent<HTMLElement>) => event.key === 'Delete' || event.key === 'Backspace';

/** Checkbox and actions are siblings of the primary button, so nothing nests an interactive control. */
export const ListItem = (props: ListItemProps) =>
  !props.onContextMenu && (props.onEdit || props.onDelete || props.extraActions?.length) ? (
    <ListItemWithMenu {...props} />
  ) : (
    <ListItemRow {...props} />
  );

/** The row's own right-click menu offers what its revealed buttons do. */
const ListItemWithMenu = (props: ListItemProps) => {
  const { t } = useTranslation();
  const { extraActions, isDisabled, onDelete, onEdit } = props;
  const menu = useContextMenu();
  // Kept through the exit animation: the anchor clears the moment the menu closes.
  const { release, value: shownAnchor } = useExitRetainedValue(menu.anchor);
  // Edit and Delete place focus themselves (an editor, an Undo row); closing must not pull it back to the row.
  const focusClaimed = useRef(false);
  const { open: openMenu, close: closeMenu, onRequestDismiss } = menu;
  const open = useCallback(
    (anchor: ListContextMenuAnchor) => {
      focusClaimed.current = false;
      openMenu({
        ...anchor,
        restoreFocus: () => {
          if (!focusClaimed.current) {
            anchor.restoreFocus();
          }
        },
      });
    },
    [openMenu]
  );
  const handleOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open) {
        closeMenu();
      }
    },
    [closeMenu]
  );
  const positioning = useMemo(
    () => ({
      getAnchorRect: () => (shownAnchor ? { height: 1, width: 1, x: shownAnchor.x, y: shownAnchor.y } : null),
      placement: 'bottom-start' as const,
    }),
    [shownAnchor]
  );
  const handleEdit = useCallback(() => {
    focusClaimed.current = true;
    onEdit?.();
  }, [onEdit]);
  const handleDelete = useCallback(() => {
    focusClaimed.current = true;
    onDelete?.(shownAnchor?.focusTarget?.()?.closest<HTMLElement>('[data-list-row]') ?? null);
  }, [onDelete, shownAnchor]);

  return (
    <>
      <ListItemRow {...props} isMenuOpen={menu.anchor !== null} onContextMenu={isDisabled ? undefined : open} />
      {/* Mounted only from open to the end of its exit, so a long list holds no menu per row. */}
      {shownAnchor ? (
        <Menu.Root
          lazyMount
          open={menu.anchor !== null}
          positioning={positioning}
          unmountOnExit
          onExitComplete={release}
          onOpenChange={handleOpenChange}
          onRequestDismiss={onRequestDismiss}
        >
          <Portal>
            <Menu.Positioner>
              <MenuContent minW="10rem">
                {onEdit ? (
                  <MenuActionItem icon={PencilIcon} label={t('common.edit')} value="edit" onSelect={handleEdit} />
                ) : null}
                {extraActions?.map((action) => (
                  <MenuActionItem
                    key={action.value}
                    disabled={action.disabled}
                    icon={action.icon}
                    label={action.label}
                    value={action.value}
                    onSelect={action.onSelect}
                  />
                ))}
                {onDelete ? (
                  <>
                    {onEdit || extraActions?.length ? <Menu.Separator /> : null}
                    <MenuActionItem
                      icon={Trash2Icon}
                      label={t('common.delete')}
                      tone="danger"
                      value="delete"
                      onSelect={handleDelete}
                    />
                  </>
                ) : null}
              </MenuContent>
            </Menu.Positioner>
          </Portal>
        </Menu.Root>
      ) : null}
    </>
  );
};

const ListItemRow = ({
  actions,
  badges,
  checkLabel,
  controls,
  density = 'regular',
  description,
  detail,
  extraActions,
  id,
  isActive = false,
  isBusy = false,
  isChecked = false,
  isDisabled = false,
  isExpanded,
  isMenuOpen = false,
  itemKey,
  leading,
  marksActive = false,
  meta,
  positionInSet,
  role = 'listitem',
  setSize,
  tabIndex = 0,
  title,
  titleEditor,
  titleTruncate = 'middle',
  trailing,
  onCheckedChange,
  onContextMenu,
  onDelete,
  onEdit,
  onIntent,
  onPress,
  pressLabel,
}: ListItemProps) => {
  // Own ids, so a row inside a form Field never points the checkbox's label at the Field's input.
  const checkInputId = useId();
  const checkIds = useMemo(() => ({ hiddenInput: checkInputId }), [checkInputId]);
  const { t } = useTranslation();
  const recipe = useSlotRecipe({ recipe: listItemSlotRecipe });
  const tone = isActive ? 'active' : isChecked ? 'selected' : 'none';
  const styles = useMemo(() => recipe({ active: tone, density }), [density, recipe, tone]);
  const rowActions = useMemo(() => extraActions?.filter((action) => action.inRow) ?? [], [extraActions]);
  const revealedCount = rowActions.length + (onEdit ? 1 : 0) + (onDelete ? 1 : 0);
  const reveals = revealedCount > 0;
  const isInteractive = onPress !== undefined || onContextMenu !== undefined || itemKey !== undefined || reveals;
  const isStatic = !isInteractive && (actions === undefined || actions === null);
  const rootRef = useRef<HTMLDivElement>(null);
  const isEditingTitle = titleEditor !== undefined && titleEditor !== null;
  const menu = isDisabled || isEditingTitle ? undefined : onContextMenu;
  const intent = isDisabled ? undefined : onIntent;
  const isPrimaryExpanded = menu && !onPress ? isMenuOpen : isExpanded;

  const openContextMenu = useCallback(
    (row: HTMLElement, point?: { x: number; y: number }) => {
      if (!onContextMenu) {
        return;
      }

      const viewport = row.closest<HTMLElement>('[data-list-viewport]');
      // A row replaced in place under the same key (an Undo row, say) is found in its list, virtualized or not.
      const list = viewport ?? row.closest<HTMLElement>('[role="list"]');
      const key = row.getAttribute('data-list-row');
      const rect = row.getBoundingClientRect();
      const focusTarget = (): HTMLElement | null => {
        if (row.isConnected) {
          return row.querySelector<HTMLElement>(PRIMARY_SELECTOR);
        }

        // A list that closed meanwhile has nothing to focus, so a Dialog's `finalFocusEl` falls back.
        const byKey = key === null || !list?.isConnected ? null : list.querySelector<HTMLElement>(PRIMARY_IN_ROW(key));

        return (
          byKey ??
          (viewport?.isConnected ? viewport.querySelector<HTMLElement>(`${PRIMARY_SELECTOR}[tabindex="0"]`) : null)
        );
      };

      onContextMenu({
        focusTarget,
        restoreFocus: () => focusTarget()?.focus(),
        x: point?.x ?? rect.left + 8,
        y: point?.y ?? rect.bottom,
      });
    },
    [onContextMenu]
  );
  const handleContextMenu = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      // A nested field's menu takes precedence. Keyboard-invoked menus can report (0,0).
      if (event.defaultPrevented) {
        return;
      }
      event.preventDefault();
      openContextMenu(
        event.currentTarget,
        event.clientX === 0 && event.clientY === 0 ? undefined : { x: event.clientX, y: event.clientY }
      );
    },
    [openContextMenu]
  );
  const handleCheckedChange = useCallback(
    (details: { checked: boolean | 'indeterminate' }) => onCheckedChange?.(details.checked === true),
    [onCheckedChange]
  );
  // Detect a mouse press positively: screen readers synthesize pointer-like clicks, and touch has no right-click.
  const pressPointerType = useRef<string | null>(null);
  const handlePointerDown = useCallback((event: PointerEvent<HTMLButtonElement>) => {
    pressPointerType.current = event.pointerType;
  }, []);
  const handlePress = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      // Firefox marks screen-reader activation as a virtual input source even when it fires pointer events for it.
      const isVirtualClick = (event.nativeEvent as { mozInputSource?: number }).mozInputSource === 0;
      const isMouseClick = pressPointerType.current === 'mouse' && event.detail > 0 && !isVirtualClick;
      pressPointerType.current = null;
      if (isBusy || isDisabled) {
        return;
      }
      if (onPress) {
        onPress(event);
      } else if (!isMouseClick && event.currentTarget.parentElement) {
        openContextMenu(event.currentTarget.parentElement);
      }
    },
    [isBusy, isDisabled, onPress, openContextMenu]
  );
  const descriptionCss = useMemo(
    () => (typeof description === 'string' ? [styles.description, TRUNCATE_CSS] : styles.description),
    [description, styles.description]
  );
  const trailingCss = useMemo(() => {
    const base = typeof trailing === 'string' ? [styles.trailing, TRUNCATE_CSS] : [styles.trailing];

    if (!reveals) {
      return base.length === 1 ? styles.trailing : base;
    }

    const actionsWidth = revealedCount * INSET_BUTTON_PX + (revealedCount - 1) * ACTION_GAP_PX + ACTIONS_END_PX;

    return [...base, META_CSS, { minW: `${actionsWidth - PRIMARY_END_PX}px` }];
  }, [revealedCount, reveals, styles.trailing, trailing]);
  const rootCss = useMemo(() => (reveals ? [styles.root, REVEAL_CSS] : styles.root), [reveals, styles.root]);
  const handleEdit = useCallback(() => onEdit?.(), [onEdit]);
  const handleDelete = useCallback(() => onDelete?.(rootRef.current), [onDelete]);
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      const fromPrimary = event.target instanceof HTMLElement && event.target.matches(PRIMARY_SELECTOR);

      if (!fromPrimary || isDisabled || isBusy || event.altKey || event.ctrlKey || event.metaKey) {
        return;
      }

      if (onEdit && isEditKey(event)) {
        onEdit();
      } else if (onDelete && isDeleteKey(event)) {
        // A held key repeats: only the first press deletes, so holding it cannot empty the list.
        if (!event.repeat) {
          onDelete(rootRef.current);
        }
      } else {
        return;
      }

      // The row's own keys, so window shortcuts (deleting a canvas or gallery selection) never act as well.
      event.preventDefault();
      event.stopPropagation();
    },
    [isBusy, isDisabled, onDelete, onEdit]
  );
  const showsTrailing =
    (trailing !== undefined && trailing !== null) || meta !== undefined || reveals || (marksActive && isActive);

  const content = (
    <>
      {leading}
      <chakra.span css={styles.body}>
        <chakra.span css={styles.titleLine}>
          {isEditingTitle ? (
            titleEditor
          ) : (
            <MiddleTruncate
              as="span"
              css={styles.title}
              tailGraphemes={titleTruncate === 'end' ? 0 : undefined}
              text={title}
            />
          )}
          {badges !== undefined && badges !== null ? <chakra.span css={styles.badges}>{badges}</chakra.span> : null}
        </chakra.span>
        {description !== undefined && description !== null ? (
          <chakra.span css={descriptionCss}>{description}</chakra.span>
        ) : null}
      </chakra.span>
      {showsTrailing ? (
        <chakra.span css={trailingCss} data-list-meta={reveals || undefined}>
          {meta === undefined ? null : <chakra.span css={META_TEXT_CSS}>{meta}</chakra.span>}
          {trailing}
          {marksActive && isActive ? <Icon as={CheckIcon} aria-hidden boxSize="3.5" color="accent.fg" /> : null}
        </chakra.span>
      ) : null}
    </>
  );

  return (
    <chakra.div
      ref={rootRef}
      aria-posinset={positionInSet}
      aria-setsize={setSize}
      css={rootCss}
      data-busy={isBusy || undefined}
      data-disabled={isDisabled || undefined}
      data-list-row={itemKey}
      data-list-surface=""
      data-menu-open={isMenuOpen || undefined}
      data-static={isStatic || undefined}
      role={role}
      onContextMenu={menu ? handleContextMenu : undefined}
      onKeyDown={reveals ? handleKeyDown : undefined}
    >
      {onCheckedChange ? (
        <chakra.div css={styles.check}>
          <Checkbox.Root
            aria-label={checkLabel ?? t('common.list.selectItem', { name: title })}
            checked={isChecked}
            ids={checkIds}
            colorPalette="accent"
            disabled={isBusy || isDisabled}
            size="sm"
            onCheckedChange={handleCheckedChange}
          >
            <Checkbox.HiddenInput />
            <Checkbox.Control />
          </Checkbox.Root>
        </chakra.div>
      ) : null}
      {isInteractive && !isEditingTitle ? (
        <chakra.button
          aria-controls={isPrimaryExpanded ? controls : undefined}
          aria-current={isActive || undefined}
          aria-disabled={isBusy || isDisabled || undefined}
          aria-expanded={isPrimaryExpanded}
          aria-haspopup={menu && !onPress ? 'menu' : undefined}
          aria-label={pressLabel}
          css={styles.primary}
          data-list-primary=""
          id={id}
          tabIndex={tabIndex}
          type="button"
          onClick={handlePress}
          onFocus={intent}
          onPointerDown={onPress ? undefined : handlePointerDown}
          onPointerEnter={intent}
        >
          {content}
        </chakra.button>
      ) : (
        // Static rows (nothing to press, no menu) and a row editing its title must not announce themselves as buttons.
        <chakra.div aria-current={isActive || undefined} css={styles.primary} data-list-primary="">
          {content}
        </chakra.div>
      )}
      {actions !== undefined && actions !== null ? (
        <chakra.div css={styles.actions} inert={isDisabled || undefined}>
          {actions}
        </chakra.div>
      ) : null}
      {reveals ? (
        <chakra.div css={styles.actions} data-list-reveal="" inert={isDisabled || isEditingTitle || undefined}>
          {rowActions.map((action) => (
            <IconButton
              key={action.value}
              {...INSET_BUTTON_PROPS}
              aria-label={`${action.label}: ${title}`}
              disabled={action.disabled}
              tooltip={action.label}
              variant="ghost"
              onClick={action.onSelect}
            >
              <action.icon />
            </IconButton>
          ))}
          {onEdit ? (
            <IconButton
              {...INSET_BUTTON_PROPS}
              aria-label={`${t('common.edit')}: ${title}`}
              tooltip={t('common.edit')}
              variant="ghost"
              onClick={handleEdit}
            >
              <PencilIcon />
            </IconButton>
          ) : null}
          {onDelete ? (
            <IconButton
              {...INSET_BUTTON_PROPS}
              aria-label={`${t('common.delete')}: ${title}`}
              css={DELETE_BUTTON_CSS}
              tooltip={t('common.delete')}
              variant="ghost"
              onClick={handleDelete}
            >
              <Trash2Icon />
            </IconButton>
          ) : null}
        </chakra.div>
      ) : null}
      {detail !== undefined && detail !== null ? (
        <chakra.div css={styles.detail} inert={isDisabled || undefined}>
          {detail}
        </chakra.div>
      ) : null}
    </chakra.div>
  );
};

export type PendingDeleteStatus = 'undoable' | 'committing';

export interface PendingDeleteHandlers<T> {
  /** Deletes for real. Runs in the account scope the delete started in, or not at all. */
  commit: (item: T) => Promise<unknown> | void;
  /**
   * A failed commit; the item is back in view. Not called once the delete's account scope has ended. Omit only for a
   * commit that cannot fail.
   */
  onError?: (error: unknown, item: T) => void;
}

/** Pending deletes live in memory: a reload or a closed tab inside the Undo window drops them, and the item stays. */
export interface PendingDeleteOptions<T> {
  getKey: (item: T) => string;
  durationMs?: number;
}

/**
 * Deletes that wait out an Undo window, owned by a component that outlives the list (the popover's trigger, say): the
 * window runs, and commits, whether the list is open or not, and a list reopened inside it shows the Undo row again.
 */
export interface PendingDeleteController<T> {
  subscribe: (listener: () => void) => () => void;
  getSnapshot: () => ReadonlyMap<string, PendingDeleteStatus>;
  /** Starts the item's window and returns its key; a key already pending keeps its own. */
  remove: (item: T, handlers: PendingDeleteHandlers<T>, list: HTMLElement | null) => string;
  undo: (key: string) => void;
  /** Pauses the window while its Undo row has hover or focus; release resumes it with the time that was left. */
  hold: (key: string, held: boolean, row: HTMLElement | null) => void;
  /** Ends every window now. */
  flush: () => void;
}

interface PendingDelete<T> {
  item: T;
  handlers: PendingDeleteHandlers<T>;
  scope: AccountScope;
  /** The list showing the row last, where focus stays if the row leaves while focused. */
  list: HTMLElement | null;
  timer: ReturnType<typeof setTimeout> | null;
  deadline: number;
  remainingMs: number;
  isHeld: boolean;
  isCommitting: boolean;
}

const ROW_IN_LIST = (key: string) => `[data-list-row="${CSS.escape(key)}"]`;
const FOCUSABLE = 'button:not(:disabled), input:not(:disabled), [tabindex="0"]';

/** Focus for a row leaving the list: a neighbour's primary control, else the first control of the list's popover. */
const findFocusAfterRow = (list: HTMLElement, key: string): (() => HTMLElement | null) => {
  const rows = [...list.querySelectorAll<HTMLElement>('[data-list-row]')];
  const index = rows.findIndex((row) => row.getAttribute('data-list-row') === key);
  const neighbour = (rows[index + 1] ?? rows[index - 1])?.querySelector<HTMLElement>(PRIMARY_SELECTOR) ?? null;
  const surface = list.closest<HTMLElement>('[role="dialog"]') ?? list.parentElement;

  return () =>
    neighbour?.isConnected ? neighbour : (surface?.querySelector<HTMLElement>(FOCUSABLE) ?? surface ?? null);
};

const createPendingDeletes = <T,>({
  durationMs = ACTION_TOAST_DURATION_MS,
  getKey,
}: PendingDeleteOptions<T>): PendingDeleteController<T> => {
  const entries = new Map<string, PendingDelete<T>>();
  const listeners = new Set<() => void>();
  let snapshot: ReadonlyMap<string, PendingDeleteStatus> = new Map();

  const emit = () => {
    snapshot = new Map([...entries].map(([key, entry]) => [key, entry.isCommitting ? 'committing' : 'undoable']));
    for (const listener of listeners) {
      listener();
    }
  };

  const settle = (key: string, entry: PendingDelete<T>, failure?: { error: unknown }) => {
    const { list } = entry;
    const row = list?.isConnected ? list.querySelector(ROW_IN_LIST(key)) : null;
    const focusAfter = list && row?.contains(document.activeElement) ? findFocusAfterRow(list, key) : null;

    entries.delete(key);

    if (focusAfter && list) {
      // A failed delete puts the item back under its key; a done one leaves, and focus must not fall to the page.
      flushSync(emit);

      if (!focusListRow(list, key)) {
        focusAfter()?.focus();
      }
    } else {
      emit();
    }

    if (failure && isAccountScopeCurrent(entry.scope)) {
      entry.handlers.onError?.(failure.error, entry.item);
    }
  };

  const run = (key: string) => {
    const entry = entries.get(key);

    if (!entry || entry.isCommitting) {
      return;
    }

    if (entry.timer !== null) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }

    if (!isAccountScopeCurrent(entry.scope)) {
      entries.delete(key);
      emit();
      return;
    }

    entry.isCommitting = true;
    emit();

    let result: Promise<unknown> | void;

    try {
      result = entry.handlers.commit(entry.item);
    } catch (error) {
      result = Promise.reject(error);
    }

    void Promise.resolve(result).then(
      () => settle(key, entry),
      (error: unknown) => settle(key, entry, { error })
    );
  };

  const start = (key: string, entry: PendingDelete<T>) => {
    entry.deadline = Date.now() + entry.remainingMs;
    entry.timer = setTimeout(() => run(key), entry.remainingMs);
  };

  return {
    flush: () => {
      for (const key of entries.keys()) {
        run(key);
      }
    },
    getSnapshot: () => snapshot,
    hold: (key, held, row) => {
      const entry = entries.get(key);

      if (!entry || entry.isCommitting) {
        return;
      }

      entry.list = row?.closest<HTMLElement>('[role="list"]') ?? entry.list;

      if (held && !entry.isHeld) {
        entry.isHeld = true;
        entry.remainingMs = Math.max(0, entry.deadline - Date.now());

        if (entry.timer !== null) {
          clearTimeout(entry.timer);
          entry.timer = null;
        }
      } else if (!held && entry.isHeld) {
        entry.isHeld = false;
        start(key, entry);
      }
    },
    remove: (item, handlers, list) => {
      const key = getKey(item);

      if (!entries.has(key)) {
        const entry: PendingDelete<T> = {
          deadline: 0,
          handlers,
          isCommitting: false,
          isHeld: false,
          item,
          list,
          remainingMs: durationMs,
          scope: captureAccountScope(),
          timer: null,
        };

        entries.set(key, entry);
        start(key, entry);
        emit();
      }

      return key;
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    undo: (key) => {
      const entry = entries.get(key);

      if (!entry || entry.isCommitting) {
        return;
      }

      if (entry.timer !== null) {
        clearTimeout(entry.timer);
      }

      entries.delete(key);
      emit();
    },
  };
};

/**
 * Pending deletes owned by the calling component; unmounting it ends every window at once. So does hiding it in an
 * `Activity` (a docked panel's other tab, a shaded floating window), which runs the same cleanup.
 */
export const usePendingDeleteController = <T,>(options: PendingDeleteOptions<T>): PendingDeleteController<T> => {
  const [controller] = useState(() => createPendingDeletes(options));

  useMountEffect(() => controller.flush);

  return controller;
};

/** What an Undo row needs of its list's pending deletes. */
export interface PendingDeleteRows {
  /** `undoable` rows render `ListItemUndo` in the item's place; `committing` ones show its Undo disabled. */
  status: (key: string) => PendingDeleteStatus | null;
  /** Puts the item back and focuses it again. */
  undo: (key: string, row: HTMLElement | null) => void;
  hold: (key: string, held: boolean, row: HTMLElement | null) => void;
}

export interface PendingDeletes<T> extends PendingDeleteRows {
  /** Hides the item now and moves focus from `row` to its Undo. */
  remove: (item: T, row: HTMLElement | null) => void;
}

/** A list's view of `controller`; `handlers` are taken at each delete, so they may close over the list's render. */
export const usePendingDeletes = <T,>(
  controller: PendingDeleteController<T>,
  { commit, onError }: PendingDeleteHandlers<T>
): PendingDeletes<T> => {
  const statuses = useSyncExternalStore(controller.subscribe, controller.getSnapshot);
  const remove = useCallback(
    (item: T, row: HTMLElement | null) => {
      const list = row?.closest<HTMLElement>('[role="list"]') ?? null;
      let key = '';

      flushSync(() => {
        key = controller.remove(item, { commit, onError }, list);
      });
      focusListRow(list, key);
    },
    [commit, controller, onError]
  );
  const undo = useCallback(
    (key: string, row: HTMLElement | null) => {
      const list = row?.closest<HTMLElement>('[role="list"]') ?? null;

      flushSync(() => controller.undo(key));
      focusListRow(list, key);
    },
    [controller]
  );
  const status = useCallback((key: string) => statuses.get(key) ?? null, [statuses]);

  return useMemo(() => ({ hold: controller.hold, remove, status, undo }), [controller.hold, remove, status, undo]);
};

export interface ListItemUndoProps {
  /** The deleted item's title, struck through. */
  title: string;
  /** The row's own leading media, dimmed, so the title stays on the rows' column. */
  leading?: ReactNode;
  /** Keeps a checkbox column's width, for lists whose rows can be checked. */
  reservesCheck?: boolean;
  itemKey: string;
  deletes: PendingDeleteRows;
  density?: ListDensity;
  tabIndex?: number;
  positionInSet?: number;
  setSize?: number;
}

const UNDO_TITLE_CSS = { color: 'fg.subtle', fontWeight: '400', textDecoration: 'line-through' } as const;
const UNDO_LEADING_CSS = { display: 'contents', '& > *': { opacity: 0.5 } } as const;
// The row draws the focus ring, as it does for a row's own button.
const UNDO_BUTTON_CSS = { _focusVisible: { outline: 'none' } } as const;

/**
 * Takes a deleted row's place, under its key, until the delete commits; its Undo is the row's primary control. Hover or
 * focus holds the Undo window open, as on a toast.
 */
export const ListItemUndo = ({
  deletes,
  density = 'regular',
  itemKey,
  leading,
  positionInSet,
  reservesCheck = false,
  setSize,
  tabIndex = 0,
  title,
}: ListItemUndoProps) => {
  const { t } = useTranslation();
  const recipe = useSlotRecipe({ recipe: listItemSlotRecipe });
  const styles = useMemo(() => recipe({ active: 'none', density }), [density, recipe]);
  // One flat object: MiddleTruncate nests its own array around a long title's css, which would drop an array here.
  const titleCss = useMemo(() => ({ ...styles.title, ...UNDO_TITLE_CSS }), [styles.title]);
  const rootRef = useRef<HTMLDivElement>(null);
  const holds = useRef({ focus: false, hover: false });
  const isCommitting = deletes.status(itemKey) === 'committing';
  const { hold, undo } = deletes;

  const setHold = useCallback(
    (reason: 'focus' | 'hover', value: boolean) => {
      const wasHeld = holds.current.focus || holds.current.hover;

      holds.current[reason] = value;

      if (wasHeld !== (holds.current.focus || holds.current.hover)) {
        hold(itemKey, !wasHeld, rootRef.current);
      }
    },
    [hold, itemKey]
  );
  // A row leaving under the pointer or with focus (the list closing) lets its window run on.
  useMountEffect(() => () => {
    if (holds.current.focus || holds.current.hover) {
      hold(itemKey, false, null);
    }
  });
  const handleFocus = useCallback(() => setHold('focus', true), [setHold]);
  const handleBlur = useCallback(
    (event: FocusEvent<HTMLDivElement>) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
        setHold('focus', false);
      }
    },
    [setHold]
  );
  const handlePointerEnter = useCallback(() => setHold('hover', true), [setHold]);
  const handlePointerLeave = useCallback(() => setHold('hover', false), [setHold]);
  const handleUndo = useCallback(() => {
    if (!isCommitting) {
      undo(itemKey, rootRef.current);
    }
  }, [isCommitting, itemKey, undo]);

  return (
    <chakra.div
      ref={rootRef}
      aria-posinset={positionInSet}
      aria-setsize={setSize}
      css={styles.root}
      data-list-row={itemKey}
      data-list-surface=""
      data-static=""
      role="listitem"
      onBlur={handleBlur}
      onFocus={handleFocus}
      onPointerEnter={handlePointerEnter}
      onPointerLeave={handlePointerLeave}
    >
      {reservesCheck ? (
        // An unseen control of the checkbox's own size, so the title keeps the checkable rows' column.
        <chakra.div aria-hidden css={styles.check} inert visibility="hidden">
          <Checkbox.Root size="sm">
            <Checkbox.Control />
          </Checkbox.Root>
        </chakra.div>
      ) : null}
      <chakra.span css={styles.primary}>
        {leading === undefined || leading === null ? null : (
          <chakra.span aria-hidden css={UNDO_LEADING_CSS}>
            {leading}
          </chakra.span>
        )}
        <chakra.span css={styles.body}>
          <MiddleTruncate as="span" css={titleCss} text={title} />
        </chakra.span>
      </chakra.span>
      <chakra.div css={styles.actions}>
        <Button
          aria-disabled={isCommitting || undefined}
          aria-label={t('common.list.undoDelete', { name: title })}
          css={UNDO_BUTTON_CSS}
          data-list-primary=""
          size="sm"
          tabIndex={tabIndex}
          variant="ghost"
          onClick={handleUndo}
        >
          {t('common.undo')}
        </Button>
      </chakra.div>
    </chakra.div>
  );
};

export interface ListItemEditFormProps {
  /** The form's accessible name, e.g. "Edit ratio". */
  label: string;
  children: ReactNode;
  submitLabel?: string;
  isSubmitDisabled?: boolean;
  /**
   * `inline` puts the fields, Cancel (an icon button) and Save on one line at a compact row's height (give inputs the
   * `sm` size), for an item that is little more than a name; `below` then holds a second line of options. `stacked`
   * gives each field its own line.
   */
  layout?: 'stacked' | 'inline';
  below?: ReactNode;
  onCancel: () => void;
  /** Default and propagation are already stopped; validate and save, or leave the form open. */
  onSubmit: (form: HTMLFormElement) => void;
}

/**
 * An item edited in place of its row: Enter saves, Escape cancels. The caller swaps it for the row and puts focus back
 * on the row (`focusListRow`) once it closes.
 */
export const ListItemEditForm = ({
  below,
  children,
  isSubmitDisabled = false,
  label,
  layout = 'stacked',
  submitLabel,
  onCancel,
  onSubmit,
}: ListItemEditFormProps) => {
  const { t } = useTranslation();
  const formRef = useRef<HTMLFormElement>(null);

  // Overlays dismiss on Escape from a document capture listener; handling it first keeps them open. Cancel's own
  // handler is always the current one.
  useMountEffect(() => {
    const claimEscape = (event: globalThis.KeyboardEvent) => {
      const form = formRef.current;

      if (event.key === 'Escape' && !event.isComposing && form?.contains(event.target as Node)) {
        event.preventDefault();
        form.querySelector<HTMLButtonElement>('[data-list-edit-cancel]')?.click();
      }
    };

    window.addEventListener('keydown', claimEscape, { capture: true });
    return () => window.removeEventListener('keydown', claimEscape, { capture: true });
  });

  const handleSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      // A portalled form would otherwise submit forms around its trigger in the React tree.
      event.stopPropagation();
      onSubmit(event.currentTarget);
    },
    [onSubmit]
  );
  const save = (
    <Button disabled={isSubmitDisabled} size="sm" type="submit">
      {submitLabel ?? t('common.save')}
    </Button>
  );

  return (
    <chakra.div role="listitem">
      {layout === 'inline' ? (
        <Stack asChild gap="1" px="1" py="0.5">
          <form ref={formRef} aria-label={label} noValidate onSubmit={handleSubmit}>
            <HStack gap="1">
              {children}
              <IconButton
                {...INSET_BUTTON_PROPS}
                aria-label={t('common.cancel')}
                data-list-edit-cancel=""
                tooltip={t('common.cancel')}
                type="button"
                variant="ghost"
                onClick={onCancel}
              >
                <XIcon />
              </IconButton>
              {save}
            </HStack>
            {below}
          </form>
        </Stack>
      ) : (
        <Stack asChild gap="2" px="2" py="1.5">
          <form ref={formRef} aria-label={label} noValidate onSubmit={handleSubmit}>
            {children}
            {below}
            <HStack gap="1.5" justifyContent="end">
              <Button data-list-edit-cancel="" size="sm" type="button" variant="ghost" onClick={onCancel}>
                {t('common.cancel')}
              </Button>
              {save}
            </HStack>
          </form>
        </Stack>
      )}
    </chakra.div>
  );
};
