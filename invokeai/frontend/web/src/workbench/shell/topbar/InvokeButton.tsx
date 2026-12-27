import type { FocusEvent, KeyboardEvent, MouseEvent } from 'react';

import {
  Box,
  Center,
  Grid,
  HStack,
  Icon,
  Kbd,
  Popover,
  Portal,
  ProgressCircle,
  Span,
  Spinner,
  Status,
} from '@chakra-ui/react';
import { getDeterminateProgressFraction } from '@features/queue/contracts';
import { useModifierHeld } from '@platform/react/useModifierHeld';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button, useUnavailableControl } from '@platform/ui/Button';
import { PopoverContent } from '@platform/ui/Popover';
import { useShortcutBinding } from '@workbench/hotkeys/useShortcutBinding';
import { isRoutingLocked, ROUTE_LABEL_KEYS } from '@workbench/invocation';
import { useActiveQueueProgress } from '@workbench/queue-integration/useActiveQueueProgress';
import { useNotify } from '@workbench/useNotify';
import { CircleAlertIcon, ListStartIcon, PlayIcon } from 'lucide-react';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type * as InvokePopoverBodyModule from './InvokePopoverBody';
import type { InvocationState } from './useInvocationState';

import { getInvokeIconMode } from './invokeButtonModel';
import { HIDE_BELOW_HINT_WIDTH } from './topbarBreakpoints';
import { TopbarShortcutKeys } from './TopbarShortcutKeys';

type InvokePopoverBodyComponent = typeof InvokePopoverBodyModule.InvokePopoverBody;

// The card and its issue fixes (which reach Generate, workflow and model owners) stay off editor boot.
let loadedPopoverBody: InvokePopoverBodyComponent | null = null;
let popoverBodyModule: Promise<InvokePopoverBodyComponent> | null = null;

/** A failed load is forgotten, so the next hover or click tries again. */
const loadPopoverBody = (): Promise<InvokePopoverBodyComponent> =>
  (popoverBodyModule ??= import('./InvokePopoverBody').then(
    (module) => (loadedPopoverBody = module.InvokePopoverBody),
    (error: unknown) => {
      popoverBodyModule = null;
      throw error;
    }
  ));

/** Invoke overlaps the iterations field's frame; doubled specificity beats the Group's `!important` reset. */
const INVOKE_BUTTON_CSS = { '&&': { borderRadius: 'sm !important' } } as const;
/** The hint inherits the button's text color; its frame is that color, faded. */
const SHORTCUT_BORDER = 'color-mix(in oklab, currentColor 40%, transparent)';
const STACKED_CSS = { '& > *': { gridArea: '1 / 1' } } as const;
/** The button is sized for this many issues; a larger count gets smaller text instead of a wider button. */
const RESERVED_ISSUE_COUNT = 99;
const POPOVER_POSITIONING = { placement: 'bottom-end', gutter: 6 } as const;
/** Frames a click waits for the list to mount before moving focus into it. */
const FOCUS_WAIT_FRAMES = 10;
/** Hover previews the issues after a beat, and forgives a short trip from the button to the card. */
const PREVIEW_OPEN_DELAY_MS = 250;
export const PREVIEW_CLOSE_DELAY_MS = 200;

/** `preview` follows hover and keyboard focus and leaves focus where it is; `pinned` stays until dismissed. */
type IssuesPopoverMode = 'closed' | 'pinned' | 'preview';
/** An open waiting on the card's chunk. Compared by identity: a later request, even of the same mode, replaces it. */
interface PendingOpen {
  mode: Exclude<IssuesPopoverMode, 'closed'>;
}

/** Keep Invoke geometry and availability stable while work runs. */
export const InvokeButton = ({
  isRouteFixed = false,
  size = 'lg',
  state,
  onJump,
}: {
  /** The route is the host's to fix (a graph preview's source): the card shows it, with no source, destination or lock to change. */
  isRouteFixed?: boolean;
  /** The control height: the top bar's own, or the host's (a dialog footer's buttons). */
  size?: 'lg' | 'md';
  state: InvocationState;
  /** Hears an issue's action leading elsewhere, after the card has closed (a host dialog closes too). */
  onJump?: () => void;
}) => {
  const { t } = useTranslation();
  const notify = useNotify();
  const { invoke, isPreparing, isValid, issues } = state;
  // App shortcuts do nothing while a modal is open, and they run the active route: a host's copy advertises none.
  const appShortcut = useShortcutBinding('app.invoke');
  const appFrontShortcut = useShortcutBinding('app.invokeFront');
  const shortcutBinding = isRouteFixed ? null : appShortcut;
  const frontBinding = isRouteFixed ? null : appFrontShortcut;
  const shortcutParts = shortcutBinding?.parts ?? null;
  // Shift+click queues at the front: holding it over a ready button says so before the click.
  const isShiftHeld = useModifierHeld('Shift');
  // ArrowDown is the keyboard's way into the card while activation queues.
  const ariaKeyShortcuts = [shortcutBinding?.aria, frontBinding?.aria, 'ArrowDown']
    .filter((value) => value !== undefined)
    .join(' ');
  const contentId = useId();
  const routeDescriptionId = useId();
  const titleId = useId();
  const buttonRef = useRef<HTMLButtonElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const timers = useRef<{ close?: number; open?: number }>({});
  const [mode, setMode] = useState<IssuesPopoverMode>('closed');
  // State, not the module variable, so the render that opens the card sees the body.
  const [PopoverBody, setPopoverBody] = useState<InvokePopoverBodyComponent | null>(() => loadedPopoverBody);
  // The open waiting on the body's chunk; any later open or close supersedes it.
  const pendingOpen = useRef<PendingOpen | null>(null);
  const [isOpenPending, setIsOpenPending] = useState(false);

  const { progress: runningProgress, summary } = useActiveQueueProgress();
  const hasOpenWork = summary.total > 0;

  const [isHovered, setIsHovered] = useState(false);
  const [isFocused, setIsFocused] = useState(false);
  const canInvoke = isValid && !isPreparing;
  const isLocked = !isRouteFixed && isRoutingLocked(state.invocation);
  // Blocked by issues: the count replaces the shortcut, and activation opens the issue list.
  const showsIssues = !isValid && !isPreparing && issues.length > 0;

  const setPendingOpen = useCallback((pending: PendingOpen | null) => {
    pendingOpen.current = pending;
    setIsOpenPending(pending !== null);
  }, []);
  const cancelPendingPin = useCallback(() => {
    if (pendingOpen.current?.mode === 'pinned') {
      setPendingOpen(null);
    }
  }, [setPendingOpen]);
  const clearTimers = useCallback(() => {
    window.clearTimeout(timers.current.open);
    window.clearTimeout(timers.current.close);
    timers.current = {};
    setPendingOpen(null);
  }, [setPendingOpen]);
  const openWhenLoaded = useCallback(
    (next: PendingOpen['mode'], onOpen?: () => void) => {
      // A click outranks hover: a pointer re-entering while the click's card loads must not demote it to a preview.
      if (next === 'preview' && pendingOpen.current?.mode === 'pinned') {
        return;
      }

      const open = (component: InvokePopoverBodyComponent) => {
        setPopoverBody(() => component);
        setMode((current) => (next === 'preview' && current !== 'closed' ? current : next));
        onOpen?.();
      };

      if (loadedPopoverBody) {
        setPendingOpen(null);
        open(loadedPopoverBody);
        return;
      }

      const request: PendingOpen = { mode: next };
      setPendingOpen(request);
      void loadPopoverBody().then(
        (component) => {
          if (pendingOpen.current === request) {
            setPendingOpen(null);
            open(component);
          }
        },
        () => {
          if (pendingOpen.current !== request) {
            return;
          }

          setPendingOpen(null);
          // A hover that came to nothing says nothing; a click gets an answer. The next attempt retries the load.
          if (next === 'pinned') {
            notify.error(t('topbar.invoke.cardLoadFailed'));
          }
        }
      );
    },
    [notify, setPendingOpen, t]
  );
  const schedulePreview = useCallback(() => {
    window.clearTimeout(timers.current.close);
    // Start the card's chunk now, so the preview after the delay (or a click before it) opens with its content.
    void loadPopoverBody().catch(() => {});
    timers.current.open = window.setTimeout(() => openWhenLoaded('preview'), PREVIEW_OPEN_DELAY_MS);
  }, [openWhenLoaded]);
  const schedulePreviewClose = useCallback(() => {
    window.clearTimeout(timers.current.open);
    if (pendingOpen.current?.mode === 'preview') {
      setPendingOpen(null);
    }
    timers.current.close = window.setTimeout(
      () => setMode((current) => (current === 'preview' ? 'closed' : current)),
      PREVIEW_CLOSE_DELAY_MS
    );
  }, [setPendingOpen]);

  // A preview timer must not outlive the button it would open the list for.
  useMountEffect(() => clearTimers);
  // A press elsewhere while a click's card loads takes the click back, even where pressing does not move focus, so a
  // late chunk never opens the card over what the person turned to.
  useMountEffect(() => {
    const handlePointerDown = (event: PointerEvent) => {
      if (!buttonRef.current?.contains(event.target as Node | null)) {
        cancelPendingPin();
      }
    };

    document.addEventListener('pointerdown', handlePointerDown, true);
    return () => document.removeEventListener('pointerdown', handlePointerDown, true);
  });
  const handlePointerEnter = useCallback(() => {
    setIsHovered(true);
    schedulePreview();
  }, [schedulePreview]);
  const handlePointerLeave = useCallback(() => {
    setIsHovered(false);
    schedulePreviewClose();
  }, [schedulePreviewClose]);
  // Check focus-visible so mouse click-focus cannot pin the play icon throughout a batch.
  const handleFocus = useCallback(
    (event: FocusEvent<HTMLButtonElement>) => {
      if (event.currentTarget.matches(':focus-visible')) {
        setIsFocused(true);
        // Dismissing the card restores focus here; that return must not reopen it after the preview delay.
        if (!contentRef.current?.contains(event.relatedTarget as Node | null)) {
          schedulePreview();
        }
      }
    },
    [schedulePreview]
  );
  const handleBlur = useCallback(
    (event: FocusEvent<HTMLButtonElement>) => {
      setIsFocused(false);
      // Focus moving into the card keeps it; anywhere else ends a preview, and a click's card still loading.
      if (!contentRef.current?.contains(event.relatedTarget as Node | null)) {
        cancelPendingPin();
        schedulePreviewClose();
      }
    },
    [cancelPendingPin, schedulePreviewClose]
  );
  // Focus goes to the list's first control once the list has mounted; opening on hover never moves it.
  const focusFirstControl = useCallback(() => {
    let frames = 0;
    const attempt = () => {
      // The first way out of the first issue, else the route's first selected segment (never one the user did not
      // choose), else its lock.
      const content = contentRef.current;
      const control =
        content?.querySelector<HTMLElement>('[data-issue-action]') ??
        content?.querySelector<HTMLElement>('[data-invoke-route] input[type="radio"]:checked') ??
        content?.querySelector<HTMLElement>('[data-routing-lock]');

      if (control) {
        control.focus();
      } else if (++frames < FOCUS_WAIT_FRAMES) {
        requestAnimationFrame(attempt);
      }
    };

    requestAnimationFrame(attempt);
  }, []);
  const handleClick = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      clearTimers();

      if (canInvoke) {
        setMode('closed');
        // Shift+click is the pointer path to the front of the queue, beside the app.invokeFront shortcut.
        void invoke(event.shiftKey ? { prepend: true } : undefined);
        return;
      }

      if (!showsIssues) {
        return;
      }

      if (mode === 'pinned') {
        setMode('closed');
        return;
      }

      // Shown as a preview or not yet: either way the click pins it and moves focus to its first control.
      openWhenLoaded('pinned', focusFirstControl);
    },
    [canInvoke, clearTimers, focusFirstControl, invoke, mode, openWhenLoaded, showsIssues]
  );
  // Activation invokes while the route is valid, so the card has its own ways in: ArrowDown takes focus to its first
  // control, the way a menu button opens.
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLButtonElement>) => {
      if (event.key !== 'ArrowDown' || event.ctrlKey || event.metaKey || event.shiftKey) {
        return;
      }

      // Handled here: the window's hotkeys (a layer nudge, gallery selection, prompt history) must not see it too.
      event.preventDefault();
      event.stopPropagation();
      clearTimers();
      openWhenLoaded('pinned', focusFirstControl);
    },
    [clearTimers, focusFirstControl, openWhenLoaded]
  );
  // The pointer's way in when a click would invoke; focus stays with the pointer.
  const handleContextMenu = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      event.preventDefault();
      clearTimers();
      openWhenLoaded('pinned');
    },
    [clearTimers, openWhenLoaded]
  );
  const pinPreview = useCallback(() => setMode((current) => (current === 'preview' ? 'pinned' : current)), []);
  // Focus comes back to Invoke only from inside the card. A preview closing, or an Escape or press while focus is
  // elsewhere, leaves it where it is: focus landing on Invoke unasked would make the next Enter queue.
  const closeCard = useCallback(() => {
    const returnsFocus = contentRef.current?.contains(document.activeElement) ?? false;

    clearTimers();
    setMode('closed');
    if (returnsFocus) {
      buttonRef.current?.focus();
    }
  }, [clearTimers]);
  const handleOpenChange = useCallback(
    ({ open }: { open: boolean }) => {
      if (!open) {
        closeCard();
      }
    },
    [closeCard]
  );
  // The list sits in a portal: Tab past its last control (or Shift+Tab before its first) closes it and returns to
  // Invoke, rather than leaving focus on the page.
  const handleContentKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.key !== 'Tab') {
        return;
      }

      const controls = [
        ...event.currentTarget.querySelectorAll<HTMLElement>('button:not(:disabled), input:checked, [tabindex="0"]'),
      ].filter((control) => control.getClientRects().length > 0);
      const edge = event.shiftKey ? controls[0] : controls.at(-1);

      if (edge && document.activeElement === edge) {
        event.preventDefault();
        closeCard();
      }
    },
    [closeCard]
  );
  // A jump to an issue's fix moves focus there; closing must not pull it back to the button.
  const handleJump = useCallback(() => {
    clearTimers();
    setMode('closed');
    onJump?.();
  }, [clearTimers, onJump]);
  const getButton = useCallback(() => buttonRef.current, []);
  // The button is the popover's anchor, not its trigger: pressing it while open is its own toggle, not an outside
  // press.
  const persistentElements = useMemo(() => [getButton], [getButton]);
  const popoverIds = useMemo(() => ({ content: contentId, title: titleId }), [contentId, titleId]);

  // Preparing is the one state with nothing to do: the reason describes the unavailable control, ahead of the route.
  const unavailable = useUnavailableControl(isPreparing ? t('topbar.invoke.preparing') : undefined, undefined);
  // The route and its lock show only in the card and a decorative mark, so the description carries them.
  const routeLabels = {
    // Video results always land in the Gallery, whatever destination the route holds.
    destination: t(ROUTE_LABEL_KEYS[state.invocation.sourceId === 'video' ? 'gallery' : state.invocation.destination]),
    source: t(ROUTE_LABEL_KEYS[state.invocation.sourceId]),
  };
  const routeDescription = `${t(
    isLocked ? 'topbar.invoke.routeDescriptionLocked' : 'topbar.invoke.routeDescription',
    routeLabels
  )} ${t('topbar.invoke.routeHint')}`;

  const iconMode = isPreparing
    ? ({ mode: 'progress', value: null } as const)
    : getInvokeIconMode({
        hasOpenWork,
        isFrontHeld: isShiftHeld && canInvoke,
        isHovered: isHovered || isFocused,
        progress: getDeterminateProgressFraction(runningProgress?.percentage),
      });

  return (
    <Popover.Root
      autoFocus={false}
      ids={popoverIds}
      lazyMount
      open={mode !== 'closed'}
      persistentElements={persistentElements}
      positioning={POPOVER_POSITIONING}
      restoreFocus={false}
      unmountOnExit
      onOpenChange={handleOpenChange}
    >
      <Popover.Anchor asChild>
        <Button
          {...unavailable?.props}
          ref={buttonRef}
          aria-describedby={
            unavailable ? `${unavailable.props['aria-describedby']} ${routeDescriptionId}` : routeDescriptionId
          }
          aria-busy={isOpenPending || undefined}
          aria-controls={mode === 'closed' ? undefined : contentId}
          // Activation opens the card only while issues block it; when ready it queues, so it announces no popup.
          aria-expanded={showsIssues ? mode === 'pinned' : undefined}
          aria-haspopup={showsIssues ? 'dialog' : undefined}
          aria-keyshortcuts={ariaKeyShortcuts}
          colorPalette={showsIssues ? 'gray' : 'brand'}
          css={INVOKE_BUTTON_CSS}
          cursor={isPreparing ? 'not-allowed' : undefined}
          data-blocked={showsIssues ? '' : undefined}
          flexShrink={0}
          size={size}
          // Blocked is not disabled: the button opens what is in the way.
          variant={showsIssues ? 'outline' : 'solid'}
          onBlur={handleBlur}
          onClick={handleClick}
          onContextMenu={handleContextMenu}
          onFocus={handleFocus}
          onKeyDown={handleKeyDown}
          onPointerEnter={handlePointerEnter}
          onPointerLeave={handlePointerLeave}
          zIndex="2"
        >
          {/* Both states share one cell, so the button keeps the wider one's width whichever shows. */}
          <Grid alignItems="center" css={STACKED_CSS} justifyItems="center">
            <HStack aria-hidden={showsIssues || undefined} visibility={showsIssues ? 'hidden' : undefined}>
              {/* Decorative: the queue's progress has its own status surfaces, and it must not change the button's name. */}
              <Center aria-hidden boxSize="3.5" position="relative">
                {showsIssues ? null : isOpenPending ? (
                  // The card is on its way: the slot says so until it opens.
                  <Spinner borderWidth="1.5px" boxSize="3.5" color="bg" />
                ) : iconMode.mode === 'play' ? (
                  <Icon as={PlayIcon} boxSize="3.5" />
                ) : iconMode.mode === 'front' ? (
                  <Icon as={ListStartIcon} boxSize="3.5" data-invoke-front-icon="" />
                ) : iconMode.value === null ? (
                  // The app-wide spinner, not the ring's indeterminate sweep, for unknown progress.
                  <Spinner borderWidth="1.5px" boxSize="3.5" color="bg" />
                ) : (
                  <ProgressCircle.Root size="xs" value={iconMode.value * 100}>
                    <ProgressCircle.Circle>
                      <ProgressCircle.Track stroke="bg/40" />
                      <ProgressCircle.Range stroke="bg" strokeLinecap="round" />
                    </ProgressCircle.Circle>
                  </ProgressCircle.Root>
                )}
              </Center>
              <Span fontFamily="display">{t('topbar.invoke.invoke')}</Span>
              {shortcutParts ? (
                // The keycap stays out of the name; aria-keyshortcuts announces the binding.
                <Kbd
                  aria-hidden
                  css={HIDE_BELOW_HINT_WIDTH}
                  variant="outline"
                  borderColor={SHORTCUT_BORDER}
                  color="inherit"
                >
                  <TopbarShortcutKeys parts={shortcutParts} />
                </Kbd>
              ) : null}
            </HStack>
            {/* Holds room for the icon, its gap and a two-digit count in the current language. */}
            <Box aria-hidden ps="5.5" visibility="hidden">
              {t('topbar.invoke.issueCount', { count: RESERVED_ISSUE_COUNT })}
            </Box>
            {showsIssues ? (
              <HStack justify="center" minW="full" w="0">
                <Center aria-hidden boxSize="3.5" flexShrink={0}>
                  {isOpenPending ? (
                    <Spinner borderWidth="1.5px" boxSize="3.5" color="fg.muted" />
                  ) : (
                    <Icon as={CircleAlertIcon} boxSize="3.5" color="fg.error" />
                  )}
                </Center>
                <Span flexShrink={0} fontSize={issues.length > RESERVED_ISSUE_COUNT ? 'sm' : undefined}>
                  {t('topbar.invoke.issueCount', { count: issues.length })}
                </Span>
              </HStack>
            ) : null}
          </Grid>
          <span hidden id={routeDescriptionId}>
            {routeDescription}
          </span>
          {unavailable?.description}
          {isLocked ? (
            // Shows the route is locked while the card is closed; the description and the card's lock control name it.
            <Status.Root
              aria-hidden
              colorPalette="accent"
              data-routing-lock-indicator=""
              pointerEvents="none"
              position="absolute"
              right="-1px"
              top="-1px"
            >
              <Status.Indicator />
            </Status.Root>
          ) : null}
        </Button>
      </Popover.Anchor>
      <Portal>
        <Popover.Positioner>
          <PopoverContent
            ref={contentRef}
            // The card's title names it, so the route the description points to is what the dialog announces.
            aria-labelledby={titleId}
            // Preview and pinned look alike; tests read the mode to tell which one a press or leave will end.
            data-invoke-card-mode={mode}
            p="3"
            onKeyDown={handleContentKeyDown}
            onPointerDown={pinPreview}
            onPointerEnter={clearTimers}
            onPointerLeave={mode === 'preview' ? schedulePreviewClose : undefined}
          >
            {PopoverBody ? (
              <PopoverBody
                frontShortcut={frontBinding?.display ?? null}
                isRouteFixed={isRouteFixed}
                shortcutParts={shortcutParts}
                state={state}
                onJump={handleJump}
              />
            ) : null}
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};
