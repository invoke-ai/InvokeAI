import type { FocusEvent, HTMLAttributes, MouseEvent, ReactNode, SyntheticEvent } from 'react';

import { chakra, HStack, Icon, Link, Popover, Portal, Stack, Text } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button } from '@platform/ui/Button';
import { PopoverContent, PopoverTitle } from '@platform/ui/Popover';
import { CircleHelpIcon, ExternalLinkIcon } from 'lucide-react';
import { useCallback, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';

import { getFeatureHint, type FeatureHintId } from './hintRegistry';
import { useFeatureHints } from './hintsContext';

/**
 * Marks the field a hint explains: hovering it reveals the hint's button, and its keyboard trigger mounts at its end,
 * positioned in it so that it scrolls with the field.
 */
export const FEATURE_HINT_FIELD_PROPS = { 'data-feature-hint-field': '', position: 'relative' } as const;

/** Marks a child of the field whose own controls come after the keyboard trigger. */
export const FEATURE_HINT_FIELD_BODY_PROPS = { 'data-feature-hint-body': '' } as const;

const HINT_GUTTER_PX = 8;
const HINT_VIEWPORT_PADDING_PX = 8;
// Starts the card this far before the button, so the arrow, kept clear of the card's corner, points at its centre.
const ARROW_ALIGNMENT_PX = 12;

const HINT_POSITIONING = {
  flip: ['bottom-start'],
  gutter: HINT_GUTTER_PX,
  hideWhenDetached: true,
  overflowPadding: HINT_VIEWPORT_PADDING_PX,
  placement: 'top-start',
  shift: -ARROW_ALIGNMENT_PX,
} satisfies Popover.RootProps['positioning'];

/** The hint's line in a flex row: give it the label's font there, so the button centres on the label's capitals. */
export const FEATURE_HINT_ANCHOR_SELECTOR = '[data-feature-hint-anchor]';

// Zero-size and positioned, so the button hangs off the end of the text without taking space or being clipped by it.
const ANCHOR_CSS = {
  display: 'inline-block',
  h: '0',
  position: 'relative',
  // Half the capital height above the baseline: the middle of the label's letters, not of its line box.
  verticalAlign: '0.5cap',
  w: '0',
} as const;

const HINT_CARD_CSS = { '--popover-size': '18rem' } as const;

const REVEALED = { opacity: 1, pointerEvents: 'auto' } as const;

const BUTTON_CSS = {
  alignItems: 'center',
  boxSize: '4',
  color: 'fg.subtle',
  cursor: 'default',
  display: 'flex',
  justifyContent: 'center',
  ms: '0.5',
  opacity: 0,
  pointerEvents: 'none',
  position: 'absolute',
  rounded: 'full',
  transform: 'translateY(-50%)',
  transitionDuration: 'faster',
  transitionProperty: 'opacity',
  _hover: { color: 'fg' },
  '&[data-state="open"]': { ...REVEALED, color: 'fg' },
  // Set while the keyboard trigger has visible focus, which this button shows for it.
  '&[data-focus-visible]': { ...REVEALED, color: 'fg' },
  focusRingOffset: '0px',
  focusVisibleRing: 'outside',
  // Only while the nearest marked field is hovered: an enclosing field's hover does not reveal a nested field's hint.
  '[data-feature-hint-field]:hover &:not([data-feature-hint-field]:not(:hover) *)': REVEALED,
  '@media (hover: none)': REVEALED,
} as const;

const readParagraphs = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === 'string') : [];

const HintCard = ({ hint, onDisable }: { hint: FeatureHintId; onDisable: (() => void) | null }) => {
  const { t } = useTranslation();
  const { href } = getFeatureHint(hint);
  const paragraphs = readParagraphs(t(`hints.${hint}.paragraphs`, { returnObjects: true }));

  return (
    <Stack gap="2">
      <Stack gap="1">
        <PopoverTitle>{t(`hints.${hint}.heading`)}</PopoverTitle>
        <Popover.Description asChild>
          <Stack gap="1.5">
            {paragraphs.map((paragraph) => (
              <Text key={paragraph} color="fg.muted" fontSize="md" lineHeight="1.45" textWrap="pretty">
                {paragraph}
              </Text>
            ))}
          </Stack>
        </Popover.Description>
      </Stack>
      {(onDisable || href) && (
        <HStack gap="2" minH="4">
          {href && (
            <Link fontSize="xs" gap="1" href={href} rel="noreferrer" target="_blank">
              {t('common.learnMore')}
              <Icon as={ExternalLinkIcon} boxSize="3" />
            </Link>
          )}
          {onDisable && (
            <Button color="fg.muted" ms="auto" size="xs" variant="ghost" onClick={onDisable}>
              {t('common.dontShowMeThese')}
            </Button>
          )}
        </HStack>
      )}
    </Stack>
  );
};

const stopPropagation = (event: SyntheticEvent) => event.stopPropagation();

/** Ends React's bubbling only: `stopPropagation` would also end the native event, which app hotkeys wait for on window. */
const hideFromReactAncestors = (event: SyntheticEvent) => {
  event.isPropagationStopped = () => true;
};

/**
 * The card and the keyboard trigger portal out but stay inside the label in the React tree; keep their events from the
 * label's ancestors (Select, ScrubberField). Release events pass so document-tracked drags still end.
 */
const PORTAL_EVENT_BOUNDARY = {
  onBlur: hideFromReactAncestors,
  onClick: hideFromReactAncestors,
  onContextMenu: hideFromReactAncestors,
  onDoubleClick: hideFromReactAncestors,
  onFocus: hideFromReactAncestors,
  onKeyDown: hideFromReactAncestors,
  onMouseDown: hideFromReactAncestors,
  onPointerDown: hideFromReactAncestors,
} satisfies HTMLAttributes<HTMLElement>;

/** The Escape that closes the card is spent on it: no hotkey or canvas gesture on window sees it. */
const claimEscape = (event: KeyboardEvent) => event.stopPropagation();

/** Keeps focus where it is and stops the press reaching the label, track, trigger or row the button sits in. */
const keepPress = (event: MouseEvent) => {
  event.preventDefault();
  event.stopPropagation();
};

const BUTTON_EVENT_BOUNDARY = {
  onDoubleClick: stopPropagation,
  onMouseDown: keepPress,
  onPointerDown: stopPropagation,
} satisfies HTMLAttributes<HTMLElement>;

/** A card opened by its trigger takes focus and gives it back; one opened by the pointer leaves focus where it is. */
const MOVES_FOCUS = { autoFocus: true, restoreFocus: true } as const;
const KEEPS_FOCUS = { autoFocus: false, restoreFocus: false } as const;

const TRIGGER_HOST_CSS =
  'position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap;border:0';

/** The trigger's portal target; built detached, so the trigger renders in the label's own commit. */
const createTriggerHost = (): HTMLSpanElement => {
  const host = document.createElement('span');

  host.style.cssText = TRIGGER_HOST_CSS;

  return host;
};

let openHintCloser: (() => void) | null = null;

interface HintButtonProps {
  hint: FeatureHintId;
  onDisable: (() => void) | null;
  triggerTabIndex: 0 | -1;
}

/**
 * The visible button takes the pointer only and is hidden from assistive technology: it sits inside labels, whose text
 * names their controls, and inside trigger buttons, where no focusable content may nest. Keyboards and assistive
 * technology use the visually hidden trigger, which mounts in the field, outside both.
 */
const HintButton = ({ hint, onDisable, triggerTabIndex }: HintButtonProps) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [openedByTrigger, setOpenedByTrigger] = useState(false);
  const [isTriggerFocusVisible, setIsTriggerFocusVisible] = useState(false);
  const [triggerHost] = useState(createTriggerHost);
  const trigger = useRef<HTMLButtonElement>(null);
  const [close] = useState(() => () => setOpen(false));
  const button = useRef<HTMLSpanElement>(null);
  // A press on the button is its own toggle, not an outside press that closes the card first.
  const [persistentElements] = useState(() => [() => button.current]);
  const setOpenHint = useCallback(
    (next: boolean) => {
      if (next && openHintCloser !== close) {
        // Synchronously: a card still open would take the new one down with it when its own outside press lands.
        openHintCloser?.();
        openHintCloser = close;
      } else if (!next && openHintCloser === close) {
        openHintCloser = null;
      }
      setOpen(next);
    },
    [close]
  );
  // Only the trigger opens through the popover; closing keeps how it opened, which decides where focus goes.
  const handleOpenChange = useCallback(
    ({ open: next }: { open: boolean }) => {
      if (next) {
        setOpenedByTrigger(true);
      }
      setOpenHint(next);
    },
    [setOpenHint]
  );
  const toggle = useCallback(
    (event: MouseEvent) => {
      keepPress(event);
      if (!open) {
        setOpenedByTrigger(false);
      }
      setOpenHint(!open);
    },
    [open, setOpenHint]
  );
  const placeTrigger = useCallback(
    (anchor: HTMLSpanElement) => {
      const field = anchor.closest('[data-feature-hint-field]');

      field?.insertBefore(triggerHost, field.querySelector(':scope > [data-feature-hint-body]'));

      return () => triggerHost.remove();
    },
    [triggerHost]
  );
  const handleTriggerFocus = useCallback((event: FocusEvent<HTMLElement>) => {
    hideFromReactAncestors(event);
    setIsTriggerFocusVisible(event.currentTarget.matches(':focus-visible'));
  }, []);
  const handleTriggerBlur = useCallback((event: FocusEvent<HTMLElement>) => {
    hideFromReactAncestors(event);
    setIsTriggerFocusVisible(false);
  }, []);
  const disable = useCallback(() => {
    if (openedByTrigger) {
      // Turning hints off removes the card and the trigger; Tab then goes on from the trigger's place in the field.
      trigger.current?.focus({ preventScroll: true });
    }
    onDisable?.();
  }, [onDisable, openedByTrigger]);

  useMountEffect(() => () => {
    if (openHintCloser === close) {
      openHintCloser = null;
    }
  });

  return (
    <Popover.Root
      lazyMount
      open={open}
      persistentElements={persistentElements}
      positioning={HINT_POSITIONING}
      unmountOnExit
      onEscapeKeyDown={claimEscape}
      onOpenChange={handleOpenChange}
      {...(openedByTrigger ? MOVES_FOCUS : KEEPS_FOCUS)}
    >
      {/* Inline in text; a flex item where the label is one, so the anchor keeps a text baseline to sit on. */}
      <span ref={placeTrigger} aria-hidden data-feature-hint-anchor="">
        <chakra.span css={ANCHOR_CSS}>
          <Popover.Anchor asChild>
            <chakra.span
              ref={button}
              css={BUTTON_CSS}
              data-feature-hint-button=""
              data-focus-visible={isTriggerFocusVisible ? '' : undefined}
              data-state={open ? 'open' : 'closed'}
              {...BUTTON_EVENT_BOUNDARY}
              onClick={toggle}
            >
              <Icon as={CircleHelpIcon} boxSize="3" />
            </chakra.span>
          </Popover.Anchor>
        </chakra.span>
      </span>
      {createPortal(
        <Popover.Trigger
          ref={trigger}
          aria-label={t('common.aboutFeature', { feature: t(`hints.${hint}.heading`) })}
          tabIndex={triggerTabIndex}
          {...PORTAL_EVENT_BOUNDARY}
          onBlur={handleTriggerBlur}
          onFocus={handleTriggerFocus}
        />,
        triggerHost
      )}
      <Portal>
        <Popover.Positioner>
          <PopoverContent css={HINT_CARD_CSS} data-feature-hint-card="" p="3" {...PORTAL_EVENT_BOUNDARY}>
            <HintCard hint={hint} onDisable={onDisable && disable} />
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};

export interface FeatureHintProps {
  hint: FeatureHintId;
  children: ReactNode;
  /** In a roving-focus widget, 0 only on the item that holds the widget's tab stop. */
  triggerTabIndex?: 0 | -1;
}

/**
 * Renders `children` untouched, then a help button that takes no layout space. Its parent must lay the button out right
 * after `children` without clipping it: inline text, or a flex row without gap in the label's font. A clipping label
 * goes in `children`.
 */
export const FeatureHint = ({ children, hint, triggerTabIndex = 0 }: FeatureHintProps) => {
  const { enabled, onDisable } = useFeatureHints();

  if (!enabled) {
    return children;
  }

  return (
    <>
      {children}
      <HintButton hint={hint} triggerTabIndex={triggerTabIndex} onDisable={onDisable} />
    </>
  );
};
