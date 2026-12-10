import type { HTMLAttributes, MouseEvent, ReactNode, SyntheticEvent } from 'react';

import { chakra, HStack, Icon, Link, Popover, Portal, Stack, Text } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button } from '@platform/ui/Button';
import { PopoverContent } from '@platform/ui/Popover';
import { CircleHelpIcon, ExternalLinkIcon } from 'lucide-react';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { getFeatureHint, type FeatureHintId } from './hintRegistry';
import { useFeatureHints } from './hintsContext';

/** Marks the field a hint explains: hovering it reveals the hint's button. */
export const FEATURE_HINT_FIELD_PROPS = { 'data-feature-hint-field': '' } as const;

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
        <Popover.Title asChild>
          <Text fontSize="md" fontWeight="800" lineHeight="1rem">
            {t(`hints.${hint}.heading`)}
          </Text>
        </Popover.Title>
        <Stack gap="1.5">
          {paragraphs.map((paragraph) => (
            <Text key={paragraph} color="fg.muted" fontSize="md" lineHeight="1.45" textWrap="pretty">
              {paragraph}
            </Text>
          ))}
        </Stack>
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

/**
 * The card portals out but stays inside its label in the React tree; stop its events bubbling into the label's
 * ancestors (Select, ScrubberField, app hotkeys). Release events pass so document-tracked drags still end.
 */
const CARD_EVENT_BOUNDARY = {
  onBlur: stopPropagation,
  onClick: stopPropagation,
  onContextMenu: stopPropagation,
  onDoubleClick: stopPropagation,
  onFocus: stopPropagation,
  onKeyDown: stopPropagation,
  onMouseDown: stopPropagation,
  onPointerDown: stopPropagation,
} satisfies HTMLAttributes<HTMLElement>;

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

let openHintCloser: (() => void) | null = null;

/**
 * Pointer only and hidden from assistive technology: it sits inside labels, whose text names their controls, and
 * inside trigger buttons, where no focusable content may nest.
 */
const HintButton = ({ hint, onDisable }: { hint: FeatureHintId; onDisable: (() => void) | null }) => {
  const [open, setOpen] = useState(false);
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
  const handleOpenChange = useCallback(({ open: next }: { open: boolean }) => setOpenHint(next), [setOpenHint]);
  const toggle = useCallback(
    (event: MouseEvent) => {
      keepPress(event);
      setOpenHint(!open);
    },
    [open, setOpenHint]
  );

  useMountEffect(() => () => {
    if (openHintCloser === close) {
      openHintCloser = null;
    }
  });

  return (
    <Popover.Root
      autoFocus={false}
      lazyMount
      open={open}
      persistentElements={persistentElements}
      positioning={HINT_POSITIONING}
      unmountOnExit
      onOpenChange={handleOpenChange}
    >
      {/* Inline in text; a flex item where the label is one, so the anchor keeps a text baseline to sit on. */}
      <span aria-hidden data-feature-hint-anchor="">
        <chakra.span css={ANCHOR_CSS}>
          <Popover.Anchor asChild>
            <chakra.span
              ref={button}
              css={BUTTON_CSS}
              data-feature-hint-button=""
              data-state={open ? 'open' : 'closed'}
              {...BUTTON_EVENT_BOUNDARY}
              onClick={toggle}
            >
              <Icon as={CircleHelpIcon} boxSize="3" />
            </chakra.span>
          </Popover.Anchor>
        </chakra.span>
      </span>
      <Portal>
        <Popover.Positioner>
          <PopoverContent css={HINT_CARD_CSS} data-feature-hint-card="" p="3" {...CARD_EVENT_BOUNDARY}>
            <HintCard hint={hint} onDisable={onDisable} />
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};

export interface FeatureHintProps {
  hint: FeatureHintId;
  children: ReactNode;
}

/**
 * Renders `children` untouched, then a help button that takes no layout space. Its parent must lay the button out right
 * after `children` without clipping it: inline text, or a flex row without gap in the label's font. A clipping label
 * goes in `children`.
 */
export const FeatureHint = ({ children, hint }: FeatureHintProps) => {
  const { enabled, onDisable } = useFeatureHints();

  if (!enabled) {
    return children;
  }

  return (
    <>
      {children}
      <HintButton hint={hint} onDisable={onDisable} />
    </>
  );
};
