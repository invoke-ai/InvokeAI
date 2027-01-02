import type { PointerEvent as ReactPointerEvent } from 'react';

import { useMountEffect } from '@platform/react/useMountEffect';
import { INSIDE_LABEL_INSET } from '@platform/ui/Field';
import { FEATURE_HINT_ANCHOR_SELECTOR } from '@platform/ui/hints';
import { fieldLabelRecipe, scrubberInteraction } from '@theme/recipes';
import { useCallback, useRef, useState } from 'react';

/** The label and value sit 12px in, so an end thumb lands a text clearance outside them. */
export const TRACK_INSET_PX = 6;
/** Just enough for the fill's rounded end to frame the 2px thumb. */
export const FILL_OVERHANG_PX = 4;
export const FILL_INSET_PX = 1.5;
export const FINE_DRAG_RATIO = 0.1;
export const COARSE_STEP_MULTIPLIER = 10;
/** A touch must travel this far horizontally before it scrubs; until then the panel may pan. */
export const TOUCH_INTENT_PX = 8;
const MAX_TICK_DIVISIONS = 10;
const THUMB_TEXT_CLEARANCE_PX = 3;
const MARK_TEXT_CLEARANCE_PX = 8;
const SCRUBBER_TEXT_SHADOW = '0 1px 2px {colors.bg.panel}, 0 0 4px {colors.bg.panel}';

export const clamp = (value: number, min: number, max: number): number => Math.min(max, Math.max(min, value));

export const countDecimals = (value: number): number => {
  const text = String(value);
  const dot = text.indexOf('.');

  return dot === -1 ? 0 : text.length - dot - 1;
};

export const roundTo = (value: number, decimals: number): number => Number(value.toFixed(decimals));

export const isValueTarget = (target: EventTarget | null): boolean =>
  target instanceof Element && target.closest('[data-part="value"]') !== null;

export const trackPosition = (fraction: number): string =>
  `calc(${TRACK_INSET_PX}px + ${fraction} * (100% - ${TRACK_INSET_PX * 2}px))`;

/** A drag or held-key run of `onChange` calls; settling ends it and reports its final value once. */
export type ScrubberGesture<T> = { readonly kind: 'drag' | 'keys'; latest: T; settle: () => void };

const STEP_KEYS = new Set(['ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'End', 'Home', 'PageDown', 'PageUp']);

/** The one gesture a scrubber has open; a held key run ends on key up, blur, or whatever edits next. */
export const useScrubberGesture = <T>({
  isSame,
  onChange,
  onChangeEnd,
  value,
}: {
  isSame: (a: T, b: T) => boolean;
  onChange: (value: T) => void;
  onChangeEnd?: (value: T) => void;
  value: T;
}) => {
  const gestureRef = useRef<ScrubberGesture<T> | null>(null);

  useMountEffect(() => () => gestureRef.current?.settle());

  const commitValue = useCallback(
    (next: T) => {
      if (isSame(next, value)) {
        return;
      }
      gestureRef.current?.settle();
      onChange(next);
      onChangeEnd?.(next);
    },
    [isSame, onChange, onChangeEnd, value]
  );
  const stepTo = useCallback(
    (next: T) => {
      if (isSame(next, value)) {
        return;
      }

      const current = gestureRef.current;

      if (current?.kind === 'keys') {
        current.latest = next;
        onChange(next);
        return;
      }

      current?.settle();
      onChange(next);

      const keys: ScrubberGesture<T> = {
        kind: 'keys',
        latest: next,
        settle: () => {
          if (gestureRef.current === keys) {
            gestureRef.current = null;
          }
          onChangeEnd?.(keys.latest);
        },
      };

      gestureRef.current = keys;
    },
    [isSame, onChange, onChangeEnd, value]
  );
  const settleKeys = useCallback(() => {
    if (gestureRef.current?.kind === 'keys') {
      gestureRef.current.settle();
    }
  }, []);
  const settleKeyUp = useCallback(
    (event: { key: string }) => {
      if (STEP_KEYS.has(event.key)) {
        settleKeys();
      }
    },
    [settleKeys]
  );

  return { commitValue, gestureRef, settleKeys, settleKeyUp, stepTo };
};

type Span = readonly [from: number, to: number];

/** The frame's width and where its label and values are drawn, in px from its left edge. */
type TextLayout = { spans: Span[]; width: number };

const readTextLayout = (frame: HTMLElement): TextLayout => {
  const { left, width } = frame.getBoundingClientRect();
  const spans = [...frame.querySelectorAll('[data-part="label"], [data-part="value"]')].map((element): Span => {
    const box = element.getBoundingClientRect();

    if (element instanceof HTMLInputElement) {
      return [box.left - left, box.right - left];
    }

    const text = document.createRange();

    text.selectNodeContents(element);
    const textBox = text.getBoundingClientRect();

    // A truncated label's text runs on past its clip.
    return [textBox.left - left, Math.min(textBox.right, box.right) - left];
  });

  return { spans, width };
};

const isSameTextLayout = (a: TextLayout, b: TextLayout): boolean =>
  a.width === b.width &&
  a.spans.length === b.spans.length &&
  a.spans.every(([from, to], i) => from === b.spans[i]![0] && to === b.spans[i]![1]);

/** The widest stretch of the frame no text covers; ticks and marks are drawn only there. */
const getOpenStretch = ({ spans, width }: TextLayout): Span => {
  let widest: Span = [0, 0];
  let from = 0;

  for (const [spanStart, spanEnd] of [...spans, [width, width] as const].sort((a, b) => a[0] - b[0])) {
    if (spanStart - from > widest[1] - widest[0]) {
      widest = [from, spanStart];
    }
    from = Math.max(from, spanEnd);
  }

  return widest;
};

/** Tracks where a scrubber's text lies; give the returned ref to the frame and to each label and value. */
export const useScrubberText = () => {
  const [layout, setLayout] = useState<TextLayout | null>(null);
  const observerRef = useRef<ResizeObserver | null>(null);
  const observe = useCallback((element: HTMLElement | null) => {
    const frame = element?.closest<HTMLElement>('[data-scope="scrubber"]');

    if (!element || !frame) {
      return undefined;
    }

    observerRef.current ??= new ResizeObserver(() => {
      const next = readTextLayout(frame);

      setLayout((current) => (current !== null && isSameTextLayout(current, next) ? current : next));
    });
    const observer = observerRef.current;

    observer.observe(element);

    return () => observer.unobserve(element);
  }, []);
  const xOf = (fraction: number): number => TRACK_INSET_PX + fraction * ((layout?.width ?? 0) - TRACK_INSET_PX * 2);
  const open = layout ? getOpenStretch(layout) : null;

  return {
    isMarkHidden: (fraction: number): boolean =>
      !open || xOf(fraction) < open[0] + MARK_TEXT_CLEARANCE_PX || xOf(fraction) > open[1] - MARK_TEXT_CLEARANCE_PX,
    isUnderText: (fraction: number): boolean =>
      layout?.spans.some(
        ([from, to]) => xOf(fraction) > from - THUMB_TEXT_CLEARANCE_PX && xOf(fraction) < to + THUMB_TEXT_CLEARANCE_PX
      ) ?? false,
    observe,
    ticksClipPath:
      layout && open
        ? `inset(0 ${layout.width - TRACK_INSET_PX - open[1] + MARK_TEXT_CLEARANCE_PX}px 0 ${open[0] - TRACK_INSET_PX + MARK_TEXT_CLEARANCE_PX}px)`
        : 'inset(50%)',
  };
};

const isWhole = (value: number): boolean => Math.abs(value - Math.round(value)) < 1e-6;

const ONE_TWO_FIVE = Array.from({ length: 21 }, (_, i) => [1, 2, 5][i % 3]! * 10 ** Math.floor(i / 3));
const DOUBLINGS = Array.from({ length: 21 }, (_, i) => 2 ** i);

/** The finest interval that leaves room between ticks and that `step` can land on. */
const getTickInterval = (span: number, step: number): number => {
  const fits = (interval: number) =>
    interval >= step && isWhole(interval / step) && span / interval <= MAX_TICK_DIVISIONS + 1e-6;
  const multiplesOfStep = (ratios: readonly number[]) => ratios.map((ratio) => ratio * step);

  if (fits(step)) {
    return step;
  }

  // The power-of-two steps of pixel sizes read best doubled: 256, 512, 768.
  if (step >= 8 && Number.isInteger(Math.log2(step))) {
    return multiplesOfStep(DOUBLINGS).find(fits) ?? span;
  }

  const magnitude = 10 ** Math.floor(Math.log10(step));
  const round = ONE_TWO_FIVE.map((ratio) => ratio * magnitude).find(fits);

  return round !== undefined && round < span ? round : (multiplesOfStep(ONE_TWO_FIVE).find(fits) ?? span);
};

/** The round values a track draws ticks at and Alt-drag snaps to: each one is reachable by `step`. */
export const getTickValues = (min: number, max: number, step: number, isLog = false): number[] => {
  if (!(max > min) || !(step > 0)) {
    return [];
  }

  const decimals = Math.max(countDecimals(step), countDecimals(min));
  const isInside = (tick: number) => tick > min && tick < max;

  if (isLog) {
    const decades = Array.from(
      { length: Math.ceil(Math.log10(max)) - Math.floor(Math.log10(min)) + 1 },
      (_, i) => 10 ** (Math.floor(Math.log10(min)) + i)
    );
    const isReachable = (tick: number) => isInside(tick) && isWhole((tick - min) / step);

    return decades.flatMap((decade) => [1, 2, 5].map((n) => roundTo(n * decade, decimals))).filter(isReachable);
  }

  const interval = getTickInterval(max - min, step);
  const round = Math.ceil(min / interval - 1e-6) * interval;
  // Multiples of the interval read best; a grid that misses them counts from its minimum instead.
  const first = isWhole((round - min) / step) ? round : min;

  return Array.from({ length: MAX_TICK_DIVISIONS + 2 }, (_, i) => roundTo(first + i * interval, decimals)).filter(
    isInside
  );
};

/** The stop nearest a track position. */
export const nearestStop = (track: number, stops: readonly number[], toTrack: (value: number) => number): number =>
  stops.reduce((best, stop) => (Math.abs(toTrack(stop) - track) < Math.abs(toTrack(best) - track) ? stop : best));

/** One hairline per track fraction. */
export const getTicksBackground = (fractions: readonly number[]): string =>
  fractions
    .map((fraction) => `linear-gradient(currentColor, currentColor) ${fraction * 100}% 0 / 1px 100% no-repeat`)
    .join(', ');

export type PointerSample = Pick<PointerEvent, 'altKey' | 'clientX' | 'pointerId' | 'shiftKey'>;

/** Pointer capture preserves drag cursor/hover isolation; `followPointer`'s window listeners cover its failure. */
export const capturePointer = (element: HTMLElement, pointerId: number): void => {
  try {
    element.setPointerCapture(pointerId);
  } catch {
    // No capture available — fall through to the window listeners.
  }
};

/** Reports the pressed pointer until `signal` aborts; moves count once it has travelled `intentPx` sideways. */
export const followPointer = (
  press: ReactPointerEvent<HTMLElement>,
  {
    intentPx,
    onEnd,
    onMove,
    signal,
  }: {
    intentPx: number;
    onEnd: (event: PointerEvent) => void;
    onMove: (pointer: PointerSample) => void;
    signal: AbortSignal;
  }
): void => {
  const { clientX, pointerId } = press;
  let hasIntent = intentPx === 0;
  const handleMove = (event: PointerEvent) => {
    if (event.pointerId !== pointerId) {
      return;
    }

    hasIntent ||= Math.abs(event.clientX - clientX) >= intentPx;

    if (hasIntent) {
      onMove(event);
    }
  };
  const handleEnd = (event: PointerEvent) => {
    if (event.pointerId === pointerId) {
      onEnd(event);
    }
  };

  window.addEventListener('pointermove', handleMove, { signal });
  window.addEventListener('pointerup', handleEnd, { signal });
  window.addEventListener('pointercancel', handleEnd, { signal });
};

export const SCRUBBER_FRAME_CSS = {
  ...scrubberInteraction,
  alignItems: 'center',
  borderColor: 'border',
  borderRadius: 'sm',
  borderWidth: '1px',
  cursor: 'ew-resize',
  display: 'flex',
  h: 'control.md',
  minW: '0',
  overflow: 'hidden',
  position: 'relative',
  textStyle: 'md',
  touchAction: 'pan-y',
  userSelect: 'none',
  w: 'full',
  _disabled: { cursor: 'not-allowed', opacity: 0.5 },
  '&[data-dragging]': { borderColor: 'border.emphasized' },
  '& [data-part="fill"]': {
    bg: 'bg.hover',
    borderRadius: `calc({radii.sm} - ${1 + FILL_INSET_PX}px)`,
    insetBlock: `${FILL_INSET_PX}px`,
    insetInlineStart: `${FILL_INSET_PX}px`,
    pointerEvents: 'none',
    position: 'absolute',
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'width',
  },
  '& [data-part="ticks"]': {
    color: 'fg.muted',
    h: '6px',
    insetInline: `${TRACK_INSET_PX}px`,
    opacity: 0,
    pointerEvents: 'none',
    position: 'absolute',
    top: 'calc(50% - 3px)',
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'opacity',
  },
  '&:hover:not([data-disabled]) [data-part="ticks"], &[data-dragging] [data-part="ticks"]': { opacity: 0.4 },
  '& [data-part="mark"]': {
    borderRadius: 'full',
    boxSize: '5px',
    pointerEvents: 'none',
    position: 'absolute',
    top: '50%',
    transform: 'translate(-50%, -50%)',
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'opacity',
    '&[data-hidden]': { opacity: 0 },
    '&[data-state="under-value"]': { borderColor: 'border.emphasized', borderWidth: '1px' },
    '&[data-state="over-value"]': { bg: 'border.emphasized' },
    '&[data-state="at-value"]': { bg: 'accent.solid' },
  },
  '& [data-part="thumb"]': {
    bg: 'fg.muted',
    borderRadius: 'full',
    h: '3.5',
    pointerEvents: 'none',
    position: 'absolute',
    top: '50%',
    transform: 'translate(-50%, -50%)',
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'left, background, opacity',
    w: '2px',
    '&[data-under-text]': { opacity: 0.3 },
  },
  '&:hover [data-part="thumb"]': { bg: 'fg' },
  '&[data-dragging] [data-part="fill"]': { transitionProperty: 'none' },
  '&[data-dragging] [data-part="thumb"]': { transitionProperty: 'opacity' },
  '& [data-part="slider"]': { inset: 0, outline: 'none', position: 'absolute' },
  // The hint follows the label as its own flex item and takes the label's font to line up with it.
  [`& ${FEATURE_HINT_ANCHOR_SELECTOR}`]: { fontSize: fieldLabelRecipe.base?.fontSize },
  '& [data-part="label"]': {
    ...fieldLabelRecipe.base,
    flexShrink: 1,
    minW: '0',
    overflow: 'hidden',
    ps: INSIDE_LABEL_INSET,
    position: 'relative',
    textOverflow: 'ellipsis',
    textShadow: SCRUBBER_TEXT_SHADOW,
    whiteSpace: 'nowrap',
  },
  '& [data-part="value"]': {
    alignSelf: 'stretch',
    appearance: 'none',
    bg: 'transparent',
    border: 0,
    color: 'fg',
    cursor: 'text',
    flexShrink: 0,
    font: 'inherit',
    fontFamily: 'mono',
    fontVariantNumeric: 'tabular-nums',
    marginInlineStart: 'auto',
    minW: '0',
    outline: 'none',
    p: 0,
    pe: '3',
    position: 'relative',
    ps: '2',
    textAlign: 'end',
    textShadow: SCRUBBER_TEXT_SHADOW,
    whiteSpace: 'nowrap',
  },
  '& input[data-part="value"]': { flex: 1, userSelect: 'text', w: 'full' },
};
