import type { BoxProps } from '@chakra-ui/react';
import type { FocusEvent, KeyboardEvent, PointerEvent as ReactPointerEvent } from 'react';

import { Box } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Tooltip } from '@platform/ui/Tooltip';
import { fieldLabelRecipe, scrubberInteraction } from '@theme/recipes';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** Keeps the whole handle inside the frame at either end. */
const PAD_INSET_PX = 9;
const POINT_SNAP_PX = 7;
/** A press that landed on a point stays there until the pointer has clearly left. */
const POINT_HOLD_PX = 3;
const COARSE_STEP_MULTIPLIER = 10;
/** Ten steps would cross half of a short axis, so a coarse step never covers more than this share of it. */
const COARSE_STEP_MAX_SHARE = 0.25;

type Axis = 'x' | 'y';

export type XYPadValue = { x: number; y: number };

export type XYPadAxis = { label: string; min: number; max: number; step: number };

export type XYPadPoint = XYPadValue & { id: string; label: string };

/** A drag or held-key run of `onChange` calls; settling ends it and reports its final value once. */
type Gesture = { readonly kind: 'drag' | 'keys'; latest: XYPadValue; settle: () => void };

type PointerSample = { clientX: number; clientY: number };

const KEY_MOVES: Partial<Record<string, { axis: Axis; direction: 1 | -1 }>> = {
  ArrowDown: { axis: 'y', direction: -1 },
  ArrowLeft: { axis: 'x', direction: -1 },
  ArrowRight: { axis: 'x', direction: 1 },
  ArrowUp: { axis: 'y', direction: 1 },
};

type OwnProps = {
  x: XYPadAxis;
  y: XYPadAxis;
  /** A coordinate outside its axis is drawn at the edge and kept until that axis is edited. */
  value: XYPadValue;
  defaultValue: XYPadValue;
  /** Named positions; a press near one lands exactly on it. */
  points?: readonly XYPadPoint[];
  disabled?: boolean;
  /** Fires per step of a gesture. A drag keeps the handler it started with, so patch-style handlers only. */
  onChange: (value: XYPadValue) => void;
  /** Once per gesture that called `onChange`, a cancelled one included. */
  onChangeEnd?: (value: XYPadValue) => void;
};

export type XYPadProps = OwnProps & Omit<BoxProps, keyof OwnProps | 'children'>;

const clamp = (value: number, min: number, max: number): number => Math.min(max, Math.max(min, value));

const snapToStep = (raw: number, { max, min, step }: XYPadAxis): number => {
  const decimals = Math.max(...[step, min].map((part) => String(part).split('.')[1]?.length ?? 0));

  return clamp(Number((min + Math.round((raw - min) / step) * step).toFixed(decimals)), min, max);
};

const coarseStep = ({ max, min, step }: XYPadAxis): number => {
  const cap = Math.floor(((max - min) * COARSE_STEP_MAX_SHARE) / step);

  return step * clamp(cap, 1, COARSE_STEP_MULTIPLIER);
};

const fractionOf = (value: number, { max, min }: XYPadAxis): number =>
  max > min ? clamp((value - min) / (max - min), 0, 1) : 0;

const isSame = (a: XYPadValue, b: XYPadValue): boolean => a.x === b.x && a.y === b.y;

const distance = (a: PointerSample, b: PointerSample): number =>
  Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);

const trackPosition = (fraction: number): string =>
  `calc(${PAD_INSET_PX}px + ${fraction} * (100% - ${PAD_INSET_PX * 2}px))`;

const ROOT_CSS = {
  ...scrubberInteraction,
  aspectRatio: '1',
  borderColor: 'border',
  borderRadius: 'sm',
  borderWidth: '1px',
  cursor: 'crosshair',
  overflow: 'hidden',
  position: 'relative',
  touchAction: 'none',
  userSelect: 'none',
  _disabled: { cursor: 'not-allowed', opacity: 0.5 },
  '&[data-dragging]': { borderColor: 'border.emphasized' },
  '& [data-part="center"]': { bg: 'border.subtle', pointerEvents: 'none', position: 'absolute' },
  // The lines stop short of the axis labels.
  '& [data-part="center"][data-axis="x"]': { h: '1px', insetInline: '18px 0', top: '50%' },
  '& [data-part="center"][data-axis="y"]': { insetBlock: '0 18px', left: '50%', w: '1px' },
  '& [data-part="axis-label"]': {
    ...fieldLabelRecipe.base,
    lineHeight: '1.3',
    overflow: 'hidden',
    pointerEvents: 'none',
    position: 'absolute',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  '& [data-part="axis-label"][data-axis="x"]': { bottom: '0.5', insetInlineEnd: '1.5', maxW: '75%' },
  '& [data-part="axis-label"][data-axis="y"]': {
    insetInlineStart: '0.5',
    maxH: '75%',
    top: '1.5',
    transform: 'rotate(180deg)',
    writingMode: 'vertical-rl',
  },
  '& [data-part="point"]': {
    alignItems: 'center',
    boxSize: '13px',
    display: 'flex',
    justifyContent: 'center',
    position: 'absolute',
    transform: 'translate(-50%, -50%)',
    _before: { bg: 'border.emphasized', borderRadius: 'full', boxSize: '5px', content: '""' },
    '&[data-active]::before': { bg: 'accent.solid' },
  },
  '& [data-part="handle"]': {
    borderColor: 'fg.muted',
    borderRadius: 'full',
    borderWidth: '2px',
    boxSize: '13px',
    pointerEvents: 'none',
    position: 'absolute',
    transform: 'translate(-50%, -50%)',
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'left, top, border-color',
  },
  '&:hover [data-part="handle"]': { borderColor: 'fg' },
  '&[data-dragging] [data-part="handle"], &:has([data-part="slider"]:focus-visible) [data-part="handle"]': {
    borderColor: 'accent.solid',
  },
  '&[data-dragging] [data-part="handle"]': { transitionProperty: 'none' },
  '& [data-part="slider"]': { inset: 0, outline: 'none', pointerEvents: 'none', position: 'absolute' },
};

export const XYPad = ({
  defaultValue,
  disabled = false,
  onChange,
  onChangeEnd,
  points,
  value,
  x,
  y,
  ...boxProps
}: XYPadProps) => {
  const { t } = useTranslation();
  const sliderRefs = useRef<Record<Axis, HTMLDivElement | null>>({ x: null, y: null });
  const gestureRef = useRef<Gesture | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  // The pad is one tab stop: the axis last used takes it, and arrows move focus to the axis they change.
  const [tabAxis, setTabAxis] = useState<Axis>('x');

  useMountEffect(() => () => gestureRef.current?.settle());

  const positionOf = (target: XYPadValue) => ({
    left: trackPosition(fractionOf(target.x, x)),
    top: trackPosition(1 - fractionOf(target.y, y)),
  });

  const commitValue = useCallback(
    (next: XYPadValue) => {
      gestureRef.current?.settle();

      if (!isSame(next, value)) {
        onChange(next);
        onChangeEnd?.(next);
      }
    },
    [onChange, onChangeEnd, value]
  );

  const stepTo = useCallback(
    (next: XYPadValue) => {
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

      const keys: Gesture = {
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
    [onChange, onChangeEnd, value]
  );

  const handlePointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (disabled || event.button !== 0) {
        return;
      }

      event.preventDefault();
      sliderRefs.current[tabAxis]?.focus({ preventScroll: true });
      gestureRef.current?.settle();

      const root = event.currentTarget;
      const rect = root.getBoundingClientRect();
      const width = Math.max(1, rect.width - PAD_INSET_PX * 2);
      const height = Math.max(1, rect.height - PAD_INSET_PX * 2);
      const valueAt = ({ clientX, clientY }: PointerSample): XYPadValue => ({
        x: snapToStep(x.min + ((clientX - rect.left - PAD_INSET_PX) / width) * (x.max - x.min), x),
        y: snapToStep(y.max - ((clientY - rect.top - PAD_INSET_PX) / height) * (y.max - y.min), y),
      });
      const pointerAt = (target: XYPadValue): PointerSample => ({
        clientX: rect.left + PAD_INSET_PX + fractionOf(target.x, x) * width,
        clientY: rect.top + PAD_INSET_PX + (1 - fractionOf(target.y, y)) * height,
      });
      const press: PointerSample = { clientX: event.clientX, clientY: event.clientY };
      const pressedPoint = points
        ?.map((point) => ({ point, reach: distance(pointerAt(point), press) }))
        .filter(({ reach }) => reach <= POINT_SNAP_PX)
        .sort((a, b) => a.reach - b.reach)[0]?.point;
      const session = new AbortController();
      let moved = false;
      let isHeld = pressedPoint !== undefined;
      let last = press;
      /** Where the pointer and value were when Shift went down. */
      let lock: { from: PointerSample; value: XYPadValue } | null = null;
      const drag: Gesture = {
        kind: 'drag',
        latest: value,
        settle: () => {
          session.abort();
          if (gestureRef.current === drag) {
            gestureRef.current = null;
          }
          setIsDragging(false);
          if (moved) {
            onChangeEnd?.(drag.latest);
          }
        },
      };
      const apply = (next: XYPadValue) => {
        if (!isSame(next, drag.latest)) {
          drag.latest = next;
          moved = true;
          onChange(next);
        }
      };

      gestureRef.current = drag;
      setIsDragging(true);

      // Pointer capture preserves drag cursor/hover isolation; window listeners cover capture failure.
      try {
        root.setPointerCapture(event.pointerId);
      } catch {
        // No capture available: fall through to the window listeners.
      }

      const move = (pointer: PointerEvent) => {
        if (pointer.pointerId !== event.pointerId) {
          return;
        }

        lock = pointer.shiftKey ? (lock ?? { from: last, value: drag.latest }) : null;
        last = { clientX: pointer.clientX, clientY: pointer.clientY };

        if (isHeld && distance(last, press) <= POINT_HOLD_PX) {
          return;
        }

        isHeld = false;
        const next = valueAt(last);

        if (!lock) {
          apply(next);
          return;
        }

        const isHorizontal = Math.abs(last.clientX - lock.from.clientX) >= Math.abs(last.clientY - lock.from.clientY);

        apply(isHorizontal ? { x: next.x, y: lock.value.y } : { x: lock.value.x, y: next.y });
      };
      const end = (pointer: PointerEvent) => {
        if (pointer.pointerId === event.pointerId) {
          drag.settle();
        }
      };
      const cancel = (key: globalThis.KeyboardEvent) => {
        if (key.key === 'Escape') {
          key.preventDefault();
          key.stopImmediatePropagation();
          apply(value);
          drag.settle();
        }
      };

      window.addEventListener('pointermove', move, { signal: session.signal });
      window.addEventListener('pointerup', end, { signal: session.signal });
      window.addEventListener('pointercancel', end, { signal: session.signal });
      // Capture, so Escape ends the drag before a dialog or hotkey takes it.
      window.addEventListener('keydown', cancel, { capture: true, signal: session.signal });

      apply(pressedPoint ? { x: pressedPoint.x, y: pressedPoint.y } : valueAt(press));
    },
    [disabled, onChange, onChangeEnd, points, tabAxis, value, x, y]
  );

  const handleDoubleClick = useCallback(() => {
    if (!disabled) {
      commitValue(defaultValue);
    }
  }, [commitValue, defaultValue, disabled]);

  // Consume handled keys so the window hotkey runtime cannot also run them.
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (disabled || event.altKey || event.ctrlKey || event.metaKey) {
        return;
      }

      const move = KEY_MOVES[event.key];

      if (!move && event.key !== 'Home' && event.key !== 'Backspace' && event.key !== 'Delete') {
        return;
      }

      event.preventDefault();
      event.stopPropagation();

      // A drag owns the value until it ends.
      if (gestureRef.current?.kind === 'drag') {
        return;
      }

      if (!move) {
        commitValue(defaultValue);
        return;
      }

      const axis = move.axis === 'x' ? x : y;
      const size = event.shiftKey ? coarseStep(axis) : axis.step;
      const next = snapToStep(clamp(value[move.axis], axis.min, axis.max) + move.direction * size, axis);

      stepTo({ ...value, [move.axis]: next });
      sliderRefs.current[move.axis]?.focus({ preventScroll: true });
    },
    [commitValue, defaultValue, disabled, stepTo, value, x, y]
  );

  const settleKeys = useCallback(() => {
    if (gestureRef.current?.kind === 'keys') {
      gestureRef.current.settle();
    }
  }, []);
  const handleKeyUp = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (KEY_MOVES[event.key]) {
        settleKeys();
      }
    },
    [settleKeys]
  );
  const handleBlur = useCallback(
    (event: FocusEvent<HTMLDivElement>) => {
      if (!event.currentTarget.contains(event.relatedTarget)) {
        settleKeys();
      }
    },
    [settleKeys]
  );
  const focusX = useCallback(() => setTabAxis('x'), []);
  const focusY = useCallback(() => setTabAxis('y'), []);
  const attachX = useCallback((element: HTMLDivElement | null) => {
    sliderRefs.current.x = element;
  }, []);
  const attachY = useCallback((element: HTMLDivElement | null) => {
    sliderRefs.current.y = element;
  }, []);

  const activePoint = points?.find((point) => isSame(point, value));
  const sliderProps = (name: Axis, axis: XYPadAxis) => ({
    'aria-disabled': disabled || undefined,
    'aria-label': axis.label,
    'aria-valuemax': Math.max(axis.max, value[name]),
    'aria-valuemin': Math.min(axis.min, value[name]),
    'aria-valuenow': value[name],
    'aria-valuetext': activePoint
      ? t('common.xyPad.valueAtPoint', { point: activePoint.label, value: value[name] })
      : String(value[name]),
    'data-part': 'slider',
    role: 'slider',
    tabIndex: !disabled && tabAxis === name ? 0 : -1,
  });

  return (
    <Box
      aria-label={t('common.xyPad.label', { x: x.label, y: y.label })}
      css={ROOT_CSS}
      data-disabled={disabled ? '' : undefined}
      data-dragging={isDragging ? '' : undefined}
      data-scope="xy-pad"
      role="group"
      {...boxProps}
      onBlur={handleBlur}
      onDoubleClick={handleDoubleClick}
      onKeyDown={handleKeyDown}
      onKeyUp={handleKeyUp}
      onPointerDown={handlePointerDown}
    >
      <div data-axis="x" data-part="center" />
      <div data-axis="y" data-part="center" />
      <span aria-hidden data-axis="x" data-part="axis-label">
        {x.label}
      </span>
      <span aria-hidden data-axis="y" data-part="axis-label">
        {y.label}
      </span>
      {points?.map((point) => (
        <Tooltip key={point.id} content={point.label} placement="top">
          <span data-active={point === activePoint ? '' : undefined} data-part="point" style={positionOf(point)} />
        </Tooltip>
      ))}
      <div data-part="handle" style={positionOf(value)} />
      <div ref={attachX} {...sliderProps('x', x)} aria-orientation="horizontal" onFocus={focusX} />
      <div ref={attachY} {...sliderProps('y', y)} aria-orientation="vertical" onFocus={focusY} />
    </Box>
  );
};
