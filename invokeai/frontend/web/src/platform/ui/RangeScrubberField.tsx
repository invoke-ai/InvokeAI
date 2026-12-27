import type { BoxProps } from '@chakra-ui/react';
import type { FeatureHintId } from '@platform/ui/hints';
import type {
  KeyboardEvent,
  PointerEvent as ReactPointerEvent,
  MouseEvent as ReactMouseEvent,
  RefCallback,
  RefObject,
} from 'react';

import { Box, VisuallyHidden } from '@chakra-ui/react';
import { FEATURE_HINT_FIELD_PROPS, FeatureHint } from '@platform/ui/hints';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  capturePointer,
  clamp,
  COARSE_STEP_MULTIPLIER,
  countDecimals,
  FILL_INSET_PX,
  FILL_OVERHANG_PX,
  FINE_DRAG_RATIO,
  followPointer,
  getTicksBackground,
  getTickValues,
  isValueTarget,
  nearestStop,
  type PointerSample,
  roundTo,
  SCRUBBER_FRAME_CSS,
  type ScrubberGesture,
  TOUCH_INTENT_PX,
  TRACK_INSET_PX,
  trackPosition,
  useScrubberGesture,
  useScrubberText,
} from './scrubberCore';
import { ScrubberValueEditor } from './ScrubberValueEditor';

/** How far either side of an end a press still grabs that end. */
const END_GRAB_PX = 10;
/** The middle keeps this much to grab however narrow the band is. */
const MIN_BAND_GRAB_PX = 8;
/** A press on a value opens its editor on release unless it travelled this far, so the text never blocks a drag. */
const VALUE_DRAG_INTENT_PX = 3;

export type ScrubberRange = [start: number, end: number];
type RangeEnd = 'end' | 'start';
type DragTarget = RangeEnd | 'band';
type Zone = { isOutside: boolean; target: DragTarget };

type OwnProps = {
  /** Names the pair; each end has its own name. */
  label: string;
  labelHidden?: boolean;
  startLabel: string;
  endLabel: string;
  value: Readonly<ScrubberRange>;
  min: number;
  max: number;
  step: number;
  /** The ends never come closer than this; one step unless given. */
  minGap?: number;
  /** Typed numbers are the value times this, so a 0–1 fraction shown as a percentage is typed as one. */
  inputScale?: number;
  /** Double-clicking the band, Backspace and Delete restore it. */
  defaultValue?: Readonly<ScrubberRange>;
  disabled?: boolean;
  hint?: FeatureHintId;
  formatValue?: (value: number) => string;
  /** Fires per step of a gesture. A drag keeps the handler it started with, so patch-style handlers only. */
  onChange: (value: ScrubberRange) => void;
  /** Once per gesture that called `onChange`, unless Escape cancelled it; a drag keeps its first handler. */
  onChangeEnd?: (value: ScrubberRange) => void;
  /** Ends a gesture Escape cancelled, after `onChange` restored the value it started from. */
  onChangeCancel?: (value: ScrubberRange) => void;
};

export type RangeScrubberFieldProps = OwnProps &
  Omit<BoxProps, keyof OwnProps | 'children' | 'css' | 'defaultValue' | 'onChange'>;

const isSameRange = (a: Readonly<ScrubberRange>, b: Readonly<ScrubberRange>): boolean => a[0] === b[0] && a[1] === b[1];

const readEnd = (element: HTMLElement): RangeEnd => (element.dataset.end === 'end' ? 'end' : 'start');

/** Drops the floating-point noise of adding a gap or scaling a percentage, and nothing a person typed. */
const denoise = (value: number): number => roundTo(value, 10);

const toTyped = (value: number, inputScale: number): number => denoise(value * inputScale);

/** What a press at `x` would grab; outside the band it is the nearest end, which then moves there. */
const getZone = (x: number, startX: number, endX: number): Zone => {
  const center = (startX + endX) / 2;
  const bandHalf = Math.max((endX - startX) / 2 - END_GRAB_PX, MIN_BAND_GRAB_PX / 2);

  if (Math.abs(x - center) <= bandHalf) {
    return { isOutside: false, target: 'band' };
  }

  return x < center
    ? { isOutside: x < Math.min(startX, center - bandHalf) - END_GRAB_PX, target: 'start' }
    : { isOutside: x > Math.max(endX, center + bandHalf) + END_GRAB_PX, target: 'end' };
};

const ROOT_CSS = {
  ...SCRUBBER_FRAME_CSS,
  '&[data-zone="band"]': { cursor: 'grab' },
  '&[data-dragging="band"]': { cursor: 'grabbing' },
  '&[data-dragging="start"], &[data-dragging="end"]': { cursor: 'ew-resize' },
  '& [data-part="fill"]': { ...SCRUBBER_FRAME_CSS['& [data-part="fill"]'], transitionProperty: 'left, right' },
  '& [data-part="slider"]': { insetBlock: 0, outline: 'none', position: 'absolute', w: 0 },
  [[
    '&[data-dragging="band"] [data-part="thumb"]',
    '&[data-dragging="start"] [data-end="start"] [data-part="thumb"]',
    '&[data-dragging="end"] [data-end="end"] [data-part="thumb"]',
    '& [data-part="slider"]:focus-visible [data-part="thumb"]',
  ].join(', ')]: { bg: 'accent.solid' },
  // The colored thumb is what tells which end has the keyboard.
  '& [data-part="slider"]:focus-visible [data-under-text]': { opacity: 0.7 },
  '& [data-part="separator"]': {
    color: 'fg.muted',
    pointerEvents: 'none',
    position: 'relative',
    px: '1',
    textShadow: SCRUBBER_FRAME_CSS['& [data-part="value"]'].textShadow,
  },
  '& [data-part="separator"] + [data-part="value"]': { marginInlineStart: 0, ps: 0 },
  '& [data-part="value"][data-end="start"]': { pe: 0 },
  '&[data-label-hidden] [data-part="value"][data-end="start"]': {
    marginInlineEnd: 'auto',
    marginInlineStart: 0,
    pe: '2',
    ps: '3',
    textAlign: 'start',
  },
  // A value reads as text to edit, except where a press would rather grab the handle or band beneath it.
  [[
    '&[data-zone="start"] [data-part="value"]',
    '&[data-zone="end"] [data-part="value"]',
    '&[data-zone="band"]:has([data-under-text]) [data-part="value"]',
    '&[data-dragging] [data-part="value"]',
  ].join(', ')]: { cursor: 'inherit' },
  '& input[data-part="value"]': { flex: 'none', userSelect: 'text' },
};

/** The two-ended ScrubberField: drag an end to resize the range, or its filled middle to move it as a whole. */
export const RangeScrubberField = ({
  defaultValue,
  disabled = false,
  endLabel,
  formatValue = String,
  hint,
  inputScale = 1,
  label,
  labelHidden = false,
  max,
  min,
  minGap,
  onChange,
  onChangeCancel,
  onChangeEnd,
  startLabel,
  step,
  value,
  ...boxProps
}: RangeScrubberFieldProps) => {
  const labelId = `${useId()}-label`;
  const [start, end] = value;
  const range = useMemo<ScrubberRange>(() => [start, end], [end, start]);
  const gap = minGap ?? step;
  const span = max - min;
  const startRef = useRef<HTMLDivElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const { commitValue, gestureRef, settleKeys, settleKeyUp, stepTo } = useScrubberGesture<ScrubberRange>({
    isSame: isSameRange,
    onChange,
    onChangeEnd,
    value: range,
  });
  const [edit, setEdit] = useState<{ draft: string; end: RangeEnd; selectAll: boolean } | null>(null);
  const [dragging, setDragging] = useState<DragTarget | null>(null);
  const [hoverZone, setHoverZone] = useState<DragTarget | 'outside' | null>(null);
  // Whether the last two presses landed outside the band: a double-click there moves an end, it does not reset.
  const pressesOutsideRef = useRef<[boolean, boolean]>([false, false]);
  // A drag that began on a value must not open its editor on release.
  const hasDraggedRef = useRef(false);

  const decimals = Math.max(countDecimals(step), countDecimals(min));
  const toTrack = useCallback((target: number): number => (span > 0 ? (target - min) / span : 0), [min, span]);
  const fractionOf = useCallback((target: number): number => clamp(toTrack(target), 0, 1), [toTrack]);
  const ticks = useMemo(() => getTickValues(min, max, step), [max, min, step]);
  // Bounds stretch to a stored value beyond them, so it can only be brought back, never jumps.
  const limitsOf = useCallback(
    (side: RangeEnd): ScrubberRange =>
      side === 'start'
        ? [Math.min(min, start), Math.max(denoise(end - gap), start)]
        : [Math.min(denoise(start + gap), end), Math.max(max, end)],
    [end, gap, max, min, start]
  );
  const resizeTo = useCallback(
    (side: RangeEnd, target: number): ScrubberRange => {
      const next = clamp(target, ...limitsOf(side));

      return side === 'start' ? [next, end] : [start, next];
    },
    [end, limitsOf, start]
  );
  const moveBy = useCallback(
    (delta: number): ScrubberRange => {
      const bounded = clamp(delta, Math.min(min - start, 0), Math.max(max - end, 0));
      const precision = Math.max(decimals, countDecimals(start), countDecimals(end));

      return [roundTo(start + bounded, precision), roundTo(end + bounded, precision)];
    },
    [decimals, end, max, min, start]
  );

  const zoneAt = useCallback(
    (root: HTMLElement, clientX: number): Zone => {
      const rect = root.getBoundingClientRect();
      const xOf = (target: number) => TRACK_INSET_PX + fractionOf(target) * (rect.width - TRACK_INSET_PX * 2);

      return getZone(clientX - rect.left, xOf(start), xOf(end));
    },
    [end, fractionOf, start]
  );

  const handlePointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (disabled || event.button !== 0 || edit) {
        return;
      }

      const root = event.currentTarget;
      const rect = root.getBoundingClientRect();
      const trackLeft = rect.left + TRACK_INSET_PX;
      const trackWidth = Math.max(1, rect.width - TRACK_INSET_PX * 2);
      const trackAt = (clientX: number): number => (clientX - trackLeft) / trackWidth;
      const { isOutside, target } = zoneAt(root, event.clientX);
      const isValuePress = isValueTarget(event.target);
      const isTouch = event.pointerType === 'touch';
      const session = new AbortController();
      const anchorOf = ([low, high]: ScrubberRange): number => toTrack(target === 'end' ? high : low);
      let isActive = false;
      let moved = false;
      // Re-anchor on sensitivity changes so toggling Shift mid-drag does not jump.
      let anchor = {
        clientX: event.clientX,
        ratio: event.shiftKey ? FINE_DRAG_RATIO : 1,
        track: isOutside ? trackAt(event.clientX) : anchorOf(range),
      };

      gestureRef.current?.settle();
      pressesOutsideRef.current = [pressesOutsideRef.current[1], isOutside];
      hasDraggedRef.current = false;

      const finish = (isCancelled: boolean) => {
        session.abort();
        if (gestureRef.current === drag) {
          gestureRef.current = null;
        }
        setDragging(null);

        if (!moved) {
          return;
        }

        if (isCancelled) {
          if (!isSameRange(drag.latest, range)) {
            onChange(range);
          }
          onChangeCancel?.(range);
        } else {
          onChangeEnd?.(drag.latest);
        }
      };
      const drag: ScrubberGesture<ScrubberRange> = { kind: 'drag', latest: range, settle: () => finish(false) };
      const activate = () => {
        isActive = true;
        hasDraggedRef.current = true;
        setDragging(target);
        capturePointer(root, event.pointerId);

        // Moving the band keeps the keyboard on whichever end already has it.
        if (target !== 'band' || document.activeElement !== endRef.current) {
          (target === 'end' ? endRef : startRef).current?.focus({ preventScroll: true });
        }
      };
      const resolve = (pointer: PointerSample): ScrubberRange => {
        const ratio = pointer.shiftKey ? FINE_DRAG_RATIO : 1;

        if (anchor.ratio !== ratio) {
          anchor = { clientX: pointer.clientX, ratio, track: anchorOf(drag.latest) };
        }

        const track = anchor.track + (trackAt(pointer.clientX) - trackAt(anchor.clientX)) * ratio;
        const raw = track * span;

        if (pointer.altKey) {
          const snap = (at: number) => nearestStop(at, [min, ...ticks, max], toTrack);

          if (target !== 'band') {
            return resizeTo(target, snap(track));
          }

          // Whichever end is closer to a stop takes it; the other keeps its distance.
          const low = min + raw;
          const high = low + end - start;
          const toLow = snap(track) - low;
          const toHigh = snap(toTrack(high)) - high;

          return moveBy(low - start + (Math.abs(toHigh) < Math.abs(toLow) ? toHigh : toLow));
        }

        return target === 'band'
          ? moveBy(Math.round((min + raw - start) / step) * step)
          : resizeTo(target, roundTo(min + Math.round(raw / step) * step, decimals));
      };
      const apply = (pointer: PointerSample) => {
        if (!isActive) {
          activate();
        }

        const next = resolve(pointer);

        if (!isSameRange(next, drag.latest)) {
          drag.latest = next;
          moved = true;
          onChange(next);
        }
      };

      gestureRef.current = drag;

      if (!isValuePress) {
        event.preventDefault();

        if (!isTouch) {
          activate();

          if (isOutside) {
            apply(event);
          }
        }
      }

      followPointer(event, {
        intentPx: isTouch ? TOUCH_INTENT_PX : isValuePress ? VALUE_DRAG_INTENT_PX : 0,
        onEnd: ({ type }) => {
          // A tap has no hover or press feedback to start from, so it moves the end only once it proved not to be a pan.
          if (isTouch && isOutside && !isValuePress && !isActive && type === 'pointerup') {
            apply(event);
          }
          finish(false);
        },
        onMove: apply,
        signal: session.signal,
      });
      window.addEventListener(
        'keydown',
        (keyEvent) => {
          if (keyEvent.key === 'Escape' && isActive) {
            keyEvent.preventDefault();
            keyEvent.stopImmediatePropagation();
            finish(true);
          }
        },
        { capture: true, signal: session.signal }
      );
    },
    [
      decimals,
      disabled,
      edit,
      gestureRef,
      end,
      max,
      min,
      moveBy,
      onChange,
      onChangeCancel,
      onChangeEnd,
      range,
      resizeTo,
      span,
      start,
      step,
      ticks,
      toTrack,
      zoneAt,
    ]
  );

  const handlePointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (!disabled && !dragging) {
        const zone = zoneAt(event.currentTarget, event.clientX);

        setHoverZone(zone.isOutside ? 'outside' : zone.target);
      }
    },
    [disabled, dragging, zoneAt]
  );

  const reset = useCallback(() => {
    if (defaultValue) {
      commitValue([defaultValue[0], defaultValue[1]]);
    }
  }, [commitValue, defaultValue]);
  const handleDoubleClick = useCallback(
    (event: ReactMouseEvent<HTMLDivElement>) => {
      if (!disabled && !isValueTarget(event.target) && !pressesOutsideRef.current.includes(true)) {
        reset();
      }
    },
    [disabled, reset]
  );

  const startEditing = useCallback(
    (side: RangeEnd, typed?: string) => {
      const current = toTyped(side === 'start' ? start : end, inputScale);

      setEdit({ draft: typed ?? String(current), end: side, selectAll: typed === undefined });
    },
    [end, inputScale, start]
  );
  const finishEditing = useCallback(
    (typed: number | null, restoreFocus: boolean) => {
      if (!edit) {
        return;
      }

      setEdit(null);

      if (restoreFocus) {
        (edit.end === 'start' ? startRef : endRef).current?.focus({ preventScroll: true });
      }

      // An untouched draft must not clamp a stored value that lies beyond the bounds.
      if (typed !== null && typed !== toTyped(edit.end === 'start' ? start : end, inputScale)) {
        commitValue(resizeTo(edit.end, denoise(typed / inputScale)));
      }
    },
    [commitValue, edit, end, inputScale, resizeTo, start]
  );

  // Consume handled keys so the window hotkey runtime cannot also treat editor-opening digits as commands.
  const handleSliderKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (disabled || event.ctrlKey || event.metaKey) {
        return;
      }

      const side = readEnd(event.currentTarget);
      const current = side === 'start' ? start : end;
      let next: ScrubberRange | null = null;

      switch (event.key) {
        case 'ArrowRight':
        case 'ArrowUp':
        case 'ArrowLeft':
        case 'ArrowDown':
        case 'PageUp':
        case 'PageDown': {
          const direction = event.key === 'ArrowRight' || event.key === 'ArrowUp' || event.key === 'PageUp' ? 1 : -1;
          const isCoarse = event.shiftKey || event.key === 'PageUp' || event.key === 'PageDown';
          const delta = direction * step * (isCoarse ? COARSE_STEP_MULTIPLIER : 1);

          next = event.altKey ? moveBy(delta) : resizeTo(side, roundTo(current + delta, decimals));
          break;
        }
        case 'Home':
          next = event.altKey ? moveBy(min - start) : resizeTo(side, min);
          break;
        case 'End':
          next = event.altKey ? moveBy(max - end) : resizeTo(side, max);
          break;
        case 'Enter':
        case 'F2':
          startEditing(side);
          break;
        case 'Backspace':
        case 'Delete':
          // Owned even without a default: unconsumed, they reach delete hotkeys.
          reset();
          break;
        default:
          if (event.altKey || !/^[\d.-]$/.test(event.key)) {
            return;
          }
          startEditing(side, event.key);
      }

      event.preventDefault();
      event.stopPropagation();

      if (next) {
        stepTo(next);
      }
    },
    [decimals, disabled, end, max, min, moveBy, reset, resizeTo, start, startEditing, step, stepTo]
  );

  const handleValueClick = useCallback(
    (event: ReactMouseEvent<HTMLButtonElement>) => {
      // `detail` is 0 for a click no pointer made.
      if (!disabled && (event.detail === 0 || !hasDraggedRef.current)) {
        startEditing(readEnd(event.currentTarget));
      }
    },
    [disabled, startEditing]
  );

  const { isUnderText, observe, ticksClipPath } = useScrubberText();
  const ticksStyle = { background: getTicksBackground(ticks.map(fractionOf)), clipPath: ticksClipPath };
  const startFraction = fractionOf(start);
  const endFraction = fractionOf(end);
  // At the track's ends the fill meets the frame's inset exactly.
  const overhangSlack = TRACK_INSET_PX - FILL_INSET_PX - FILL_OVERHANG_PX;
  const fillStyle = {
    left: `calc(${trackPosition(startFraction)} - ${FILL_OVERHANG_PX + (1 - startFraction) * overhangSlack}px)`,
    right: `calc(${trackPosition(1 - endFraction)} - ${FILL_OVERHANG_PX + endFraction * overhangSlack}px)`,
  };
  const labelElement = labelHidden ? (
    <VisuallyHidden id={labelId}>{label}</VisuallyHidden>
  ) : (
    <span ref={observe} data-part="label" id={labelId}>
      {label}
    </span>
  );
  const renderSlider = (side: RangeEnd, ref: RefObject<HTMLDivElement | null>, current: number, fraction: number) => {
    const [lower, upper] = limitsOf(side);

    return (
      <div
        ref={ref}
        aria-disabled={disabled || undefined}
        aria-keyshortcuts="Alt+ArrowLeft Alt+ArrowRight"
        aria-label={side === 'start' ? startLabel : endLabel}
        aria-orientation="horizontal"
        aria-valuemax={upper}
        aria-valuemin={lower}
        aria-valuenow={current}
        aria-valuetext={formatValue(current)}
        data-end={side}
        data-part="slider"
        role="slider"
        style={{ left: trackPosition(fraction) }}
        tabIndex={disabled ? -1 : 0}
        onBlur={settleKeys}
        onKeyDown={handleSliderKeyDown}
        onKeyUp={settleKeyUp}
      >
        <div data-part="thumb" data-under-text={isUnderText(fraction) ? '' : undefined} />
      </div>
    );
  };
  const renderValue = (side: RangeEnd, current: number) => (
    <RangeValue
      disabled={disabled}
      edit={edit?.end === side ? edit : null}
      formatted={formatValue(current)}
      label={side === 'start' ? startLabel : endLabel}
      observe={observe}
      side={side}
      onClick={handleValueClick}
      onFinish={finishEditing}
    />
  );

  return (
    <Box
      ref={observe}
      aria-labelledby={labelId}
      css={ROOT_CSS}
      data-disabled={disabled ? '' : undefined}
      data-dragging={dragging ?? undefined}
      data-editing={edit ? '' : undefined}
      data-label-hidden={labelHidden ? '' : undefined}
      data-scope="scrubber"
      data-zone={disabled ? undefined : (hoverZone ?? undefined)}
      role="group"
      {...(hint ? FEATURE_HINT_FIELD_PROPS : undefined)}
      {...boxProps}
      onDoubleClick={handleDoubleClick}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
    >
      <div data-part="fill" style={fillStyle} />
      <div data-part="ticks" style={ticksStyle} />
      {renderSlider('start', startRef, start, startFraction)}
      {renderSlider('end', endRef, end, endFraction)}
      {hint ? <FeatureHint hint={hint}>{labelElement}</FeatureHint> : labelElement}
      {renderValue('start', start)}
      {labelHidden ? null : (
        <span aria-hidden data-part="separator">
          –
        </span>
      )}
      {renderValue('end', end)}
    </Box>
  );
};

const RangeValue = ({
  disabled,
  edit,
  formatted,
  label,
  observe,
  onClick,
  onFinish,
  side,
}: {
  disabled: boolean;
  edit: { draft: string; selectAll: boolean } | null;
  formatted: string;
  label: string;
  observe: RefCallback<HTMLElement>;
  onClick: (event: ReactMouseEvent<HTMLButtonElement>) => void;
  onFinish: (typed: number | null, restoreFocus: boolean) => void;
  side: RangeEnd;
}) => {
  const { t } = useTranslation();
  // Room for the number being replaced and one more digit, beside the field's own padding.
  const editorStyle = useMemo(() => ({ width: `calc(${formatted.length + 1}ch + 1.25rem)` }), [formatted.length]);

  return edit ? (
    <ScrubberValueEditor
      end={side}
      initialDraft={edit.draft}
      label={label}
      selectAll={edit.selectAll}
      style={editorStyle}
      onFinish={onFinish}
    />
  ) : (
    <button
      ref={observe}
      aria-label={t('common.scrubber.editValue', { label, value: formatted })}
      data-end={side}
      data-part="value"
      disabled={disabled}
      tabIndex={-1}
      type="button"
      onClick={onClick}
    >
      {formatted}
    </button>
  );
};
