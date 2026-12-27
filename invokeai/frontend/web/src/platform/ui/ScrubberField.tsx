import type { StackProps } from '@chakra-ui/react';
import type { FeatureHintId } from '@platform/ui/hints';
import type { KeyboardEvent, PointerEvent as ReactPointerEvent, MouseEvent as ReactMouseEvent } from 'react';

import { Box, Stack, Text, VisuallyHidden } from '@chakra-ui/react';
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

const MARK_EPSILON_RATIO = 1e-6;
/** A tick closer to a mark than this share of the track gives way to it. */
const MARK_TICK_CLEARANCE = 0.03;

type ScrubberMarkState = 'at-value' | 'over-value' | 'under-value';

type OwnProps = {
  label: string;
  /** For a row that already shows the label beside the field; it stays the accessible name. */
  labelHidden?: boolean;
  value: number;
  min: number;
  max: number;
  step: number;
  /** Drawn as dots; Alt-drag snaps to them, `defaultValue`, the ticks and both ends of the track. */
  marks?: number[];
  /** Looser clamps for typed and keyboard values (the track bounds apply to scrubbing). */
  inputMin?: number;
  inputMax?: number;
  /** `value`, typing, keys and bounds stay in real units; `log` needs `min > 0`, else the track stays linear. */
  scale?: 'linear' | 'log';
  stepFor?: (value: number, direction: 1 | -1) => number;
  defaultValue?: number;
  disabled?: boolean;
  hint?: FeatureHintId;
  error?: string | null;
  helpText?: string;
  /** Formats the displayed value and its `aria-valuetext`; typing always edits the raw number. */
  formatValue?: (value: number) => string;
  /** Fires per step of a gesture. A drag keeps the handler it started with, so patch-style handlers only. */
  onChange: (value: number) => void;
  /** Once per gesture that called `onChange`, so previews can record one undo step; a drag keeps its first handler. */
  onChangeEnd?: (value: number) => void;
};

export type ScrubberFieldProps = OwnProps & Omit<StackProps, keyof OwnProps | 'children' | 'defaultValue' | 'onChange'>;

const isSameValue = (a: number, b: number): boolean => a === b;

const ROOT_CSS = {
  ...SCRUBBER_FRAME_CSS,
  '&[data-dragging] [data-part="thumb"], &:has([data-part="slider"]:focus-visible) [data-part="thumb"]': {
    bg: 'accent.solid',
  },
};

export const ScrubberField = ({
  defaultValue,
  disabled = false,
  error,
  formatValue,
  helpText,
  hint,
  inputMax,
  inputMin,
  label,
  labelHidden = false,
  marks,
  max,
  min,
  onChange,
  onChangeEnd,
  scale = 'linear',
  step,
  stepFor,
  value,
  ...stackProps
}: ScrubberFieldProps) => {
  const { t } = useTranslation();
  const id = useId();
  const labelId = `${id}-label`;
  const messageId = `${id}-message`;
  const sliderRef = useRef<HTMLDivElement>(null);
  const { commitValue, gestureRef, settleKeys, settleKeyUp, stepTo } = useScrubberGesture({
    isSame: isSameValue,
    onChange,
    onChangeEnd,
    value,
  });
  const [edit, setEdit] = useState<{ draft: string; selectAll: boolean } | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  // A log track needs a positive minimum; without one it falls back to linear rather than produce NaN.
  const isLog = scale === 'log' && min > 0;
  const span = isLog ? Math.log(max / min) : max - min;
  const decimals = Math.max(countDecimals(step), countDecimals(min));
  const typedMin = inputMin ?? min;
  const typedMax = inputMax ?? max;
  const snapToStep = useCallback(
    (raw: number, lower: number, upper: number): number =>
      clamp(roundTo(min + Math.round((raw - min) / step) * step, decimals), lower, upper),
    [decimals, min, step]
  );
  // Unclamped, so a drag anchored beyond either end still moves relative to the real value.
  const toTrack = useCallback(
    (target: number): number => {
      if (!(span > 0)) {
        return 0;
      }

      if (isLog) {
        return target > 0 ? Math.log(target / min) / span : Number.NEGATIVE_INFINITY;
      }

      return (target - min) / span;
    },
    [isLog, min, span]
  );
  const fromTrack = useCallback(
    (track: number): number => (isLog ? min * Math.exp(track * span) : min + track * span),
    [isLog, min, span]
  );
  const fractionOf = useCallback((target: number): number => clamp(toTrack(target), 0, 1), [toTrack]);
  const valueFraction = fractionOf(value);
  const thumbPosition = trackPosition(valueFraction);
  const fillOverhang =
    FILL_OVERHANG_PX - FILL_INSET_PX + valueFraction * (TRACK_INSET_PX - FILL_INSET_PX - FILL_OVERHANG_PX);
  const formatted = formatValue ? formatValue(value) : String(value);
  const markEpsilon = step * MARK_EPSILON_RATIO;
  const markValues = useMemo(() => {
    const stops = defaultValue === undefined ? marks : [...(marks ?? []), defaultValue];

    return stops ? [...new Set(stops.filter((mark) => mark >= min && mark <= max))] : undefined;
  }, [defaultValue, marks, max, min]);
  const markEntries = useMemo(
    () =>
      markValues
        ?.filter((mark) => mark > min && mark < max)
        .map((mark) => {
          const state: ScrubberMarkState =
            Math.abs(mark - value) <= markEpsilon ? 'at-value' : mark < value ? 'over-value' : 'under-value';

          return { mark, state };
        }),
    [markEpsilon, markValues, max, min, value]
  );
  const ticks = useMemo(
    () =>
      getTickValues(min, max, step, isLog).filter(
        (tick) => !markValues?.some((mark) => Math.abs(fractionOf(mark) - fractionOf(tick)) < MARK_TICK_CLEARANCE)
      ),
    [fractionOf, isLog, markValues, max, min, step]
  );
  const stops = useMemo(() => [min, ...ticks, ...(markValues ?? []), max], [markValues, max, min, ticks]);
  const { isMarkHidden, isUnderText, observe, ticksClipPath } = useScrubberText();
  const ticksStyle = { background: getTicksBackground(ticks.map(fractionOf)), clipPath: ticksClipPath };

  const finishEditing = useCallback(
    (typed: number | null, restoreFocus: boolean) => {
      setEdit(null);

      if (restoreFocus) {
        sliderRef.current?.focus({ preventScroll: true });
      }

      // An untouched draft must not clamp a stored value that lies beyond the typed bounds.
      if (typed !== null && typed !== value) {
        commitValue(clamp(typed, typedMin, typedMax));
      }
    },
    [commitValue, typedMax, typedMin, value]
  );

  const handlePointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (disabled || event.button !== 0 || edit || isValueTarget(event.target)) {
        return;
      }

      event.preventDefault();
      sliderRef.current?.focus({ preventScroll: true });
      gestureRef.current?.settle();

      const root = event.currentTarget;
      const rect = root.getBoundingClientRect();
      const trackLeft = rect.left + TRACK_INSET_PX;
      const trackWidth = Math.max(1, rect.width - TRACK_INSET_PX * 2);
      const trackAt = (clientX: number): number => (clientX - trackLeft) / trackWidth;
      const session = new AbortController();
      let moved = false;
      // Re-anchor on sensitivity changes so toggling Shift mid-drag does not jump.
      let anchor = { clientX: event.clientX, ratio: event.shiftKey ? FINE_DRAG_RATIO : 1, track: toTrack(value) };
      // A value beyond the track stays reachable: dragging away holds it rather than snapping to the track's end.
      const lower = Math.min(min, value);
      const upper = Math.max(max, value);
      const drag: ScrubberGesture<number> = {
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

      gestureRef.current = drag;
      setIsDragging(true);

      capturePointer(root, event.pointerId);

      const resolve = (pointer: PointerSample): number => {
        const ratio = pointer.shiftKey ? FINE_DRAG_RATIO : 1;

        if (anchor.ratio !== ratio) {
          anchor = { clientX: pointer.clientX, ratio, track: toTrack(drag.latest) };
        }

        const rawTrack = anchor.track + (trackAt(pointer.clientX) - trackAt(anchor.clientX)) * ratio;

        return pointer.altKey ? nearestStop(rawTrack, stops, toTrack) : snapToStep(fromTrack(rawTrack), lower, upper);
      };

      followPointer(event, {
        intentPx: event.pointerType === 'touch' ? TOUCH_INTENT_PX : 0,
        onEnd: drag.settle,
        onMove: (pointer) => {
          const next = resolve(pointer);

          if (next !== drag.latest) {
            drag.latest = next;
            moved = true;
            onChange(next);
          }
        },
        signal: session.signal,
      });
    },
    [disabled, edit, fromTrack, gestureRef, max, min, onChange, onChangeEnd, snapToStep, stops, toTrack, value]
  );

  const handleDoubleClick = useCallback(
    (event: ReactMouseEvent<HTMLDivElement>) => {
      if (!disabled && defaultValue !== undefined && !isValueTarget(event.target)) {
        commitValue(defaultValue);
      }
    },
    [commitValue, defaultValue, disabled]
  );

  // Consume handled keys so the window hotkey runtime cannot also treat editor-opening digits as commands.
  const handleSliderKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (disabled || event.ctrlKey || event.metaKey) {
        return;
      }

      let next: number | undefined;
      let precision = decimals;

      switch (event.key) {
        case 'ArrowRight':
        case 'ArrowUp':
        case 'ArrowLeft':
        case 'ArrowDown':
        case 'PageUp':
        case 'PageDown': {
          const direction = event.key === 'ArrowRight' || event.key === 'ArrowUp' || event.key === 'PageUp' ? 1 : -1;
          const coarse = event.shiftKey || event.key === 'PageUp' || event.key === 'PageDown';
          const fine = stepFor ? stepFor(value, direction) : step;
          next = value + direction * fine * (coarse ? COARSE_STEP_MULTIPLIER : 1);
          // A value-dependent step can be finer than `step`; rounding keeps its decimals.
          precision = Math.max(decimals, countDecimals(fine));
          break;
        }
        case 'Home':
          next = min;
          break;
        case 'End':
          next = max;
          break;
        case 'Enter':
        case 'F2':
          event.preventDefault();
          event.stopPropagation();
          setEdit({ draft: String(value), selectAll: true });
          return;
        case 'Backspace':
        case 'Delete':
          // Owned even without a default: unconsumed, they reach delete hotkeys.
          event.preventDefault();
          event.stopPropagation();

          if (defaultValue !== undefined) {
            commitValue(defaultValue);
          }
          return;
        default:
          if (!event.altKey && /^[\d.-]$/.test(event.key)) {
            event.preventDefault();
            event.stopPropagation();
            setEdit({ draft: event.key, selectAll: false });
          }
          return;
      }

      event.preventDefault();
      event.stopPropagation();
      stepTo(clamp(roundTo(next, precision), Math.min(typedMin, value), Math.max(typedMax, value)));
    },
    [commitValue, decimals, defaultValue, disabled, max, min, step, stepFor, stepTo, typedMax, typedMin, value]
  );

  const handleValueClick = useCallback(() => {
    if (!disabled) {
      setEdit({ draft: String(value), selectAll: true });
    }
  }, [disabled, value]);

  const message = error ?? helpText;
  const labelElement = labelHidden ? (
    <VisuallyHidden id={labelId}>{label}</VisuallyHidden>
  ) : (
    <span ref={observe} data-part="label" id={labelId}>
      {label}
    </span>
  );

  return (
    <Stack gap="1.5" minW="0" w="full" {...(hint ? FEATURE_HINT_FIELD_PROPS : undefined)} {...stackProps}>
      <Box
        ref={observe}
        css={ROOT_CSS}
        data-disabled={disabled ? '' : undefined}
        data-dragging={isDragging ? '' : undefined}
        data-editing={edit ? '' : undefined}
        data-invalid={error ? '' : undefined}
        data-scope="scrubber"
        onDoubleClick={handleDoubleClick}
        onPointerDown={handlePointerDown}
      >
        <div data-part="fill" style={{ width: `calc(${thumbPosition} + ${fillOverhang}px)` }} />
        <div data-part="ticks" style={ticksStyle} />
        {markEntries?.map(({ mark, state }) => (
          <div
            key={mark}
            data-hidden={isMarkHidden(fractionOf(mark)) ? '' : undefined}
            data-part="mark"
            data-state={state}
            style={{ left: trackPosition(fractionOf(mark)) }}
          />
        ))}
        <div
          data-part="thumb"
          data-under-text={isUnderText(valueFraction) ? '' : undefined}
          style={{ left: thumbPosition }}
        />
        <div
          ref={sliderRef}
          aria-describedby={message ? messageId : undefined}
          aria-disabled={disabled || undefined}
          aria-invalid={error ? true : undefined}
          aria-labelledby={labelId}
          aria-orientation="horizontal"
          aria-valuemax={Math.max(max, value)}
          aria-valuemin={Math.min(min, value)}
          aria-valuenow={value}
          aria-valuetext={formatted}
          data-part="slider"
          role="slider"
          tabIndex={disabled ? -1 : 0}
          onBlur={settleKeys}
          onKeyDown={handleSliderKeyDown}
          onKeyUp={settleKeyUp}
        />
        {/* The hint follows the label, which clips its own content. */}
        {hint ? <FeatureHint hint={hint}>{labelElement}</FeatureHint> : labelElement}
        {edit ? (
          <ScrubberValueEditor
            initialDraft={edit.draft}
            inputRef={observe}
            label={label}
            selectAll={edit.selectAll}
            onFinish={finishEditing}
          />
        ) : (
          <button
            ref={observe}
            aria-label={t('common.scrubber.editValue', { label, value: formatted })}
            data-part="value"
            disabled={disabled}
            tabIndex={-1}
            type="button"
            onClick={handleValueClick}
          >
            {formatted}
          </button>
        )}
      </Box>
      {message ? (
        <Text color={error ? 'fg.error' : 'fg.muted'} fontSize="xs" id={messageId} role={error ? 'alert' : undefined}>
          {message}
        </Text>
      ) : null}
    </Stack>
  );
};
