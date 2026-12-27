import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from 'react';

import { Box } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { scrubberInteraction } from '@theme/recipes';
import { useCallback, useRef, useState } from 'react';

const SNAP_DEGREES = 15;
/** Travel, in px, that turns a press into a drag; less is a click. */
const DRAG_THRESHOLD_PX = 3;
/** Closer to the centre than this, a pointer has no usable direction. */
const CENTRE_DEAD_ZONE_PX = 3;
const RAD_TO_DEG = 180 / Math.PI;

const STEP_DIRECTIONS: Partial<Record<string, 1 | -1>> = {
  ArrowDown: -1,
  ArrowLeft: -1,
  ArrowRight: 1,
  ArrowUp: 1,
  PageDown: -1,
  PageUp: 1,
};

/** Maps a value to the needle's direction, in degrees clockwise from 12 o'clock, and back. */
export interface AngleDialFrame {
  toNeedle: (value: number) => number;
  toValue: (needle: number) => number;
}

type AngleDialProps = {
  label: string;
  /** Degrees; any multiple of a turn renders right, and only an edit rewrites it. */
  value: number;
  /** `signed` reads and reports (-180, 180]; otherwise [0, 360). */
  signed?: boolean;
  /** Without one, 0 points up and values grow clockwise. */
  frame?: AngleDialFrame;
  defaultValue?: number;
  disabled?: boolean;
  /** Fires per step of a gesture. A drag keeps the handler it started with, so patch-style handlers only. */
  onChange: (value: number) => void;
  /** Once per gesture that called `onChange`; a cancelled drag ends on the exact value it started from. */
  onChangeEnd?: (value: number) => void;
};

type Gesture = { readonly kind: 'drag' | 'keys'; latest: number; settle: () => void };
type PointerSample = { clientX: number; clientY: number };

const CLOCKWISE_FROM_UP: AngleDialFrame = { toNeedle: (value) => value, toValue: (needle) => needle };

const wrapDegrees = (degrees: number, signed: boolean): number => {
  const turn = ((degrees % 360) + 360) % 360;

  return signed && turn > 180 ? turn - 360 : turn;
};

const ROOT_CSS = {
  ...scrubberInteraction,
  borderColor: 'border',
  borderRadius: 'full',
  borderWidth: '1px',
  boxSize: 'control.md',
  cursor: 'grab',
  flexShrink: 0,
  position: 'relative',
  touchAction: 'none',
  userSelect: 'none',
  _disabled: { cursor: 'not-allowed', opacity: 0.5 },
  '&[data-dragging]': { borderColor: 'border.emphasized', cursor: 'grabbing' },
  '& [data-part="needle"]': {
    bg: 'fg.muted',
    borderRadius: 'full',
    bottom: '50%',
    h: '10px',
    left: 'calc(50% - 1px)',
    pointerEvents: 'none',
    position: 'absolute',
    transformOrigin: 'bottom center',
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'background',
    w: '2px',
  },
  '&:hover:not([data-disabled]) [data-part="needle"]': { bg: 'fg' },
  '&[data-dragging] [data-part="needle"], &:has([data-part="slider"]:focus-visible) [data-part="needle"]': {
    bg: 'accent.solid',
  },
  '& [data-part="slider"]': { borderRadius: 'full', inset: 0, outline: 'none', position: 'absolute' },
};

export const AngleDial = ({
  defaultValue,
  disabled = false,
  frame = CLOCKWISE_FROM_UP,
  label,
  onChange,
  onChangeEnd,
  signed = false,
  value,
}: AngleDialProps) => {
  const sliderRef = useRef<HTMLDivElement>(null);
  const gestureRef = useRef<Gesture | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const shown = Math.round(wrapDegrees(value, signed) * 100) / 100;

  useMountEffect(() => () => gestureRef.current?.settle());

  const commitValue = useCallback(
    (next: number) => {
      gestureRef.current?.settle();
      if (next !== wrapDegrees(value, signed)) {
        onChange(next);
        onChangeEnd?.(next);
      }
    },
    [onChange, onChangeEnd, signed, value]
  );

  const stepTo = useCallback(
    (next: number) => {
      const current = gestureRef.current;

      if (current?.kind === 'keys') {
        current.latest = next;
        onChange(next);
        return;
      }

      current?.settle();
      if (next === shown) {
        return;
      }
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
    [onChange, onChangeEnd, shown]
  );

  const handlePointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (disabled || event.button !== 0) {
        return;
      }

      event.preventDefault();
      sliderRef.current?.focus({ preventScroll: true });
      gestureRef.current?.settle();

      const root = event.currentTarget;
      const rect = root.getBoundingClientRect();
      const centre = { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
      const directionOf = ({ clientX, clientY }: PointerSample): number | null => {
        const x = clientX - centre.x;
        const y = clientY - centre.y;

        return Math.hypot(x, y) < CENTRE_DEAD_ZONE_PX ? null : Math.atan2(x, -y) * RAD_TO_DEG;
      };
      const settleOn = (raw: number, snap: boolean): number => {
        const step = snap ? SNAP_DEGREES : 1;
        const next = wrapDegrees(Math.round(raw / step) * step, signed);

        // Back on the start, hand over the stored value itself, so an equivalent angle is not rewritten.
        return next === wrapDegrees(value, signed) ? value : next;
      };
      const startNeedle = frame.toNeedle(value);
      const pressed = directionOf(event);
      const session = new AbortController();
      let anchor = pressed;
      let pointed = pressed;
      let isDrag = false;
      let changed = false;
      const emit = (next: number) => {
        if (next !== drag.latest) {
          drag.latest = next;
          changed = true;
          onChange(next);
        }
      };
      const drag: Gesture = {
        kind: 'drag',
        latest: value,
        settle: () => {
          session.abort();
          if (gestureRef.current === drag) {
            gestureRef.current = null;
          }
          setIsDragging(false);
          if (changed) {
            onChangeEnd?.(drag.latest);
          }
        },
      };

      gestureRef.current = drag;
      setIsDragging(true);

      // Pointer capture preserves drag cursor/hover isolation; window listeners cover capture failure.
      try {
        root.setPointerCapture(event.pointerId);
      } catch {
        // No capture available — fall through to the window listeners.
      }

      const follow = (snap: boolean) => {
        if (isDrag && anchor !== null && pointed !== null) {
          emit(settleOn(frame.toValue(startNeedle + pointed - anchor), snap));
        }
      };
      const handleMove = (pointer: PointerEvent) => {
        if (pointer.pointerId !== event.pointerId) {
          return;
        }
        isDrag ||= Math.hypot(pointer.clientX - event.clientX, pointer.clientY - event.clientY) >= DRAG_THRESHOLD_PX;
        if (isDrag) {
          pointed = directionOf(pointer) ?? pointed;
          anchor ??= pointed;
          follow(pointer.shiftKey);
        }
      };
      const handleUp = (pointer: PointerEvent) => {
        if (pointer.pointerId !== event.pointerId) {
          return;
        }
        if (!isDrag && pressed !== null) {
          emit(settleOn(frame.toValue(pressed), pointer.shiftKey));
        }
        drag.settle();
      };
      const handleCancel = (pointer: PointerEvent) => {
        if (pointer.pointerId === event.pointerId) {
          drag.settle();
        }
      };
      const handleKey = (key: globalThis.KeyboardEvent) => {
        if (key.key === 'Shift') {
          follow(key.type === 'keydown');
        } else if (key.key === 'Escape' && key.type === 'keydown') {
          // Owned while dragging: unconsumed, it would also cancel the canvas's own session.
          key.preventDefault();
          key.stopPropagation();
          emit(value);
          drag.settle();
        }
      };
      const { signal } = session;

      window.addEventListener('pointermove', handleMove, { signal });
      window.addEventListener('pointerup', handleUp, { signal });
      window.addEventListener('pointercancel', handleCancel, { signal });
      window.addEventListener('keydown', handleKey, { capture: true, signal });
      window.addEventListener('keyup', handleKey, { capture: true, signal });
    },
    [disabled, frame, onChange, onChangeEnd, signed, value]
  );

  const handleDoubleClick = useCallback(() => {
    if (!disabled && defaultValue !== undefined) {
      commitValue(defaultValue);
    }
  }, [commitValue, defaultValue, disabled]);

  // Consume handled keys so they cannot also reach window hotkeys.
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (disabled || event.ctrlKey || event.metaKey) {
        return;
      }

      const direction = STEP_DIRECTIONS[event.key];
      const isReset = event.key === 'Backspace' || event.key === 'Delete';

      if (!direction && !isReset && event.key !== 'Home') {
        return;
      }

      event.preventDefault();
      event.stopPropagation();

      if (direction) {
        const step = event.shiftKey || event.key.startsWith('Page') ? SNAP_DEGREES : 1;
        const from = gestureRef.current?.kind === 'keys' ? gestureRef.current.latest : shown;
        const steps = direction > 0 ? Math.floor(from / step) + 1 : Math.ceil(from / step) - 1;

        stepTo(wrapDegrees(steps * step, signed));
      } else if (event.key === 'Home') {
        stepTo(0);
      } else if (defaultValue !== undefined) {
        commitValue(defaultValue);
      }
    },
    [commitValue, defaultValue, disabled, shown, signed, stepTo]
  );

  const settleKeys = useCallback(() => {
    if (gestureRef.current?.kind === 'keys') {
      gestureRef.current.settle();
    }
  }, []);
  const handleKeyUp = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (STEP_DIRECTIONS[event.key] || event.key === 'Home') {
        settleKeys();
      }
    },
    [settleKeys]
  );

  return (
    <Box
      css={ROOT_CSS}
      data-disabled={disabled ? '' : undefined}
      data-dragging={isDragging ? '' : undefined}
      data-scope="angle-dial"
      onDoubleClick={handleDoubleClick}
      onPointerDown={handlePointerDown}
    >
      <div data-part="needle" style={{ transform: `rotate(${frame.toNeedle(value)}deg)` }} />
      <div
        ref={sliderRef}
        aria-disabled={disabled || undefined}
        aria-label={label}
        aria-valuemax={signed ? 180 : 360}
        aria-valuemin={signed ? -180 : 0}
        aria-valuenow={shown}
        aria-valuetext={`${shown}°`}
        data-part="slider"
        role="slider"
        tabIndex={disabled ? -1 : 0}
        onBlur={settleKeys}
        onKeyDown={handleKeyDown}
        onKeyUp={handleKeyUp}
      />
    </Box>
  );
};
