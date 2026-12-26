/**
 * Draws black/white selection paths with zoom-compensated widths and dashes. A throttled injected frame loop advances
 * phase through overlay-only invalidation; run only while selected and attached, and cancel pending frames on stop.
 */

import type { RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { Mat2d } from '@workbench/canvas-engine/types';

import { getScale, identity, multiply } from '@workbench/canvas-engine/math/mat2d';

const IDENTITY = identity();

/** Dash length in screen pixels; the offset advances by {@link ANTS_STEP_PX} per tick. */
export const ANTS_DASH_PX = 4;
/** Screen-pixel advance of the dash offset per animation step. */
export const ANTS_STEP_PX = 1;
/** Default step interval (ms) — ~5 fps, the legacy marching-ants cadence. */
export const ANTS_INTERVAL_MS = 200;

const ANTS_LINE_WIDTH_PX = 1;
const ANTS_DARK = '#000000';
const ANTS_LIGHT = '#ffffff';

/** What {@link drawMarchingAnts} needs: the committed outlines and the animation phase. */
export interface MarchingAntsRender {
  paths: readonly Path2D[];
  /** Animated dash offset in screen pixels. */
  phase: number;
  /**
   * Optional document transform moves ants with live float pixels without rebuilding paths. Commit replaces selection
   * geometry and removes the override.
   */
  matrix?: Mat2d | null;
}

/** `view` maps document→CSS px and `base` CSS→backing px, so dash and width stay CSS-constant at any DPR. */
export const drawMarchingAnts = (
  ctx: RasterSurface['ctx'],
  view: Mat2d,
  render: MarchingAntsRender,
  base: Mat2d = IDENTITY
): void => {
  if (render.paths.length === 0) {
    return;
  }
  const transform = multiply(base, render.matrix ? multiply(view, render.matrix) : view);
  // Width and dash follow the VIEW scale only, staying screen-constant: a float scaled up must not thicken its outline.
  const scale = getScale(view) || 1;
  const dash = ANTS_DASH_PX / scale;
  const lineWidth = ANTS_LINE_WIDTH_PX / scale;
  const offset = render.phase / scale;

  ctx.save();
  ctx.setTransform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
  ctx.lineWidth = lineWidth;

  // Dark base run: a continuous dashed outline.
  ctx.setLineDash([dash, dash]);
  ctx.lineDashOffset = -offset;
  ctx.strokeStyle = ANTS_DARK;
  for (const path of render.paths) {
    ctx.stroke(path);
  }

  // Light run, offset by one dash so it fills the gaps and appears to crawl.
  ctx.lineDashOffset = -offset + dash;
  ctx.strokeStyle = ANTS_LIGHT;
  for (const path of render.paths) {
    ctx.stroke(path);
  }

  ctx.restore();
};

/** The animator handle the engine starts/stops as selection presence + attachment change. */
export interface AntsAnimator {
  /** Begins the animation loop (idempotent). */
  start(): void;
  /** Stops the loop and cancels any pending frame (idempotent). */
  stop(): void;
  readonly isRunning: boolean;
}

/** Dependencies for {@link createAntsAnimator}; all injectable for deterministic tests. */
export interface AntsAnimatorDeps {
  requestFrame(callback: () => void): number;
  cancelFrame(handle: number): void;
  /** Monotonic clock (ms) used to throttle steps to {@link AntsAnimatorDeps.intervalMs}. */
  now(): number;
  /** Every polled frame, before the step check; a smooth-animation consumer invalidates from here. */
  onFrame?(): void;
  /** Called on each throttled step (the engine advances the phase + invalidates the overlay). */
  onStep(): void;
  /** Step interval in ms; defaults to {@link ANTS_INTERVAL_MS}. */
  intervalMs?: number;
  /**
   * Whether `onFrame` needs every display frame. While it does not, the animator sleeps on `setTimer` until the next
   * step instead of polling each frame. Absent: polls every frame.
   */
  smooth?(): boolean;
  setTimer?(callback: () => void, ms: number): unknown;
  clearTimer?(handle: unknown): void;
}

/** Fires `onStep` at `intervalMs` boundaries while running, polling frames only while `smooth` asks for them. */
export const createAntsAnimator = (deps: AntsAnimatorDeps): AntsAnimator => {
  const intervalMs = deps.intervalMs ?? ANTS_INTERVAL_MS;
  let running = false;
  let handle: number | null = null;
  let timer: { readonly handle: unknown } | null = null;
  let lastStep = 0;

  const polls = (): boolean => !deps.setTimer || !deps.smooth || deps.smooth();

  const schedule = (): void => {
    if (polls()) {
      handle = deps.requestFrame(frame);
      return;
    }
    const wait = Math.max(0, lastStep + intervalMs - deps.now());
    timer = {
      handle: deps.setTimer!(() => {
        timer = null;
        frame();
      }, wait),
    };
  };

  const cancel = (): void => {
    if (handle !== null) {
      deps.cancelFrame(handle);
      handle = null;
    }
    if (timer) {
      deps.clearTimer?.(timer.handle);
      timer = null;
    }
  };

  function frame(): void {
    handle = null;
    if (!running) {
      return;
    }
    const t = deps.now();
    deps.onFrame?.();
    if (t - lastStep >= intervalMs) {
      lastStep = t;
      deps.onStep();
    }
    // Reschedule while running (even between steps) so the clock keeps advancing.
    if (running) {
      schedule();
    }
  }

  return {
    get isRunning() {
      return running;
    },
    start: () => {
      if (running) {
        // A smooth consumer that appeared while sleeping wakes the frame loop now, not at the next step.
        if (timer && polls()) {
          cancel();
          handle = deps.requestFrame(frame);
        }
        return;
      }
      running = true;
      // Force the first frame to step immediately.
      lastStep = deps.now() - intervalMs;
      handle = deps.requestFrame(frame);
    },
    stop: () => {
      running = false;
      cancel();
    },
  };
};
