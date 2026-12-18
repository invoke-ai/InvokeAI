/**
 * Ctrl+wheel or Cmd/meta+wheel sizes the brush/eraser on any device, as the legacy canvas did, and is otherwise
 * swallowed: one step per notch, or per 50px of smooth scrolling in one direction within a stream. A pinch, which
 * browsers deliver as ctrl+wheel without Control held, zooms continuously around the cursor in every mode. Mouse wheel:
 * plain wheel zooms around the cursor, resting on snap points. Trackpad: plain wheel pans on both axes for every tool.
 * `scrollInput` picks one, or `auto` judges each event (`wheelDevice.ts`); a two-axis event or a pinch proves a trackpad.
 */

import type { ScalarStore, ScrollInput } from '@workbench/canvas-engine/engineStores';
import type { ControlKeyState } from '@workbench/canvas-engine/input/pointerPipeline';
import type { WheelSample } from '@workbench/canvas-engine/input/wheelDevice';
import type { InvalidatePayload } from '@workbench/canvas-engine/render/scheduler';
import type { Tool } from '@workbench/canvas-engine/tools/tool';
import type { Vec2 } from '@workbench/canvas-engine/types';
import type { Viewport } from '@workbench/canvas-engine/viewport';

import { readInputOrigin } from '@workbench/canvas-engine/input/pointerPipeline';
import { createWheelDeviceClassifier } from '@workbench/canvas-engine/input/wheelDevice';

export interface WheelHandlerDeps {
  viewport: Viewport;
  invalidate(payload: InvalidatePayload): void;
  getInputElement(): HTMLElement | null;
  getActiveTool(): Tool | undefined;
  /** Steps the active brush/eraser diameter by one notch (`+1` grow, `-1` shrink). */
  stepActiveBrushSize(direction: 1 | -1): void;
  /** Inverts ctrl/cmd+wheel brush sizing (default false: wheel-up grows); a user preference read fresh per event. */
  getInvertBrushSizeScroll(): boolean;
  getScrollInput(): ScrollInput;
  /** The physical Control key; a pinch's ctrl+wheel arrives with it `up` or, right after window focus, `unknown`. */
  getControlKeyState(): ControlKeyState;
  /** A wheel without ctrlKey shows Control up, so a pinch that follows a scroll right after focus is known as one. */
  onWheelWithoutControl(): void;
  /** Set on trackpad proof; gates `auto` routing of smooth scrolling. */
  trackpadDetected: Pick<ScalarStore<boolean>, 'get' | 'set'>;
  /** A pointer gesture is under way: iPadOS also sends pinch gesture events for touches, mid-stroke. */
  isGestureActive(): boolean;
}

export interface WheelInputHandlers {
  onWheel(event: WheelEvent): void;
  /** Safari sends a trackpad pinch as these instead of ctrl+wheel; unhandled, it magnifies the page. */
  onPinchGestureStart(event: Event): void;
  onPinchGestureChange(event: Event): void;
  endBurst(): void;
}

/** Safari's non-standard `GestureEvent`, absent from lib.dom; `scale` is relative to the gesture's start. */
interface SafariGestureEvent extends Event {
  readonly scale: number;
  readonly clientX: number;
  readonly clientY: number;
}

/** Browser pinch steps are a few pixels each; matches the image map's pinch gain. */
const PINCH_ZOOM_GAIN = 0.01;
/** Bounds a ctrl+mouse-wheel notch (~100px, e^1 unbounded) while leaving pinch steps untouched. */
const MAX_PINCH_ZOOM_STEP = 1.25;

/** Smooth-scroll distance per size step: half a 100px Chromium notch. */
const BRUSH_SIZE_SCROLL_STEP_PX = 50;

/** Wheel events closer than this belong to one burst. */
const WHEEL_BURST_MS = 100;

const pinchZoomFactor = (deltaY: number): number =>
  Math.min(MAX_PINCH_ZOOM_STEP, Math.max(1 / MAX_PINCH_ZOOM_STEP, Math.exp(-deltaY * PINCH_ZOOM_GAIN)));

export const createWheelInput = (deps: WheelHandlerDeps): WheelInputHandlers => {
  const classify = createWheelDeviceClassifier();
  // Null while the pinch belongs to a touch that is already drawing.
  let gestureStartZoom: number | null = null;
  let brushSizeScroll = 0;

  // Reused within a burst: each zoom step re-renders chrome, so a fresh read per event would force layout each time.
  let burst: { origin: { left: number; top: number }; last: number } | null = null;
  const screenAnchor = (event: { clientX: number; clientY: number; timeStamp?: number }): Vec2 => {
    const time = event.timeStamp;
    if (time === undefined || !burst || time < burst.last || time - burst.last > WHEEL_BURST_MS) {
      burst = time === undefined ? null : { last: time, origin: readInputOrigin(deps.getInputElement()) };
    } else {
      burst.last = time;
    }
    const origin = burst?.origin ?? readInputOrigin(deps.getInputElement());
    return { x: event.clientX - origin.left, y: event.clientY - origin.top };
  };

  const routesAsTrackpad = (sample: WheelSample): boolean => {
    const scrollInput = deps.getScrollInput();
    if (scrollInput !== 'auto') {
      return scrollInput === 'trackpad';
    }
    // A sideways-only wheel has nothing to zoom by.
    if (sample.deltaY === 0 && sample.deltaX !== 0) {
      return true;
    }
    if (sample.kind === 'notched') {
      return false;
    }
    if (sample.twoAxis || sample.pinch) {
      deps.trackpadDetected.set(true);
    }
    // Until a trackpad shows itself, smooth scrolling may be a high-resolution mouse wheel, which zooms.
    return deps.trackpadDetected.get();
  };

  const sizeBrush = (sample: WheelSample): void => {
    const tool = deps.getActiveTool();
    if ((tool?.id !== 'brush' && tool?.id !== 'eraser') || sample.deltaY === 0) {
      return;
    }
    let steps = Math.sign(sample.deltaY);
    if (sample.kind === 'smooth') {
      if (!sample.continuesStream || Math.sign(brushSizeScroll) !== Math.sign(sample.deltaY)) {
        brushSizeScroll = 0;
      }
      brushSizeScroll += sample.deltaY;
      steps = Math.trunc(brushSizeScroll / BRUSH_SIZE_SCROLL_STEP_PX);
      brushSizeScroll -= steps * BRUSH_SIZE_SCROLL_STEP_PX;
    }
    const direction = steps < 0 !== deps.getInvertBrushSizeScroll() ? 1 : -1;
    for (let i = 0; i < Math.abs(steps); i++) {
      deps.stepActiveBrushSize(direction);
    }
  };

  return {
    endBurst: () => {
      burst = null;
    },
    onPinchGestureChange: (event) => {
      event.preventDefault();
      if (gestureStartZoom === null) {
        return;
      }
      const gesture = event as SafariGestureEvent;
      deps.trackpadDetected.set(true);
      deps.viewport.zoomAtPoint(gestureStartZoom * gesture.scale, screenAnchor(gesture));
      deps.invalidate({ view: true });
    },
    onPinchGestureStart: (event) => {
      event.preventDefault();
      gestureStartZoom = deps.isGestureActive() ? null : deps.viewport.getZoom();
    },
    onWheel: (event) => {
      event.preventDefault();
      if (!event.ctrlKey) {
        deps.onWheelWithoutControl();
      }
      const controlKey = deps.getControlKeyState();
      const sample = classify(event, deps.viewport.getViewportSize(), controlKey);
      const trackpad = routesAsTrackpad(sample);
      const pinch = event.ctrlKey && controlKey !== 'down' && (trackpad || sample.pinch);

      if ((event.metaKey || event.ctrlKey) && !pinch) {
        sizeBrush(sample);
        return;
      }

      const anchor = screenAnchor(event);
      if (pinch) {
        deps.viewport.zoomAtPoint(deps.viewport.getZoom() * pinchZoomFactor(sample.deltaY), anchor);
      } else if (trackpad) {
        // Content follows the fingers, as native scrolling moves a page.
        deps.viewport.panBy({ x: -sample.deltaX, y: -sample.deltaY });
      } else {
        deps.viewport.wheelZoom(sample.deltaY, anchor);
      }
      deps.invalidate({ view: true });
    },
  };
};
