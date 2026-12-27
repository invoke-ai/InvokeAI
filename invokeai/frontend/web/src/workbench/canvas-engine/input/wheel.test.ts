import type { ScrollInput } from '@workbench/canvas-engine/engineStores';
import type { ControlKeyState, PaintHold } from '@workbench/canvas-engine/input/pointerPipeline';
import type { Tool } from '@workbench/canvas-engine/tools/tool';
import type { ToolId } from '@workbench/canvas-engine/types';

import { createWheelInput } from '@workbench/canvas-engine/input/wheel';
import { createViewport } from '@workbench/canvas-engine/viewport';
import { describe, expect, it, vi } from 'vitest';

interface WheelInit {
  continueStream?: boolean;
  ctrlKey?: boolean;
  deltaMode?: number;
  deltaX?: number;
  metaKey?: boolean;
  shiftKey?: boolean;
  wheelDeltaX?: number;
  wheelDeltaY?: number;
}

const ANCHOR = { x: 10, y: 10 };

const createHarness = (
  opts: {
    controlKey?: ControlKeyState;
    gestureActive?: boolean;
    invertBrushSizeScroll?: boolean;
    paintHold?: PaintHold;
    scrollInput?: ScrollInput;
    tool?: ToolId;
    trackpadDetected?: boolean;
  } = {}
) => {
  const viewport = createViewport();
  const stepActiveBrushSize = vi.fn();
  const stepPaintOption = vi.fn();
  const invalidate = vi.fn();
  const detected = { value: opts.trackpadDetected ?? false };
  const tool: Tool = { id: opts.tool ?? 'brush' };
  let controlKey = opts.controlKey ?? 'down';
  const input = createWheelInput({
    getActiveTool: () => tool,
    getControlKeyState: () => controlKey,
    getInputElement: () => ({ getBoundingClientRect: () => ({ left: 0, top: 0 }) }) as unknown as HTMLElement,
    getInvertBrushSizeScroll: () => opts.invertBrushSizeScroll ?? false,
    getPaintHold: () => opts.paintHold ?? null,
    getScrollInput: () => opts.scrollInput ?? 'auto',
    invalidate,
    isGestureActive: () => opts.gestureActive ?? false,
    // As the focused pipeline does.
    onWheelWithoutControl: () => {
      controlKey = 'up';
    },
    stepActiveBrushSize,
    stepPaintOption,
    trackpadDetected: {
      get: () => detected.value,
      set: (value) => {
        detected.value = value;
      },
    },
    viewport,
  });
  let timeStamp = 0;
  const wheel = (deltaY: number, init: WheelInit = {}): void => {
    timeStamp += init.continueStream ? 16 : 1000;
    input.onWheel({
      clientX: ANCHOR.x,
      clientY: ANCHOR.y,
      ctrlKey: init.ctrlKey ?? false,
      deltaMode: init.deltaMode ?? 0,
      deltaX: init.deltaX ?? 0,
      deltaY,
      metaKey: init.metaKey ?? false,
      preventDefault: vi.fn(),
      shiftKey: init.shiftKey ?? false,
      timeStamp,
      wheelDeltaX: init.wheelDeltaX ?? 0,
      wheelDeltaY: init.wheelDeltaY ?? 0,
    } as unknown as WheelEvent);
  };
  const notch = (direction: 1 | -1, init: WheelInit = {}) =>
    wheel(100 * direction, { wheelDeltaY: -120 * direction, ...init });
  const smooth = (deltaY: number, init: WheelInit = {}) => wheel(deltaY, { wheelDeltaY: -3 * deltaY, ...init });
  const smoothStream = (deltas: number[], init: WheelInit = {}) =>
    deltas.forEach((deltaY, index) => smooth(deltaY, { ...init, continueStream: index > 0 }));
  const wheelZoom = vi.spyOn(viewport, 'wheelZoom');
  return {
    detected,
    input,
    invalidate,
    notch,
    smooth,
    smoothStream,
    stepActiveBrushSize,
    stepPaintOption,
    viewport,
    wheel,
    wheelZoom,
  };
};

describe('wheel input: mouse wheel', () => {
  it('zooms around the pointer, whatever the event looks like', () => {
    const h = createHarness({ scrollInput: 'mouse' });
    h.notch(-1);
    h.smooth(-6, { deltaX: 2 });
    expect(h.wheelZoom.mock.calls).toEqual([
      [-100, ANCHOR],
      [-6, ANCHOR],
    ]);
    expect(h.invalidate).toHaveBeenCalledWith({ view: true });
    expect(h.detected.value).toBe(false);
  });

  it('steps the brush or eraser size once per ctrl+wheel notch, inverted by the preference', () => {
    const brush = createHarness({ scrollInput: 'mouse' });
    brush.notch(-1, { ctrlKey: true });
    brush.notch(-1, { continueStream: true, ctrlKey: true });
    brush.notch(1, { ctrlKey: true });
    expect(brush.stepActiveBrushSize.mock.calls).toEqual([[1], [1], [-1]]);

    const inverted = createHarness({ invertBrushSizeScroll: true, scrollInput: 'mouse', tool: 'eraser' });
    inverted.notch(-1, { ctrlKey: true });
    expect(inverted.stepActiveBrushSize).toHaveBeenCalledWith(-1);
  });

  it('steps the brush size on cmd+wheel, as on macOS', () => {
    const h = createHarness({ scrollInput: 'mouse' });
    h.notch(-1, { metaKey: true });
    expect(h.stepActiveBrushSize).toHaveBeenCalledWith(1);
    expect(h.wheelZoom).not.toHaveBeenCalled();
  });

  it('swallows ctrl+wheel for other tools', () => {
    const h = createHarness({ scrollInput: 'mouse', tool: 'view' });
    h.notch(-1, { ctrlKey: true });
    expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
    expect(h.wheelZoom).not.toHaveBeenCalled();
    expect(h.viewport.getState()).toEqual({ pan: { x: 0, y: 0 }, zoom: 1 });
  });

  it('zooms continuously on a pinch, without snapping or sizing the brush', () => {
    const h = createHarness({ controlKey: 'up', scrollInput: 'mouse' });
    h.smooth(-10, { ctrlKey: true });
    expect(h.viewport.getZoom()).toBeCloseTo(Math.exp(0.1), 10);
    expect(h.wheelZoom).not.toHaveBeenCalled();
    expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
  });
});

describe('wheel input: held paint option', () => {
  it('steps the option once per notch and per 50px of smooth scrolling, without moving the view', () => {
    const h = createHarness({ paintHold: 'opacity', trackpadDetected: true });
    h.notch(-1);
    h.notch(1);
    h.smoothStream([-30, -30], { deltaX: 4 });
    expect(h.stepPaintOption.mock.calls).toEqual([
      ['opacity', 1, false],
      ['opacity', -1, false],
      ['opacity', 1, false],
    ]);
    expect(h.viewport.getState()).toEqual({ pan: { x: 0, y: 0 }, zoom: 1 });
    expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
  });

  it('takes one fine step per Shift+notch, which browsers turn sideways, and follows the invert preference', () => {
    const h = createHarness({ invertBrushSizeScroll: true, paintHold: 'hardness' });
    h.wheel(0, { deltaX: -100, shiftKey: true, wheelDeltaX: 120 });
    expect(h.stepPaintOption.mock.calls).toEqual([['hardness', -1, true]]);
    expect(h.viewport.getState()).toEqual({ pan: { x: 0, y: 0 }, zoom: 1 });
  });
});

describe('wheel input: trackpad', () => {
  it('pans on both axes so content follows the fingers, a notch included', () => {
    const h = createHarness({ scrollInput: 'trackpad', tool: 'view' });
    h.smooth(30, { deltaX: -12 });
    h.notch(1);
    expect(h.viewport.getState()).toEqual({ pan: { x: 12, y: -130 }, zoom: 1 });
    expect(h.invalidate).toHaveBeenCalledWith({ view: true });
  });

  it('zooms continuously around the pointer on a pinch, at most 1.25x per event, without sizing the brush', () => {
    const h = createHarness({ controlKey: 'up', scrollInput: 'trackpad' });
    const documentUnderPointer = h.viewport.screenToDocument(ANCHOR);
    h.smooth(-10, { ctrlKey: true });
    expect(h.viewport.getZoom()).toBeCloseTo(Math.exp(0.1), 10);
    const after = h.viewport.screenToDocument(ANCHOR);
    expect(after.x).toBeCloseTo(documentUnderPointer.x, 10);
    expect(after.y).toBeCloseTo(documentUnderPointer.y, 10);

    h.notch(1, { ctrlKey: true });
    expect(h.viewport.getZoom()).toBeCloseTo(Math.exp(0.1) / 1.25, 10);
    expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
  });

  it('steps the brush size on ctrl+scroll with Control held or on cmd+scroll, without panning or zooming', () => {
    const h = createHarness({ controlKey: 'down', scrollInput: 'trackpad' });
    h.smoothStream([-30, -30], { ctrlKey: true });
    h.smoothStream([30, 30], { ctrlKey: true, metaKey: true });
    h.smoothStream([-30, -30], { metaKey: true });
    expect(h.stepActiveBrushSize.mock.calls).toEqual([[1], [-1], [1]]);
    expect(h.viewport.getState()).toEqual({ pan: { x: 0, y: 0 }, zoom: 1 });
  });

  it('zooms on a pinch made with Cmd held', () => {
    const h = createHarness({ controlKey: 'up', scrollInput: 'trackpad' });
    h.smooth(-10, { ctrlKey: true, metaKey: true });
    expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
    expect(h.viewport.getZoom()).toBeCloseTo(Math.exp(0.1), 10);
  });
});

describe('wheel input: auto', () => {
  it('sizes the brush once per 50px of smooth ctrl+wheel in one stream, after a trackpad was detected', () => {
    const h = createHarness({ controlKey: 'down', trackpadDetected: true });
    h.smoothStream(Array<number>(10).fill(-12), { ctrlKey: true });
    expect(h.stepActiveBrushSize.mock.calls).toEqual([[1], [1]]);
    expect(h.viewport.getState()).toEqual({ pan: { x: 0, y: 0 }, zoom: 1 });
  });

  it('drops the smooth brush-size remainder on a direction flip and on a new stream', () => {
    const h = createHarness({ controlKey: 'down' });
    h.smoothStream([-45, 20, 40], { ctrlKey: true });
    expect(h.stepActiveBrushSize.mock.calls).toEqual([[-1]]);
    h.smoothStream([-45], { ctrlKey: true });
    h.smoothStream([-45], { ctrlKey: true });
    expect(h.stepActiveBrushSize).toHaveBeenCalledOnce();
  });

  it('zooms on a notch and sizes the brush on ctrl+notch, even after a trackpad was detected', () => {
    const h = createHarness({ trackpadDetected: true });
    h.notch(-1);
    h.notch(-1, { ctrlKey: true });
    expect(h.wheelZoom.mock.calls).toEqual([[-100, ANCHOR]]);
    expect(h.stepActiveBrushSize).toHaveBeenCalledWith(1);
  });

  it('zooms on smooth scrolling until a trackpad is detected, then pans', () => {
    const h = createHarness();
    h.smooth(-6);
    expect(h.wheelZoom).toHaveBeenCalledWith(-6, ANCHOR);

    h.detected.value = true;
    h.smooth(-6);
    expect(h.wheelZoom).toHaveBeenCalledOnce();
    expect(h.viewport.getState().pan).toEqual({ x: 0, y: 6 });
  });

  it('detects a trackpad from a two-axis event and pans by that event', () => {
    const h = createHarness();
    h.smooth(6, { deltaX: 2 });
    expect(h.detected.value).toBe(true);
    expect(h.wheelZoom).not.toHaveBeenCalled();
    expect(h.viewport.getState().pan).toEqual({ x: -2, y: -6 });
  });

  it.each(['up', 'unknown'] as const)(
    'detects a pinch, a whole-tick ctrl+wheel step with Control %s, and zooms by it instead of sizing the brush',
    (controlKey) => {
      const h = createHarness({ controlKey });
      // Chromium stamps each pinch step as one whole wheel tick.
      h.wheel(-10, { ctrlKey: true, wheelDeltaY: 120 });
      expect(h.detected.value).toBe(true);
      expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
      expect(h.viewport.getZoom()).toBeCloseTo(Math.exp(0.1), 10);
    }
  );

  it('sizes the brush on whole-tick ctrl+wheel steps while Control is held', () => {
    const h = createHarness({ controlKey: 'down' });
    h.smoothStream(Array<number>(5).fill(-10), { ctrlKey: true, wheelDeltaY: 120 });
    expect(h.stepActiveBrushSize.mock.calls).toEqual([[1]]);
    expect(h.detected.value).toBe(false);
  });

  it('zooms by a pinch whose first step is large, which Chromium also stamps as a whole tick', () => {
    const h = createHarness({ controlKey: 'up' });
    h.wheel(-30, { ctrlKey: true, wheelDeltaY: 120 });
    expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
    expect(h.viewport.getZoom()).toBeCloseTo(1.25, 10);
  });

  it('sizes the brush on a ctrl+notch that arrives with Control up, as Sticky Keys sends it', () => {
    const h = createHarness({ controlKey: 'up' });
    h.notch(-1, { ctrlKey: true });
    h.wheel(-3, { ctrlKey: true, deltaMode: 1 });
    expect(h.stepActiveBrushSize.mock.calls).toEqual([[1], [1]]);
    expect(h.detected.value).toBe(false);
  });

  it('reads an unstamped pinch, as Firefox sends it, once a plain scroll after focus showed Control up', () => {
    const h = createHarness({ controlKey: 'unknown' });
    h.smooth(4);
    h.smooth(-10, { ctrlKey: true });
    expect(h.detected.value).toBe(true);
    expect(h.stepActiveBrushSize).not.toHaveBeenCalled();
  });

  it('sizes the brush on smooth ctrl+wheel while Control may be held', () => {
    for (const controlKey of ['down', 'unknown'] as const) {
      const h = createHarness({ controlKey });
      h.smoothStream([-30, -30], { ctrlKey: true });
      expect(h.detected.value).toBe(false);
      expect(h.stepActiveBrushSize).toHaveBeenCalledWith(1);
    }
  });

  it('pans on a sideways-only wheel before detection, without detecting, in pixels or lines', () => {
    const h = createHarness();
    h.wheel(0, { deltaX: 8 });
    h.wheel(0, { deltaMode: 1, deltaX: 1 });
    expect(h.viewport.getState().pan).toEqual({ x: -24, y: 0 });
    expect(h.wheelZoom).not.toHaveBeenCalled();
    expect(h.detected.value).toBe(false);
  });

  it('measures line-mode deltas at 16px per line', () => {
    const h = createHarness({ trackpadDetected: true });
    h.wheel(3, { deltaMode: 1 });
    expect(h.wheelZoom).toHaveBeenCalledWith(48, ANCHOR);

    const trackpad = createHarness({ scrollInput: 'trackpad' });
    trackpad.wheel(3, { deltaMode: 1, deltaX: 1 });
    expect(trackpad.viewport.getState().pan).toEqual({ x: -16, y: -48 });
  });
});

const pinchGesture = (h: ReturnType<typeof createHarness>, type: 'gesturestart' | 'gesturechange', scale: number) => {
  const event = { clientX: ANCHOR.x, clientY: ANCHOR.y, preventDefault: vi.fn(), scale, type };
  (type === 'gesturestart' ? h.input.onPinchGestureStart : h.input.onPinchGestureChange)(event as unknown as Event);
  return event.preventDefault;
};

describe('wheel input: Safari pinch gesture', () => {
  it('leaves the view alone while a pointer gesture is under way, as an iPad touch pinch mid-stroke', () => {
    const h = createHarness({ gestureActive: true });
    expect(pinchGesture(h, 'gesturestart', 1)).toHaveBeenCalled();
    expect(pinchGesture(h, 'gesturechange', 2)).toHaveBeenCalled();
    expect(h.viewport.getZoom()).toBe(1);
    expect(h.detected.value).toBe(false);
  });

  it('zooms by the gesture scale from its start, around the pointer, and detects a trackpad in any mode', () => {
    const h = createHarness({ scrollInput: 'mouse' });
    h.viewport.zoomAtPoint(2, ANCHOR);
    const documentUnderPointer = h.viewport.screenToDocument(ANCHOR);
    expect(pinchGesture(h, 'gesturestart', 1)).toHaveBeenCalled();
    pinchGesture(h, 'gesturechange', 1.5);
    expect(pinchGesture(h, 'gesturechange', 0.5)).toHaveBeenCalled();
    expect(h.viewport.getZoom()).toBeCloseTo(1, 10);
    const after = h.viewport.screenToDocument(ANCHOR);
    expect(after.x).toBeCloseTo(documentUnderPointer.x, 10);
    expect(after.y).toBeCloseTo(documentUnderPointer.y, 10);
    expect(h.detected.value).toBe(true);
  });
});
