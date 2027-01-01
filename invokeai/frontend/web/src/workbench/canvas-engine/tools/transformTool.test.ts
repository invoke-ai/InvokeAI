import type { CanvasDocumentContractV3, CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { FloatingSelection } from '@workbench/canvas-engine/selection/floatingSelection';
import type { Tool, ToolContext } from '@workbench/canvas-engine/tools/tool';
import type { LayerTransform } from '@workbench/canvas-engine/transform/transformMath';
import type { LayerWarp, TransformMode } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { PointerInput, Vec2 } from '@workbench/canvas-engine/types';

import { stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { getDocumentLeaves } from '@workbench/canvas-engine/document/documentIndex';
import { createTestInsertionAnchorCapture } from '@workbench/canvas-engine/document/insertionAnchors.testStub';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { applyToPoint } from '@workbench/canvas-engine/math/mat2d';
import {
  layerTransformMatrix,
  TRANSFORM_ROTATE_NUB_PX,
  transformOverlayGeometry,
} from '@workbench/canvas-engine/transform/transformMath';
import { splitWarp } from '@workbench/canvas-engine/transform/warp/warpEdits';
import { createWarp } from '@workbench/canvas-engine/transform/warp/warpMap';
import { anchorControlIndex } from '@workbench/canvas-engine/transform/warp/warpMesh';
import { describe, expect, it, vi } from 'vitest';

import { createTransformTool as createTool } from './transformTool';

const createTransformTool = () => createTool({ isMacOs: false });

const imageLayer = (
  id: string,
  opts: { x?: number; y?: number; width?: number; height?: number; isLocked?: boolean; isEnabled?: boolean } = {}
): CanvasLayerContract => ({
  blendMode: 'normal',
  id,
  isEnabled: opts.isEnabled ?? true,
  isLocked: opts.isLocked ?? false,
  name: id,
  opacity: 1,
  source: { image: { height: opts.height ?? 100, imageName: id, width: opts.width ?? 100 }, type: 'image' },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: opts.x ?? 0, y: opts.y ?? 0 },
  type: 'raster',
});

const makeDoc = (layers: CanvasLayerContract[], selectedLayerId: string | null): CanvasDocumentContractV3 => ({
  background: 'transparent',
  bbox: { height: 200, width: 200, x: 0, y: 0 },
  height: 200,
  stacks: stacksFrom(layers),
  selectedLayerId,
  version: 3,
  width: 200,
});

const pointer = (
  x: number,
  y: number,
  opts: { shift?: boolean; alt?: boolean; ctrl?: boolean; buttons?: number } = {}
): PointerInput => ({
  buttons: opts.buttons ?? 1,
  documentPoint: { x, y },
  modifiers: { alt: opts.alt ?? false, ctrl: opts.ctrl ?? false, meta: false, shift: opts.shift ?? false },
  pointerType: 'mouse',
  pressure: 0.5,
  screenPoint: { x, y },
  timeStamp: 0,
});

const pointerAtScreen = (screen: Vec2, zoom: number): PointerInput => ({
  buttons: 1,
  documentPoint: { x: screen.x / zoom, y: screen.y / zoom },
  modifiers: { alt: false, ctrl: false, meta: false, shift: false },
  pointerType: 'mouse',
  pressure: 0.5,
  screenPoint: screen,
  timeStamp: 0,
});

const nubTipScreen = (
  transform: LayerTransform,
  sz: { x: number; y: number; width: number; height: number },
  zoom: number
): Vec2 => {
  const geo = transformOverlayGeometry(transform, sz);
  const toScreen = (p: Vec2) => ({ x: zoom * p.x, y: zoom * p.y });
  const a = toScreen(geo.rotationAnchor);
  const c = toScreen(geo.center);
  const dx = a.x - c.x;
  const dy = a.y - c.y;
  const len = Math.hypot(dx, dy) || 1;
  return { x: a.x + (dx / len) * TRANSFORM_ROTATE_NUB_PX, y: a.y + (dy / len) * TRANSFORM_ROTATE_NUB_PX };
};

const rotateAbout = (p: Vec2, pivot: Vec2, rad: number): Vec2 => {
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const dx = p.x - pivot.x;
  const dy = p.y - pivot.y;
  return { x: pivot.x + cos * dx - sin * dy, y: pivot.y + sin * dx + cos * dy };
};

interface Harness {
  ctx: ToolContext;
  applyCount: () => number;
  commitFloatCount: () => number;
  cancelFloatCount: () => number;
  session: () => ReturnType<ReturnType<typeof createEngineStores>['transformSession']['get']>;
  overrides: { layerId: string; override: unknown }[];
  float: { current: FloatingSelection | null };
  floatTransforms: LayerTransform[];
  warps: LayerWarp[];
  steps: ReturnType<typeof vi.fn>;
  split: ReturnType<typeof vi.fn>;
  toggle: ReturnType<typeof vi.fn>;
  selections: (readonly number[])[];
}

const createHarness = (doc: CanvasDocumentContractV3, zoom = 1, float?: FloatingSelection | null): Harness => {
  const stores = createEngineStores();
  stores.snapToGrid.set(false);
  const overrides: { layerId: string; override: unknown }[] = [];
  const state = { applyCount: 0, commitFloatCount: 0, cancelFloatCount: 0 };
  const floatRef: { current: FloatingSelection | null } = { current: float ?? null };
  const floatTransforms: LayerTransform[] = [];
  const warps: LayerWarp[] = [];
  const selections: (readonly number[])[] = [];
  const steps = vi.fn();
  const split = vi.fn();
  const toggle = vi.fn();

  const beginTransformSession = (layerId: string): void => {
    const layer = getDocumentLeaves(doc).find((entry) => entry.id === layerId);
    if (!layer) {
      return;
    }
    const start: LayerTransform = { ...layer.transform };
    stores.transformSession.set({
      canRedo: false,
      canUndo: false,
      layerId,
      mode: 'free',
      startTransform: start,
      transform: start,
    });
    const source = layer.type === 'raster' && layer.source.type === 'image' ? layer.source.image : null;
    stores.transformWarp.set(source ? createWarp({ height: source.height, width: source.width, x: 0, y: 0 }) : null);
    overrides.push({ layerId, override: start });
  };
  const updateTransformSession = (transform: LayerTransform): void => {
    const session = stores.transformSession.get();
    if (!session) {
      return;
    }
    stores.transformSession.set({ ...session, transform });
    overrides.push({ layerId: session.layerId, override: transform });
  };
  const cancelTransform = (): void => {
    const session = stores.transformSession.get();
    if (session) {
      overrides.push({ layerId: session.layerId, override: null });
    }
    stores.transformSession.set(null);
  };

  const ctx: ToolContext = {
    scheduleFrame: () => () => undefined,
    applyTransform: () => {
      state.applyCount += 1;
    },
    backend: null as never,
    beginTransformSession,
    cancelFloatingSelection: () => {
      state.cancelFloatCount += 1;
      floatRef.current = null;
    },
    cancelTransform,
    commitFloatingSelection: () => {
      state.commitFloatCount += 1;
      floatRef.current = null;
    },
    commitStructural: vi.fn(),
    commitTransformStep: steps,
    captureInsertionAnchor: createTestInsertionAnchorCapture('p'),
    createLayerId: () => 'x',
    createPath2D: (d) => ({ d }) as unknown as Path2D,
    dispatch: vi.fn(),
    beginStrokeEdit: () => null,
    getDocument: () => doc,
    getFloatingSelection: () => floatRef.current,
    invalidate: vi.fn(),
    layers: null as never,
    notifyLayerPainted: vi.fn(),
    setFloatingTransform: (transform) => {
      floatTransforms.push(transform);
      if (floatRef.current) {
        floatRef.current.transform = transform;
      }
    },
    setLayerTransformOverride: vi.fn(),
    setOverlayCursor: vi.fn(),
    setTransformWarpSelection: (anchors) => {
      selections.push(anchors);
      stores.transformWarpEdit.set({
        ...stores.transformWarpEdit.get(),
        selection: [...anchors].sort((a, b) => a - b),
      });
    },
    splitTransformWarp: split,
    stores,
    toggleTransformWarpAnchors: toggle,
    updateCursor: vi.fn(),
    updateTransformSession,
    updateTransformWarp: (warp) => {
      warps.push(warp);
      stores.transformWarp.set(warp);
    },
    viewport: {
      documentToScreen: (p: Vec2) => ({ x: zoom * p.x, y: zoom * p.y }),
      screenToDocument: (p: Vec2) => ({ x: p.x / zoom, y: p.y / zoom }),
      viewMatrix: () => ({ a: zoom, b: 0, c: 0, d: zoom, e: 0, f: 0 }),
    } as never,
  };

  return {
    applyCount: () => state.applyCount,
    cancelFloatCount: () => state.cancelFloatCount,
    commitFloatCount: () => state.commitFloatCount,
    ctx,
    float: floatRef,
    floatTransforms,
    overrides,
    selections,
    session: () => stores.transformSession.get(),
    split,
    steps,
    toggle,
    warps,
  };
};

/** Opens a session on the selected layer in `mode`, optionally over a prepared warp. */
const openIn = (tool: Tool, h: Harness, mode: TransformMode, warp?: LayerWarp): void => {
  activate(tool, h.ctx);
  const { stores } = h.ctx;
  stores.transformSession.set({ ...stores.transformSession.get()!, mode });
  if (warp) {
    stores.transformWarp.set(warp);
  }
};

const quadOf = (h: Harness): readonly Vec2[] => h.ctx.stores.transformWarp.get()!.quad;

const IDENTITY: LayerTransform = { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 };

/** The next press opens a session as the engine resumes a suspended one: transformed, in `mode`. */
const resumeOnPress = (h: Harness, mode: TransformMode, transform: LayerTransform): void => {
  h.ctx.beginTransformSession = (layerId) => {
    h.ctx.stores.transformSession.set({
      canRedo: false,
      canUndo: true,
      layerId,
      mode,
      startTransform: IDENTITY,
      transform,
    });
    h.ctx.stores.transformWarp.set(createWarp({ height: 100, width: 100, x: 0, y: 0 }));
  };
};

const activate = (t: Tool, ctx: ToolContext): void => t.onActivate?.(ctx);
const down = (t: Tool, ctx: ToolContext, i: PointerInput): void => t.onPointerDown?.(ctx, i);
const move = (t: Tool, ctx: ToolContext, i: PointerInput): void => t.onPointerMove?.(ctx, i, [i]);
const key = (t: Tool, ctx: ToolContext, code: 'Alt' | 'Shift', pressed: boolean) =>
  t.onModifierKey?.(ctx, code, pressed);
const up = (t: Tool, ctx: ToolContext, i: PointerInput): void => t.onPointerUp?.(ctx, i);

describe('transform tool: session lifecycle', () => {
  it('opens a session on the selected eligible layer when activated', () => {
    const doc = makeDoc([imageLayer('a')], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();

    activate(tool, h.ctx);

    const s = h.session();
    expect(s?.layerId).toBe('a');
    expect(s?.transform).toEqual({ rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 });
  });

  it('opens no session on a locked selected layer', () => {
    const doc = makeDoc([imageLayer('a', { isLocked: true })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();

    activate(tool, h.ctx);

    expect(h.session()).toBeNull();
  });

  it('opens no session on a hidden selected layer', () => {
    const doc = makeDoc([imageLayer('a', { isEnabled: false })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();

    activate(tool, h.ctx);

    expect(h.session()).toBeNull();
  });

  it('pressing with no session opens one on the SELECTED layer (move gesture)', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(50, 50));
    expect(h.session()?.layerId).toBe('a');
  });

  it('moves a session a press resumes from its own scale, not the committed one', () => {
    const h = createHarness(makeDoc([imageLayer('a')], 'a'));
    const tool = createTransformTool();
    const scaled = { ...IDENTITY, scaleX: 2, scaleY: 2 };
    resumeOnPress(h, 'free', scaled);

    // Inside the resumed 200 px frame, outside the committed 100 px one.
    down(tool, h.ctx, pointer(150, 150));
    move(tool, h.ctx, pointer(160, 170));

    expect(h.session()?.transform).toEqual({ ...scaled, x: 10, y: 20 });
  });

  it('opens no session when nothing is selected, however the press lands', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], null);
    const h = createHarness(doc);
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(50, 50));
    expect(h.session()).toBeNull();
  });

  it('does not adopt the layer under the pointer over the selected one', () => {
    const doc = makeDoc(
      [imageLayer('top', { width: 100, height: 100 }), imageLayer('bottom', { width: 100, height: 100 })],
      'bottom'
    );
    const h = createHarness(doc);
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(50, 50));
    expect(h.session()?.layerId).toBe('bottom');
  });
});

describe('transform tool: gestures', () => {
  it('scales via a corner handle drag (updates the session, no dispatch)', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(150, 150));
    up(tool, h.ctx, pointer(150, 150));

    const s = h.session();
    expect(s?.transform.scaleX).toBeCloseTo(1.5, 5);
    expect(s?.transform.scaleY).toBeCloseTo(1.5, 5);
    expect(h.ctx.commitStructural).not.toHaveBeenCalled();
  });

  it('keeps an edge drag proportional while the aspect link is on, and Shift frees it', () => {
    const dragEastEdge = (shift: boolean) => {
      const h = createHarness(makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a'));
      const tool = createTransformTool();
      activate(tool, h.ctx);
      down(tool, h.ctx, pointer(100, 50));
      move(tool, h.ctx, pointer(150, 50, { shift }));
      return h.session()!.transform;
    };

    const linked = dragEastEdge(false);
    expect(linked.scaleX).toBeCloseTo(1.5, 9);
    expect(linked.scaleY).toBeCloseTo(1.5, 9);
    const free = dragEastEdge(true);
    expect(free.scaleX).toBeCloseTo(1.5, 9);
    expect(free.scaleY).toBe(1);
  });

  it('moves via an interior drag', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(50, 50));
    move(tool, h.ctx, pointer(70, 65));
    up(tool, h.ctx, pointer(70, 65));

    const s = h.session();
    expect(s?.transform.x).toBeCloseTo(20, 5);
    expect(s?.transform.y).toBeCloseTo(15, 5);
  });

  it('rotates via a corner rotate zone drag', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(112, 112));
    move(tool, h.ctx, pointer(100, 130));
    up(tool, h.ctx, pointer(100, 130));

    const s = h.session();
    expect(s?.transform.rotation).not.toBe(0);
  });

  it('ignores a sub-threshold drag (no session change)', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);
    const startOverrides = h.overrides.length;

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(101, 101));
    up(tool, h.ctx, pointer(101, 101));

    expect(h.overrides.length).toBe(startOverrides);
    expect(h.session()?.transform.scaleX).toBe(1);
  });
});

describe('transform tool: grid snapping', () => {
  const snapHarness = (grid: number, float?: FloatingSelection) => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc, 1, float);
    h.ctx.stores.snapToGrid.set(true);
    h.ctx.stores.bboxGrid.set(grid);
    return h;
  };

  it('snaps an interior move to the grid', () => {
    const h = snapHarness(8);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(50, 50));
    move(tool, h.ctx, pointer(71, 65));
    up(tool, h.ctx, pointer(71, 65));

    expect(h.session()?.transform.x).toBeCloseTo(24, 5);
    expect(h.session()?.transform.y).toBeCloseTo(16, 5);
  });

  it('bypasses the move snap while alt is held', () => {
    const h = snapHarness(8);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(50, 50));
    move(tool, h.ctx, pointer(71, 65, { alt: true }));

    expect(h.session()?.transform.x).toBeCloseTo(21, 5);
    expect(h.session()?.transform.y).toBeCloseTo(15, 5);
  });

  it('lands a dragged scale handle on the grid', () => {
    const h = snapHarness(8);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    // se corner at doc (100,100) dragged to (153,153) → snaps to (152,152).
    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(153, 153));

    expect(h.session()?.transform.scaleX).toBeCloseTo(1.52, 5);
    expect(h.session()?.transform.scaleY).toBeCloseTo(1.52, 5);
  });

  it('still scales about center under alt (alt is not a bypass on a handle)', () => {
    const h = snapHarness(8);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(153, 153, { alt: true }));

    const next = h.session()!.transform;
    const center = applyToPoint(layerTransformMatrix(next), { x: 50, y: 50 });
    expect(center.x).toBeCloseTo(50, 5);
    expect(center.y).toBeCloseTo(50, 5);
  });

  it('does not snap a float gesture (its transform is layer-local)', () => {
    const float = {
      layerId: 'a',
      pixels: { rect: { height: 100, width: 100, x: 0, y: 0 } },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
    } as FloatingSelection;
    const h = snapHarness(8, float);
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(50, 50));
    move(tool, h.ctx, pointer(71, 65));

    expect(h.floatTransforms.at(-1)).toMatchObject({ x: 21, y: 15 });
  });
});

describe('transform tool: rotation nub (regression — a nub press must rotate, not reset)', () => {
  const transformed: LayerTransform = { rotation: 0.4, scaleX: 1.6, scaleY: 1.3, x: 30, y: 20 };
  const layerSize = { height: 100, width: 100, x: 0, y: 0 };

  const run = (zoom: number): void => {
    const layer: CanvasLayerContract = { ...imageLayer('a'), transform: transformed };
    const doc = makeDoc([layer], 'a');
    const h = createHarness(doc, zoom);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    const startTransform = h.session()?.transform;
    expect(startTransform).toEqual(transformed);
    const overridesBefore = h.overrides.length;

    const tip = nubTipScreen(transformed, layerSize, zoom);
    down(tool, h.ctx, pointerAtScreen(tip, zoom));

    expect(h.session()?.transform).toEqual(startTransform);
    expect(h.overrides.length).toBe(overridesBefore);

    const geo = transformOverlayGeometry(transformed, layerSize);
    const centerScreen: Vec2 = { x: zoom * geo.center.x, y: zoom * geo.center.y };
    const moved = rotateAbout(tip, centerScreen, 0.5);
    move(tool, h.ctx, pointerAtScreen(moved, zoom));

    const after = h.session()?.transform;
    expect(after).toBeDefined();
    expect(after?.scaleX).toBeCloseTo(transformed.scaleX, 6);
    expect(after?.scaleY).toBeCloseTo(transformed.scaleY, 6);
    expect(after?.rotation).toBeCloseTo(transformed.rotation + 0.5, 6);
  };

  it.each([1, 2.5])('rotates (does not reset) at zoom %s', (zoom) => run(zoom));
});

describe('transform tool: apply / cancel', () => {
  it('Enter applies the session', () => {
    const doc = makeDoc([imageLayer('a')], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    tool.onKeyCommand?.(h.ctx, 'apply');

    expect(h.applyCount()).toBe(1);
  });

  it('Escape cancels the session', () => {
    const doc = makeDoc([imageLayer('a')], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);
    expect(h.session()).not.toBeNull();

    tool.onKeyCommand?.(h.ctx, 'cancel');

    expect(h.session()).toBeNull();
  });

  it('tool switch (deactivate) cancels the session', () => {
    const doc = makeDoc([imageLayer('a')], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    tool.onDeactivate?.(h.ctx);

    expect(h.session()).toBeNull();
  });

  it('pointercancel reverts the drag but keeps the session', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(160, 160));
    expect(h.session()?.transform.scaleX).toBeGreaterThan(1);

    tool.onPointerCancel?.(h.ctx);

    const s = h.session();
    expect(s).not.toBeNull();
    expect(s?.transform.scaleX).toBe(1);
  });

  it('Enter mid-drag no-ops: the gesture continues (a further move still updates the session) and pointer-up still works', () => {
    const doc = makeDoc([imageLayer('a', { width: 100, height: 100 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(120, 120));
    const midDrag = h.session()?.transform.scaleX;
    expect(midDrag).toBeGreaterThan(1);

    tool.onKeyCommand?.(h.ctx, 'apply');

    expect(h.applyCount()).toBe(0);

    move(tool, h.ctx, pointer(150, 150));
    expect(h.session()?.transform.scaleX).toBeGreaterThan(midDrag!);

    up(tool, h.ctx, pointer(150, 150));
    expect(h.session()).not.toBeNull();
  });
});

describe('transform tool: temp-tool switch (space/alt hold)', () => {
  it('a temporary deactivate preserves the session; the matching temporary activate leaves it untouched', () => {
    const doc = makeDoc([imageLayer('a', { x: 5, y: 5 })], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);
    h.ctx.updateTransformSession?.({ rotation: 0, scaleX: 2, scaleY: 1, x: 40, y: 5 });
    const edited = h.session()?.transform;

    tool.onDeactivate?.(h.ctx, { temporary: true });
    expect(h.session()?.transform).toEqual(edited);

    tool.onActivate?.(h.ctx, { temporary: true });
    expect(h.session()?.transform).toEqual(edited);
  });

  it('a temporary activate does not resurrect a session the engine already cancelled while held (e.g. its layer was deleted)', () => {
    const doc = makeDoc([imageLayer('a')], 'a');
    const h = createHarness(doc);
    const tool = createTransformTool();
    activate(tool, h.ctx);
    expect(h.session()).not.toBeNull();

    tool.onDeactivate?.(h.ctx, { temporary: true });
    h.ctx.cancelTransform?.();
    expect(h.session()).toBeNull();

    tool.onActivate?.(h.ctx, { temporary: true });
    expect(h.session()).toBeNull();
  });
});

describe('transform tool: floating selections', () => {
  const IDENTITY: LayerTransform = { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 };

  const makeFloat = (layerId: string, rect = { height: 100, width: 100, x: 0, y: 0 }): FloatingSelection =>
    ({ layerId, pixels: { rect }, transform: { ...IDENTITY } }) as FloatingSelection;

  const doc = (layerOpts: Parameters<typeof imageLayer>[1] = { height: 100, width: 100 }) =>
    makeDoc([imageLayer('a', layerOpts)], 'a');

  it('frames the float instead of opening a layer session on activate', () => {
    const h = createHarness(doc(), 1, makeFloat('a'));
    const tool = createTransformTool();

    activate(tool, h.ctx);

    expect(h.session()).toBeNull();
  });

  it('moves the float when the frame interior is dragged', () => {
    const h = createHarness(doc(), 1, makeFloat('a'));
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(50, 50));
    move(tool, h.ctx, pointer(70, 60));

    expect(h.floatTransforms.at(-1)).toMatchObject({ x: 20, y: 10 });
    expect(h.session()).toBeNull();
  });

  it('scales the float from a corner handle', () => {
    const h = createHarness(doc(), 1, makeFloat('a'));
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(150, 150));

    const scaled = h.floatTransforms.at(-1)!;
    expect(scaled.scaleX).toBeCloseTo(1.5, 5);
    expect(scaled.scaleY).toBeCloseTo(1.5, 5);
  });

  it('maps the pointer through the layer matrix, so a scaled layer drags true', () => {
    const h = createHarness(doc({ height: 100, width: 100 }), 1, makeFloat('a'));
    const scaled = getDocumentLeaves(h.ctx.getDocument())[0]!;
    scaled.transform.scaleX = 2;
    scaled.transform.scaleY = 2;
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(50, 50));
    move(tool, h.ctx, pointer(90, 50));

    expect(h.floatTransforms.at(-1)).toMatchObject({ x: 20, y: 0 });
  });

  it('banks the float on Enter rather than applying a layer transform', () => {
    const h = createHarness(doc(), 1, makeFloat('a'));
    const tool = createTransformTool();

    tool.onKeyCommand?.(h.ctx, 'apply');

    expect(h.commitFloatCount()).toBe(1);
    expect(h.applyCount()).toBe(0);
  });

  it('abandons the float on Escape', () => {
    const h = createHarness(doc(), 1, makeFloat('a'));
    const tool = createTransformTool();

    tool.onKeyCommand?.(h.ctx, 'cancel');

    expect(h.cancelFloatCount()).toBe(1);
  });

  it('reverts only the current drag on pointercancel, keeping the float', () => {
    const h = createHarness(doc(), 1, makeFloat('a'));
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(50, 50));
    move(tool, h.ctx, pointer(70, 60));
    tool.onPointerCancel?.(h.ctx);

    expect(h.floatTransforms.at(-1)).toEqual(IDENTITY);
    expect(h.float.current).not.toBeNull();
    expect(h.cancelFloatCount()).toBe(0);
  });

  it('does not cancel the float on a real tool switch — the engine banks it', () => {
    const h = createHarness(doc(), 1, makeFloat('a'));
    const tool = createTransformTool();

    tool.onDeactivate?.(h.ctx);

    expect(h.cancelFloatCount()).toBe(0);
    expect(h.float.current).not.toBeNull();
  });

  it('presses off the frame are a no-op — the float stays framed', () => {
    const h = createHarness(doc(), 1, makeFloat('a', { height: 20, width: 20, x: 0, y: 0 }));
    const tool = createTransformTool();

    down(tool, h.ctx, pointer(400, 400));
    move(tool, h.ctx, pointer(420, 420));

    expect(h.floatTransforms).toHaveLength(0);
    expect(h.float.current).not.toBeNull();
  });
});

describe('transform tool: quad modes', () => {
  const doc = (transform?: LayerTransform) =>
    makeDoc([{ ...imageLayer('a'), ...(transform ? { transform } : {}) }], 'a');

  it('drags a Distort corner through the layer transform and records one step on release', () => {
    const h = createHarness(doc({ rotation: 0, scaleX: 2, scaleY: 2, x: 10, y: 20 }));
    const tool = createTransformTool();
    openIn(tool, h, 'distort');

    down(tool, h.ctx, pointer(210, 220));
    move(tool, h.ctx, pointer(220, 235));
    move(tool, h.ctx, pointer(230, 250));
    up(tool, h.ctx, pointer(230, 250));

    expect(quadOf(h)).toEqual([
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 110, y: 115 },
      { x: 0, y: 100 },
    ]);
    expect(h.session()?.transform).toEqual({ rotation: 0, scaleX: 2, scaleY: 2, x: 10, y: 20 });
    expect(h.steps).toHaveBeenCalledTimes(1);
  });

  it('restores the press-time quad on pointercancel and records nothing', () => {
    const h = createHarness(doc());
    const tool = createTransformTool();
    openIn(tool, h, 'distort');
    const start = h.ctx.stores.transformWarp.get();

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(130, 120));
    tool.onPointerCancel?.(h.ctx);

    expect(h.ctx.stores.transformWarp.get()).toEqual(start);
    expect(h.steps).not.toHaveBeenCalled();
  });

  it('switches a Distort side to sliding and back as Shift changes mid-drag, without a pointer move', () => {
    const h = createHarness(doc());
    const tool = createTransformTool();
    openIn(tool, h, 'distort');
    const free = [
      { x: 0, y: 0 },
      { x: 120, y: 10 },
      { x: 120, y: 110 },
      { x: 0, y: 100 },
    ];

    down(tool, h.ctx, pointer(100, 50));
    move(tool, h.ctx, pointer(120, 60));
    expect(quadOf(h)).toEqual(free);
    expect(tool.cursor?.(h.ctx)).toBe('move');

    expect(key(tool, h.ctx, 'Shift', true)).toBe(false);
    expect(quadOf(h)).toEqual([
      { x: 0, y: 0 },
      { x: 100, y: 10 },
      { x: 100, y: 110 },
      { x: 0, y: 100 },
    ]);
    expect(tool.cursor?.(h.ctx)).toBe('ns-resize');
    expect(h.ctx.updateCursor).toHaveBeenCalledTimes(1);

    key(tool, h.ctx, 'Shift', false);
    expect(quadOf(h)).toEqual(free);
    expect(tool.cursor?.(h.ctx)).toBe('move');
  });

  it('follows Shift in the hover cursor over a Distort side', () => {
    const h = createHarness(doc());
    const tool = createTransformTool();
    openIn(tool, h, 'distort');

    move(tool, h.ctx, pointer(100, 50, { buttons: 0 }));
    expect(tool.cursor?.(h.ctx)).toBe('move');
    key(tool, h.ctx, 'Shift', true);
    expect(tool.cursor?.(h.ctx)).toBe('ns-resize');
  });

  it('scales about the centre while Alt is held mid-drag in Free', () => {
    const h = createHarness(doc());
    const tool = createTransformTool();
    openIn(tool, h, 'free');

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(110, 110));
    key(tool, h.ctx, 'Alt', true);

    expect(h.session()?.transform).toMatchObject({
      scaleX: expect.closeTo(1.2, 9),
      scaleY: expect.closeTo(1.2, 9),
      x: expect.closeTo(-10, 9),
      y: expect.closeTo(-10, 9),
    });
  });

  it('moves the partner corner the opposite way in Perspective', () => {
    const h = createHarness(doc());
    const tool = createTransformTool();
    openIn(tool, h, 'perspective');

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(120, 100));

    expect(quadOf(h)).toEqual([
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 120, y: 100 },
      { x: -20, y: 100 },
    ]);
  });

  it('distorts a corner on a Free Mod-drag instead of scaling', () => {
    const h = createHarness(doc());
    const tool = createTransformTool();
    openIn(tool, h, 'free');

    down(tool, h.ctx, pointer(100, 100, { ctrl: true }));
    move(tool, h.ctx, pointer(120, 130, { ctrl: true }));

    expect(h.session()?.transform.scaleX).toBe(1);
    expect(quadOf(h)[2]).toEqual({ x: 120, y: 130 });
  });

  it('frames the warped bounds in Free mode, so its handles scale that rect', () => {
    const warped = { ...createWarp({ height: 100, width: 100, x: 0, y: 0 }) };
    const h = createHarness(doc());
    const tool = createTransformTool();
    openIn(tool, h, 'free', {
      ...warped,
      quad: [warped.quad[0], warped.quad[1], { x: 150, y: 150 }, warped.quad[3]],
    });

    down(tool, h.ctx, pointer(150, 150));
    move(tool, h.ctx, pointer(225, 225));

    expect(h.session()?.transform.scaleX).toBeCloseTo(1.5, 9);
    expect(h.session()?.transform.scaleY).toBeCloseTo(1.5, 9);
  });
});

describe('transform tool: warp mode', () => {
  const NW = 0;
  const NE = 1;
  const SW = 2;
  const SE = 3;

  const warpHarness = (warp?: LayerWarp, selection: number[] = []) => {
    const h = createHarness(makeDoc([imageLayer('a')], 'a'));
    const tool = createTransformTool();
    openIn(tool, h, 'warp', warp);
    h.ctx.stores.transformWarpEdit.set({ armedSplit: null, selection });
    return { h, tool };
  };

  const anchorFrame = (h: Harness, anchor: number): Vec2 => {
    const mesh = h.ctx.stores.transformWarp.get()!.mesh!;
    return mesh.points[anchorControlIndex(mesh, anchor)]!;
  };

  it('drags the whole selection from a selected anchor, in frame units', () => {
    const { h, tool } = warpHarness(undefined, [NW, NE]);

    down(tool, h.ctx, pointer(100, 0));
    move(tool, h.ctx, pointer(110, 20));
    up(tool, h.ctx, pointer(110, 20));

    expect(anchorFrame(h, NW)).toEqual({ x: expect.closeTo(0.1, 9), y: expect.closeTo(0.2, 9) });
    expect(anchorFrame(h, NE)).toEqual({ x: expect.closeTo(1.1, 9), y: expect.closeTo(0.2, 9) });
    expect(anchorFrame(h, SE)).toEqual({ x: 1, y: 1 });
    expect(h.steps).toHaveBeenCalledTimes(1);
  });

  it('drags the mesh when a press resumes a Warp session, leaving the layer in place', () => {
    const h = createHarness(makeDoc([imageLayer('a')], 'a'));
    const tool = createTransformTool();
    resumeOnPress(h, 'warp', IDENTITY);

    down(tool, h.ctx, pointer(100, 100));
    move(tool, h.ctx, pointer(110, 120));

    expect(anchorFrame(h, SE)).toEqual({ x: expect.closeTo(1.1, 9), y: expect.closeTo(1.2, 9) });
    expect(h.session()?.transform).toEqual(IDENTITY);
  });

  it('never moves the layer from a modifier-click that resumes a Warp session', () => {
    const h = createHarness(makeDoc([imageLayer('a')], 'a'));
    const tool = createTransformTool();
    resumeOnPress(h, 'warp', IDENTITY);

    down(tool, h.ctx, pointer(0, 100, { alt: true }));
    move(tool, h.ctx, pointer(20, 120, { alt: true }));

    expect(h.toggle).toHaveBeenCalledWith([SW]);
    expect(h.session()?.transform).toEqual(IDENTITY);
    expect(h.warps).toHaveLength(0);
  });

  it.each([{ shift: true }, { ctrl: true }])('toggles an anchor without dragging on a click with %o', (modifiers) => {
    const { h, tool } = warpHarness(undefined, [NW]);

    down(tool, h.ctx, pointer(100, 100, modifiers));
    move(tool, h.ctx, pointer(120, 120, modifiers));

    expect(h.ctx.stores.transformWarpEdit.get().selection).toEqual([NW, SE]);
    expect(h.warps).toHaveLength(0);
  });

  it('toggles independence on Alt-click without dragging', () => {
    const { h, tool } = warpHarness();

    down(tool, h.ctx, pointer(0, 100, { alt: true }));
    move(tool, h.ctx, pointer(20, 120, { alt: true }));

    expect(h.toggle).toHaveBeenCalledWith([SW]);
    expect(h.warps).toHaveLength(0);
  });

  it('splits at the pressed mesh point while a split is armed', () => {
    const { h, tool } = warpHarness();
    h.ctx.stores.transformWarpEdit.set({ armedSplit: 'vertical', selection: [] });

    down(tool, h.ctx, pointer(40, 50));

    const [frame, kind] = h.split.mock.calls[0]!;
    expect(kind).toBe('vertical');
    expect(frame.x).toBeCloseTo(0.4, 9);
    expect(frame.y).toBeCloseTo(0.5, 9);
  });

  it('adds the perpendicular split on a Mod-click on a split line', () => {
    const { h, tool } = warpHarness(
      splitWarp(createWarp({ height: 100, width: 100, x: 0, y: 0 }), { x: 0.5, y: 0.5 }, 'vertical')
    );

    down(tool, h.ctx, pointer(50, 50, { ctrl: true }));

    expect(h.split).toHaveBeenCalledWith({ x: 0.5, y: 0.5 }, 'horizontal');
  });

  it('lets Shift win over a Mod split on the surface', () => {
    const { h, tool } = warpHarness(undefined, [SE]);
    const modifiers = { ctrl: true, shift: true };

    down(tool, h.ctx, pointer(40, 40, modifiers));
    move(tool, h.ctx, pointer(-10, -10, modifiers));
    up(tool, h.ctx, pointer(-10, -10, modifiers));

    expect(h.split).not.toHaveBeenCalled();
    expect(h.ctx.stores.transformWarpEdit.get().selection).toEqual([NW, SE]);
  });

  it('replaces the selection with a plain marquee from outside the mesh, and clears it on a click there', () => {
    const { h, tool } = warpHarness(undefined, [SE]);

    down(tool, h.ctx, pointer(-30, -30));
    move(tool, h.ctx, pointer(60, 120));
    up(tool, h.ctx, pointer(60, 120));
    expect(h.ctx.stores.transformWarpEdit.get().selection).toEqual([NW, SW]);

    down(tool, h.ctx, pointer(-30, -30, { shift: true }));
    up(tool, h.ctx, pointer(-30, -30, { shift: true }));
    expect(h.ctx.stores.transformWarpEdit.get().selection).toEqual([NW, SW]);

    down(tool, h.ctx, pointer(-30, -30));
    up(tool, h.ctx, pointer(-30, -30));
    expect(h.ctx.stores.transformWarpEdit.get().selection).toEqual([]);
  });

  it('adds the anchors inside a Shift-drag from the surface, leaving the warp alone', () => {
    const { h, tool } = warpHarness(undefined, [SE]);

    down(tool, h.ctx, pointer(40, 40, { shift: true }));
    move(tool, h.ctx, pointer(-10, -10, { shift: true }));
    up(tool, h.ctx, pointer(-10, -10, { shift: true }));

    expect(h.ctx.stores.transformWarpEdit.get().selection).toEqual([NW, SE]);
    expect(h.warps).toHaveLength(0);
    expect(h.steps).not.toHaveBeenCalled();
  });

  it('adds the anchors inside a Shift-drag marquee on release', () => {
    const { h, tool } = warpHarness(undefined, [SE]);

    down(tool, h.ctx, pointer(-30, -30, { shift: true }));
    move(tool, h.ctx, pointer(60, 120, { shift: true }));
    expect(h.ctx.stores.marqueePreview.get()).toEqual({
      kind: 'rect',
      rect: { height: 150, width: 90, x: -30, y: -30 },
    });
    up(tool, h.ctx, pointer(60, 120, { shift: true }));

    expect(h.ctx.stores.transformWarpEdit.get().selection).toEqual([NW, SW, SE]);
    expect(h.ctx.stores.marqueePreview.get()).toBeNull();
  });
});
