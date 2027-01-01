/**
 * Transform sessions frame the selected eligible layer without retargeting and span multiple gestures/numeric edits.
 * Each session mode owns its hit targets, cursors and drags; floats are always Free.
 *
 * Free: handles scale about opposite anchors (Alt center; the aspect link, inverted by Shift, keeps proportions); rotate
 * zones use Shift 15-degree snap; interior moves with axis lock. On a layer that can warp, Mod-drag on a handle edits
 * the quad instead (Photoshop's Ctrl/⌘ shortcuts). Skew / Distort / Perspective drag quad corners and sides; Warp drags
 * mesh anchors, handles and the surface, selects anchors and splits the mesh.
 *
 * Layer origins/handles snap to the model grid; Alt bypasses move snapping but retains center-scale meaning.
 * Local-space floats never snap. A finished layer drag records one session step; pointercancel reverts only its drag.
 */

import type { CanvasDocumentContractV3, CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type {
  LayerTransform,
  TransformHandle,
  TransformRect,
  TransformTarget,
} from '@workbench/canvas-engine/transform/transformMath';
import type { LayerWarp, TransformMode } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { WarpTarget } from '@workbench/canvas-engine/transform/warp/warpHitTest';
import type {
  QuadCornerConstraint,
  QuadDragOptions,
  QuadEdgeConstraint,
  WarpCorner,
} from '@workbench/canvas-engine/transform/warp/warpQuad';
import type { Mat2d, PointerInput, PointerModifiers, Rect, Vec2 } from '@workbench/canvas-engine/types';

import { lookupDocumentLeaf } from '@workbench/canvas-engine/document-model/documentModel';
import { getDocumentLayer } from '@workbench/canvas-engine/document/documentIndex';
import { isLeafEditable } from '@workbench/canvas-engine/document/layerEligibility';
import { applyToPoint, invert, multiply } from '@workbench/canvas-engine/math/mat2d';
import { transformFrameRect } from '@workbench/canvas-engine/transform/transformFrame';
import {
  applyMove,
  applyRotate,
  applyScale,
  layerTransformMatrix,
  resizeCursorForHandle,
  transformTargetAt,
} from '@workbench/canvas-engine/transform/transformMath';
import { dragWarpSurface, moveWarpAnchors, moveWarpHandle } from '@workbench/canvas-engine/transform/warp/warpEdits';
import { anchorsInRect, warpTargetAt } from '@workbench/canvas-engine/transform/warp/warpHitTest';
import { frameFromLocal, warpSurfaceFrameAt } from '@workbench/canvas-engine/transform/warp/warpMap';
import { dragQuadCorner, dragQuadEdge, WARP_EDGES } from '@workbench/canvas-engine/transform/warp/warpQuad';
import { IS_MAC_OS } from '@workbench/hotkeys/keys';

import type { Tool, ToolContext } from './tool';

import { positionGrid } from './gridSnap';
import { hittableLayerRect, layerMatrix } from './moveHitTest';

/** Bit for the primary (usually left) mouse button in `PointerEvent.buttons`. */
const PRIMARY_BUTTON = 1;

/** Screen-space distance (CSS px) the pointer must travel before a press becomes a drag. */
export const TRANSFORM_DRAG_THRESHOLD_PX = 3;

type QuadSessionMode = 'skew' | 'distort' | 'perspective';

/** `free` is the Mod-drag shortcut on a Free-mode handle. */
type QuadMode = QuadSessionMode | 'free';

const quadCornerOptions = (mode: QuadMode, { alt, shift }: PointerModifiers): QuadDragOptions<QuadCornerConstraint> => {
  if (mode === 'skew') {
    return { constraint: 'side', mirror: alt };
  }
  if (mode === 'perspective' || (mode === 'free' && alt && shift)) {
    return { constraint: 'perspective', mirror: false };
  }
  return { constraint: shift ? 'axis' : 'free', mirror: alt };
};

const quadEdgeOptions = (mode: QuadMode, { alt, shift }: PointerModifiers): QuadDragOptions<QuadEdgeConstraint> => ({
  constraint: mode === 'skew' || mode === 'perspective' || shift ? 'slide' : 'free',
  mirror: alt,
});

const isWarpCorner = (handle: TransformHandle): handle is WarpCorner => handle.length === 2;

/** `delta` is layer-local. */
const dragQuadHandle = (
  warp: LayerWarp,
  handle: TransformHandle,
  delta: Vec2,
  mode: QuadMode,
  modifiers: PointerModifiers
): LayerWarp => ({
  ...warp,
  quad: isWarpCorner(handle)
    ? dragQuadCorner(warp.quad, handle, delta, quadCornerOptions(mode, modifiers))
    : dragQuadEdge(warp.quad, handle, delta, quadEdgeOptions(mode, modifiers)),
});

const RESIZE_CURSORS = ['ew-resize', 'nesw-resize', 'ns-resize', 'nwse-resize'] as const;

/** Screen space is y-down; opposite directions share a cursor. */
const resizeCursorAlong = (a: Vec2, b: Vec2): string => {
  const deg = ((((Math.atan2(a.y - b.y, b.x - a.x) * 180) / Math.PI) % 180) + 180) % 180;
  return RESIZE_CURSORS[Math.round(deg / 45) % 4]!;
};

const cursorForTarget = (transform: LayerTransform, target: TransformTarget): string => {
  if (target.kind === 'scale') {
    return resizeCursorForHandle(transform, target.handle);
  }
  return target.kind === 'rotate' ? 'grab' : 'move';
};

/**
 * Layer gestures use document space; floats use layer-local space. Convert pointers through to/fromDocument so bounds,
 * transforms and gesture math share one coordinate system.
 */
interface TransformSubject {
  readonly kind: 'layer' | 'float';
  readonly rect: TransformRect;
  readonly transform: LayerTransform;
  toDocument(point: Vec2): Vec2;
  fromDocument(point: Vec2): Vec2;
  /**
   * Rotation the subject's own space adds on top of `transform.rotation`, so a resize cursor points the right way for a
   * float on a rotated layer.
   */
  readonly spaceRotation: number;
}

/** The open layer session as the gestures see it. */
interface LayerSession {
  readonly mode: TransformMode;
  readonly transform: LayerTransform;
  /** Null when the layer cannot warp. */
  readonly warp: LayerWarp | null;
  /** What Free mode frames: the warped bounds once the warp is not identity. Derived on first read. */
  frameRect(): TransformRect;
  /** Document → layer-local. */
  readonly toLocal: Mat2d;
  /** Layer-local → CSS px. */
  readonly toScreen: Mat2d;
}

/** A pressed target's drag: `drag` runs past the threshold, `release` on pointer-up, `cancel` restores the press state. */
interface Gesture {
  readonly startScreen: Vec2;
  cursor(modifiers: PointerModifiers): string;
  drag(input: PointerInput): void;
  release(moved: boolean, input: PointerInput): void;
  cancel(): void;
}

const identityPoint = (point: Vec2): Vec2 => point;

const layerSubject = (session: LayerSession): TransformSubject => ({
  fromDocument: identityPoint,
  kind: 'layer',
  rect: session.frameRect(),
  spaceRotation: 0,
  toDocument: identityPoint,
  transform: session.transform,
});

/** An armed split cuts through the visible surface point under the pointer. */
const splitFrameAt = (session: LayerSession, warp: LayerWarp, point: Vec2, target: WarpTarget | null): Vec2 | null =>
  target?.kind === 'line' || target?.kind === 'surface'
    ? target.frame
    : warpSurfaceFrameAt(warp, session.toScreen, point);

/** A line of constant u is vertical, so the perpendicular split through it is horizontal. */
const perpendicularSplit = (axis: 'u' | 'v'): 'horizontal' | 'vertical' => (axis === 'u' ? 'horizontal' : 'vertical');

/**
 * Whether a transform session may open on `layer`: an editable, non-empty leaf. `liveRect` also counts pixels the live
 * cache holds but persistence has not acknowledged yet.
 */
export const isTransformEligible = (
  layer: CanvasLayerContract,
  doc: CanvasDocumentContractV3,
  liveRect?: Rect
): boolean => isLeafEditable(lookupDocumentLeaf(doc, layer.id)) && hittableLayerRect(layer, doc, liveRect) !== null;

/** `isMacOs` picks the Mod key: ⌘ on macOS, where Ctrl-click opens the context menu, Ctrl elsewhere. */
export const createTransformTool = ({ isMacOs = IS_MAC_OS }: { isMacOs?: boolean } = {}): Tool => {
  let gesture: Gesture | null = null;
  let moved = false;
  // The cursor for the target under the pointer while idle (session but no drag).
  let hoverCursor: string | null = null;
  // The latest pointer sample with the modifiers now held, so a modifier key acts without a pointer move.
  let lastInput: PointerInput | null = null;

  const isMod = (modifiers: PointerModifiers): boolean => (isMacOs ? modifiers.meta : modifiers.ctrl);

  /** Live floats take precedence over layer sessions so the frame follows detached pixels. */
  const floatSubject = (ctx: ToolContext): TransformSubject | null => {
    const doc = ctx.getDocument();
    const float = ctx.getFloatingSelection?.() ?? null;
    const layer = doc && float ? getDocumentLayer(doc, float.layerId) : undefined;
    const matrix = layer ? layerMatrix(layer.transform) : null;
    const inverse = matrix ? invert(matrix) : null;
    if (!float || !layer || !matrix || !inverse) {
      return null;
    }
    return {
      fromDocument: (point) => applyToPoint(inverse, point),
      kind: 'float',
      rect: float.pixels.rect,
      spaceRotation: layer.transform.rotation,
      toDocument: (point) => applyToPoint(matrix, point),
      transform: float.transform,
    };
  };

  const layerSessionOf = (ctx: ToolContext): LayerSession | null => {
    const doc = ctx.getDocument();
    const session = ctx.stores.transformSession.get();
    const layer = doc && session ? getDocumentLayer(doc, session.layerId) : undefined;
    const rect = doc && layer ? hittableLayerRect(layer, doc) : null;
    const matrix = session ? layerTransformMatrix(session.transform) : null;
    const toLocal = matrix ? invert(matrix) : null;
    if (!session || !rect || !matrix || !toLocal) {
      return null;
    }
    const warp = ctx.stores.transformWarp.get();
    let frame: TransformRect | null = null;
    return {
      frameRect: () => (frame ??= transformFrameRect(rect, warp)),
      mode: warp ? session.mode : 'free',
      toLocal,
      toScreen: multiply(ctx.viewport.viewMatrix(1), matrix),
      transform: session.transform,
      warp,
    };
  };

  /** Publishes a live transform to whichever subject the gesture is driving. */
  const publish = (ctx: ToolContext, kind: TransformSubject['kind'], transform: LayerTransform): void => {
    if (kind === 'float') {
      ctx.setFloatingTransform?.(transform);
    } else {
      ctx.updateTransformSession?.(transform);
    }
  };

  const selectAnchors = (ctx: ToolContext, anchors: readonly number[]): void => {
    ctx.setTransformWarpSelection?.(anchors);
    ctx.invalidate({ overlay: true });
  };

  const setSplitHover = (ctx: ToolContext, frame: Vec2 | null): void => {
    const store = ctx.stores.transformWarpSplitHover;
    const before = store.get();
    store.set(frame);
    if (store.get() !== before) {
      ctx.invalidate({ overlay: true });
    }
  };

  // ---- Free: TRS handles, plus the Mod quad shortcuts on a layer that can warp.

  /** The cursor for a target, accounting for any rotation the subject's space adds. */
  const freeCursor = (subject: TransformSubject, target: TransformTarget): string =>
    cursorForTarget({ ...subject.transform, rotation: subject.transform.rotation + subject.spaceRotation }, target);

  const freeTargetAt = (ctx: ToolContext, subject: TransformSubject, screenPoint: Vec2): TransformTarget | null =>
    transformTargetAt({
      point: screenPoint,
      rect: subject.rect,
      toScreen: (p) => ctx.viewport.documentToScreen(subject.toDocument(p)),
      transform: subject.transform,
    });

  const nextTransform = (
    ctx: ToolContext,
    subject: TransformSubject,
    target: TransformTarget,
    startPointer: Vec2,
    input: PointerInput
  ): LayerTransform => {
    const pointer = subject.fromDocument(input.documentPoint);
    const start = subject.transform;
    // A float works in its layer's LOCAL space, so a document-space grid would skew it on a rotated/scaled layer — only
    // layer gestures snap.
    const gridFor = (bypass: boolean): number => (subject.kind === 'layer' ? positionGrid(ctx, bypass) : 0);
    switch (target.kind) {
      case 'move':
        return applyMove(
          start,
          { x: pointer.x - startPointer.x, y: pointer.y - startPointer.y },
          input.modifiers.shift,
          gridFor(input.modifiers.alt)
        );
      case 'scale':
        return applyScale({
          alt: input.modifiers.alt,
          constrain: ctx.stores.transformOptions.get().aspectLinked !== input.modifiers.shift,
          // No alt bypass on a scale handle — alt already means scale-about-center.
          grid: gridFor(false),
          handle: target.handle,
          pointerDoc: pointer,
          rect: subject.rect,
          start,
          startPointerDoc: startPointer,
        });
      case 'rotate':
        return applyRotate({
          pointerDoc: pointer,
          shift: input.modifiers.shift,
          rect: subject.rect,
          start,
          startPointerDoc: startPointer,
        });
    }
  };

  /** `warp` enables the Mod shortcuts; Mod is read live, so the drag switches between scaling and the quad. */
  const freeGesture = (
    ctx: ToolContext,
    subject: TransformSubject,
    target: TransformTarget,
    input: PointerInput,
    warp: LayerWarp | null
  ): Gesture => {
    const startTransform = subject.transform;
    const startPointer = subject.fromDocument(input.documentPoint);
    const toLocal = subject.kind === 'layer' && warp ? invert(layerTransformMatrix(startTransform)) : null;
    const startLocal = toLocal ? applyToPoint(toLocal, input.documentPoint) : null;
    let shownTransform = startTransform;
    let shownWarp = warp;
    const show = (transform: LayerTransform, nextWarp: LayerWarp | null): void => {
      if (transform !== shownTransform) {
        shownTransform = transform;
        publish(ctx, subject.kind, transform);
      }
      if (nextWarp && nextWarp !== shownWarp) {
        shownWarp = nextWarp;
        ctx.updateTransformWarp?.(nextWarp);
      }
    };
    const cursor = target.kind === 'rotate' ? 'grabbing' : freeCursor(subject, target);
    return {
      cancel: () => {
        if (subject.kind === 'float') {
          if (ctx.getFloatingSelection?.()) {
            ctx.setFloatingTransform?.(startTransform);
          }
        } else if (ctx.stores.transformSession.get()) {
          ctx.updateTransformSession?.(startTransform);
          if (warp && shownWarp !== warp) {
            ctx.updateTransformWarp?.(warp);
          }
        }
      },
      cursor: () => cursor,
      drag: (next) => {
        if (warp && toLocal && startLocal && target.kind === 'scale' && isMod(next.modifiers)) {
          const p = applyToPoint(toLocal, next.documentPoint);
          const delta = { x: p.x - startLocal.x, y: p.y - startLocal.y };
          show(startTransform, dragQuadHandle(warp, target.handle, delta, 'free', next.modifiers));
        } else {
          show(nextTransform(ctx, subject, target, startPointer, next), warp);
        }
      },
      release: (didMove) => {
        if (didMove && subject.kind === 'layer') {
          ctx.commitTransformStep?.();
        }
      },
      startScreen: input.screenPoint,
    };
  };

  const freePress = (
    ctx: ToolContext,
    subject: TransformSubject,
    warp: LayerWarp | null,
    input: PointerInput
  ): Gesture | null => {
    const target = freeTargetAt(ctx, subject, input.screenPoint);
    // A press off the frame is a no-op; the subject persists.
    return target ? freeGesture(ctx, subject, target, input, warp) : null;
  };

  const freeHover = (ctx: ToolContext, subject: TransformSubject, input: PointerInput): string => {
    const target = freeTargetAt(ctx, subject, input.screenPoint);
    return target ? freeCursor(subject, target) : 'default';
  };

  // ---- Warp edits shared by the quad modes and Warp.

  /** Drives the warp from the gesture-start value; a release without a drag is a click. */
  const warpEditGesture = (
    ctx: ToolContext,
    startWarp: LayerWarp,
    input: PointerInput,
    cursor: Gesture['cursor'],
    edit: (input: PointerInput) => LayerWarp,
    onClick?: () => void
  ): Gesture => {
    let shown = startWarp;
    return {
      cancel: () => {
        if (shown !== startWarp && ctx.stores.transformSession.get()) {
          ctx.updateTransformWarp?.(startWarp);
        }
      },
      cursor,
      drag: (next) => {
        shown = edit(next);
        ctx.updateTransformWarp?.(shown);
      },
      release: (didMove) => {
        if (didMove) {
          ctx.commitTransformStep?.();
        } else {
          onClick?.();
        }
      },
      startScreen: input.screenPoint,
    };
  };

  // ---- Skew / Distort / Perspective: quad corners and sides; inside moves the layer.

  const quadTargetAt = (
    session: LayerSession,
    warp: LayerWarp,
    mode: QuadSessionMode,
    point: Vec2
  ): WarpTarget | null => warpTargetAt({ mode, point, selection: [], toScreen: session.toScreen, warp });

  const quadCursor = (
    session: LayerSession,
    warp: LayerWarp,
    mode: QuadMode,
    target: WarpTarget,
    modifiers: PointerModifiers
  ): string => {
    if (target.kind !== 'edge' || quadEdgeOptions(mode, modifiers).constraint !== 'slide') {
      return 'move';
    }
    const k = WARP_EDGES.indexOf(target.edge);
    return resizeCursorAlong(
      applyToPoint(session.toScreen, warp.quad[k]!),
      applyToPoint(session.toScreen, warp.quad[(k + 1) % 4]!)
    );
  };

  const quadPress = (
    ctx: ToolContext,
    session: LayerSession,
    warp: LayerWarp,
    mode: QuadSessionMode,
    input: PointerInput
  ): Gesture | null => {
    const target = quadTargetAt(session, warp, mode, input.screenPoint);
    if (target?.kind === 'inside') {
      return freeGesture(ctx, layerSubject(session), { kind: 'move' }, input, null);
    }
    if (target?.kind !== 'corner' && target?.kind !== 'edge') {
      return null;
    }
    const handle = target.kind === 'corner' ? target.corner : target.edge;
    const start = applyToPoint(session.toLocal, input.documentPoint);
    const cursor = (modifiers: PointerModifiers): string => quadCursor(session, warp, mode, target, modifiers);
    return warpEditGesture(ctx, warp, input, cursor, (next) => {
      const p = applyToPoint(session.toLocal, next.documentPoint);
      return dragQuadHandle(warp, handle, { x: p.x - start.x, y: p.y - start.y }, mode, next.modifiers);
    });
  };

  const quadHover = (session: LayerSession, warp: LayerWarp, mode: QuadSessionMode, input: PointerInput): string => {
    const target = quadTargetAt(session, warp, mode, input.screenPoint);
    return target ? quadCursor(session, warp, mode, target, input.modifiers) : 'default';
  };

  // ---- Warp: mesh anchors, handles, surface, selection and splits.

  const warpTargetFor = (ctx: ToolContext, session: LayerSession, warp: LayerWarp, point: Vec2): WarpTarget | null =>
    warpTargetAt({
      mode: 'warp',
      point,
      selection: ctx.stores.transformWarpEdit.get().selection,
      toScreen: session.toScreen,
      warp,
    });

  /** Drags the anchors' marquee in screen space; Shift or Mod at the press adds to the selection instead of replacing. */
  const marqueeGesture = (ctx: ToolContext, session: LayerSession, warp: LayerWarp, input: PointerInput): Gesture => {
    const additive = input.modifiers.shift || isMod(input.modifiers);
    const start = input.screenPoint;
    const clear = (): void => {
      ctx.stores.marqueePreview.set(null);
      ctx.invalidate({ overlay: true });
    };
    return {
      cancel: clear,
      cursor: () => 'crosshair',
      drag: (next) => {
        const a = ctx.viewport.screenToDocument(start);
        const b = ctx.viewport.screenToDocument(next.screenPoint);
        ctx.stores.marqueePreview.set({
          kind: 'rect',
          rect: {
            height: Math.abs(b.y - a.y),
            width: Math.abs(b.x - a.x),
            x: Math.min(a.x, b.x),
            y: Math.min(a.y, b.y),
          },
        });
        ctx.invalidate({ overlay: true });
      },
      release: (didMove, next) => {
        clear();
        if (!didMove) {
          if (!additive) {
            selectAnchors(ctx, []);
          }
          return;
        }
        const end = next.screenPoint;
        const rect = { height: end.y - start.y, width: end.x - start.x, x: start.x, y: start.y };
        const inside = anchorsInRect(warp, session.toScreen, rect);
        selectAnchors(ctx, additive ? [...ctx.stores.transformWarpEdit.get().selection, ...inside] : inside);
      },
      startScreen: start,
    };
  };

  const warpPress = (ctx: ToolContext, session: LayerSession, warp: LayerWarp, input: PointerInput): Gesture | null => {
    const { armedSplit, selection } = ctx.stores.transformWarpEdit.get();
    const { modifiers, screenPoint } = input;
    const target = warpTargetFor(ctx, session, warp, screenPoint);
    if (armedSplit) {
      const frame = splitFrameAt(session, warp, screenPoint, target);
      if (frame) {
        ctx.splitTransformWarp?.(frame, armedSplit);
        setSplitHover(ctx, null);
      }
      return null;
    }
    if (!target || (modifiers.shift && (target.kind === 'line' || target.kind === 'surface'))) {
      return marqueeGesture(ctx, session, warp, input);
    }
    if (isMod(modifiers) && (target.kind === 'line' || target.kind === 'surface')) {
      ctx.splitTransformWarp?.(target.frame, target.kind === 'line' ? perpendicularSplit(target.axis) : 'crosswise');
      ctx.invalidate({ overlay: true });
      return null;
    }
    const startFrame = frameFromLocal(warp, applyToPoint(session.toLocal, input.documentPoint));
    const frameDelta = (next: PointerInput): Vec2 => {
      const frame = frameFromLocal(warp, applyToPoint(session.toLocal, next.documentPoint));
      return { x: frame.x - startFrame.x, y: frame.y - startFrame.y };
    };
    switch (target.kind) {
      case 'anchor': {
        const anchor = target.anchorIndex;
        if (modifiers.alt) {
          ctx.toggleTransformWarpAnchors?.([anchor]);
          ctx.invalidate({ overlay: true });
          return null;
        }
        if (modifiers.shift || isMod(modifiers)) {
          selectAnchors(
            ctx,
            selection.includes(anchor) ? selection.filter((a) => a !== anchor) : [...selection, anchor]
          );
          return null;
        }
        const anchors = selection.includes(anchor) ? selection : [anchor];
        if (anchors !== selection) {
          selectAnchors(ctx, anchors);
        }
        return warpEditGesture(
          ctx,
          warp,
          input,
          () => 'move',
          (next) => moveWarpAnchors(warp, anchors, frameDelta(next))
        );
      }
      case 'handle': {
        const control = target.controlIndex;
        return warpEditGesture(
          ctx,
          warp,
          input,
          () => 'move',
          (next) => moveWarpHandle(warp, control, frameDelta(next))
        );
      }
      case 'line':
      case 'surface': {
        const { frame } = target;
        return warpEditGesture(
          ctx,
          warp,
          input,
          () => 'grabbing',
          (next) => dragWarpSurface(warp, frame, frameDelta(next)),
          () => selectAnchors(ctx, [])
        );
      }
      default:
        return null;
    }
  };

  const warpHover = (ctx: ToolContext, session: LayerSession, warp: LayerWarp, input: PointerInput): string => {
    const target = warpTargetFor(ctx, session, warp, input.screenPoint);
    if (ctx.stores.transformWarpEdit.get().armedSplit) {
      const frame = splitFrameAt(session, warp, input.screenPoint, target);
      setSplitHover(ctx, frame);
      return frame ? 'crosshair' : 'default';
    }
    setSplitHover(ctx, null);
    switch (target?.kind) {
      case 'anchor':
      case 'handle':
        return 'move';
      case 'line':
      case 'surface':
        return isMod(input.modifiers) || input.modifiers.shift ? 'crosshair' : 'grab';
      default:
        return 'default';
    }
  };

  // ---- Dispatch by subject and mode.

  const press = (ctx: ToolContext, input: PointerInput): Gesture | null | undefined => {
    const float = floatSubject(ctx);
    if (float) {
      return freePress(ctx, float, null, input);
    }
    const session = layerSessionOf(ctx);
    if (!session) {
      return undefined;
    }
    const { mode, warp } = session;
    if (mode === 'free' || !warp) {
      return freePress(ctx, layerSubject(session), warp, input);
    }
    return mode === 'warp' ? warpPress(ctx, session, warp, input) : quadPress(ctx, session, warp, mode, input);
  };

  const hover = (ctx: ToolContext, input: PointerInput): string | null => {
    const float = floatSubject(ctx);
    const session = float ? null : layerSessionOf(ctx);
    if (session?.mode !== 'warp') {
      setSplitHover(ctx, null);
    }
    if (float) {
      return freeHover(ctx, float, input);
    }
    if (!session) {
      return null;
    }
    const { mode, warp } = session;
    if (mode === 'free' || !warp) {
      return freeHover(ctx, layerSubject(session), input);
    }
    return mode === 'warp' ? warpHover(ctx, session, warp, input) : quadHover(session, warp, mode, input);
  };

  const refreshHover = (ctx: ToolContext, input: PointerInput): void => {
    const cursor = hover(ctx, input);
    if (cursor !== hoverCursor) {
      hoverCursor = cursor;
      ctx.updateCursor();
    }
  };

  /** Runs the active drag on `input`, once past the threshold. */
  const dragTo = (ctx: ToolContext, active: Gesture, previous: PointerModifiers, input: PointerInput): void => {
    if (active.cursor(input.modifiers) !== active.cursor(previous)) {
      ctx.updateCursor();
    }
    const { startScreen } = active;
    moved ||=
      Math.hypot(input.screenPoint.x - startScreen.x, input.screenPoint.y - startScreen.y) >=
      TRANSFORM_DRAG_THRESHOLD_PX;
    if (moved) {
      active.drag(input);
    }
  };

  const endGesture = (): void => {
    gesture = null;
    moved = false;
  };

  return {
    cursor: () => {
      if (gesture && lastInput) {
        return gesture.cursor(lastInput.modifiers);
      }
      return hoverCursor ?? 'default';
    },
    id: 'transform',
    // Alt scales about the centre on a handle, bypasses the grid on a move and mirrors quad drags.
    usesAltKey: true,
    onActivate: (ctx, opts) => {
      if (opts?.temporary) {
        // Temporary reactivation preserves existing edits and does not reopen from committed transforms. If deletion
        // cancelled the session mid-hold, leave it closed.
        return;
      }
      // A live float already owns the session; do not open a layer session over it.
      if (ctx.getFloatingSelection?.()) {
        return;
      }
      // Entering the tool on an eligible selected layer opens a session on it.
      const doc = ctx.getDocument();
      const selectedId = doc?.selectedLayerId;
      const selected = selectedId ? getDocumentLayer(doc, selectedId) : undefined;
      if (doc && selected && isTransformEligible(selected, doc)) {
        ctx.beginTransformSession?.(selected.id);
      }
    },
    onDeactivate: (ctx, opts) => {
      hoverCursor = null;
      lastInput = null;
      setSplitHover(ctx, null);
      endGesture();
      if (opts?.temporary) {
        // Temporary switches (only between gestures) clear hover but keep session/preview.
        return;
      }
      // A float is NOT cancelled here — the engine banks it on a real switch, so the pixels land rather than snapping
      // back.
      ctx.cancelTransform?.();
    },
    onKeyCommand: (ctx, command) => {
      if (gesture) {
        // Ignore apply/cancel during captured drags to avoid tearing down the still-active pointer session.
        return false;
      }
      if (ctx.getFloatingSelection?.()) {
        if (command === 'apply') {
          ctx.commitFloatingSelection?.();
        } else {
          ctx.cancelFloatingSelection?.();
        }
        return true;
      }
      const open = ctx.stores.transformSession.get() !== null;
      if (command === 'apply') {
        ctx.applyTransform?.();
      } else if (open) {
        ctx.cancelTransform?.();
      }
      return open;
    },
    onModifierKey: (ctx, code, pressed) => {
      const key = code === 'Alt' ? 'alt' : 'shift';
      if (code === 'Space' || !lastInput || lastInput.modifiers[key] === pressed) {
        return false;
      }
      const previous = lastInput.modifiers;
      lastInput = { ...lastInput, modifiers: { ...previous, [key]: pressed } };
      if (gesture) {
        dragTo(ctx, gesture, previous, lastInput);
      } else if (!ctx.stores.transformWarpEdit.get().armedSplit) {
        // An armed split's hover line must not come back after the pointer left the canvas.
        refreshHover(ctx, lastInput);
      }
      // Never claims the key: `usesAltKey` already refuses the picker, and Space keeps its pan hold.
      return false;
    },
    onPointerCancel: (ctx) => {
      // Revert just this drag (keep the session / the float); Escape's own session-level cancel is separate.
      if (gesture) {
        gesture.cancel();
        endGesture();
        ctx.invalidate({ overlay: true });
      }
    },
    onPointerDown: (ctx, input) => {
      if (gesture || (input.buttons & PRIMARY_BUTTON) === 0) {
        return;
      }
      lastInput = input;
      const doc = ctx.getDocument();
      if (!doc) {
        return;
      }
      const pressed = press(ctx, input);
      if (pressed !== undefined) {
        gesture = pressed;
        moved = false;
        return;
      }

      // Open a session on the selection without retargeting; it may resume a suspended one, so the press resolves
      // against the session's own state as any later press would, except that in Free a press off its targets moves
      // the layer.
      const selectedId = doc.selectedLayerId;
      const selected = selectedId ? getDocumentLayer(doc, selectedId) : undefined;
      if (!selected || !isTransformEligible(selected, doc)) {
        return;
      }
      ctx.beginTransformSession?.(selected.id);
      const session = layerSessionOf(ctx);
      if (!session) {
        return;
      }
      const free = session.mode === 'free' || !session.warp;
      gesture =
        press(ctx, input) ?? (free ? freeGesture(ctx, layerSubject(session), { kind: 'move' }, input, null) : null);
      moved = false;
    },
    onPointerMove: (ctx, input) => {
      const previous = lastInput?.modifiers ?? input.modifiers;
      lastInput = input;
      if (gesture) {
        dragTo(ctx, gesture, previous, input);
      } else {
        refreshHover(ctx, input);
      }
    },
    onPointerUp: (_ctx, input) => {
      lastInput = input;
      gesture?.release(moved, input);
      endGesture();
    },
  };
};
