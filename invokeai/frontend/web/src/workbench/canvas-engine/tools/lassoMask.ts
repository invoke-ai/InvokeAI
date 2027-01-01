import type { PointerInput, PointerModifiers, SelectionOp, Vec2 } from '@workbench/canvas-engine/types';

import { lookupDocumentLeaf } from '@workbench/canvas-engine/document-model/documentModel';
import { getDocumentLeaves } from '@workbench/canvas-engine/document/documentIndex';
import { createEmptyInpaintMask, nextInpaintMaskName } from '@workbench/canvas-engine/document/layerFactories';
import { leafPaintRefusal } from '@workbench/canvas-engine/editing/controlPixelEdit';
import { maskLassoModeFor } from '@workbench/canvas-engine/selection/selectionOpMode';
import { IS_MAC_OS } from '@workbench/hotkeys/keys';

import type { Tool, ToolContext } from './tool';

import { MASK_PAINT_COLOR } from './paintConstants';
import { movePolyline, polylinePreview, pressPolyline, startPolyline, type PolylineSession } from './polylineSession';
import { commitShapePixels, polygonShapeFrom } from './shapePixels';

/** Applies a closed lasso to the inpaint mask within the current selection and frame clip. */
const commitLassoMask = (ctx: ToolContext, points: readonly Vec2[], mode: SelectionOp): void => {
  const document = ctx.getDocument();
  // The lasso already samples the trace for its preview. Filtering again in document space can cut off visible corners.
  const first = points[0];
  const second = points.find((point) => point.x !== first?.x || point.y !== first?.y);
  // A line has no fill, but signed area alone would also reject valid self-crossing outlines.
  if (
    !first ||
    !second ||
    !points.some((point) => (second.x - first.x) * (point.y - first.y) !== (second.y - first.y) * (point.x - first.x))
  ) {
    return;
  }
  const placed = polygonShapeFrom(points, { fill: MASK_PAINT_COLOR, stroke: null, strokeWidth: 0 }, 0);
  if (!document || !placed) {
    return;
  }
  const layers = getDocumentLeaves(document);
  const masks = layers
    .filter((layer) => layer.type === 'inpaint_mask')
    .filter((layer) => {
      const leaf = lookupDocumentLeaf(document, layer.id);
      return leaf?.contributionEnabled;
    });
  const existing = masks.find((layer) => layer.id === document.selectedLayerId) ?? masks[0];
  if (!existing && (mode === 'subtract' || mode === 'intersect')) {
    return;
  }
  if (existing) {
    const leaf = lookupDocumentLeaf(document, existing.id);
    const refusal = leaf && leafPaintRefusal(leaf);
    if (refusal) {
      ctx.reportEditRefusal?.({ layerId: existing.id, layerName: existing.name, status: refusal });
      return;
    }
    if (existing.mask.bitmap) {
      const cache = ctx.layers.get(existing.id);
      if (!cache || cache.stale) {
        ctx.requestLayerRasterization?.(existing.id);
        ctx.reportEditRefusal?.({ layerId: existing.id, layerName: existing.name, status: 'layer-loading' });
        return;
      }
    }
  }
  const layer =
    existing ??
    createEmptyInpaintMask(ctx.createLayerId(), nextInpaintMaskName(layers.map((candidate) => candidate.name)));
  commitShapePixels(ctx, layer, placed, mode === 'subtract' ? 'cutout' : mode === 'add' ? 'draw' : mode, {
    ...(existing ? {} : { createdLayer: { anchor: ctx.captureInsertionAnchor('inpaint_mask', null), layer } }),
    tool: mode === 'subtract' ? 'lasso-mask-cutout' : 'lasso-mask',
  });
};

const PRIMARY_BUTTON = 1;

const distance = (a: Vec2, b: Vec2): number => Math.hypot(a.x - b.x, a.y - b.y);

/**
 * Least on-screen gap (CSS px) between a kept freehand point and the one before it. Below a pixel, so it never removes
 * an outline the user can see, at any zoom; it only collapses dense pointer samples (high-rate mice, pens) that would
 * otherwise each become a vertex the preview copies and strokes on every frame.
 */
const FREEHAND_MIN_SPACING_PX = 0.5;

/** A freehand drag in progress: document points, with the screen point each was sampled at. */
interface FreehandSession {
  kind: 'freehand';
  points: Vec2[];
  screenPoints: Vec2[];
}

/**
 * The last point gives way to a new sample while both lie within `FREEHAND_MIN_SPACING_PX` of the point before it; once
 * one leaves that radius the last point stays. Every dropped sample lies within the spacing of a kept point, so
 * thinning moves the outline by less than the spacing and keeps corners and reversals beyond it, and the outline always
 * ends at the latest sample. Redundant points on a forward straight run are dropped too.
 */
const appendFreehandPoint = (session: FreehandSession, sample: PointerInput): void => {
  const { points, screenPoints } = session;
  const point = sample.documentPoint;
  const screen = sample.screenPoint;
  const end = points.length - 1;
  const last = points[end]!;
  if (last.x === point.x && last.y === point.y) {
    return;
  }
  const previous = points[end - 1];
  const previousScreen = screenPoints[end - 1];
  if (previous && previousScreen) {
    const withinSpacing =
      distance(previousScreen, screenPoints[end]!) < FREEHAND_MIN_SPACING_PX &&
      distance(previousScreen, screen) < FREEHAND_MIN_SPACING_PX;
    const dx = last.x - previous.x;
    const dy = last.y - previous.y;
    const nextDx = point.x - last.x;
    const nextDy = point.y - last.y;
    const forwardStraight = dx * nextDy === dy * nextDx && dx * nextDx + dy * nextDy > 0;
    if (withinSpacing || forwardStraight) {
      points[end] = { x: point.x, y: point.y };
      screenPoints[end] = { x: screen.x, y: screen.y };
      return;
    }
  }
  points.push({ x: point.x, y: point.y });
  screenPoints.push({ x: screen.x, y: screen.y });
};

type MaskLassoSession =
  | FreehandSession
  | ({ kind: 'polygon'; pressed: boolean; closing: { invert: boolean } | null } & PolylineSession);

export const createMaskLassoTool = (isMacOs = IS_MAC_OS): Tool => {
  let session: MaskLassoSession | null = null;
  const invertHeld = (modifiers: PointerModifiers): boolean => (isMacOs ? modifiers.meta : modifiers.ctrl);

  const publishPreview = (ctx: ToolContext): void => {
    ctx.stores.lassoPreview.set(
      session?.kind === 'polygon'
        ? polylinePreview(session)
        : session
          ? { kind: 'freehand', points: session.points.slice() }
          : null
    );
    ctx.invalidate({ overlay: true });
  };

  const cancel = (ctx: ToolContext): void => {
    session = null;
    publishPreview(ctx);
  };

  const commit = (ctx: ToolContext, points: readonly Vec2[], invert: boolean): void => {
    cancel(ctx);
    commitLassoMask(ctx, points, maskLassoModeFor(ctx.stores.maskLassoOptions.get().mode, invert));
  };

  return {
    id: 'maskLasso',
    cursor: () => (session?.kind === 'polygon' && session.closeArmed ? 'pointer' : 'crosshair'),
    onDeactivate: (ctx, opts) => {
      if (!opts?.temporary) {
        cancel(ctx);
      }
    },
    onKeyCommand: (ctx, command) => {
      if (!session) {
        return false;
      }
      if (command === 'cancel') {
        cancel(ctx);
        return true;
      }
      if (session.kind !== 'polygon') {
        return false;
      }
      if (session.pressed) {
        session.closing = { invert: false };
      } else {
        commit(ctx, session.points, false);
      }
      return true;
    },
    onPointerCancel: cancel,
    onPointerDown: (ctx, input) => {
      if ((input.buttons & PRIMARY_BUTTON) === 0) {
        return;
      }
      const { shape } = ctx.stores.maskLassoOptions.get();
      if (!session) {
        session =
          shape === 'polygon'
            ? { ...startPolyline(input), kind: 'polygon', pressed: true, closing: null }
            : { kind: 'freehand', points: [{ ...input.documentPoint }], screenPoints: [{ ...input.screenPoint }] };
      } else if (shape === 'polygon' && session.kind === 'polygon') {
        session.pressed = true;
        if (pressPolyline(ctx, session, input, input.modifiers.shift) === 'close') {
          session.closing = { invert: invertHeld(input.modifiers) };
          return;
        }
      } else {
        return;
      }
      publishPreview(ctx);
    },
    onPointerMove: (ctx, input, batch) => {
      if (!session) {
        return;
      }
      if (session.kind === 'polygon') {
        if (movePolyline(ctx, session, input, input.modifiers.shift)) {
          ctx.updateCursor();
        }
      } else {
        for (const sample of batch) {
          appendFreehandPoint(session, sample);
        }
      }
      publishPreview(ctx);
    },
    onPointerUp: (ctx, input) => {
      if (session?.kind === 'polygon') {
        session.pressed = false;
        if (session.closing) {
          commit(ctx, session.points, session.closing.invert);
        }
      } else if (session) {
        appendFreehandPoint(session, input);
        commit(ctx, session.points, invertHeld(input.modifiers));
      }
    },
  };
};
