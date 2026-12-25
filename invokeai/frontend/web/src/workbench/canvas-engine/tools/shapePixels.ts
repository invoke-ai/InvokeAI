import type { CanvasLayerContract, CanvasLayerSourceContract } from '@workbench/canvas-engine/contracts';
import type { PlacedSurface, Rect, Vec2 } from '@workbench/canvas-engine/types';

import { isLayerTransparencyLocked } from '@workbench/canvas-engine/document/layerEligibility';
import { isMaskLayer } from '@workbench/canvas-engine/document/sources';
import { polygonBounds } from '@workbench/canvas-engine/freehand';
import { identity, invert, multiply, translate } from '@workbench/canvas-engine/math/mat2d';
import { intersect, roundOut, transformBounds, union } from '@workbench/canvas-engine/math/rect';
import { drawShapeSource } from '@workbench/canvas-engine/render/rasterizers/shapeRasterizer';
import { installCreatedStrokeLayer } from '@workbench/canvas-engine/strokeCommit';

import type { StrokeCommittedEvent, ToolContext } from './tool';

import { layerMatrix } from './moveHitTest';
import { MASK_PAINT_COLOR } from './paintConstants';
import { MIN_POLYLINE_POINTS } from './polylineSession';

export interface PlacedShape {
  source: Extract<CanvasLayerSourceContract, { type: 'shape' }>;
  rect: Rect;
}

const drawsNothing = (source: PlacedShape['source']): boolean =>
  source.fill === null && (source.stroke === null || source.strokeWidth <= 0);

const coverageOf = (source: PlacedShape['source']): PlacedShape['source'] => ({
  ...source,
  fill: source.fill === null ? null : MASK_PAINT_COLOR,
  stroke: source.stroke === null ? null : MASK_PAINT_COLOR,
});

/**
 * One pixel-shape stroke within selection/bbox clips, drawn through the layer inverse with the same masks as brush
 * painting, on paint pixels or mask alpha alike. A drawn shape grows the cache to cover it; a cutout erases its
 * opaque footprint from the pixels already cached and never grows it.
 */
export const commitShapePixels = (
  ctx: ToolContext,
  layer: CanvasLayerContract,
  placed: PlacedShape,
  mode: 'draw' | 'cutout' | 'replace' | 'intersect',
  options: {
    createdLayer?: StrokeCommittedEvent['createdLayer'];
    tool?: StrokeCommittedEvent['tool'];
  } = {}
): void => {
  if (drawsNothing(placed.source)) {
    return;
  }
  const toLocal = invert(layerMatrix(layer.transform));
  if (!toLocal) {
    // A zero-scale layer has no pixels to draw into.
    return;
  }
  const clipMask: PlacedSurface | null = ctx.getSelectionMask?.() ?? null;
  const clipRect: Rect | null = ctx.getStrokeClipRect?.() ?? null;
  const original = ctx.layers.peek(layer.id);
  const replacesCoverage = mode === 'replace' || mode === 'intersect';
  if (mode === 'intersect' && !original) {
    return;
  }
  const originalBounds =
    replacesCoverage && original ? transformBounds(layerMatrix(layer.transform), original.rect) : null;
  let docRect: Rect | null =
    mode === 'intersect' ? originalBounds : originalBounds ? union(placed.rect, originalBounds) : placed.rect;
  if (docRect && clipMask) {
    docRect = intersect(docRect, clipMask.rect);
  }
  if (docRect && clipRect) {
    docRect = intersect(docRect, clipRect);
  }
  let dirtyRect = docRect ? roundOut(transformBounds(toLocal, docRect)) : null;
  if (dirtyRect && (mode === 'cutout' || mode === 'intersect')) {
    // Only cached pixels can be erased; an uncached layer has none.
    dirtyRect = original ? intersect(dirtyRect, original.rect) : null;
  }
  if (!dirtyRect || dirtyRect.width < 1 || dirtyRect.height < 1) {
    return;
  }
  // Admitted before the first pixel changes: the before/after pair is the step's footprint.
  const edit = ctx.beginStrokeEdit(dirtyRect.width * dirtyRect.height * 8);
  if (!edit) {
    return;
  }
  const originalRect = original ? { ...original.rect } : null;
  const previousSelectedLayerId = ctx.getDocument()?.selectedLayerId ?? null;
  let cancelCreatedLayer: (() => void) | null = null;
  let beforeImageData: ImageData | null = null;
  let sx = 0;
  let sy = 0;
  /** Puts the pre-shape pixels and cache extent back and ends the edit unrecorded. */
  const restore = (): void => {
    const entry = ctx.layers.peek(layer.id);
    if (entry && beforeImageData) {
      entry.surface.ctx.putImageData(beforeImageData, sx, sy);
    }
    if (originalRect) {
      ctx.layers.shrinkToRect(layer.id, originalRect);
    } else {
      ctx.layers.delete(layer.id);
    }
    ctx.notifyLayerPainted(layer.id);
    cancelCreatedLayer?.();
    edit.cancel();
  };
  try {
    if (options.createdLayer) {
      cancelCreatedLayer = installCreatedStrokeLayer(
        { dispatch: ctx.dispatch, layerCache: ctx.layers, previousSelectedLayerId },
        options.createdLayer
      );
    }
    const entry = ctx.layers.growToRect(layer.id, dirtyRect);
    const surfaceCtx = entry.surface.ctx;
    sx = dirtyRect.x - entry.rect.x;
    sy = dirtyRect.y - entry.rect.y;
    beforeImageData = surfaceCtx.getImageData(sx, sy, dirtyRect.width, dirtyRect.height);

    // Draw into dirty-rect-local scratch so clipping and transparency lock apply in one composite; map through
    // layer inverse then scratch offset.
    const scratch = ctx.backend.createSurface(dirtyRect.width, dirtyRect.height);
    const draw = scratch.ctx;
    const { rect } = placed;
    const source = mode === 'cutout' || isMaskLayer(layer) ? coverageOf(placed.source) : placed.source;
    const toScratch = multiply(translate(identity(), { x: -dirtyRect.x, y: -dirtyRect.y }), toLocal);
    draw.setTransform(toScratch.a, toScratch.b, toScratch.c, toScratch.d, toScratch.e, toScratch.f);
    drawShapeSource(draw, source, rect.x, rect.y, rect.width, rect.height);
    if (replacesCoverage) {
      const outline = draw.getImageData(0, 0, dirtyRect.width, dirtyRect.height);
      // The clip is independent of the outline: these modes also clear pixels outside the outline.
      draw.setTransform(1, 0, 0, 1, 0, 0);
      draw.clearRect(0, 0, dirtyRect.width, dirtyRect.height);
      draw.setTransform(toScratch.a, toScratch.b, toScratch.c, toScratch.d, toScratch.e, toScratch.f);
      draw.fillStyle = '#000';
      if (clipMask) {
        draw.drawImage(clipMask.surface.canvas, clipMask.rect.x, clipMask.rect.y);
      } else if (clipRect) {
        draw.fillRect(clipRect.x, clipRect.y, clipRect.width, clipRect.height);
      }
      if (clipMask && clipRect) {
        draw.globalCompositeOperation = 'destination-in';
        draw.fillRect(clipRect.x, clipRect.y, clipRect.width, clipRect.height);
      }
      const clip = clipMask || clipRect ? draw.getImageData(0, 0, dirtyRect.width, dirtyRect.height).data : null;
      for (let i = 3; i < outline.data.length; i += 4) {
        const previous = beforeImageData.data[i]!;
        const coverage = outline.data[i]!;
        const target = mode === 'intersect' ? (previous * coverage) / 255 : coverage;
        const weight = clip ? clip[i]! / 255 : 1;
        outline.data[i] = previous + (target - previous) * weight;
      }
      surfaceCtx.putImageData(outline, sx, sy);
    } else {
      draw.globalCompositeOperation = 'destination-in';
      if (clipMask) {
        // The mask sits in document space, so it goes through the same mapping.
        draw.drawImage(clipMask.surface.canvas, clipMask.rect.x, clipMask.rect.y);
      }
      if (clipRect && (toLocal.b !== 0 || toLocal.c !== 0)) {
        // The dirty-rect clamp only bounds the AABB on a rotated/sheared layer;
        // keep exactly the pixels inside the document-space rect.
        draw.fillStyle = '#000';
        draw.beginPath();
        draw.rect(clipRect.x, clipRect.y, clipRect.width, clipRect.height);
        draw.fill();
      }
      surfaceCtx.save();
      surfaceCtx.setTransform(1, 0, 0, 1, 0, 0);
      surfaceCtx.globalCompositeOperation =
        mode === 'cutout' ? 'destination-out' : isLayerTransparencyLocked(layer) ? 'source-atop' : 'source-over';
      surfaceCtx.drawImage(scratch.canvas, sx, sy);
      surfaceCtx.restore();
    }
    const afterImageData = surfaceCtx.getImageData(sx, sy, dirtyRect.width, dirtyRect.height);
    const tool = options.tool ?? (mode === 'cutout' ? 'shape-cutout' : 'shape');
    if (
      !edit.commit({
        afterImageData,
        beforeImageData,
        dirtyRect,
        layerId: layer.id,
        tool,
        ...(options.createdLayer ? { createdLayer: options.createdLayer } : {}),
      })
    ) {
      restore();
    }
  } catch (error) {
    restore();
    throw error;
  }
};

const distance = (a: Vec2, b: Vec2): number => Math.hypot(a.x - b.x, a.y - b.y);

type ShapeSource = PlacedShape['source'];

/**
 * A polygon source for document-space vertices: the extent is the vertex
 * bounds, and the stored points are relative to that box's origin.
 */
export const polygonShapeFrom = (
  vertices: readonly Vec2[],
  style: Pick<ShapeSource, 'fill' | 'stroke' | 'strokeWidth'>,
  minVertexSpacing = 1
): PlacedShape | null => {
  const distinct =
    minVertexSpacing > 0
      ? vertices.filter((point, index) => index === 0 || distance(point, vertices[index - 1]!) >= minVertexSpacing)
      : vertices;
  const bounds = polygonBounds(distinct);
  if (distinct.length < MIN_POLYLINE_POINTS || bounds.width < 1 || bounds.height < 1) {
    return null;
  }
  const rect = roundOut(bounds);
  return {
    rect,
    source: {
      ...style,
      height: rect.height,
      kind: 'polygon',
      points: distinct.map((point) => ({ x: point.x - rect.x, y: point.y - rect.y })),
      type: 'shape',
      width: rect.width,
    },
  };
};
