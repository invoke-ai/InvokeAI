import type { CanvasBezierPathContract, CanvasVectorLayerContract } from '@workbench/canvas-engine/contracts';
import type { Mat2d, Rect } from '@workbench/canvas-engine/types';

import { transformBezierPath } from '@workbench/canvas-engine/math/bezierPath';
import { applyToPoint, invert } from '@workbench/canvas-engine/math/mat2d';
import {
  expand,
  getBezierPathBounds,
  intersect,
  polygonBounds,
  roundOut,
  union,
} from '@workbench/canvas-engine/math/rect';
import {
  buildTraceStrokeGeometry,
  getTraceStrokeAppearance,
  sampleTraceStroke,
} from '@workbench/canvas-engine/math/vectorTrace';

import type { OverlayState } from './overlayRenderer';
import type { RasterBackend, RasterSurface } from './raster';

export interface VectorStrokePreview {
  layer: CanvasVectorLayerContract;
  paths: readonly CanvasBezierPathContract[];
  matrix: Mat2d;
}

const createPath = () => new Path2D();
const MAX_PREVIEW_SIDE = 2048;

const prepare = ({ layer, paths, matrix }: VectorStrokePreview) => {
  const appearance = getTraceStrokeAppearance(layer);
  const strokes: ReturnType<typeof buildTraceStrokeGeometry>[] = [];
  let bounds: Rect | null = null;
  let budget = 200_000;
  for (const source of paths) {
    if (source.points.length < 2) {
      continue;
    }
    budget -= source.points.length;
    if (budget <= 0) {
      return null;
    }
    const path = transformBezierPath(source, matrix);
    const ribbon = sampleTraceStroke(path, appearance, budget);
    if (ribbon === null) {
      return null;
    }
    budget -= ribbon?.length ?? 0;
    strokes.push(buildTraceStrokeGeometry(path, ribbon, appearance, createPath));
    const extent = expand(getBezierPathBounds(path.points, path.isClosed), appearance.width / 2 + 2);
    bounds = bounds ? union(bounds, extent) : extent;
  }
  return bounds ? { bounds, strokes, appearance } : null;
};

const sameMatrix = (a: Mat2d, b: Mat2d) =>
  a.a === b.a && a.b === b.b && a.c === b.c && a.d === b.d && a.e === b.e && a.f === b.f;

const sameRect = (a: Rect, b: Rect) => a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;

interface StrokePreviewCache {
  source: VectorStrokePreview;
  prepared: ReturnType<typeof prepare>;
  raster: { rect: Rect; surface: RasterSurface; pixelWidth: number; pixelHeight: number } | null;
}

export const createVectorStrokePreviewRenderer = (backend: RasterBackend) => {
  const cache = new Map<string, StrokePreviewCache>();

  const drawLayer = (ctx: RasterSurface['ctx'], preview: VectorStrokePreview, visible: Rect, maxSide: number) => {
    let entry = cache.get(preview.layer.id);
    const previous = entry?.source;
    const geometryChanged =
      !previous ||
      previous.paths !== preview.paths ||
      previous.layer !== preview.layer ||
      !sameMatrix(previous.matrix, preview.matrix);
    if (!entry || geometryChanged) {
      entry = { source: preview, prepared: prepare(preview), raster: entry?.raster ?? null };
      cache.set(preview.layer.id, entry);
    }
    const { prepared } = entry;
    if (!prepared) {
      entry.raster = null;
      return;
    }
    const clipped = intersect(prepared.bounds, visible);
    if (!clipped) {
      entry.raster = null;
      return;
    }
    const rect = roundOut(clipped);
    const scale = Math.min(1, maxSide / Math.max(rect.width, rect.height));
    const pixelWidth = Math.min(maxSide, Math.ceil(rect.width * scale));
    const pixelHeight = Math.min(maxSide, Math.ceil(rect.height * scale));
    let { raster } = entry;
    if (
      geometryChanged ||
      !raster ||
      !sameRect(raster.rect, rect) ||
      raster.pixelWidth !== pixelWidth ||
      raster.pixelHeight !== pixelHeight ||
      raster.surface.width > maxSide ||
      raster.surface.height > maxSide
    ) {
      // Round allocation up so small changes to the bounds during a drag reuse the backing store.
      const backingWidth = Math.min(maxSide, Math.ceil(pixelWidth / 64) * 64);
      const backingHeight = Math.min(maxSide, Math.ceil(pixelHeight / 64) * 64);
      const surface = raster?.surface ?? backend.createSurface(backingWidth, backingHeight);
      if (surface.width !== backingWidth || surface.height !== backingHeight) {
        surface.resize(backingWidth, backingHeight);
      }
      const draw = surface.ctx;
      draw.setTransform(1, 0, 0, 1, 0, 0);
      draw.clearRect(0, 0, pixelWidth, pixelHeight);
      const sx = pixelWidth / rect.width;
      const sy = pixelHeight / rect.height;
      draw.setTransform(sx, 0, 0, sy, -rect.x * sx, -rect.y * sy);
      draw.fillStyle = prepared.appearance.color;
      draw.strokeStyle = prepared.appearance.color;
      draw.lineWidth = prepared.appearance.width;
      draw.lineJoin = 'round';
      draw.lineCap = 'round';
      for (const stroke of prepared.strokes) {
        if (stroke.fill) {
          draw.fill(stroke.path);
        } else {
          draw.stroke(stroke.path);
        }
      }
      raster = { rect, surface, pixelWidth, pixelHeight };
      entry.raster = raster;
    }
    ctx.save();
    ctx.globalAlpha *= prepared.appearance.opacity;
    ctx.drawImage(
      raster.surface.canvas,
      0,
      0,
      raster.pixelWidth,
      raster.pixelHeight,
      rect.x,
      rect.y,
      rect.width,
      rect.height
    );
    ctx.restore();
  };
  const drawPreview = (
    ctx: RasterSurface['ctx'],
    { vectorStrokePreviews: previews, view, viewportSize }: OverlayState
  ): void => {
    if (!previews?.length) {
      cache.clear();
      return;
    }
    const inverse = invert(view);
    if (!inverse) {
      return;
    }
    const enabledIds = new Set(previews.map(({ layer }) => layer.id));
    for (const id of cache.keys()) {
      if (!enabledIds.has(id)) {
        cache.delete(id);
      }
    }
    const { width, height } = viewportSize;
    const visible = expand(
      polygonBounds([
        applyToPoint(inverse, { x: 0, y: 0 }),
        applyToPoint(inverse, { x: width, y: 0 }),
        applyToPoint(inverse, { x: width, y: height }),
        applyToPoint(inverse, { x: 0, y: height }),
      ]),
      2
    );
    // Bound the combined backing stores to the same pixel budget as a single preview.
    const maxSide = Math.max(1, Math.floor(MAX_PREVIEW_SIDE / Math.sqrt(previews.length)));
    ctx.save();
    ctx.transform(view.a, view.b, view.c, view.d, view.e, view.f);
    ctx.imageSmoothingEnabled = false;
    for (const preview of previews) {
      drawLayer(ctx, preview, visible, maxSide);
    }
    ctx.restore();
  };
  return { draw: drawPreview, clear: () => cache.clear() };
};
