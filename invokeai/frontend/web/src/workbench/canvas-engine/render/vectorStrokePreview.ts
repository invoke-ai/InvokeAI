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
  TRACE_SAMPLE_LIMIT,
  traceSegmentSampleCount,
} from '@workbench/canvas-engine/math/vectorTrace';

import type { OverlayState, VectorStrokePreview } from './overlayRenderer';
import type { RasterBackend, RasterSurface } from './raster';

const createPath = () => new Path2D();
const MAX_PREVIEW_SIDE = 2048;

const prepare = ({ layer, paths, matrix }: VectorStrokePreview, visible: Rect) => {
  if (traceSegmentSampleCount(paths) > TRACE_SAMPLE_LIMIT) {
    return null;
  }
  const appearance = getTraceStrokeAppearance(layer);
  const strokes: ReturnType<typeof buildTraceStrokeGeometry>[] = [];
  let bounds: Rect | null = null;
  let clipped: Rect | null = null;
  let budget = TRACE_SAMPLE_LIMIT;
  for (const source of paths) {
    if (source.points.length < 2) {
      continue;
    }
    const path = transformBezierPath(source, matrix);
    const extent = expand(getBezierPathBounds(path.points, path.isClosed), appearance.width / 2 + 2);
    bounds = bounds ? union(bounds, extent) : extent;
    const visibleExtent = intersect(extent, visible);
    if (!visibleExtent) {
      continue;
    }
    clipped = clipped ? union(clipped, visibleExtent) : visibleExtent;
    const ribbon = sampleTraceStroke(path, appearance, budget);
    if (ribbon === null) {
      return null;
    }
    budget -= ribbon?.length ?? 0;
    strokes.push(buildTraceStrokeGeometry(path, ribbon, appearance, createPath, visible));
  }
  return bounds && clipped ? { bounds, clipped, strokes, appearance } : null;
};

const sameMatrix = (a: Mat2d, b: Mat2d) =>
  a.a === b.a && a.b === b.b && a.c === b.c && a.d === b.d && a.e === b.e && a.f === b.f;

const contains = (outer: Rect, inner: Rect) =>
  outer.x <= inner.x &&
  outer.y <= inner.y &&
  outer.x + outer.width >= inner.x + inner.width &&
  outer.y + outer.height >= inner.y + inner.height;

const sameRect = (a: Rect, b: Rect) => a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;

interface StrokePreviewCache {
  source: VectorStrokePreview;
  visible: Rect;
  maxSide: number;
  raster: {
    bounds: Rect;
    rect: Rect;
    surface: RasterSurface;
    pixelWidth: number;
    pixelHeight: number;
    opacity: number;
  } | null;
}

export const createVectorStrokePreviewRenderer = (backend: RasterBackend) => {
  const cache = new Map<string, StrokePreviewCache>();

  const rasterize = (preview: VectorStrokePreview, visible: Rect, maxSide: number, previous?: RasterSurface) => {
    const prepared = prepare(preview, visible);
    if (!prepared) {
      return null;
    }
    const rect = roundOut(prepared.clipped);
    const scale = Math.min(1, maxSide / Math.max(rect.width, rect.height));
    const pixelWidth = Math.min(maxSide, Math.ceil(rect.width * scale));
    const pixelHeight = Math.min(maxSide, Math.ceil(rect.height * scale));
    // Round allocation up so small changes to the bounds during a drag reuse the backing store.
    const backingWidth = Math.min(maxSide, Math.ceil(pixelWidth / 64) * 64);
    const backingHeight = Math.min(maxSide, Math.ceil(pixelHeight / 64) * 64);
    const surface = previous ?? backend.createSurface(backingWidth, backingHeight);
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
    return { bounds: prepared.bounds, rect, surface, pixelWidth, pixelHeight, opacity: prepared.appearance.opacity };
  };

  const drawLayer = (ctx: RasterSurface['ctx'], preview: VectorStrokePreview, visible: Rect, maxSide: number) => {
    let entry = cache.get(preview.layer.id);
    if (
      !entry ||
      entry.source.paths !== preview.paths ||
      entry.source.layer !== preview.layer ||
      !sameMatrix(entry.source.matrix, preview.matrix) ||
      (!sameRect(entry.visible, visible) &&
        !(entry.raster && contains(entry.visible, entry.raster.bounds) && contains(visible, entry.raster.bounds))) ||
      entry.maxSide !== maxSide
    ) {
      // Only raster pixels survive between draws. Taper ribbons can contain hundreds of thousands of triangles.
      entry = {
        source: preview,
        visible,
        maxSide,
        raster: rasterize(preview, visible, maxSide, entry?.raster?.surface),
      };
      cache.set(preview.layer.id, entry);
    }
    const { raster } = entry;
    if (!raster) {
      return;
    }
    const { rect } = raster;
    ctx.save();
    ctx.globalAlpha *= raster.opacity;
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
