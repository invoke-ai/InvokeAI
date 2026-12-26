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

export const createVectorStrokePreviewRenderer = (backend: RasterBackend) => {
  let previous: VectorStrokePreview | undefined;
  let prepared: ReturnType<typeof prepare> = null;
  let raster: { rect: Rect; surface: RasterSurface; pixelWidth: number; pixelHeight: number } | null = null;

  const clear = () => {
    previous = undefined;
    prepared = null;
    raster = null;
  };

  const drawPreview = (
    ctx: RasterSurface['ctx'],
    { vectorStrokePreview: preview, view, viewportSize }: OverlayState
  ): void => {
    if (!preview) {
      clear();
      return;
    }
    const inverse = invert(view);
    if (!inverse) {
      return;
    }
    const geometryChanged =
      !previous ||
      previous.paths !== preview.paths ||
      previous.layer !== preview.layer ||
      !sameMatrix(previous.matrix, preview.matrix);
    if (geometryChanged) {
      prepared = prepare(preview);
      previous = preview;
    }
    if (!prepared) {
      raster = null;
      return;
    }
    const { width, height } = viewportSize;
    const visible = polygonBounds([
      applyToPoint(inverse, { x: 0, y: 0 }),
      applyToPoint(inverse, { x: width, y: 0 }),
      applyToPoint(inverse, { x: width, y: height }),
      applyToPoint(inverse, { x: 0, y: height }),
    ]);
    const clipped = intersect(prepared.bounds, expand(visible, 2));
    if (!clipped) {
      raster = null;
      return;
    }
    const rect = roundOut(clipped);
    if (geometryChanged || !raster || !sameRect(raster.rect, rect)) {
      // Rasterize on the document pixel grid. At distant zoom levels, bound the backing surface.
      const scale = Math.min(1, MAX_PREVIEW_SIDE / Math.max(rect.width, rect.height));
      const pixelWidth = Math.ceil(rect.width * scale);
      const pixelHeight = Math.ceil(rect.height * scale);
      // Round allocation up so small changes to the bounds during a drag reuse the backing store.
      const backingWidth = Math.ceil(pixelWidth / 64) * 64;
      const backingHeight = Math.ceil(pixelHeight / 64) * 64;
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
    }
    ctx.save();
    ctx.transform(view.a, view.b, view.c, view.d, view.e, view.f);
    ctx.imageSmoothingEnabled = false;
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
  return { draw: drawPreview, clear };
};
