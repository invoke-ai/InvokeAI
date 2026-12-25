import type { VectorTraceResult } from '@workbench/canvas-engine/capabilities';
import type { CanvasBezierPathContract, CanvasDocumentContractV3 } from '@workbench/canvas-engine/contracts';
import type { CanvasNodeInsertionAnchor } from '@workbench/canvas-engine/document/insertionAnchors';
import type { RasterBackend } from '@workbench/canvas-engine/render/raster';
import type { Rect, Vec2 } from '@workbench/canvas-engine/types';

import { lookupDocumentLeaf } from '@workbench/canvas-engine/document-model/documentModel';
import { getDocumentLeaves } from '@workbench/canvas-engine/document/documentIndex';
import {
  advanceMaskFillColors,
  DEFAULT_INPAINT_MASK_FILL,
  nextMaskFillColor,
} from '@workbench/canvas-engine/document/layerFactories';
import { approximateBezierPath, transformBezierPath } from '@workbench/canvas-engine/math/bezierPath';
import { expand, getBezierPathBounds, polygonBounds, roundOut, union } from '@workbench/canvas-engine/math/rect';
import {
  findVectorFillRegionsAsync,
  VectorFillLimitError,
  VECTOR_FILL_LIMITS,
} from '@workbench/canvas-engine/math/vectorFillRegions';
import {
  buildTaperedTracePath,
  buildBezierPath2D,
  sampleTaperedTrace,
} from '@workbench/canvas-engine/math/vectorTrace';

import type { CanvasMutationContext } from './mutationContext';

import { addedLayerHistoryBytes, paintLayerAt, publishAddedRasterLayer, rgbaBytes } from './editSteps';

type Options = {
  document: CanvasDocumentContractV3;
  layerId: string;
  pathId?: string;
  appearance?: boolean;
  fillOnly?: boolean;
  asMask?: boolean;
  ctx: CanvasMutationContext;
  backend: RasterBackend;
  id: string;
  anchor: CanvasNodeInsertionAnchor;
  signal?: AbortSignal;
  isCurrent(): boolean;
  /** The controller can be tested against recording surfaces without browser globals. */
  createPath?: (data?: string) => Path2D;
};

/** Prepare against one immutable snapshot; admit pixels/history only after cancelable geometry work. */
export const traceVectorLayer = async (o: Options): Promise<VectorTraceResult> => {
  const current = () => !o.signal?.aborted && o.isCurrent();
  if (!current()) {
    return { status: o.signal?.aborted ? 'aborted' : 'stale' };
  }
  if (!o.ctx.canEdit()) {
    return { status: 'busy' };
  }
  if (o.ctx.isGestureActive()) {
    return { status: 'gesture-active' };
  }
  const leaf = lookupDocumentLeaf(o.document, o.layerId);
  if (
    !leaf ||
    leaf.layer.type !== 'vector' ||
    !leaf.contributionEnabled ||
    leaf.documentHidden ||
    leaf.effectiveLocked
  ) {
    return { status: 'not-ready' };
  }
  const layer = leaf.layer;
  const fill = o.fillOnly === true || (o.appearance === true && (layer.fillEnabled ?? false));
  const stroke = !o.fillOnly && (o.appearance !== true || (layer.strokeEnabled ?? true));
  if (!fill && !stroke) {
    return { status: 'empty' };
  }
  const mode = layer.traceTaperMode ?? (layer.traceTaperEnds ? 'all' : 'off');
  const taperEnabled = mode !== 'off';
  const width = Math.max(1, Math.min(600, Math.round(layer.strokeWidth)));
  const color = layer.strokeColor;
  const paths = o.pathId === undefined ? layer.paths : layer.paths.filter((path) => path.id === o.pathId);
  const sampleCount = paths.reduce(
    (sum, path) => sum + Math.max(0, path.points.length - (path.isClosed ? 0 : 1)) * 24,
    0
  );
  if (sampleCount > (fill && !o.fillOnly ? VECTOR_FILL_LIMITS.segments : 200_000)) {
    return { status: 'too-complex' };
  }
  const createPath = o.createPath ?? ((data?: string) => (data ? new Path2D(data) : new Path2D()));
  try {
    const legacyLength = layer.traceTaperMode === undefined && layer.traceTaperLengthUnit === undefined;
    const lengthUnit = legacyLength ? 'width' : (layer.traceTaperLengthUnit ?? 'percent');
    const taper = legacyLength
      ? (layer.traceTaper ?? 100) * 0.6
      : Math.min(100, layer.traceTaper ?? (lengthUnit === 'width' ? 60 : 100));
    const traces: {
      path: CanvasBezierPathContract;
      coordinates: Vec2[];
      ribbon: NonNullable<ReturnType<typeof sampleTaperedTrace>> | null;
    }[] = [];
    let taperBudget = 200_000;
    for (const source of paths) {
      o.signal?.throwIfAborted();
      if (source.points.length < 2) {
        continue;
      }
      const path = transformBezierPath(source, leaf.worldTransform);
      if (o.asMask && (!path.isClosed || path.points.length < 3)) {
        continue;
      }
      let ribbon = null;
      if (stroke && taperEnabled && taper > 0 && layer.traceTaperMinWidth !== 100) {
        const last = path.points.length - 1;
        const marked = new Set<number>();
        if (mode === 'marked') {
          path.points.forEach((point, index) => {
            if (point.taperMarked) {
              marked.add(index);
            }
          });
          if (path.isClosed && marked.has(0)) {
            marked.add(last + 1);
          }
        } else if (!path.isClosed) {
          if (layer.traceTaperMode || !path.points[0]?.disableTaper) {
            marked.add(0);
          }
          if (layer.traceTaperMode || !path.points[last]?.disableTaper) {
            marked.add(last);
          }
        }
        if (marked.size > 0) {
          const points = path.isClosed ? [...path.points, path.points[0]!] : path.points;
          ribbon = sampleTaperedTrace(points, taperBudget, marked, o.signal);
          if (!ribbon) {
            return { status: 'too-complex' };
          }
          taperBudget -= ribbon.length;
        }
      }
      traces.push({
        path,
        coordinates: fill && !o.asMask ? approximateBezierPath(path.points, path.isClosed) : [],
        ribbon,
      });
    }
    const regions = !fill
      ? []
      : o.fillOnly
        ? traces
            .filter((trace) => trace.path.isClosed && trace.coordinates.length >= 3)
            .map((trace) => trace.coordinates)
        : await findVectorFillRegionsAsync(
            traces.map((trace) => trace.coordinates),
            { signal: o.signal }
          );
    if (!current()) {
      return { status: o.signal?.aborted ? 'aborted' : 'stale' };
    }
    let bounds: Rect | null = null;
    const include = (rect: Rect) => {
      bounds = bounds ? union(bounds, rect) : rect;
    };
    for (const region of regions) {
      include(expand(polygonBounds(region), 2));
    }
    if (o.asMask) {
      for (const { path } of traces) {
        const extent = getBezierPathBounds(path.points, true);
        if (extent.width > 0 && extent.height > 0) {
          include(expand(extent, 2));
        }
      }
    }
    if (stroke) {
      for (const { path } of traces) {
        include(expand(getBezierPathBounds(path.points, path.isClosed), width / 2 + 2));
      }
    }
    if (!bounds) {
      return { status: 'empty' };
    }
    const rect = roundOut(bounds);
    const txn = o.ctx.begin({ historyBytes: addedLayerHistoryBytes(rect) });
    if (!('publish' in txn)) {
      return txn;
    }
    try {
      if (!current()) {
        return { status: o.signal?.aborted ? 'aborted' : 'stale' };
      }
      if (!txn.reserveRaster(rgbaBytes(rect))) {
        return { status: 'over-budget' };
      }
      const pixels = o.backend.createSurface(rect.width, rect.height),
        draw = pixels.ctx;
      draw.setTransform(1, 0, 0, 1, -rect.x, -rect.y);
      draw.fillStyle = color;
      draw.strokeStyle = color;
      draw.lineWidth = width;
      draw.lineCap = 'round';
      draw.lineJoin = 'round';
      if (o.asMask) {
        draw.fillStyle = '#ffffff';
        for (const { path } of traces) {
          draw.fill(buildBezierPath2D(path, createPath));
        }
      }
      if (regions.length > 0) {
        const regionPath = createPath();
        for (const region of regions) {
          regionPath.moveTo(region[0]!.x, region[0]!.y);
          for (const point of region.slice(1)) {
            regionPath.lineTo(point.x, point.y);
          }
          regionPath.closePath();
        }
        draw.fillStyle = layer.fillColor ?? '#ffffff';
        draw.fill(regionPath);
        draw.fillStyle = color;
      }
      if (stroke) {
        for (const trace of traces) {
          if (trace.ribbon) {
            draw.fill(
              buildTaperedTracePath(
                trace.ribbon,
                width,
                {
                  length: taper,
                  lengthUnit,
                  minWidth: (layer.traceTaperMinWidth ?? 0) / 100,
                  closed: trace.path.isClosed,
                  taperBothEnds:
                    mode === 'all' &&
                    (layer.traceTaperMode === 'all' ||
                      (!trace.path.points[0]?.disableTaper && !trace.path.points.at(-1)?.disableTaper)),
                },
                createPath
              )
            );
          } else {
            draw.stroke(buildBezierPath2D(trace.path, createPath));
          }
        }
      }
      const raster = paintLayerAt(
        o.id,
        `${layer.name} ${o.fillOnly ? 'Fill' : o.appearance ? 'Trace-Fill' : 'Trace'}`,
        rect
      );
      const result = publishAddedRasterLayer(o.ctx, txn, {
        label: o.asMask
          ? 'Create mask from vector path'
          : o.fillOnly
            ? 'Fill vector path'
            : o.appearance
              ? 'Trace/Fill vector paths'
              : 'Trace vector paths',
        layer: o.asMask
          ? {
              type: 'inpaint_mask',
              id: o.id,
              name: `${layer.name} Mask`,
              isEnabled: true,
              isLocked: false,
              opacity: 1,
              blendMode: 'normal',
              transform: raster.transform,
              mask: {
                bitmap: null,
                offset: { x: rect.x, y: rect.y },
                fill: {
                  ...DEFAULT_INPAINT_MASK_FILL,
                  color: nextMaskFillColor('inpaint_mask', 0, getDocumentLeaves(o.document)),
                },
              },
            }
          : raster,
        rect,
        pixels,
        anchor: o.anchor,
        preserveSelection: !o.asMask,
        selectedLayerId: o.document.selectedLayerId,
      });
      if (o.asMask && result.status === 'committed') {
        advanceMaskFillColors('inpaint_mask');
      }
      return {
        status:
          result.status === 'committed' ? 'committed' : result.status === 'over-budget' ? 'over-budget' : 'failed',
      };
    } finally {
      txn.end();
    }
  } catch (error) {
    if (o.signal?.aborted) {
      return { status: 'aborted' };
    }
    return { status: error instanceof VectorFillLimitError ? 'too-complex' : 'failed' };
  }
};
