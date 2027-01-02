import type { CanvasBezierPathContract, CanvasVectorLayerContract } from '@workbench/canvas-engine/contracts';
import type { Rect, Vec2 } from '@workbench/canvas-engine/types';

import { resolveVectorTaperLength } from '@workbench/canvas-engine/vectorDefaults';

import { evaluateBezierSegment } from './rect';

export const buildBezierPath2D = (
  { points, isClosed }: CanvasBezierPathContract,
  createPath: (data?: string) => Path2D
): Path2D => {
  const path = createPath();
  const first = points[0]!;
  path.moveTo(first.anchor.x, first.anchor.y);
  for (let i = 0; i < (isClosed ? points.length : points.length - 1); i++) {
    const from = points[i]!;
    const to = points[(i + 1) % points.length]!;
    const a = from.outHandle ?? from.anchor;
    const b = to.inHandle ?? to.anchor;
    path.bezierCurveTo(a.x, a.y, b.x, b.y, to.anchor.x, to.anchor.y);
  }
  if (isClosed) {
    path.closePath();
  }
  return path;
};

type TraceSample = { center: Vec2; normal: Vec2; distance: number; join: boolean; marked: boolean };

const delta = (a: Vec2, b: Vec2): Vec2 => ({ x: b.x - a.x, y: b.y - a.y });
const length = ({ x, y }: Vec2): number => Math.hypot(x, y);

/** Sample the original cubic and its derivative, preserving both tangents at each join. */
export const sampleTaperedTrace = (
  points: CanvasBezierPathContract['points'],
  budget: number,
  marked: ReadonlySet<number>,
  signal?: AbortSignal
): TraceSample[] | null => {
  const samples: TraceSample[] = [];
  let distance = 0;
  let previous: Vec2 | undefined;
  for (let i = 1; i < points.length; i++) {
    signal?.throwIfAborted();
    const from = points[i - 1]!;
    const to = points[i]!;
    const a = delta(from.anchor, from.outHandle ?? from.anchor);
    const b = delta(from.outHandle ?? from.anchor, to.inHandle ?? to.anchor);
    const c = delta(to.inHandle ?? to.anchor, to.anchor);
    const extent = length(a) + length(b) + length(c);
    if (extent === 0) {
      continue;
    }
    const count = Math.max(MIN_TRACE_SEGMENT_SAMPLES, Math.ceil(extent / 3));
    if (samples.length + count + 1 > budget) {
      return null;
    }
    for (let j = 0; j <= count; j++) {
      const t = j / count;
      const u = 1 - t;
      const center = evaluateBezierSegment(from, to, t);
      let tangent = { x: u * u * a.x + 2 * t * u * b.x + t * t * c.x, y: u * u * a.y + 2 * t * u * b.y + t * t * c.y };
      if (length(tangent) < 1e-9) {
        const nearby = evaluateBezierSegment(from, to, t === 1 ? t - 0.0001 : t + 0.0001);
        tangent = t === 1 ? delta(nearby, center) : delta(center, nearby);
      }
      const magnitude = length(tangent);
      if (magnitude === 0) {
        continue;
      }
      if (previous) {
        distance += length(delta(previous, center));
      }
      samples.push({
        center,
        normal: { x: -tangent.y / magnitude, y: tangent.x / magnitude },
        distance,
        join: j === 0 && !!previous,
        marked: (j === 0 && marked.has(i - 1)) || (j === count && marked.has(i)),
      });
      previous = center;
    }
  }
  return samples;
};

const offset = ({ center, normal }: TraceSample, radius: number): Vec2 => ({
  x: center.x + normal.x * radius,
  y: center.y + normal.y * radius,
});

/** Fill a continuous ribbon with one winding direction, including where the ribbon overlaps itself. */
export const buildTaperedTracePath = (
  samples: readonly TraceSample[],
  width: number,
  options: {
    length: number;
    lengthUnit: 'percent' | 'width';
    minWidth: number;
    closed: boolean;
    taperBothEnds: boolean;
    relativeToMarks?: boolean;
  },
  createPath: (data?: string) => Path2D,
  clip?: Rect
): Path2D => {
  const path = createPath();
  const total = samples.at(-1)?.distance ?? 0;
  const basis = options.lengthUnit === 'width' ? width * 10 : total;
  const requestedLength = (basis * options.length) / 100;
  const taperLength = options.taperBothEnds ? Math.min(total / 2, requestedLength) : requestedLength;
  if (total === 0 || taperLength <= 0) {
    return path;
  }
  const signedArea = (a: Vec2, b: Vec2, c: Vec2) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  const triangle = (a: Vec2, b: Vec2, c: Vec2, area: number) => {
    if (area === 0) {
      return;
    }
    const next = area > 0 ? b : c;
    const last = area > 0 ? c : b;
    path.moveTo(a.x, a.y);
    path.lineTo(next.x, next.y);
    path.lineTo(last.x, last.y);
    path.closePath();
  };
  // Adjacent positive triangles cancel their shared edge under nonzero winding. Keep folded cells separate.
  const reverseEdge: Vec2[] = [];
  const closeStrip = () => {
    if (!reverseEdge.length) {
      return;
    }
    for (let i = reverseEdge.length - 1; i >= 0; i--) {
      const point = reverseEdge[i]!;
      path.lineTo(point.x, point.y);
    }
    path.closePath();
    reverseEdge.length = 0;
  };
  const padding = width / 2;
  const outside = (a: Vec2, b: Vec2) =>
    clip &&
    (Math.max(a.x, b.x) + padding < clip.x ||
      Math.min(a.x, b.x) - padding > clip.x + clip.width ||
      Math.max(a.y, b.y) + padding < clip.y ||
      Math.min(a.y, b.y) - padding > clip.y + clip.height);
  const marks = samples.filter((sample) => sample.marked).map((sample) => sample.distance);
  let nextMark = 0;
  let previous: { left: Vec2; right: Vec2 } | undefined;
  for (const [index, sample] of samples.entries()) {
    if (sample.join) {
      closeStrip();
      previous = undefined;
    }
    if (
      clip &&
      outside(sample.center, samples[index - 1]?.center ?? sample.center) &&
      outside(sample.center, samples[index + 1]?.center ?? sample.center)
    ) {
      closeStrip();
      previous = undefined;
      continue;
    }
    while (nextMark < marks.length && marks[nextMark]! < sample.distance) {
      nextMark++;
    }
    const before = marks[nextMark - 1] ?? (options.closed ? (marks.at(-1) ?? -Infinity) - total : -Infinity);
    const after = marks[nextMark] ?? (options.closed ? (marks[0] ?? Infinity) + total : Infinity);
    const distance = Math.min(sample.distance - before, after - sample.distance);
    let length = taperLength;
    if (options.relativeToMarks && options.lengthUnit === 'percent') {
      const hasBefore = Number.isFinite(before);
      const hasAfter = Number.isFinite(after);
      const interval = (hasAfter ? after : total) - (hasBefore ? before : 0);
      length = (interval * Math.min(options.length, hasBefore && hasAfter ? 50 : 100)) / 100;
    }
    const t = distance === 0 ? 0 : length > 0 ? Math.min(1, distance / length) : 1;
    const radius = (width / 2) * (options.minWidth + (1 - options.minWidth) * t * t * (3 - 2 * t));
    const left = offset(sample, radius);
    const right = offset(sample, -radius);
    if (previous) {
      const a = signedArea(previous.right, right, left);
      const b = signedArea(previous.right, left, previous.left);
      if (a >= 0 && b >= 0) {
        if (!reverseEdge.length) {
          path.moveTo(previous.right.x, previous.right.y);
          reverseEdge.push(previous.left);
        }
        path.lineTo(right.x, right.y);
        reverseEdge.push(left);
      } else {
        closeStrip();
        triangle(previous.right, right, left, a);
        triangle(previous.right, left, previous.left, b);
      }
    }
    if ((sample.join || (options.closed && index === samples.length - 1)) && radius > 0) {
      closeStrip();
      path.moveTo(sample.center.x + radius, sample.center.y);
      path.arc(sample.center.x, sample.center.y, radius, 0, 2 * Math.PI);
      path.closePath();
    }
    previous = { left, right };
  }
  closeStrip();
  return path;
};

export const TRACE_SAMPLE_LIMIT = 200_000;
const MIN_TRACE_SEGMENT_SAMPLES = 24;
export const traceSegmentSampleCount = (paths: readonly CanvasBezierPathContract[]): number =>
  paths.reduce(
    (sum, path) => sum + Math.max(0, path.points.length - (path.isClosed ? 0 : 1)) * MIN_TRACE_SEGMENT_SAMPLES,
    0
  );

export const getTraceStrokeAppearance = (layer: CanvasVectorLayerContract) => {
  const mode = layer.traceTaperMode ?? (layer.traceTaperEnds ? 'all' : 'off');
  const width = Math.max(1, Math.min(600, Math.round(layer.strokeWidth)));
  const color = layer.strokeColor;
  const { unit: lengthUnit, amount: taper } = resolveVectorTaperLength(layer);
  const opacity = (layer.strokeOpacity ?? 100) / 100;
  return { layer, mode, width, color, opacity, lengthUnit, taper };
};

type TraceStrokeAppearance = ReturnType<typeof getTraceStrokeAppearance>;

/** Undefined means a regular stroke. Null means the taper exceeded the sampling budget. */
export const sampleTraceStroke = (
  path: CanvasBezierPathContract,
  appearance: TraceStrokeAppearance,
  budget: number,
  signal?: AbortSignal
): ReturnType<typeof sampleTaperedTrace> | undefined => {
  const { layer, mode, taper } = appearance;
  if (mode !== 'off' && taper > 0 && layer.traceTaperMinWidth !== 100) {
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
      marked.add(0);
      marked.add(last);
    }
    if (marked.size > 0) {
      const points = path.isClosed ? [...path.points, path.points[0]!] : path.points;
      return sampleTaperedTrace(points, budget, marked, signal);
    }
  }
  return undefined;
};

export const buildTraceStrokeGeometry = (
  path: CanvasBezierPathContract,
  ribbon: ReturnType<typeof sampleTraceStroke>,
  appearance: TraceStrokeAppearance,
  createPath: (data?: string) => Path2D,
  clip?: Rect
): { path: Path2D; fill: boolean } => {
  const { layer, mode, width, taper, lengthUnit } = appearance;
  if (!ribbon) {
    return { path: buildBezierPath2D(path, createPath), fill: false };
  }
  return {
    fill: true,
    path: buildTaperedTracePath(
      ribbon,
      width,
      {
        length: taper,
        lengthUnit,
        relativeToMarks: mode === 'marked',
        minWidth: (layer.traceTaperMinWidth ?? 0) / 100,
        closed: path.isClosed,
        taperBothEnds: mode === 'all',
      },
      createPath,
      clip
    ),
  };
};
