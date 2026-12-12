import type { XYPosition } from '@features/workflow/contracts';
import type { Rect } from '@xyflow/react';

/** Most a chord may stray from the drawn curve, in screen px. */
const CURVE_TOLERANCE_PX = 0.25;
/** Sample spacing for a path whose commands are not XYFlow's absolute M/L/Q/C. */
const FALLBACK_SAMPLE_SPACING_PX = 4;
const MAX_CURVE_CHORDS = 4096;
const PATH_TOKENS = /[a-z]|-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?/gi;

const cross = (origin: XYPosition, a: XYPosition, b: XYPosition): number =>
  (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x);

const isWithinBox = (a: XYPosition, point: XYPosition, b: XYPosition): boolean =>
  point.x >= Math.min(a.x, b.x) &&
  point.x <= Math.max(a.x, b.x) &&
  point.y >= Math.min(a.y, b.y) &&
  point.y <= Math.max(a.y, b.y);

/** Whether segments ab and cd share a point, touching and collinear overlap included. */
export const segmentsIntersect = (a: XYPosition, b: XYPosition, c: XYPosition, d: XYPosition): boolean => {
  const d1 = cross(c, d, a);
  const d2 = cross(c, d, b);
  const d3 = cross(a, b, c);
  const d4 = cross(a, b, d);

  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) {
    return true;
  }

  return (
    (d1 === 0 && isWithinBox(c, a, d)) ||
    (d2 === 0 && isWithinBox(c, b, d)) ||
    (d3 === 0 && isWithinBox(a, c, b)) ||
    (d4 === 0 && isWithinBox(a, d, b))
  );
};

/**
 * The path as a polyline (flat x, y pairs) within `tolerance` of it: lines exact, curves cut into enough chords that
 * none strays further (a chord over step h strays at most h² · max|B''| / 8). Null for commands XYFlow does not draw.
 */
const flattenPath = (d: string, tolerance: number): number[] | null => {
  const tokens = d.match(PATH_TOKENS) ?? [];
  const points: number[] = [];
  let index = 0;
  const read = () => Number(tokens[index++]);

  while (index < tokens.length) {
    const command = tokens[index++];

    if ((command === 'M' && points.length === 0) || command === 'L') {
      points.push(read(), read());
      continue;
    }

    if ((command !== 'Q' && command !== 'C') || points.length === 0) {
      return null;
    }

    const x0 = points[points.length - 2]!;
    const y0 = points[points.length - 1]!;
    const x1 = read();
    const y1 = read();
    const x2 = read();
    const y2 = read();
    const isCubic = command === 'C';
    const x3 = isCubic ? read() : x2;
    const y3 = isCubic ? read() : y2;
    const maxSecondDerivative = isCubic
      ? 6 * Math.max(Math.hypot(x0 - 2 * x1 + x2, y0 - 2 * y1 + y2), Math.hypot(x1 - 2 * x2 + x3, y1 - 2 * y2 + y3))
      : 2 * Math.hypot(x0 - 2 * x1 + x2, y0 - 2 * y1 + y2);
    const steps = Math.max(1, Math.ceil(Math.sqrt(maxSecondDerivative / (8 * tolerance))));

    // A truncated command (NaN) or a runaway curve falls back to sampling instead of a silent miss or a stalled frame.
    if (!Number.isFinite(steps) || steps > MAX_CURVE_CHORDS) {
      return null;
    }

    for (let step = 1; step <= steps; step += 1) {
      const t = step / steps;
      const u = 1 - t;

      if (isCubic) {
        points.push(
          u * u * u * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3,
          u * u * u * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3
        );
      } else {
        points.push(u * u * x0 + 2 * u * t * x1 + t * t * x2, u * u * y0 + 2 * u * t * y1 + t * t * y2);
      }
    }
  }

  return points.length > 0 && !points.some(Number.isNaN) ? points : null;
};

const samplePath = (path: SVGPathElement, spacing: number): number[] => {
  const length = path.getTotalLength();
  const points: number[] = [];

  for (let distance = 0; ; distance = Math.min(distance + spacing, length)) {
    const { x, y } = path.getPointAtLength(distance);
    points.push(x, y);

    if (distance >= length) {
      return points;
    }
  }
};

/**
 * Ids of the drawn edges in `container` with a chord of their rendered path that `crosses` the region; a one-point
 * path is a chord from the point to itself. Paths whose box misses `bounds` (flow coordinates) are skipped; hidden
 * edges are not drawn.
 */
export const getDrawnEdgeHits = ({
  bounds,
  container,
  crosses,
  skipIds,
  zoom,
}: {
  bounds: Rect;
  container: ParentNode;
  crosses: (a: XYPosition, b: XYPosition) => boolean;
  skipIds?: ReadonlySet<string>;
  zoom: number;
}): string[] => {
  const edgeIds: string[] = [];
  const right = bounds.x + bounds.width;
  const bottom = bounds.y + bounds.height;
  const start = { x: 0, y: 0 };
  const end = { x: 0, y: 0 };

  for (const path of container.querySelectorAll<SVGPathElement>('.react-flow__edge-path')) {
    const edgeId = path.closest<SVGGElement>('.react-flow__edge')?.dataset.id;

    if (!edgeId || skipIds?.has(edgeId)) {
      continue;
    }

    let points: number[];

    try {
      const box = path.getBBox();

      if (box.x > right || box.x + box.width < bounds.x || box.y > bottom || box.y + box.height < bounds.y) {
        continue;
      }

      points =
        flattenPath(path.getAttribute('d') ?? '', CURVE_TOLERANCE_PX / zoom) ??
        samplePath(path, FALLBACK_SAMPLE_SPACING_PX / zoom);
    } catch {
      continue;
    }

    const chordCount = Math.max(1, points.length / 2 - 1);

    for (let chord = 0; chord < chordCount; chord += 1) {
      const next = Math.min(chord * 2 + 2, points.length - 2);
      start.x = points[chord * 2]!;
      start.y = points[chord * 2 + 1]!;
      end.x = points[next]!;
      end.y = points[next + 1]!;

      if (crosses(start, end)) {
        edgeIds.push(edgeId);
        break;
      }
    }
  }

  return edgeIds;
};
