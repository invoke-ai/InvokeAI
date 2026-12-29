/**
 * Traces alpha masks as pixel-edge contours: clockwise outer boundaries and counterclockwise holes in screen
 * coordinates, preserving nonzero-fill shape.
 */

interface MaskAlphaSource {
  /** RGBA pixel data (only the alpha channel is read). */
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

/** The most boundary edges a trace follows; it bounds the vertex list and path strings, which the extent does not. */
export const MAX_OUTLINE_EDGES = 1 << 20;

// Directions: 0 = right, 1 = down, 2 = left, 3 = up (screen coordinates).
const DIRECTION_X = [1, 0, -1, 0] as const;
const DIRECTION_Y = [0, 1, 0, -1] as const;

/**
 * Traces the outline of every alpha region as an SVG path in document space (`origin` offsets the mask-local pixel
 * grid). Pixels count as inside at `alpha >= threshold`. Returns an empty string for an empty mask, and null, before
 * building any path, for one with more than `edgeLimit` boundary edges.
 */
export const traceMaskOutlinePath = (
  source: MaskAlphaSource,
  origin: { x: number; y: number },
  threshold = 128,
  edgeLimit = MAX_OUTLINE_EDGES
): string | null => {
  const { data, height, width } = source;
  if (width <= 0 || height <= 0) {
    return '';
  }
  // Directed boundary edges by start vertex on the (width+1)×(height+1) pixel-corner grid: bits 0-3 hold the outgoing
  // directions, bits 4-6 one plus the direction added first. Travelling each edge keeps the inside on the right, which
  // makes outer loops clockwise and holes counter-clockwise. Vertices are walked in the order they first gained an edge.
  const stride = width + 1;
  const edges = new Uint8Array(stride * (height + 1));
  const order: number[] = [];
  let edgeCount = 0;
  const addEdge = (x: number, y: number, direction: number): void => {
    edgeCount += 1;
    if (edgeCount > edgeLimit) {
      return;
    }
    const key = y * stride + x;
    const cell = edges[key]!;
    if (cell === 0) {
      order.push(key);
      edges[key] = (1 << direction) | ((direction + 1) << 4);
    } else {
      edges[key] = cell | (1 << direction);
    }
  };
  const rowBytes = width * 4;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0, alpha = y * rowBytes + 3; x < width; x += 1, alpha += 4) {
      if (data[alpha]! < threshold) {
        continue;
      }
      if (y === 0 || data[alpha - rowBytes]! < threshold) {
        addEdge(x, y, 0);
      }
      if (x + 1 === width || data[alpha + 4]! < threshold) {
        addEdge(x + 1, y, 1);
      }
      if (y + 1 === height || data[alpha + rowBytes]! < threshold) {
        addEdge(x + 1, y + 1, 2);
      }
      if (x === 0 || data[alpha - 4]! < threshold) {
        addEdge(x, y + 1, 3);
      }
      if (edgeCount > edgeLimit) {
        return null;
      }
    }
  }
  if (order.length === 0) {
    return '';
  }

  const removeEdge = (vertex: number, direction: number): void => {
    edges[vertex] = edges[vertex]! & ~(1 << direction);
  };

  /** The remaining outgoing edge added earliest, as a loop's first step. */
  const firstEdge = (vertex: number): number => {
    const cell = edges[vertex]!;
    const first = (cell >> 4) - 1;
    if (cell & (1 << first)) {
      return first;
    }
    for (let direction = 0; direction < 4; direction++) {
      if (cell & (1 << direction)) {
        return direction;
      }
    }
    return -1;
  };

  // At a pinch vertex (two regions touching diagonally) two edges leave the same corner; preferring the tightest right
  // turn keeps each loop around its own region instead of crossing over to the neighbour.
  const takeEdge = (vertex: number, incoming: number): number => {
    const cell = edges[vertex]! & 0xf;
    for (const direction of [(incoming + 1) & 3, incoming, (incoming + 3) & 3]) {
      if (cell & (1 << direction)) {
        removeEdge(vertex, direction);
        return direction;
      }
    }
    return -1;
  };

  const segments: string[] = [];
  const points: number[] = [];
  for (const startVertex of order) {
    for (let direction = firstEdge(startVertex); direction !== -1; direction = firstEdge(startVertex)) {
      removeEdge(startVertex, direction);
      let vertex = startVertex;
      const startX = vertex % stride;
      const startY = (vertex - startX) / stride;
      points.length = 0;
      points.push(startX, startY);
      let lastDirection = direction;
      for (;;) {
        vertex += DIRECTION_Y[direction]! * stride + DIRECTION_X[direction]!;
        const x = vertex % stride;
        const y = (vertex - x) / stride;
        if (direction === lastDirection && points.length >= 4) {
          points[points.length - 2] = x;
          points[points.length - 1] = y;
        } else {
          points.push(x, y);
        }
        lastDirection = direction;
        if (vertex === startVertex) {
          break;
        }
        const next = takeEdge(vertex, direction);
        if (next === -1) {
          // Unreachable for well-formed edge sets; bail rather than loop forever.
          break;
        }
        direction = next;
      }
      // The walk re-appends the start vertex before closing; `Z` already closes.
      if (points.length >= 4 && points[points.length - 2] === startX && points[points.length - 1] === startY) {
        points.length -= 2;
      }
      const parts = [`M ${origin.x + points[0]!} ${origin.y + points[1]!}`];
      for (let index = 2; index < points.length; index += 2) {
        parts.push(`L ${origin.x + points[index]!} ${origin.y + points[index + 1]!}`);
      }
      parts.push('Z');
      segments.push(parts.join(' '));
    }
  }
  return segments.join(' ');
};
