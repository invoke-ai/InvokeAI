/** Quad gestures for Skew / Distort / Perspective. Results are unconstrained: callers pass them through `constrainWarp`. */

import type { Rect, Vec2 } from '@workbench/canvas-engine/types';

import type { WarpQuad } from './warpContracts';

export type WarpCorner = 'nw' | 'ne' | 'se' | 'sw';

export type WarpEdge = 'n' | 'e' | 's' | 'w';

/** Quad order. */
export const WARP_CORNERS: readonly WarpCorner[] = ['nw', 'ne', 'se', 'sw'];

/** Edge `k` runs from corner `k` to corner `k + 1`. */
export const WARP_EDGES: readonly WarpEdge[] = ['n', 'e', 's', 'w'];

/**
 * `axis`: the delta keeps only its dominant layer-local axis. `side`: the delta is projected onto the adjacent side it
 * runs along most. `perspective`: as `side`, and the side's other corner moves the opposite way.
 */
export type QuadCornerConstraint = 'free' | 'axis' | 'side' | 'perspective';

/** `slide`: the delta is projected onto the edge's own direction. */
export type QuadEdgeConstraint = 'free' | 'slide';

export interface QuadDragOptions<C> {
  constraint: C;
  /** Alt: the opposite corner or edge moves by the negative. */
  mirror: boolean;
}

export const domainQuad = (rect: Rect): WarpQuad => [
  { x: rect.x, y: rect.y },
  { x: rect.x + rect.width, y: rect.y },
  { x: rect.x + rect.width, y: rect.y + rect.height },
  { x: rect.x, y: rect.y + rect.height },
];

export const quadEdgeMidpoint = (quad: WarpQuad, edge: WarpEdge): Vec2 => {
  const k = WARP_EDGES.indexOf(edge);
  const a = quad[k]!;
  const b = quad[(k + 1) % 4]!;
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
};

const project = (delta: Vec2, from: Vec2, to: Vec2): Vec2 => {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) {
    return { x: 0, y: 0 };
  }
  const t = (delta.x * dx + delta.y * dy) / len2;
  return { x: t * dx, y: t * dy };
};

const moved = (start: WarpQuad, moves: ReadonlyMap<number, Vec2>): WarpQuad => {
  const at = (i: number): Vec2 => {
    const p = start[i]!;
    const d = moves.get(i);
    return d ? { x: p.x + d.x, y: p.y + d.y } : p;
  };
  return [at(0), at(1), at(2), at(3)];
};

const negate = (v: Vec2): Vec2 => ({ x: -v.x, y: -v.y });

export const dragQuadCorner = (
  start: WarpQuad,
  corner: WarpCorner,
  delta: Vec2,
  { constraint, mirror }: QuadDragOptions<QuadCornerConstraint>
): WarpQuad => {
  const i = WARP_CORNERS.indexOf(corner);
  const moves = new Map<number, Vec2>();
  if (constraint === 'free' || constraint === 'axis') {
    const step =
      constraint === 'free'
        ? delta
        : Math.abs(delta.x) >= Math.abs(delta.y)
          ? { x: delta.x, y: 0 }
          : { x: 0, y: delta.y };
    moves.set(i, step);
  } else {
    const next = (i + 1) % 4;
    const prev = (i + 3) % 4;
    const alongNext = project(delta, start[i]!, start[next]!);
    const alongPrev = project(delta, start[i]!, start[prev]!);
    const useNext = Math.hypot(alongNext.x, alongNext.y) >= Math.hypot(alongPrev.x, alongPrev.y);
    const step = useNext ? alongNext : alongPrev;
    moves.set(i, step);
    if (constraint === 'perspective') {
      moves.set(useNext ? next : prev, negate(step));
      return moved(start, moves);
    }
  }
  if (mirror) {
    moves.set((i + 2) % 4, negate(moves.get(i)!));
  }
  return moved(start, moves);
};

export const dragQuadEdge = (
  start: WarpQuad,
  edge: WarpEdge,
  delta: Vec2,
  { constraint, mirror }: QuadDragOptions<QuadEdgeConstraint>
): WarpQuad => {
  const k = WARP_EDGES.indexOf(edge);
  const a = k;
  const b = (k + 1) % 4;
  const step = constraint === 'slide' ? project(delta, start[a]!, start[b]!) : delta;
  const moves = new Map<number, Vec2>([
    [a, step],
    [b, step],
  ]);
  if (mirror) {
    moves.set((a + 2) % 4, negate(step));
    moves.set((b + 2) % 4, negate(step));
  }
  return moved(start, moves);
};
