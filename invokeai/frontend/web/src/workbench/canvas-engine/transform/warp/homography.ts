import type { Vec2 } from '@workbench/canvas-engine/types';

import type { WarpQuad } from './warpContracts';

/** Row-major 3×3: `(x·w, y·w, w) = H · (u, v, 1)`. */
export type Homography = readonly [number, number, number, number, number, number, number, number, number];

/** Maps (0,0), (1,0), (1,1), (0,1) to the quad's corners in order; null when the quad is degenerate. */
export const squareToQuad = (quad: WarpQuad): Homography | null => {
  const [p0, p1, p2, p3] = quad;
  const dx1 = p1.x - p2.x;
  const dx2 = p3.x - p2.x;
  const dx3 = p0.x - p1.x + p2.x - p3.x;
  const dy1 = p1.y - p2.y;
  const dy2 = p3.y - p2.y;
  const dy3 = p0.y - p1.y + p2.y - p3.y;
  const det = dx1 * dy2 - dx2 * dy1;
  const size = Math.max(Math.abs(dx1), Math.abs(dx2), Math.abs(dy1), Math.abs(dy2));
  if (!(Math.abs(det) > 1e-12 * size * size)) {
    return null;
  }
  const g = (dx3 * dy2 - dx2 * dy3) / det;
  const h = (dx1 * dy3 - dx3 * dy1) / det;
  const m: Homography = [
    p1.x - p0.x + g * p1.x,
    p3.x - p0.x + h * p3.x,
    p0.x,
    p1.y - p0.y + g * p1.y,
    p3.y - p0.y + h * p3.y,
    p0.y,
    g,
    h,
    1,
  ];
  return m.every(Number.isFinite) ? m : null;
};

export const invertHomography = (m: Homography): Homography | null => {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = f * g - d * i;
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  const norm = Math.max(...m.map(Math.abs));
  if (!(Math.abs(det) > 1e-12 * norm * norm * norm)) {
    return null;
  }
  const k = 1 / det;
  return [
    A * k,
    (c * h - b * i) * k,
    (b * f - c * e) * k,
    B * k,
    (a * i - c * g) * k,
    (c * d - a * f) * k,
    C * k,
    (b * g - a * h) * k,
    (a * e - b * d) * k,
  ];
};

export const applyHomography = (m: Homography, p: Vec2): Vec2 => {
  const w = m[6] * p.x + m[7] * p.y + m[8];
  return { x: (m[0] * p.x + m[1] * p.y + m[2]) / w, y: (m[3] * p.x + m[4] * p.y + m[5]) / w };
};
