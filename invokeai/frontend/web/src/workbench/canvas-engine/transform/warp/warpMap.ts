/** The composed map `local → H(mesh(frame(local)))`: validity, bounds, tessellation and guides. */

import type { Mat2d, Rect, Vec2 } from '@workbench/canvas-engine/types';

import { roundOut } from '@workbench/canvas-engine/math/rect';

import type { Homography } from './homography';
import type { LayerWarp, WarpMesh, WarpPreset, WarpTriangles } from './warpContracts';

import { applyHomography, invertHomography, squareToQuad } from './homography';
import { isWarpSizeWithinLimits, MAX_WARP_OUTPUT_PIXELS } from './warpLimits';
import { evaluateMesh, identityMesh, identityMeshWithSplits, isMeshIdentity, meshCols, meshRows } from './warpMesh';
import { presetMesh } from './warpPresets';
import { domainQuad } from './warpQuad';

/** Smallest permitted `w` anywhere on the mapped surface, relative to the largest: bounds the perspective. */
export const WARP_MIN_W_RATIO = 0.02;

/** Largest permitted side of the warped bounds, in multiples of the domain's larger side. */
export const WARP_MAX_BOUNDS_SCALE = 8;

const CONSTRAIN_STEPS = 12;
const MAX_PATCH_SEGMENTS = 64;
/** Per axis over all patches: at most 2 · 256² ≈ 131k triangles whatever the grid. */
const MAX_AXIS_SEGMENTS = 256;
const DEFAULT_TOLERANCE = 0.25;
const BOUNDS_TOLERANCE = 0.05;
/** Screen px: hit tests need the patch under the pointer, not a raster-exact surface. */
const HIT_TOLERANCE = 1.5;
const GUIDE_SEGMENTS_PER_PATCH = 12;

export const createWarp = (domain: Rect): LayerWarp => ({
  domain: { height: domain.height, width: domain.width, x: domain.x, y: domain.y },
  mesh: null,
  preset: null,
  quad: domainQuad(domain),
});

/** Warp mode edits this: a null mesh is the 1 × 1 identity mesh. */
export const warpMeshOrIdentity = (warp: LayerWarp): WarpMesh => warp.mesh ?? identityMesh(1, 1);

export const isWarpIdentity = (warp: LayerWarp): boolean => {
  const corners = domainQuad(warp.domain);
  return (
    warp.quad.every((p, i) => p.x === corners[i]!.x && p.y === corners[i]!.y) &&
    (warp.mesh === null || isMeshIdentity(warp.mesh))
  );
};

/** `H`: the unit frame square → the quad, layer-local. */
export const warpHomography = (warp: LayerWarp): Homography => {
  const { height, width, x, y } = warp.domain;
  // constrainWarp keeps session warps valid; the identity map keeps a stray invalid one NaN-free.
  return squareToQuad(warp.quad) ?? [width, 0, x, 0, height, y, 0, 0, 1];
};

/** Layer-local → frame through the inverse of `H` only (no mesh): turns a pointer into mesh coordinates. */
export const frameFromLocal = (warp: LayerWarp, local: Vec2): Vec2 => {
  const inverse = invertHomography(warpHomography(warp));
  const { height, width, x, y } = warp.domain;
  return inverse ? applyHomography(inverse, local) : { x: (local.x - x) / width, y: (local.y - y) / height };
};

/** Frame → layer-local through `H` only. */
export const localFromFrame = (warp: LayerWarp, frame: Vec2): Vec2 => applyHomography(warpHomography(warp), frame);

const surfacePoint = (warp: LayerWarp, h: Homography, u: number, v: number): Vec2 =>
  applyHomography(h, warp.mesh ? evaluateMesh(warp.mesh, u, v) : { x: u, y: v });

/** Where the layer-local source point lands, layer-local. */
export const warpPoint = (warp: LayerWarp, local: Vec2): Vec2 => {
  const { height, width, x, y } = warp.domain;
  return surfacePoint(warp, warpHomography(warp), (local.x - x) / width, (local.y - y) / height);
};

const sameDomain = (a: Rect, b: Rect): boolean =>
  a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;

/**
 * Control points bound the surface (convex hull), so their `w` and mapped bounds are conservative. The bounds must also
 * fit what the kernel can bake layer-local; a document-space bake under a layer scale above 1 can still exceed it.
 */
export const isWarpValid = (warp: LayerWarp): boolean => {
  const { domain } = warp;
  if (!(domain.width > 0 && domain.height > 0 && Number.isFinite(domain.x) && Number.isFinite(domain.y))) {
    return false;
  }
  const h = squareToQuad(warp.quad);
  if (!h || !invertHomography(h)) {
    return false;
  }
  const corners: readonly Vec2[] = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ];
  let minW = Infinity;
  let maxW = -Infinity;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const q of warp.mesh ? [...corners, ...warp.mesh.points] : corners) {
    const w = h[6] * q.x + h[7] * q.y + h[8];
    const x = (h[0] * q.x + h[1] * q.y + h[2]) / w;
    const y = (h[3] * q.x + h[4] * q.y + h[5]) / w;
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return false;
    }
    minW = Math.min(minW, w);
    maxW = Math.max(maxW, w);
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  const limit = WARP_MAX_BOUNDS_SCALE * Math.max(domain.width, domain.height);
  return (
    maxW > 0 &&
    minW >= WARP_MIN_W_RATIO * maxW &&
    maxX - minX <= limit &&
    maxY - minY <= limit &&
    isWarpSizeWithinLimits(
      Math.ceil(maxX) - Math.floor(minX),
      Math.ceil(maxY) - Math.floor(minY),
      MAX_WARP_OUTPUT_PIXELS
    )
  );
};

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

const lerpPoint = (a: Vec2, b: Vec2, t: number): Vec2 => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t) });

const sameSplits = (a: WarpMesh, b: WarpMesh): boolean =>
  a.us.length === b.us.length &&
  a.vs.length === b.vs.length &&
  a.us.every((x, i) => x === b.us[i]) &&
  a.vs.every((x, i) => x === b.vs[i]);

const blendPresets = (a: WarpPreset, b: WarpPreset, t: number): WarpPreset => ({
  ...b,
  bend: lerp(a.bend, b.bend, t),
  horizontal: lerp(a.horizontal, b.horizontal, t),
  vertical: lerp(a.vertical, b.vertical, t),
});

/** The straight path from `from` to `to`, or null when the two cannot blend (other domain or mesh layout). */
const blendPath = (from: LayerWarp, to: LayerWarp): ((t: number) => LayerWarp) | null => {
  if (!sameDomain(from.domain, to.domain)) {
    return null;
  }
  const quadAt = (t: number): LayerWarp['quad'] => {
    const [a, b, c, d] = from.quad.map((p, i) => lerpPoint(p, to.quad[i]!, t));
    return [a!, b!, c!, d!];
  };
  const { preset: fromPreset } = from;
  const { preset: toPreset } = to;
  if (
    fromPreset &&
    toPreset &&
    fromPreset.style === toPreset.style &&
    fromPreset.orientation === toPreset.orientation
  ) {
    // A style slider slides along its own parameters, so the limit keeps the style.
    return (t) => {
      const preset = blendPresets(fromPreset, toPreset, t);
      return { ...to, mesh: presetMesh(preset, to.domain), preset, quad: quadAt(t) };
    };
  }
  if (!from.mesh && !to.mesh) {
    return (t) => ({ ...to, quad: quadAt(t) });
  }
  const a = from.mesh ?? identityMeshWithSplits(to.mesh!.us, to.mesh!.vs);
  const b = to.mesh ?? identityMeshWithSplits(a.us, a.vs);
  if (!sameSplits(a, b)) {
    return null;
  }
  return (t) => ({
    ...to,
    mesh: { ...b, points: a.points.map((p, i) => lerpPoint(p, b.points[i]!, t)) },
    preset: null,
    quad: quadAt(t),
  });
};

/**
 * `requested` when valid; otherwise the furthest valid point on the straight path from `lastValid` (which must be
 * valid), so a drag slides along the limit instead of sticking or jumping.
 */
export const constrainWarp = (lastValid: LayerWarp, requested: LayerWarp): LayerWarp => {
  if (isWarpValid(requested)) {
    return requested;
  }
  const path = blendPath(lastValid, requested);
  if (!path) {
    return lastValid;
  }
  let lo = 0;
  let hi = 1;
  for (let step = 0; step < CONSTRAIN_STEPS; step++) {
    const mid = (lo + hi) / 2;
    if (isWarpValid(path(mid))) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo === 0 ? lastValid : path(lo);
};

interface WarpGrid {
  /** Frame parameters of the vertex columns and rows. */
  readonly us: readonly number[];
  readonly vs: readonly number[];
  /** Homogeneous destination positions, 3 per vertex, row-major. */
  readonly positions: Float64Array;
}

const jacobianNorm = (h: Homography, to: Mat2d, q: Vec2): number => {
  const w = h[6] * q.x + h[7] * q.y + h[8];
  const x = (h[0] * q.x + h[1] * q.y + h[2]) / w;
  const y = (h[3] * q.x + h[4] * q.y + h[5]) / w;
  const xu = (h[0] - x * h[6]) / w;
  const xv = (h[1] - x * h[7]) / w;
  const yu = (h[3] - y * h[6]) / w;
  const yv = (h[4] - y * h[7]) / w;
  return Math.hypot(to.a * xu + to.c * yu, to.a * xv + to.c * yv, to.b * xu + to.d * yu, to.b * xv + to.d * yv);
};

const segmentsFor = (curvature: number, tolerance: number): number =>
  Math.min(MAX_PATCH_SEGMENTS, Math.max(1, Math.ceil(Math.sqrt(curvature / (4 * tolerance)))));

/**
 * Per patch column and row, enough segments that triangles stay within `tolerance` destination px of the surface. The
 * second-difference bound runs on the frame-space net scaled by the largest Jacobian of `to ∘ H` over it, so `H`'s
 * own curvature (reproduced exactly by homogeneous interpolation) costs no triangles.
 */
const patchSegments = (
  mesh: WarpMesh,
  h: Homography,
  to: Mat2d,
  tolerance: number
): { cols: number[]; rows: number[] } => {
  const cols = Array.from({ length: meshCols(mesh) }, () => 1);
  const rows = Array.from({ length: meshRows(mesh) }, () => 1);
  const width = 3 * meshCols(mesh) + 1;
  const at = (i: number, j: number): Vec2 => mesh.points[j * width + i]!;
  for (let pj = 0; pj < rows.length; pj++) {
    for (let pi = 0; pi < cols.length; pi++) {
      let uu = 0;
      let vv = 0;
      let uv = 0;
      let jac = 0;
      for (let j = 0; j < 4; j++) {
        for (let i = 0; i < 4; i++) {
          const gi = 3 * pi + i;
          const gj = 3 * pj + j;
          const p = at(gi, gj);
          jac = Math.max(jac, jacobianNorm(h, to, p));
          if (i < 2) {
            const a = at(gi + 1, gj);
            const b = at(gi + 2, gj);
            uu = Math.max(uu, Math.hypot(b.x - 2 * a.x + p.x, b.y - 2 * a.y + p.y));
          }
          if (j < 2) {
            const a = at(gi, gj + 1);
            const b = at(gi, gj + 2);
            vv = Math.max(vv, Math.hypot(b.x - 2 * a.x + p.x, b.y - 2 * a.y + p.y));
          }
          if (i < 3 && j < 3) {
            const a = at(gi + 1, gj);
            const b = at(gi, gj + 1);
            const c = at(gi + 1, gj + 1);
            uv = Math.max(uv, Math.hypot(c.x - a.x - b.x + p.x, c.y - a.y - b.y + p.y));
          }
        }
      }
      // Linear interpolation error ≤ (hu²·|f_uu| + 2·hu·hv·|f_uv| + hv²·|f_vv|) / 8, with |f_uu| ≤ 6·uu, |f_uv| ≤ 9·uv.
      cols[pi] = Math.max(cols[pi]!, segmentsFor(jac * (6 * uu + 9 * uv), tolerance));
      rows[pj] = Math.max(rows[pj]!, segmentsFor(jac * (6 * vv + 9 * uv), tolerance));
    }
  }
  return { cols: capSegments(cols), rows: capSegments(rows) };
};

/** Scales a patch axis' segment counts down proportionally (each keeping at least one) to fit the axis cap. */
const capSegments = (segments: number[]): number[] => {
  const total = segments.reduce((sum, n) => sum + n, 0);
  if (total <= MAX_AXIS_SEGMENTS) {
    return segments;
  }
  const scale = (MAX_AXIS_SEGMENTS - segments.length) / (total - segments.length);
  return segments.map((n) => 1 + Math.floor((n - 1) * scale));
};

const samples = (splits: readonly number[], segments: readonly number[]): number[] => {
  const out: number[] = [];
  segments.forEach((n, patch) => {
    for (let k = 0; k < n; k++) {
      out.push(splits[patch]! + ((splits[patch + 1]! - splits[patch]!) * k) / n);
    }
  });
  out.push(1);
  return out;
};

/** Exactly the domain: edges are geometric, so a raster's rect is the surface's own bounds. */
const buildGrid = (warp: LayerWarp, to: Mat2d, tolerance: number): WarpGrid => {
  const h = warpHomography(warp);
  const { mesh } = warp;
  const segments = mesh ? patchSegments(mesh, h, to, tolerance) : null;
  // A pure quad is exact as two triangles.
  const us = mesh && segments ? samples(mesh.us, segments.cols) : [0, 1];
  const vs = mesh && segments ? samples(mesh.vs, segments.rows) : [0, 1];
  const positions = new Float64Array(us.length * vs.length * 3);
  let k = 0;
  for (const v of vs) {
    for (const u of us) {
      const q = mesh ? evaluateMesh(mesh, u, v) : { x: u, y: v };
      const x = h[0] * q.x + h[1] * q.y + h[2];
      const y = h[3] * q.x + h[4] * q.y + h[5];
      const w = h[6] * q.x + h[7] * q.y + h[8];
      positions[k++] = to.a * x + to.c * y + to.e * w;
      positions[k++] = to.b * x + to.d * y + to.f * w;
      positions[k++] = w;
    }
  }
  return { positions, us, vs };
};

const gridIndices = (columns: number, rows: number): Uint32Array => {
  const indices = new Uint32Array((columns - 1) * (rows - 1) * 6);
  let k = 0;
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < columns - 1; i++) {
      const a = j * columns + i;
      const b = a + 1;
      const c = a + columns;
      const d = c + 1;
      indices.set([a, b, d, a, d, c], k);
      k += 6;
    }
  }
  return indices;
};

export interface WarpTessellationOptions {
  /** Layer-local → destination pixels. */
  toDestination: Mat2d;
  /** Layer-local position of the source buffer's pixel origin. */
  sourceOrigin: Vec2;
  /** Source pixels per layer-local unit. */
  sourceScale: number;
  /** Destination px; default 0.25. */
  tolerance?: number;
}

/** Row-major grid triangulation; later triangles win where the surface folds over. */
export const tessellateWarp = (warp: LayerWarp, options: WarpTessellationOptions): WarpTriangles => {
  const grid = buildGrid(warp, options.toDestination, options.tolerance ?? DEFAULT_TOLERANCE);
  const { domain } = warp;
  const { sourceOrigin, sourceScale } = options;
  const uvs = new Float32Array(grid.us.length * grid.vs.length * 2);
  let k = 0;
  for (const v of grid.vs) {
    for (const u of grid.us) {
      uvs[k++] = (domain.x + u * domain.width - sourceOrigin.x) * sourceScale;
      uvs[k++] = (domain.y + v * domain.height - sourceOrigin.y) * sourceScale;
    }
  }
  return {
    indices: gridIndices(grid.us.length, grid.vs.length),
    positions: new Float32Array(grid.positions),
    uvs,
  };
};

/** The source a raster of the warp samples: the domain on whole pixels; pixels outside it are not part of the warp. */
export const warpSourceRect = (warp: LayerWarp): Rect => roundOut(warp.domain);

const IDENTITY_MATRIX: Mat2d = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };

const positionBounds = (positions: Float64Array): Rect => {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let k = 0; k < positions.length; k += 3) {
    const x = positions[k]! / positions[k + 2]!;
    const y = positions[k + 1]! / positions[k + 2]!;
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  return { height: maxY - minY, width: maxX - minX, x: minX, y: minY };
};

// Warps are immutable values, so the overlay, tool, preview and forms share one computation per warp.
let boundsCache: WeakMap<LayerWarp, Rect> | null = null;

/** Layer-local AABB of the warped domain: exact for a pure quad, within a small tolerance for a mesh. Not rounded. */
export const warpBounds = (warp: LayerWarp): Rect => {
  boundsCache ??= new WeakMap();
  let bounds = boundsCache.get(warp);
  if (!bounds) {
    bounds = warp.mesh
      ? positionBounds(buildGrid(warp, IDENTITY_MATRIX, BOUNDS_TOLERANCE).positions)
      : positionBounds(new Float64Array(warp.quad.flatMap((p) => [p.x, p.y, 1])));
    boundsCache.set(warp, bounds);
  }
  return { ...bounds };
};

/**
 * The pixel rect a raster of the warp covers in `toPixels` space: its tessellation's vertex bounds rounded outward,
 * which is `roundOut` of {@link warpBounds} mapped through `toPixels` up to the tessellation tolerance.
 */
export const warpRasterRect = (warp: LayerWarp, toPixels: Mat2d): Rect =>
  roundOut(positionBounds(buildGrid(warp, toPixels, DEFAULT_TOLERANCE).positions));

/** A screen-space surface tessellation for point queries: per vertex x, y, 1/w; per cell its AABB. */
interface SurfaceHitGrid {
  readonly to: Mat2d;
  readonly tolerance: number;
  readonly us: readonly number[];
  readonly vs: readonly number[];
  readonly vertices: Float64Array;
  readonly cells: Float64Array;
}

// One entry: session history keeps up to 200 warps alive, and a grid can hold megabytes.
let hitGrid: { readonly warp: LayerWarp; readonly grid: SurfaceHitGrid } | null = null;

const sameMatrix = (a: Mat2d, b: Mat2d): boolean =>
  a.a === b.a && a.b === b.b && a.c === b.c && a.d === b.d && a.e === b.e && a.f === b.f;

/** Hovering re-tests the same tessellation until the view or warp changes. */
const surfaceHitGrid = (warp: LayerWarp, to: Mat2d, tolerance: number): SurfaceHitGrid => {
  const cached = hitGrid?.warp === warp ? hitGrid.grid : null;
  if (cached && cached.tolerance === tolerance && sameMatrix(cached.to, to)) {
    return cached;
  }
  const { positions, us, vs } = buildGrid(warp, to, tolerance);
  const vertices = new Float64Array(positions.length);
  for (let k = 0; k < positions.length; k += 3) {
    const w = positions[k + 2]!;
    vertices[k] = positions[k]! / w;
    vertices[k + 1] = positions[k + 1]! / w;
    vertices[k + 2] = 1 / w;
  }
  const columns = us.length;
  const cells = new Float64Array((columns - 1) * (vs.length - 1) * 4);
  let c = 0;
  for (let j = 0; j < vs.length - 1; j++) {
    for (let i = 0; i < columns - 1; i++) {
      const a = (j * columns + i) * 3;
      const corners = [a, a + 3, a + columns * 3, a + columns * 3 + 3];
      cells[c++] = Math.min(...corners.map((v) => vertices[v]!));
      cells[c++] = Math.max(...corners.map((v) => vertices[v]!));
      cells[c++] = Math.min(...corners.map((v) => vertices[v + 1]!));
      cells[c++] = Math.max(...corners.map((v) => vertices[v + 1]!));
    }
  }
  const grid: SurfaceHitGrid = { cells, tolerance, to: { ...to }, us, vertices, vs };
  hitGrid = { grid, warp };
  return grid;
};

/** Perspective-correct frame parameter of `point` in triangle `(i0, i1, i2)`, or null outside it. */
const triangleFrameAt = (grid: SurfaceHitGrid, i0: number, i1: number, i2: number, point: Vec2): Vec2 | null => {
  const p = grid.vertices;
  const x0 = p[i0 * 3]!;
  const y0 = p[i0 * 3 + 1]!;
  const x1 = p[i1 * 3]!;
  const y1 = p[i1 * 3 + 1]!;
  const x2 = p[i2 * 3]!;
  const y2 = p[i2 * 3 + 1]!;
  const det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
  if (det === 0) {
    return null;
  }
  const l1 = ((point.x - x0) * (y2 - y0) - (x2 - x0) * (point.y - y0)) / det;
  const l2 = ((x1 - x0) * (point.y - y0) - (point.x - x0) * (y1 - y0)) / det;
  const l0 = 1 - l1 - l2;
  const eps = -1e-9;
  if (l0 < eps || l1 < eps || l2 < eps) {
    return null;
  }
  // Barycentrics over w recover the frame-space weights.
  const w0 = l0 * p[i0 * 3 + 2]!;
  const w1 = l1 * p[i1 * 3 + 2]!;
  const w2 = l2 * p[i2 * 3 + 2]!;
  const sum = w0 + w1 + w2;
  const columns = grid.us.length;
  const u = (i: number): number => grid.us[i % columns]!;
  const v = (i: number): number => grid.vs[Math.floor(i / columns)]!;
  return {
    x: (w0 * u(i0) + w1 * u(i1) + w2 * u(i2)) / sum,
    y: (w0 * v(i0) + w1 * v(i1) + w2 * v(i2)) / sum,
  };
};

/**
 * The frame parameter of the visible surface point under `point` (destination px), topmost where the surface folds
 * over; null off the surface. Within about `tolerance` px of the true surface.
 */
export const warpSurfaceFrameAt = (
  warp: LayerWarp,
  toDestination: Mat2d,
  point: Vec2,
  tolerance = HIT_TOLERANCE
): Vec2 | null => {
  const grid = surfaceHitGrid(warp, toDestination, tolerance);
  const columns = grid.us.length;
  const { cells } = grid;
  for (let cell = cells.length / 4 - 1; cell >= 0; cell--) {
    const c = cell * 4;
    if (point.x < cells[c]! || point.x > cells[c + 1]! || point.y < cells[c + 2]! || point.y > cells[c + 3]!) {
      continue;
    }
    const a = Math.floor(cell / (columns - 1)) * columns + (cell % (columns - 1));
    const b = a + 1;
    const d = a + columns + 1;
    // Same triangles and order as `gridIndices`: (a, b, d) then (a, d, c), the later one on top.
    const hit = triangleFrameAt(grid, a, d, a + columns, point) ?? triangleFrameAt(grid, a, b, d, point);
    if (hit) {
      return hit;
    }
  }
  return null;
};

export interface WarpGuidePolylines {
  /** Closed loop (first point not repeated). */
  readonly outline: Vec2[];
  /** Interior mesh lines. */
  readonly splits: Vec2[][];
  /** `density` evenly spaced lines between each pair of neighbouring lines, both axes. */
  readonly guides: Vec2[][];
}

/** Layer-local polylines; straight quad lines are two points, mesh lines about 12 points per patch span. */
export const warpGuidePolylines = (warp: LayerWarp, { density }: { density: number }): WarpGuidePolylines => {
  const h = warpHomography(warp);
  const { mesh } = warp;
  const us = mesh?.us ?? [0, 1];
  const vs = mesh?.vs ?? [0, 1];
  const along = (splits: readonly number[], from: number, to: number): number[] => {
    if (!mesh) {
      return [from, to];
    }
    const out: number[] = [];
    const forward = from <= to;
    const ordered = forward ? splits : [...splits].reverse();
    for (let k = 0; k < ordered.length - 1; k++) {
      for (let s = 0; s < GUIDE_SEGMENTS_PER_PATCH; s++) {
        out.push(lerp(ordered[k]!, ordered[k + 1]!, s / GUIDE_SEGMENTS_PER_PATCH));
      }
    }
    out.push(to);
    return out;
  };
  const constantU = (u: number): Vec2[] => along(vs, 0, 1).map((v) => surfacePoint(warp, h, u, v));
  const constantV = (v: number): Vec2[] => along(us, 0, 1).map((u) => surfacePoint(warp, h, u, v));
  const side = (values: number[], point: (t: number) => Vec2): Vec2[] => values.slice(0, -1).map(point);
  const outline = [
    ...side(along(us, 0, 1), (u) => surfacePoint(warp, h, u, 0)),
    ...side(along(vs, 0, 1), (v) => surfacePoint(warp, h, 1, v)),
    ...side(along(us, 1, 0), (u) => surfacePoint(warp, h, u, 1)),
    ...side(along(vs, 1, 0), (v) => surfacePoint(warp, h, 0, v)),
  ];
  const count = Math.max(0, Math.floor(density));
  const between = (splits: readonly number[]): number[] =>
    splits
      .slice(0, -1)
      .flatMap((a, k) => Array.from({ length: count }, (_, g) => lerp(a, splits[k + 1]!, (g + 1) / (count + 1))));
  return {
    guides: [...between(us).map(constantU), ...between(vs).map(constantV)],
    outline,
    splits: [...us.slice(1, -1).map(constantU), ...vs.slice(1, -1).map(constantV)],
  };
};
