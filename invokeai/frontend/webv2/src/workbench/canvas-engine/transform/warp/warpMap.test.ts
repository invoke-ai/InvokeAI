import type { Mat2d, Vec2 } from '@workbench/canvas-engine/types';

import { applyToPoint, identity } from '@workbench/canvas-engine/math/mat2d';
import { transformFrameRect } from '@workbench/canvas-engine/transform/transformFrame';
import { describe, expect, it } from 'vitest';

import type { LayerWarp, WarpTriangles } from './warpContracts';

import { applyWarpPreset } from './warpEdits';
import {
  constrainWarp,
  createWarp,
  isWarpValid,
  tessellateWarp,
  warpBounds,
  warpPoint,
  warpRasterRect,
  warpSurfaceFrameAt,
} from './warpMap';
import { identityMesh } from './warpMesh';

const domain = { height: 40, width: 100, x: 10, y: 20 };

const toDestination: Mat2d = { a: 2, b: 0.3, c: -0.2, d: 1.5, e: 40, f: -7 };

/** Destination point of the source pixel at `uv`, via the triangle containing it in UV space. */
const rasterPoint = (tris: WarpTriangles, uv: Vec2): Vec2 | null => {
  const { indices, positions, uvs } = tris;
  for (let t = indices.length - 3; t >= 0; t -= 3) {
    const [i0, i1, i2] = [indices[t]!, indices[t + 1]!, indices[t + 2]!];
    const [u0, v0, u1, v1, u2, v2] = [
      uvs[2 * i0]!,
      uvs[2 * i0 + 1]!,
      uvs[2 * i1]!,
      uvs[2 * i1 + 1]!,
      uvs[2 * i2]!,
      uvs[2 * i2 + 1]!,
    ];
    const det = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
    const l1 = ((uv.x - u0) * (v2 - v0) - (u2 - u0) * (uv.y - v0)) / det;
    const l2 = ((u1 - u0) * (uv.y - v0) - (uv.x - u0) * (v1 - v0)) / det;
    const l0 = 1 - l1 - l2;
    if (l0 >= -1e-9 && l1 >= -1e-9 && l2 >= -1e-9) {
      const h = (k: number): number =>
        l0 * positions[3 * i0 + k]! + l1 * positions[3 * i1 + k]! + l2 * positions[3 * i2 + k]!;
      return { x: h(0) / h(2), y: h(1) / h(2) };
    }
  }
  return null;
};

const perspectiveWarp: LayerWarp = {
  ...createWarp(domain),
  quad: [
    { x: 20, y: 25 },
    { x: 120, y: 10 },
    { x: 105, y: 75 },
    { x: 0, y: 60 },
  ],
};

const archPreset = { bend: 0, horizontal: 0, orientation: 'horizontal', style: 'arch', vertical: 0 } as const;

const sourceUv = (p: Vec2): Vec2 => ({ x: p.x - domain.x, y: p.y - domain.y });

const options = { sourceOrigin: { x: domain.x, y: domain.y }, sourceScale: 1, toDestination };

describe('tessellateWarp', () => {
  it('is two triangles for a pure quad, reproducing the projective map exactly', () => {
    const tris = tessellateWarp(perspectiveWarp, options);
    expect(tris.indices).toHaveLength(6);
    expect(tris.positions).toHaveLength(12);
    for (const p of [
      { x: 37, y: 31 },
      { x: 92, y: 55 },
    ]) {
      const expected = applyToPoint(toDestination, warpPoint(perspectiveWarp, p));
      const actual = rasterPoint(tris, sourceUv(p))!;
      expect(actual.x).toBeCloseTo(expected.x, 3);
      expect(actual.y).toBeCloseTo(expected.y, 3);
    }
  });

  it('keeps a bent mesh within tolerance of the true surface', () => {
    const tolerance = 0.25;
    for (const base of [createWarp(domain), perspectiveWarp]) {
      const warp = applyWarpPreset(base, {
        bend: 70,
        horizontal: 15,
        orientation: 'horizontal',
        style: 'arc',
        vertical: 0,
      });
      const tris = tessellateWarp(warp, { ...options, tolerance });
      let worst = 0;
      for (let k = 0; k <= 40; k++) {
        for (let j = 0; j <= 16; j++) {
          const p = { x: domain.x + (k / 40) * domain.width, y: domain.y + (j / 16) * domain.height };
          const expected = applyToPoint(toDestination, warpPoint(warp, p));
          const actual = rasterPoint(tris, sourceUv(p))!;
          worst = Math.max(worst, Math.hypot(actual.x - expected.x, actual.y - expected.y));
        }
      }
      expect(worst).toBeLessThanOrEqual(tolerance);
    }
  });

  it('places UVs in the source buffer by its origin and scale', () => {
    const tris = tessellateWarp(createWarp(domain), {
      sourceOrigin: { x: 0, y: 10 },
      sourceScale: 2,
      toDestination,
    });
    expect([...tris.uvs]).toEqual([20, 20, 220, 20, 20, 100, 220, 100]);
  });

  it('caps a dense mesh at 256 segments per axis', () => {
    // 16 × 16 patches whose handles alternate by 4% of the frame: each patch alone would take 64 segments per axis.
    const mesh = identityMesh(16, 16);
    const width = 3 * 16 + 1;
    const ripple: LayerWarp = {
      ...createWarp({ height: 4096, width: 4096, x: 0, y: 0 }),
      mesh: {
        ...mesh,
        points: mesh.points.map((p, k) => ({
          x: p.x + (Math.floor(k / width) % 2 ? 0.04 : -0.04),
          y: p.y + ((k % width) % 2 ? 0.04 : -0.04),
        })),
      },
    };
    expect(isWarpValid(ripple)).toBe(true);

    const tris = tessellateWarp(ripple, { sourceOrigin: { x: 0, y: 0 }, sourceScale: 1, toDestination: identity() });
    expect(tris.indices.length / 3).toBe(2 * 256 * 256);
  });
});

describe('warp raster rects', () => {
  const toPreview = { a: 0.5, b: 0, c: 0, d: 0.5, e: 0, f: 0 };

  it('agree between the Free frame, the bake and the preview for a skewed quad', () => {
    const square = { height: 100, width: 100, x: 0, y: 0 };
    const skewed: LayerWarp = {
      ...createWarp(square),
      quad: [
        { x: 10, y: 0 },
        { x: 110, y: 0 },
        { x: 100, y: 100 },
        { x: 0, y: 100 },
      ],
    };
    expect(transformFrameRect(square, skewed)).toEqual({ height: 100, width: 110, x: 0, y: 0 });
    expect(warpRasterRect(skewed, identity())).toEqual({ height: 100, width: 110, x: 0, y: 0 });
    expect(warpRasterRect(skewed, toPreview)).toEqual({ height: 50, width: 55, x: 0, y: 0 });
  });

  it('agree for a stretched quad off the pixel grid, the bake and preview rounding outward', () => {
    const small = { height: 10, width: 10, x: 0, y: 0 };
    const stretched: LayerWarp = {
      ...createWarp(small),
      quad: [
        { x: 0.5, y: 0 },
        { x: 80.5, y: 0 },
        { x: 80.5, y: 10 },
        { x: 0.5, y: 10 },
      ],
    };
    expect(transformFrameRect(small, stretched)).toEqual({ height: 10, width: 80, x: 0.5, y: 0 });
    expect(warpRasterRect(stretched, identity())).toEqual({ height: 10, width: 81, x: 0, y: 0 });
    // 0.25 … 40.25 preview pixels across.
    expect(warpRasterRect(stretched, toPreview)).toEqual({ height: 5, width: 41, x: 0, y: 0 });
  });
});

describe('warpBounds', () => {
  it('is the AABB of a pure quad', () => {
    expect(warpBounds(perspectiveWarp)).toEqual({ height: 65, width: 120, x: 0, y: 10 });
  });

  it('follows a mesh past its corners', () => {
    // A full-bend arch's top row peaks half the chord above the box.
    const arch = applyWarpPreset(createWarp(domain), { ...archPreset, bend: 100 });
    const bounds = warpBounds(arch);
    expect(bounds.x).toBeCloseTo(10, 6);
    expect(bounds.width).toBeCloseTo(100, 6);
    expect(Math.abs(bounds.y - (20 - 50))).toBeLessThan(0.1);
    expect(bounds.y + bounds.height).toBeCloseTo(60, 6);
  });
});

describe('isWarpValid', () => {
  it('refuses warped bounds a layer-local bake could not hold', () => {
    const big = createWarp({ height: 4096, width: 4096, x: 0, y: 0 });
    const spanning = (width: number, height: number): LayerWarp => ({
      ...big,
      quad: [
        { x: 0, y: 0 },
        { x: width, y: 0 },
        { x: width, y: height },
        { x: 0, y: height },
      ],
    });
    expect(isWarpValid(spanning(8000, 8000))).toBe(true);
    expect(isWarpValid(spanning(9000, 9000))).toBe(false);
    expect(isWarpValid(spanning(20_000, 1000))).toBe(false);
  });
});

describe('constrainWarp', () => {
  it('slides to the furthest valid warp instead of accepting an invalid one', () => {
    const start = createWarp(domain);
    const target = { x: 160, y: 90 };
    const requested: LayerWarp = { ...start, quad: [target, start.quad[1], start.quad[2], start.quad[3]] };
    expect(isWarpValid(requested)).toBe(false);

    const result = constrainWarp(start, requested);
    expect(isWarpValid(result)).toBe(true);
    const t = (result.quad[0].x - start.quad[0].x) / (target.x - start.quad[0].x);
    expect(t).toBeGreaterThan(0.1);
    expect(result.quad[0].y - start.quad[0].y).toBeCloseTo(t * (target.y - start.quad[0].y), 9);
    const further = (s: number): Vec2 => ({
      x: start.quad[0].x + s * (target.x - start.quad[0].x),
      y: start.quad[0].y + s * (target.y - start.quad[0].y),
    });
    expect(isWarpValid({ ...start, quad: [further(t + 0.01), start.quad[1], start.quad[2], start.quad[3]] })).toBe(
      false
    );
  });

  it('keeps the style while a preset slider runs into the limit', () => {
    // The bottom edge recedes: w grows downward and turns negative above the box, where a strong arch reaches.
    const receding: LayerWarp = {
      ...createWarp(domain),
      quad: [
        { x: 10, y: 20 },
        { x: 110, y: 20 },
        { x: 65, y: 60 },
        { x: 45, y: 60 },
      ],
    };
    const start = applyWarpPreset(receding, archPreset);
    const requested = applyWarpPreset(start, { ...archPreset, bend: 100 });
    expect(isWarpValid(requested)).toBe(false);
    const result = constrainWarp(start, requested);
    expect(isWarpValid(result)).toBe(true);
    expect(result.preset?.bend).toBeGreaterThan(0);
    expect(result.preset?.bend).toBeLessThan(100);
    expect(result.preset?.style).toBe('arch');
  });
});

describe('warpSurfaceFrameAt', () => {
  it('keeps the hit grid of the latest warp only', () => {
    // Moved in place below, so a grid still held for this object answers for its old position.
    const corners: Vec2[] = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    const a = { ...createWarp({ height: 10, width: 10, x: 0, y: 0 }), quad: corners } as unknown as LayerWarp;
    const b = createWarp({ height: 10, width: 10, x: 50, y: 50 });
    const view = identity();
    expect(warpSurfaceFrameAt(a, view, { x: 5, y: 5 })).toEqual({ x: 0.5, y: 0.5 });
    for (const corner of corners) {
      corner.x += 20;
    }
    expect(warpSurfaceFrameAt(a, view, { x: 5, y: 5 })).toEqual({ x: 0.5, y: 0.5 });

    expect(warpSurfaceFrameAt(b, view, { x: 55, y: 55 })).toEqual({ x: 0.5, y: 0.5 });
    expect(warpSurfaceFrameAt(a, view, { x: 5, y: 5 })).toBeNull();
    expect(warpSurfaceFrameAt(a, view, { x: 25, y: 5 })).toEqual({ x: 0.5, y: 0.5 });
  });
});
