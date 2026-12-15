import type { WarpTriangles } from '@workbench/canvas-engine/transform/warp/warpContracts';

import {
  createWarpRasterPass,
  prepareWarpSource,
  rasterizeWarp,
  type WarpKernelFilter,
  type WarpRasterJob,
  type WarpSource,
} from '@workbench/canvas-engine/render/warp/warpKernel';
import { gridWarpTriangles } from '@workbench/canvas-engine/render/warp/warpRasterService.testing';
import { describe, expect, it } from 'vitest';

const seeded = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const noise = (width: number, height: number, alpha?: number): WarpSource => {
  const random = seeded(width * 31 + height);
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let p = 0; p < pixels.length; p += 4) {
    const a = alpha ?? (random() < 0.1 ? 0 : 1 + Math.floor(random() * 255));
    pixels[p + 3] = a;
    if (a > 0) {
      pixels[p] = random() * 256;
      pixels[p + 1] = random() * 256;
      pixels[p + 2] = random() * 256;
    }
  }
  return { height, pixels, width };
};

const solid = (texels: readonly (readonly [number, number, number, number])[], width: number): WarpSource => ({
  height: texels.length / width,
  pixels: new Uint8ClampedArray(texels.flat()),
  width,
});

/** One triangle per entry: three destination points (w = 1) and their source points. */
const triangles = (list: readonly (readonly [number, number, number, number])[][]): WarpTriangles => ({
  indices: Uint32Array.from(list.flatMap((_, t) => [3 * t, 3 * t + 1, 3 * t + 2])),
  positions: Float32Array.from(list.flatMap((vertices) => vertices.flatMap(([x, y]) => [x, y, 1]))),
  uvs: Float32Array.from(list.flatMap((vertices) => vertices.flatMap(([, , u, v]) => [u, v]))),
});

const pixel = (pixels: Uint8ClampedArray, width: number, x: number, y: number) =>
  Array.from(pixels.subarray((y * width + x) * 4, (y * width + x) * 4 + 4));

const FILTERS: readonly WarpKernelFilter[] = ['bilinear', 'bicubic'];

describe('rasterizeWarp', () => {
  it.each(FILTERS.flatMap((filter) => ([1, 2] as const).map((supersample) => [filter, supersample] as const)))(
    'reproduces a 1:1 integer-offset mapping byte for byte (%s, S=%i)',
    (filter, supersample) => {
      const source = noise(23, 17);
      const [ox, oy, width, height] = [3, 5, 30, 26];
      const job: WarpRasterJob = {
        filter,
        height,
        supersample,
        triangles: gridWarpTriangles(23, 17, 1, 1, (u, v) => [u + ox, v + oy, 1]),
        width,
      };

      const expected = new Uint8ClampedArray(width * height * 4);
      for (let y = 0; y < 17; y++) {
        expected.set(source.pixels.subarray(y * 23 * 4, (y + 1) * 23 * 4), ((y + oy) * width + ox) * 4);
      }
      expect(rasterizeWarp(prepareWarpSource(source), job)).toEqual(expected);
    }
  );

  it('maps a source texel through a perspective quad to the pixel the homography puts it in', () => {
    const h = [2.5, 0.3, 4, 0.1, 2.2, 3, 0.02, 0.01, 1];
    const project = (u: number, v: number) => {
      const w = h[6]! * u + h[7]! * v + h[8]!;
      return [(h[0]! * u + h[1]! * v + h[2]!) / w, (h[3]! * u + h[4]! * v + h[5]!) / w, w] as const;
    };
    const pixels = new Uint8ClampedArray(16 * 16 * 4).fill(40);
    pixels.set([250, 200, 100, 255], (3 * 16 + 9) * 4);
    for (let p = 3; p < pixels.length; p += 4) {
      pixels[p] = 255;
    }
    const [width, height] = [40, 40];
    const job: WarpRasterJob = {
      filter: 'bilinear',
      height,
      supersample: 1,
      triangles: gridWarpTriangles(16, 16, 1, 1, project),
      width,
    };

    const out = rasterizeWarp(prepareWarpSource({ height: 16, pixels, width: 16 }), job);
    let brightest = 0;
    for (let p = 0; p < width * height; p++) {
      if (out[p * 4]! > out[brightest * 4]!) {
        brightest = p;
      }
    }
    const [x, y] = project(9.5, 3.5);
    expect([brightest % width, Math.floor(brightest / width)]).toEqual([Math.floor(x), Math.floor(y)]);
  });

  it('leaves no seam where triangles share edges through pixel centres, whatever the winding', () => {
    const source = noise(8, 8, 128);
    const place = (u: number, v: number) => [2 * u + 0.5, 2 * v + 0.5, 1] as const;
    const job = (triangles: WarpTriangles): WarpRasterJob => ({
      filter: 'bilinear',
      height: 18,
      supersample: 1,
      triangles,
      width: 18,
    });
    const fine = gridWarpTriangles(8, 8, 4, 4, place);
    for (let t = 3; t < fine.indices.length; t += 6) {
      fine.indices.set([fine.indices[t + 2]!, fine.indices[t + 1]!, fine.indices[t]!], t);
    }
    const prepared = prepareWarpSource(source);

    const coarse = rasterizeWarp(prepared, job(gridWarpTriangles(8, 8, 1, 1, place)));
    expect(rasterizeWarp(prepared, job(fine))).toEqual(coarse);
    expect(pixel(coarse, 18, 8, 8)[3]).toBe(128);
  });

  it.each([1, 2] as const)('draws a later overlapping triangle over an earlier one (S=%i)', (supersample) => {
    const source = solid(
      [
        [255, 0, 0, 255],
        [0, 0, 255, 255],
      ],
      2
    );
    const red = [
      [0, 0, 0.5, 0.5],
      [8, 0, 0.5, 0.5],
      [0, 8, 0.5, 0.5],
    ] as const;
    const blue = [
      [0, 0, 1.5, 0.5],
      [8, 0, 1.5, 0.5],
      [8, 8, 1.5, 0.5],
    ] as const;
    const render = (list: (typeof red | typeof blue)[]) =>
      rasterizeWarp(prepareWarpSource(source), {
        filter: 'bilinear',
        height: 8,
        supersample,
        triangles: triangles(list.map((vertices) => [...vertices])),
        width: 8,
      });

    const blueLast = render([red, blue]);
    const redLast = render([blue, red]);
    expect(pixel(blueLast, 8, 4, 1)).toEqual([0, 0, 255, 255]);
    expect(pixel(redLast, 8, 4, 1)).toEqual([255, 0, 0, 255]);
    expect(pixel(blueLast, 8, 1, 5)).toEqual([255, 0, 0, 255]);
    expect(pixel(redLast, 8, 6, 5)).toEqual([0, 0, 255, 255]);
  });

  it.each(FILTERS)(
    'keeps a magnified edge pixel the edge texel’s exact colour, with no fringe from transparent texels (%s)',
    (filter) => {
      const source = solid(
        [
          [255, 0, 0, 255],
          [0, 255, 0, 0],
        ],
        2
      );
      const out = rasterizeWarp(prepareWarpSource(source), {
        filter,
        height: 10,
        supersample: 2,
        triangles: gridWarpTriangles(2, 1, 1, 1, (u, v) => [1 + 8 * u, 1 + 8 * v, 1]),
        width: 18,
      });

      for (let p = 0; p < 18 * 10; p++) {
        if (out[p * 4 + 3]! > 0) {
          expect(Array.from(out.subarray(p * 4, p * 4 + 3))).toEqual([255, 0, 0]);
        }
      }
      for (const y of [1, 5, 8]) {
        expect(pixel(out, 18, 1, y)).toEqual([255, 0, 0, 255]);
        expect(pixel(out, 18, 0, y)[3]).toBe(0);
      }
      expect(pixel(out, 18, 4, 1)).toEqual([255, 0, 0, 255]);
      expect(pixel(out, 18, 4, 0)[3]).toBe(0);
    }
  );

  it.each(FILTERS)(
    'gives a pixel half covered by the silhouette half alpha and the unchanged colour at S=2 (%s)',
    (filter) => {
      const source = solid(
        [
          [40, 120, 200, 255],
          [40, 120, 200, 255],
        ],
        2
      );
      // The right edge lands at x = 4.5: pixel 4's left column of samples is inside, its right one outside.
      const out = rasterizeWarp(prepareWarpSource(source), {
        filter,
        height: 4,
        supersample: 2,
        triangles: gridWarpTriangles(2, 1, 1, 1, (u, v) => [2.25 * u, 4 * v, 1]),
        width: 6,
      });

      expect(pixel(out, 6, 3, 2)).toEqual([40, 120, 200, 255]);
      expect(pixel(out, 6, 4, 2)).toEqual([40, 120, 200, 128]);
      expect(pixel(out, 6, 5, 2)[3]).toBe(0);
    }
  );

  it.each(FILTERS)('averages a minified one-texel checkerboard to grey instead of aliasing (%s)', (filter) => {
    const pixels = new Uint8ClampedArray(64 * 64 * 4);
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const value = (x + y) % 2 ? 255 : 0;
        pixels.set([value, value, value, 255], (y * 64 + x) * 4);
      }
    }
    const out = rasterizeWarp(prepareWarpSource({ height: 64, pixels, width: 64 }), {
      filter,
      height: 16,
      supersample: 1,
      // Pixel centres land on texel centres, where sampling level 0 alone would read pure black.
      triangles: gridWarpTriangles(64, 64, 1, 1, (u, v) => [u / 4 + 0.375, v / 4 + 0.375, 1]),
      width: 16,
    });

    for (let y = 1; y < 15; y++) {
      for (let x = 1; x < 15; x++) {
        const [r, , , a] = pixel(out, 16, x, y);
        expect(r).toBeGreaterThanOrEqual(126);
        expect(r).toBeLessThanOrEqual(129);
        expect(a).toBe(255);
      }
    }
  });

  it('renders the same pixels band by band in any order as in one call', () => {
    const prepared = prepareWarpSource(noise(96, 80));
    const job: WarpRasterJob = {
      filter: 'bicubic',
      height: 230,
      supersample: 2,
      triangles: gridWarpTriangles(96, 80, 9, 7, (u, v) => [
        10 + 2.2 * u + 6 * Math.sin(v / 9),
        5 + 2.6 * v + 5 * Math.cos(u / 11),
        1 + u / 400,
      ]),
      width: 240,
    };
    const pass = createWarpRasterPass(prepared, job);
    expect(pass.bandCount).toBeGreaterThan(2);
    for (let band = pass.bandCount - 1; band >= 0; band--) {
      pass.renderBand(band);
    }

    expect(pass.finish()).toEqual(rasterizeWarp(prepared, job));
  });
});
