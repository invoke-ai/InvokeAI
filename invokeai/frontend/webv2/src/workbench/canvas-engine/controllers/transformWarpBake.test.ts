import type { LayerExportGuard } from '@workbench/canvas-engine/capabilities';
import type { RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { Rect } from '@workbench/canvas-engine/types';

import { identity } from '@workbench/canvas-engine/math/mat2d';
import { imageDataOf } from '@workbench/canvas-engine/render/exactAdjustments';
import { createWarpRasterService } from '@workbench/canvas-engine/render/warp/warpRasterService';
import { createInlineWarpExecutor } from '@workbench/canvas-engine/render/warp/warpRasterService.testing';
import { createWarp, warpRasterRect } from '@workbench/canvas-engine/transform/warp/warpMap';
import { afterEach, describe, expect, it } from 'vitest';

import type { WarpBakePlan } from './transformBakePlan';

import { renderTransformWarpBake } from './transformWarpBake';

const RED = [255, 0, 0, 255];
const BLUE = [0, 0, 255, 255];

const plan: WarpBakePlan = {
  bakesAdjustments: false,
  detachesOriginal: false,
  filter: 'bilinear',
  kind: 'warp',
  rasterizes: false,
  result: 'paint',
  space: 'layer',
  undoKeepsPixels: false,
};

/** Opaque, red in the left half and blue in the right. */
const halves = ({ height, width }: Rect): Uint8ClampedArray => {
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    pixels.set(i % width < width / 2 ? RED : BLUE, i * 4);
  }
  return pixels;
};

const services: (() => void)[] = [];
afterEach(() => {
  for (const dispose of services.splice(0)) {
    dispose();
  }
});

const bake = async (cacheRect: Rect, warp: LayerWarp) => {
  const raster = createWarpRasterService({
    createExecutor: createInlineWarpExecutor,
    reserve: () => ({ lease: { release: () => undefined }, status: 'ok' }),
  });
  services.push(() => raster.dispose());
  const pixels = halves(cacheRect);
  const surface = {
    ctx: { getImageData: (_x: number, _y: number, w: number, h: number) => imageDataOf(pixels.slice(), w, h) },
  } as unknown as RasterSurface;
  const rect = warpRasterRect(warp, identity());
  const result = await renderTransformWarpBake(
    {
      adjustmentRefusal: () => 'not-ready',
      raster,
      readLayerPixels: () =>
        Promise.resolve({
          guard: { cacheVersion: 1 } as LayerExportGuard,
          rect: cacheRect,
          release: () => undefined,
          status: 'ok',
          surface,
        }),
    },
    {
      adjust: null,
      admitSource: () => true,
      key: 'bake',
      layerId: 'a',
      onRendering: () => undefined,
      plan,
      rect,
      reserved: { output: { release: () => undefined }, source: { release: () => undefined } },
      signal: new AbortController().signal,
      toDestination: identity(),
      warp,
    }
  );
  if (result.status !== 'ok') {
    throw new Error(`bake ${result.status}`);
  }
  result.lease.release();
  return (x: number, y: number): number[] => {
    const at = ((y - rect.y) * rect.width + x - rect.x) * 4;
    return [...result.after.data.subarray(at, at + 4)];
  };
};

describe('renderTransformWarpBake', () => {
  it('reproduces a source whose cache rect is the domain', async () => {
    const cache = { height: 10, width: 10, x: 5, y: 5 };
    const pixelAt = await bake(cache, createWarp(cache));

    expect(pixelAt(5, 5)).toEqual(RED);
    expect(pixelAt(8, 10)).toEqual(RED);
    expect(pixelAt(12, 10)).toEqual(BLUE);
    expect(pixelAt(14, 14)).toEqual(BLUE);
  });

  it('keeps the domain transparent where the cache has no pixels instead of stretching its edge', async () => {
    const cache = { height: 10, width: 10, x: 5, y: 5 };
    const domain = { height: 20, width: 20, x: 0, y: 0 };
    const same = await bake(cache, createWarp(domain));
    expect(same(8, 10)).toEqual(RED);
    expect(same(12, 10)).toEqual(BLUE);
    expect(same(2, 10)[3]).toBe(0);
    expect(same(10, 2)[3]).toBe(0);
    expect(same(17, 17)[3]).toBe(0);

    // Twice as wide: domain x maps to 2x.
    const stretched = await bake(cache, {
      ...createWarp(domain),
      quad: [
        { x: 0, y: 0 },
        { x: 40, y: 0 },
        { x: 40, y: 20 },
        { x: 0, y: 20 },
      ],
    });
    expect(stretched(16, 10)).toEqual(RED);
    expect(stretched(24, 10)).toEqual(BLUE);
    expect(stretched(5, 10)[3]).toBe(0);
    expect(stretched(35, 17)[3]).toBe(0);
    expect(stretched(20, 18)[3]).toBe(0);
  });
});
