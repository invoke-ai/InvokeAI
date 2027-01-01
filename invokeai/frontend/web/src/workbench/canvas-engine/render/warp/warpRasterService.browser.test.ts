import type { WarpRasterJob, WarpSource } from '@workbench/canvas-engine/render/warp/warpKernel';

import { RasterMemoryBudgetController } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import { prepareWarpSource, rasterizeWarp } from '@workbench/canvas-engine/render/warp/warpKernel';
import {
  createWarpRasterService,
  createWarpWorkerExecutor,
  type WarpRasterExecutor,
  type WarpRasterService,
} from '@workbench/canvas-engine/render/warp/warpRasterService';
import { gridWarpTriangles } from '@workbench/canvas-engine/render/warp/warpRasterService.testing';
import { afterEach, describe, expect, it } from 'vitest';

const createSource = (width: number, height: number): WarpSource => {
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = (y * width + x) * 4;
      pixels.set([(x * 7) % 256, (y * 5) % 256, (x * y) % 256, x < 3 || y < 2 ? 0 : 128 + ((x + y) % 128)], p);
    }
  }
  return { height, pixels, width };
};

const meshJob = (width: number, height: number): WarpRasterJob => ({
  filter: 'bicubic',
  height: 150,
  supersample: 2,
  triangles: gridWarpTriangles(width, height, 12, 9, (u, v) => [
    8 + 1.6 * u + 9 * Math.sin(v / 13),
    6 + 1.7 * v + 7 * Math.cos(u / 17),
    1 + (u + v) / 600,
  ]),
  width: 180,
});

const disposers: { dispose(): void }[] = [];

afterEach(() => {
  for (const disposer of disposers.splice(0)) {
    disposer.dispose();
  }
});

describe('warp raster worker', () => {
  it('returns pixels identical to rasterizing on the main thread', async () => {
    const budget = new RasterMemoryBudgetController({ budgetBytes: 64 * 1024 * 1024 });
    const service: WarpRasterService = createWarpRasterService({
      reserve: (bytes) => budget.reserveOperation(bytes, { purpose: 'layer-operation' }),
    });
    disposers.push(service);
    const source = createSource(96, 80);
    const job = meshJob(96, 80);
    const expected = rasterizeWarp(prepareWarpSource({ ...source, pixels: source.pixels.slice() }), job);

    expect(await service.load('layer', source)).toBe('ok');
    expect(source.pixels.byteLength).toBe(0);
    const result = await service.render('layer', { ...job, priority: 'bake' });

    expect(result.status === 'ok' && result.pixels).toEqual(expected);
    if (result.status === 'ok') {
      result.lease.release();
    }
    expect(budget.snapshot().reservedBytes).toBe(96 * 80 * 4);
  });

  it('stops an aborted long render between bands and keeps serving the next render', async () => {
    const executor: WarpRasterExecutor = createWarpWorkerExecutor();
    disposers.push(executor);
    const source = createSource(96, 80);
    const expected = rasterizeWarp(prepareWarpSource({ ...source, pixels: source.pixels.slice() }), meshJob(96, 80));
    expect(await executor.load('layer', source)).toBe('ok');

    const controller = new AbortController();
    const long = executor.render(
      'layer',
      {
        filter: 'bicubic',
        height: 2048,
        supersample: 3,
        triangles: gridWarpTriangles(96, 80, 1, 1, (u, v) => [u * 21, v * 25, 1]),
        width: 2048,
      },
      controller.signal
    );
    controller.abort();

    expect(await long).toEqual({ status: 'aborted' });
    const next = await executor.render('layer', meshJob(96, 80), new AbortController().signal);
    expect(next.status === 'ok' && new Uint8ClampedArray(next.buffer)).toEqual(expected);
  });
});
