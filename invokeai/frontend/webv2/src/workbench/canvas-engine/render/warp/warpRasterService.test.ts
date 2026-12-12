import type { WarpRasterJob, WarpSource } from '@workbench/canvas-engine/render/warp/warpKernel';
import type {
  WarpExecutorRenderResult,
  WarpRasterExecutor,
  WarpRenderRequest,
  WarpRenderResult,
} from '@workbench/canvas-engine/render/warp/warpRasterService';

import { RasterMemoryBudgetController } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import { prepareWarpSource, rasterizeWarp } from '@workbench/canvas-engine/render/warp/warpKernel';
import { createWarpRasterService, WARP_WORKER_IDLE_MS } from '@workbench/canvas-engine/render/warp/warpRasterService';
import {
  createInlineWarpExecutor,
  gridWarpTriangles,
} from '@workbench/canvas-engine/render/warp/warpRasterService.testing';
import { afterEach, describe, expect, it, vi } from 'vitest';

const SOURCE_BYTES = 4 * 4 * 4;

const source = (): WarpSource => ({ height: 4, pixels: new Uint8ClampedArray(SOURCE_BYTES).fill(200), width: 4 });

/** `tag` is the output width, so a started job can be identified; each output is `tag × 1` pixels. */
const request = (
  tag: number,
  priority: WarpRenderRequest['priority'] = 'preview',
  signal?: AbortSignal
): WarpRenderRequest => ({
  filter: 'bilinear',
  height: 1,
  priority,
  signal,
  supersample: 1,
  triangles: gridWarpTriangles(4, 4, 1, 1, (u, v) => [u, v, 1]),
  width: tag,
});

const flush = async () => {
  for (let i = 0; i < 5; i++) {
    await Promise.resolve();
  }
};

const createManualExecutors = () => {
  const executors: { disposed: boolean; unloaded: string[] }[] = [];
  const loads: { key: string; settle: (status: 'ok' | 'error' | 'crash') => void }[] = [];
  const renders: {
    key: string;
    job: WarpRasterJob;
    signal: AbortSignal;
    settle: (status: WarpExecutorRenderResult['status'] | 'crash') => void;
  }[] = [];
  const create = (): WarpRasterExecutor => {
    const state = { disposed: false, unloaded: [] as string[] };
    executors.push(state);
    const rejects = new Set<(error: Error) => void>();
    const pending = <T>(onSettle: (resolve: (value: T) => void, reject: (error: Error) => void) => void) =>
      new Promise<T>((resolve, reject) => {
        rejects.add(reject);
        onSettle(resolve, (error) => {
          rejects.delete(reject);
          reject(error);
        });
      });
    return {
      dispose: () => {
        state.disposed = true;
        for (const reject of rejects) {
          reject(new Error('terminated'));
        }
      },
      load: (key) =>
        pending((resolve, reject) =>
          loads.push({ key, settle: (status) => (status === 'crash' ? reject(new Error('crash')) : resolve(status)) })
        ),
      render: (key, job, signal) =>
        pending((resolve, reject) =>
          renders.push({
            job,
            key,
            settle: (status) =>
              status === 'crash'
                ? reject(new Error('crash'))
                : resolve(
                    status === 'ok' ? { buffer: new ArrayBuffer(job.width * job.height * 4), status } : { status }
                  ),
            signal,
          })
        ),
      unload: (key) => state.unloaded.push(key),
    };
  };
  return { create, executors, loads, renders };
};

const setup = (budgetBytes = 1 << 20) => {
  const budget = new RasterMemoryBudgetController({ budgetBytes });
  const manual = createManualExecutors();
  const service = createWarpRasterService({
    createExecutor: manual.create,
    reserve: (bytes) => budget.reserveOperation(bytes, { purpose: 'layer-operation' }),
  });
  const reserved = () => budget.snapshot().reservedBytes;
  const started = () => manual.renders.map(({ job }) => job.width);
  const load = async (key: string) => {
    const result = service.load(key, source());
    await flush();
    manual.loads.at(-1)!.settle('ok');
    return result;
  };
  const settleRender = async (index: number, status: WarpExecutorRenderResult['status'] | 'crash' = 'ok') => {
    manual.renders[index]!.settle(status);
    await flush();
  };
  return { ...manual, load, reserved, service, settleRender, started };
};

const track = (promise: Promise<WarpRenderResult>) => {
  const state: { result: WarpRenderResult | null } = { result: null };
  void promise.then((result) => {
    state.result = result;
  });
  return state;
};

afterEach(() => {
  vi.useRealTimers();
});

describe('createWarpRasterService', () => {
  it('renders a loaded source with the kernel and accounts source and output bytes until the caller drops them', async () => {
    const budget = new RasterMemoryBudgetController({ budgetBytes: 1 << 20 });
    const service = createWarpRasterService({
      createExecutor: createInlineWarpExecutor,
      reserve: (bytes) => budget.reserveOperation(bytes, { purpose: 'layer-operation' }),
    });
    const pixels = new Uint8ClampedArray(12 * 9 * 4).map((_, i) => (i * 53) % 256);
    const job: WarpRasterJob = {
      filter: 'bicubic',
      height: 30,
      supersample: 2,
      triangles: gridWarpTriangles(12, 9, 3, 2, (u, v) => [3 + 2 * u + v / 3, 2 + 2.5 * v, 1 + u / 40]),
      width: 34,
    };
    const expected = rasterizeWarp(prepareWarpSource({ height: 9, pixels: pixels.slice(), width: 12 }), job);

    expect(await service.load('layer', { height: 9, pixels, width: 12 })).toBe('ok');
    expect(budget.snapshot().reservedBytes).toBe(12 * 9 * 4);
    const pending = service.render('layer', { ...job, priority: 'bake' });
    expect(budget.snapshot().reservedBytes).toBe(12 * 9 * 4 + 34 * 30 * 4);
    const result = await pending;

    expect(result.status === 'ok' && result.pixels).toEqual(expected);
    expect(budget.snapshot().reservedBytes).toBe(12 * 9 * 4 + 34 * 30 * 4);
    if (result.status === 'ok') {
      result.lease.release();
    }
    expect(budget.snapshot().reservedBytes).toBe(12 * 9 * 4);
    service.unload('layer');
    expect(budget.snapshot().reservedBytes).toBe(0);
  });

  it('runs one render at a time, bakes first, and lets a newer preview take over its key’s queued one', async () => {
    const { load, renders, service, settleRender, started } = setup();
    await load('a');
    await load('b');
    const first = service.render('a', request(1));
    const replaced = track(service.render('a', request(2)));
    const otherKey = service.render('b', request(3));
    const bake = service.render('a', request(4, 'bake'));
    const replacement = service.render('a', request(5));
    await flush();

    expect(replaced.result).toEqual({ status: 'superseded' });
    expect(started()).toEqual([1]);
    expect(renders[0]!.signal.aborted).toBe(false);
    for (let i = 0; i < 4; i++) {
      await settleRender(i);
    }

    expect(started()).toEqual([1, 4, 5, 3]);
    for (const result of await Promise.all([first, otherKey, bake, replacement])) {
      expect(result.status).toBe('ok');
    }
  });

  it('drops an aborted queued render and answers an aborted running one at once, holding its slot until it stops', async () => {
    const { load, reserved, renders, service, settleRender, started } = setup();
    await load('a');
    const running = new AbortController();
    const queued = new AbortController();
    const first = service.render('a', request(1, 'bake', running.signal));
    const dropped = service.render('a', request(2, 'bake', queued.signal));
    const next = service.render('a', request(3, 'bake'));
    await flush();

    queued.abort();
    running.abort();
    expect(await dropped).toEqual({ status: 'aborted' });
    expect(await first).toEqual({ status: 'aborted' });
    expect(renders[0]!.signal.aborted).toBe(true);
    expect(started()).toEqual([1]);
    expect(reserved()).toBe(SOURCE_BYTES + 4);

    await settleRender(0, 'aborted');
    expect(started()).toEqual([1, 3]);
    await settleRender(1);
    const result = await next;
    expect(result.status === 'ok' && result.pixels.byteLength).toBe(12);
    expect(reserved()).toBe(SOURCE_BYTES + 12);
  });

  it('answers already-aborted and disposed requests without reserving', async () => {
    const { load, reserved, service } = setup();
    await load('a');
    const signal = AbortSignal.abort();

    expect(await service.load('b', source(), { signal })).toBe('aborted');
    expect(await service.render('a', request(1, 'bake', signal))).toEqual({ status: 'aborted' });
    expect(reserved()).toBe(SOURCE_BYTES);
    service.dispose();
    expect(await service.load('a', source())).toBe('aborted');
    expect(await service.render('a', request(1))).toEqual({ status: 'aborted' });
    expect(reserved()).toBe(0);
  });

  it('forgets every source when the executor crashes and starts a fresh one on the next load', async () => {
    const { executors, load, reserved, service, settleRender } = setup();
    await load('a');
    await load('b');
    const running = service.render('a', request(1));
    const queued = service.render('b', request(2, 'bake'));
    await flush();

    await settleRender(0, 'crash');
    expect(await running).toEqual({ status: 'error' });
    expect(await queued).toEqual({ status: 'missing' });
    expect(reserved()).toBe(0);
    expect(executors.map(({ disposed }) => disposed)).toEqual([true]);
    expect(await service.render('a', request(3))).toEqual({ status: 'missing' });

    expect(await load('a')).toBe('ok');
    expect(executors.map(({ disposed }) => disposed)).toEqual([true, false]);
  });

  it('holds one reservation per resident source through replacement, unload and dispose', async () => {
    const { executors, loads, load, reserved, service } = setup();
    expect(await load('a')).toBe('ok');
    expect(await load('a')).toBe('ok');
    expect(reserved()).toBe(SOURCE_BYTES);

    const replaced = service.load('a', source());
    service.unload('a');
    expect(await replaced).toBe('aborted');
    expect(executors[0]!.unloaded).toEqual(['a']);
    expect(reserved()).toBe(0);

    const pending = service.load('b', source());
    await flush();
    loads.at(-1)!.settle('error');
    expect(await pending).toBe('error');
    expect(reserved()).toBe(0);

    await load('c');
    const disposedLoad = service.load('d', source());
    service.dispose();
    expect(await disposedLoad).toBe('aborted');
    expect(reserved()).toBe(0);
    expect(executors.map(({ disposed }) => disposed)).toEqual([true]);
  });

  it('refuses sizes past the kernel caps and reservations past the budget without changing anything', async () => {
    const { load, reserved, service, settleRender, started } = setup(SOURCE_BYTES + 8);
    await load('a');
    const wide = { height: 1, pixels: new Uint8ClampedArray(20_000 * 4), width: 20_000 };

    expect(await service.load('b', wide)).toBe('too-large');
    expect(await service.render('a', { ...request(1), height: 20_000, width: 20_000 })).toEqual({
      status: 'too-large',
    });
    expect(await service.load('a', source())).toBe('over-budget');
    expect(await service.render('a', request(3))).toEqual({ status: 'over-budget' });
    expect(reserved()).toBe(SOURCE_BYTES);

    const fits = service.render('a', request(2));
    await flush();
    await settleRender(0);
    expect((await fits).status).toBe('ok');
    expect(started()).toEqual([2]);
  });

  it('takes over handed-in reservations, giving back a refused call’s at once', async () => {
    const { load, loads, reserved, service, settleRender } = setup();
    await load('a');
    const refusedSource = service.reserve(SOURCE_BYTES)!;
    const refusedOutput = service.reserve(4)!;
    expect(await service.load('b', source(), { reservation: refusedSource, signal: AbortSignal.abort() })).toBe(
      'aborted'
    );
    expect(await service.render('missing', { ...request(1), reservation: refusedOutput })).toEqual({
      status: 'missing',
    });
    expect(reserved()).toBe(SOURCE_BYTES);

    const loaded = service.load('b', source(), { reservation: service.reserve(SOURCE_BYTES)! });
    await flush();
    loads.at(-1)!.settle('ok');
    expect(await loaded).toBe('ok');
    const rendered = service.render('b', { ...request(1, 'bake'), reservation: service.reserve(4)! });
    await flush();
    expect(reserved()).toBe(2 * SOURCE_BYTES + 4);
    await settleRender(0);
    const result = await rendered;
    expect(result.status).toBe('ok');
    if (result.status === 'ok') {
      result.lease.release();
    }
    service.unload('b');
    expect(reserved()).toBe(SOURCE_BYTES);
  });

  it('terminates the idle executor only once no source is loaded', async () => {
    vi.useFakeTimers();
    const { executors, load, service, settleRender } = setup();
    await load('a');
    const render = service.render('a', request(1));
    await flush();
    await settleRender(0);
    await render;

    await vi.advanceTimersByTimeAsync(WARP_WORKER_IDLE_MS * 2);
    expect(executors.map(({ disposed }) => disposed)).toEqual([false]);
    service.unload('a');
    await vi.advanceTimersByTimeAsync(WARP_WORKER_IDLE_MS - 1);
    expect(executors.map(({ disposed }) => disposed)).toEqual([false]);
    await vi.advanceTimersByTimeAsync(1);
    expect(executors.map(({ disposed }) => disposed)).toEqual([true]);
  });

  it('rejects source pixels that do not span exactly one whole buffer', () => {
    const { service } = setup();

    expect(() =>
      service.load('a', {
        height: 4,
        pixels: new Uint8ClampedArray(SOURCE_BYTES * 2).subarray(0, SOURCE_BYTES),
        width: 4,
      })
    ).toThrow(RangeError);
    expect(() => service.load('a', { height: 4, pixels: new Uint8ClampedArray(SOURCE_BYTES + 4), width: 4 })).toThrow(
      RangeError
    );
  });
});
