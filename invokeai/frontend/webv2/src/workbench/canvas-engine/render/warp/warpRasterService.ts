// SPDX-License-Identifier: Apache-2.0
/**
 * Runs warp rasterization in one module worker that keeps each session's source resident under a caller key. Production
 * code imports only this module from the warp renderer; the shared warp limits are its only runtime imports.
 */

import type {
  RasterMemoryLease,
  RasterMemoryReservationResult,
} from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import type { WarpRasterJob, WarpSource } from '@workbench/canvas-engine/render/warp/warpKernel';

import {
  isWarpSizeWithinLimits,
  MAX_WARP_OUTPUT_PIXELS,
  MAX_WARP_SOURCE_PIXELS,
} from '@workbench/canvas-engine/transform/warp/warpLimits';

export type WarpLoadResult = 'ok' | 'aborted' | 'too-large' | 'over-budget' | 'error';

export interface WarpLoadOptions {
  readonly signal?: AbortSignal;
  /** Bytes for the source admitted through {@link WarpRasterService.reserve}; a call that does not throw takes it over. */
  readonly reservation?: RasterMemoryLease;
}

export interface WarpRenderRequest extends WarpRasterJob {
  /** `bake` jobs run before every queued `preview`; a newer preview for a key replaces its queued one. */
  readonly priority: 'preview' | 'bake';
  readonly signal?: AbortSignal;
  /** Bytes for the output admitted through {@link WarpRasterService.reserve}; a call that does not throw takes it over. */
  readonly reservation?: RasterMemoryLease;
}

export type WarpRenderResult =
  /** `lease` keeps the output's reservation, now the caller's: release it once the pixels are dropped or copied. */
  | { readonly status: 'ok'; readonly pixels: Uint8ClampedArray; readonly lease: RasterMemoryLease }
  | { readonly status: 'superseded' | 'aborted' | 'missing' | 'too-large' | 'over-budget' | 'error' };

export interface WarpRasterService {
  /**
   * Reserves what a later `load` or `render` would, so a caller can admit it before preparing that call's input; null
   * when it does not fit.
   */
  reserve(bytes: number): RasterMemoryLease | null;
  /**
   * Keeps `source` resident under `key`, replacing that key's previous source once the new one is accepted.
   * `source.pixels` must span exactly one whole `ArrayBuffer` of `width * height * 4` bytes (a `RangeError` otherwise);
   * an accepted load transfers it, so callers must not use it afterwards.
   */
  load(key: string, source: WarpSource, options?: WarpLoadOptions): Promise<WarpLoadResult>;
  /** `missing` when the key has no source, including one lost to a worker crash: the caller reloads. */
  render(key: string, request: WarpRenderRequest): Promise<WarpRenderResult>;
  unload(key: string): void;
  /** Aborts everything, releases every reservation and terminates the worker; idempotent. */
  dispose(): void;
}

export interface WarpRasterServiceOptions {
  /** Reserves raster memory; the caller binds the reservation purpose. */
  readonly reserve: (bytes: number) => RasterMemoryReservationResult;
  readonly createExecutor?: () => WarpRasterExecutor;
}

export type WarpExecutorRenderResult =
  | { readonly status: 'ok'; readonly buffer: ArrayBuffer }
  | { readonly status: 'aborted' | 'missing' | 'error' };

/**
 * The worker seam. Promises reject only when the executor broke (crash, undeliverable reply); the service then drops
 * it, forgets every source and creates a fresh one on demand. `dispose` rejects everything pending.
 */
export interface WarpRasterExecutor {
  /** Transfers `source.pixels.buffer`; `error` when it could not be sent or prepared. */
  load(key: string, source: WarpSource): Promise<'ok' | 'error'>;
  /** Aborting `signal` stops the render between bands, which then resolves `aborted`. */
  render(key: string, job: WarpRasterJob, signal: AbortSignal): Promise<WarpExecutorRenderResult>;
  unload(key: string): void;
  dispose(): void;
}

export type WarpWorkerRequest =
  | {
      readonly type: 'load';
      readonly id: number;
      readonly key: string;
      readonly width: number;
      readonly height: number;
      readonly buffer: ArrayBuffer;
    }
  | { readonly type: 'unload'; readonly key: string }
  | { readonly type: 'render'; readonly id: number; readonly key: string; readonly job: WarpRasterJob }
  | { readonly type: 'cancel'; readonly id: number };

export interface WarpWorkerResponse {
  readonly id: number;
  readonly status: 'ok' | 'aborted' | 'missing' | 'error';
  /** The rendered pixels of an `ok` render. */
  readonly buffer?: ArrayBuffer;
  readonly message?: string;
}

/** An idle worker holds its module and heap; recreating one costs a module load, so keep it through short pauses. */
export const WARP_WORKER_IDLE_MS = 30_000;

export const createWarpWorkerExecutor = (): WarpRasterExecutor => {
  const worker = new Worker(new URL('./warpRaster.worker.ts', import.meta.url), { type: 'module' });
  const pending = new Map<number, { settle: (response: WarpWorkerResponse) => void; reject: (error: Error) => void }>();
  let nextId = 0;

  const rejectPending = (error: Error) => {
    const settlers = [...pending.values()];
    pending.clear();
    for (const { reject } of settlers) {
      reject(error);
    }
  };

  worker.addEventListener('message', (event: MessageEvent<WarpWorkerResponse>) => {
    const settler = pending.get(event.data.id);
    pending.delete(event.data.id);
    settler?.settle(event.data);
  });
  worker.addEventListener('error', (event) => {
    rejectPending(new Error(event.message || 'Warp raster worker failed.'));
  });
  worker.addEventListener('messageerror', () => {
    rejectPending(new Error('Warp raster worker reply could not be deserialized.'));
  });

  const send = (request: WarpWorkerRequest, transfer: Transferable[] = []): boolean => {
    try {
      worker.postMessage(request, transfer);
      return true;
    } catch {
      // The message never left (e.g. a detached buffer cannot be transferred); the worker is still healthy.
      return false;
    }
  };

  return {
    dispose: () => {
      worker.terminate();
      rejectPending(new Error('Warp raster worker was terminated.'));
    },
    load: (key, { height, pixels, width }) =>
      new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { reject, settle: ({ status }) => resolve(status === 'ok' ? 'ok' : 'error') });
        const { buffer } = pixels;
        if (!send({ buffer: buffer as ArrayBuffer, height, id, key, type: 'load', width }, [buffer])) {
          pending.delete(id);
          resolve('error');
        }
      }),
    render: (key, job, signal) =>
      new Promise((resolve, reject) => {
        const id = nextId++;
        const onAbort = () => send({ id, type: 'cancel' });
        pending.set(id, {
          reject: (error) => {
            signal.removeEventListener('abort', onAbort);
            reject(error);
          },
          settle: ({ buffer, status }) => {
            signal.removeEventListener('abort', onAbort);
            resolve(status === 'ok' && buffer ? { buffer, status } : { status: status === 'ok' ? 'error' : status });
          },
        });
        if (!send({ id, job, key, type: 'render' })) {
          pending.delete(id);
          resolve({ status: 'error' });
          return;
        }
        signal.addEventListener('abort', onAbort, { once: true });
      }),
    unload: (key) => {
      send({ key, type: 'unload' });
    },
  };
};

interface Source {
  readonly lease: RasterMemoryLease;
  /** Answers the caller's `load` while the executor is still preparing this source. */
  settleLoad: ((result: WarpLoadResult) => void) | null;
}

interface Render {
  readonly key: string;
  readonly request: WarpRenderRequest;
  readonly resolve: (result: WarpRenderResult) => void;
  readonly detach: () => void;
  /** Set while the executor runs it. */
  controller: AbortController | null;
  /** The output's reservation: handed in, or taken when the render starts. */
  lease: RasterMemoryLease | null;
  answered: boolean;
}

const ABORTED: WarpRenderResult = { status: 'aborted' };
const SUPERSEDED: WarpRenderResult = { status: 'superseded' };
const MISSING: WarpRenderResult = { status: 'missing' };
const TOO_LARGE: WarpRenderResult = { status: 'too-large' };
const OVER_BUDGET: WarpRenderResult = { status: 'over-budget' };
const ERROR: WarpRenderResult = { status: 'error' };

const assertPositiveSize = (width: number, height: number) => {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
    throw new RangeError('Warp raster sizes must be positive integers.');
  }
};

/**
 * One render runs at a time, `bake` before `preview`, FIFO otherwise. Each loaded source holds a reservation for its
 * pixels until it is unloaded, replaced, lost or disposed; each render holds one for its output from when it starts (or
 * is requested, when handed in) until the executor returns, so an aborted running render keeps it, and the run slot,
 * until the worker stops. An `ok` render hands its reservation to the caller with the pixels.
 */
export const createWarpRasterService = ({
  createExecutor = createWarpWorkerExecutor,
  reserve,
}: WarpRasterServiceOptions): WarpRasterService => {
  const sources = new Map<string, Source>();
  const bakes: Render[] = [];
  const previews: Render[] = [];
  let running: Render | null = null;
  let executor: WarpRasterExecutor | null = null;
  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  const releaseLease = (job: Render) => {
    job.lease?.release();
    job.lease = null;
  };

  /** A job that is not running gives its reservation back with its answer. */
  const answer = (job: Render, result: WarpRenderResult) => {
    if (!job.answered) {
      job.answered = true;
      job.detach();
      job.resolve(result);
    }
    if (job !== running) {
      releaseLease(job);
    }
  };

  const dequeue = (job: Render): boolean => {
    const queue = job.request.priority === 'bake' ? bakes : previews;
    const index = queue.indexOf(job);
    if (index < 0) {
      return false;
    }
    queue.splice(index, 1);
    return true;
  };

  const answerQueued = (result: WarpRenderResult, key?: string) => {
    for (const queue of [bakes, previews]) {
      for (const job of queue.filter((queued) => key === undefined || queued.key === key)) {
        queue.splice(queue.indexOf(job), 1);
        answer(job, result);
      }
    }
  };

  const forget = (key: string, source: Source, loadResult: WarpLoadResult) => {
    sources.delete(key);
    source.lease.release();
    source.settleLoad?.(loadResult);
    source.settleLoad = null;
  };

  const clearIdle = () => {
    if (idleTimer) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  };

  const dropExecutor = () => {
    const current = executor;
    executor = null;
    current?.dispose();
  };

  const idleCheck = () => {
    if (disposed || !executor || idleTimer || running || bakes.length || previews.length || sources.size) {
      return;
    }
    idleTimer = setTimeout(() => {
      idleTimer = null;
      dropExecutor();
    }, WARP_WORKER_IDLE_MS);
  };

  const acquireExecutor = (): WarpRasterExecutor | null => {
    try {
      executor ??= createExecutor();
      return executor;
    } catch {
      return null;
    }
  };

  /** Every source lived in the broken executor's heap, so all of them are gone. */
  const onExecutorBroken = (broken: WarpRasterExecutor) => {
    if (executor !== broken) {
      return;
    }
    executor = null;
    broken.dispose();
    for (const [key, source] of sources) {
      forget(key, source, 'error');
    }
    answerQueued(MISSING);
  };

  const execute = async (job: Render, current: WarpRasterExecutor) => {
    const { filter, height, supersample, triangles, width } = job.request;
    const controller = new AbortController();
    job.controller = controller;
    try {
      const result = await current.render(
        job.key,
        { filter, height, supersample, triangles, width },
        controller.signal
      );
      if (result.status === 'ok' && !job.answered && job.lease) {
        const { lease } = job;
        job.lease = null;
        answer(job, { lease, pixels: new Uint8ClampedArray(result.buffer), status: 'ok' });
      } else {
        answer(job, result.status === 'aborted' ? ABORTED : result.status === 'missing' ? MISSING : ERROR);
      }
    } catch {
      answer(job, ERROR);
      onExecutorBroken(current);
    } finally {
      releaseLease(job);
      if (running === job) {
        running = null;
        pump();
      }
    }
  };

  const pump = () => {
    for (;;) {
      if (disposed || running) {
        return;
      }
      const next = bakes.shift() ?? previews.shift();
      if (!next) {
        idleCheck();
        return;
      }
      if (!next.lease) {
        const { height, width } = next.request;
        const reservation = reserve(width * height * 4);
        if (reservation.status !== 'ok') {
          answer(next, OVER_BUDGET);
          continue;
        }
        next.lease = reservation.lease;
      }
      const current = acquireExecutor();
      if (!current) {
        answer(next, ERROR);
        continue;
      }
      clearIdle();
      running = next;
      void execute(next, current);
    }
  };

  const load = (key: string, source: WarpSource, options: WarpLoadOptions = {}): Promise<WarpLoadResult> => {
    const { reservation: handed, signal } = options;
    const refuse = (result: WarpLoadResult): Promise<WarpLoadResult> => {
      handed?.release();
      return Promise.resolve(result);
    };
    const { height, pixels, width } = source;
    assertPositiveSize(width, height);
    const { buffer } = pixels;
    // Transfer moves the whole buffer: a partial view would detach memory its caller still uses.
    if (
      !(buffer instanceof ArrayBuffer) ||
      pixels.length !== width * height * 4 ||
      pixels.byteLength !== buffer.byteLength
    ) {
      throw new RangeError('Warp source pixels must be width * height RGBA8 bytes owning an ArrayBuffer.');
    }
    if (disposed || signal?.aborted) {
      return refuse('aborted');
    }
    if (!isWarpSizeWithinLimits(width, height, MAX_WARP_SOURCE_PIXELS)) {
      return refuse('too-large');
    }
    // Mip levels (a third of the source), band scratch (at most 16 MB) and triangle setup (at most 34 MB), one job at a
    // time, live in the worker's heap, bounded by the kernel's and the tessellation's caps, and are not counted here.
    let lease = handed;
    if (!lease) {
      const reservation = reserve(width * height * 4);
      if (reservation.status !== 'ok') {
        return Promise.resolve('over-budget');
      }
      lease = reservation.lease;
    }
    const current = acquireExecutor();
    if (!current) {
      lease.release();
      return Promise.resolve('error');
    }
    clearIdle();
    const previous = sources.get(key);
    if (previous) {
      forget(key, previous, 'aborted');
    }

    return new Promise<WarpLoadResult>((resolve) => {
      const onAbort = () => {
        if (sources.get(key) === entry && entry.settleLoad) {
          forget(key, entry, 'aborted');
          answerQueued(MISSING, key);
          current.unload(key);
          idleCheck();
        }
      };
      const entry: Source = {
        lease,
        settleLoad: (result) => {
          signal?.removeEventListener('abort', onAbort);
          resolve(result);
        },
      };
      sources.set(key, entry);
      signal?.addEventListener('abort', onAbort, { once: true });
      current.load(key, source).then(
        (status) => {
          if (sources.get(key) !== entry) {
            return;
          }
          if (status === 'ok') {
            entry.settleLoad?.('ok');
            entry.settleLoad = null;
            return;
          }
          forget(key, entry, 'error');
          answerQueued(MISSING, key);
          idleCheck();
        },
        () => onExecutorBroken(current)
      );
    });
  };

  const render = (key: string, request: WarpRenderRequest): Promise<WarpRenderResult> => {
    const { height, reservation, signal, width } = request;
    const refuse = (result: WarpRenderResult): Promise<WarpRenderResult> => {
      reservation?.release();
      return Promise.resolve(result);
    };
    assertPositiveSize(width, height);
    if (disposed || signal?.aborted) {
      return refuse(ABORTED);
    }
    if (!isWarpSizeWithinLimits(width, height, MAX_WARP_OUTPUT_PIXELS)) {
      return refuse(TOO_LARGE);
    }
    if (!sources.has(key)) {
      return refuse(MISSING);
    }

    return new Promise<WarpRenderResult>((resolve) => {
      const onAbort = () => {
        if (dequeue(job)) {
          answer(job, ABORTED);
        } else if (running === job) {
          answer(job, ABORTED);
          job.controller?.abort();
        }
      };
      const job: Render = {
        answered: false,
        controller: null,
        detach: () => signal?.removeEventListener('abort', onAbort),
        key,
        lease: reservation ?? null,
        request,
        resolve,
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      if (request.priority === 'bake') {
        bakes.push(job);
      } else {
        const index = previews.findIndex((queued) => queued.key === key);
        if (index < 0) {
          previews.push(job);
        } else {
          // Take over the replaced job's place so a key that keeps changing is not pushed behind other keys.
          const replaced = previews[index]!;
          previews[index] = job;
          answer(replaced, SUPERSEDED);
        }
      }
      pump();
    });
  };

  return {
    dispose: () => {
      if (disposed) {
        return;
      }
      disposed = true;
      answerQueued(ABORTED);
      if (running) {
        answer(running, ABORTED);
        releaseLease(running);
      }
      for (const [key, source] of sources) {
        forget(key, source, 'aborted');
      }
      clearIdle();
      dropExecutor();
    },
    load,
    render,
    reserve: (bytes) => {
      if (disposed) {
        return null;
      }
      const reservation = reserve(bytes);
      return reservation.status === 'ok' ? reservation.lease : null;
    },
    unload: (key) => {
      const source = sources.get(key);
      if (!source) {
        return;
      }
      forget(key, source, 'aborted');
      answerQueued(MISSING, key);
      executor?.unload(key);
      idleCheck();
    },
  };
};
