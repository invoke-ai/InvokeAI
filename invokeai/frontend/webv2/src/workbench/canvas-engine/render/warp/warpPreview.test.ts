import type { CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { StubRasterSurface } from '@workbench/canvas-engine/render/raster.testStub';
import type { WarpRasterExecutor, WarpRenderRequest } from '@workbench/canvas-engine/render/warp/warpRasterService';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { Rect } from '@workbench/canvas-engine/types';

import { RasterMemoryBudgetController } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import { identity } from '@workbench/canvas-engine/math/mat2d';
import { createDerivedSurfaceCache } from '@workbench/canvas-engine/render/derivedSurfaceCache';
import { createLayerCacheStore } from '@workbench/canvas-engine/render/layerCache';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { createWarpRasterService } from '@workbench/canvas-engine/render/warp/warpRasterService';
import { createInlineWarpExecutor } from '@workbench/canvas-engine/render/warp/warpRasterService.testing';
import { createWarp } from '@workbench/canvas-engine/transform/warp/warpMap';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { createWarpPreviewController, WARP_PREVIEW_DRAFT_PIXELS } from './warpPreview';

const layer = { id: 'a', type: 'raster' } as unknown as CanvasLayerContract;

/** The top edge pulled in by a tenth on each side: a perspective trapezoid inside the domain. */
const trapezoid = (domain: Rect): LayerWarp => {
  const inset = domain.width / 10;
  const { height, width, x, y } = domain;
  return {
    ...createWarp(domain),
    quad: [
      { x: x + inset, y },
      { x: x + width - inset, y },
      { x: x + width, y: y + height },
      { x, y: y + height },
    ],
  };
};

const isDraft = (request: { width: number; height: number }) =>
  request.width * request.height <= WARP_PREVIEW_DRAFT_PIXELS;

const settle = async () => {
  for (let i = 0; i < 4; i++) {
    await new Promise((resolve) => {
      setTimeout(resolve, 0);
    });
  }
};

const disposers: (() => void)[] = [];
afterEach(() => {
  for (const dispose of disposers.splice(0)) {
    dispose();
  }
});

const setup = (domain: Rect, budgetBytes = 1024 * 1024 * 1024) => {
  const backend = createTestStubRasterBackend();
  const memory = new RasterMemoryBudgetController({ budgetBytes });
  let held: Promise<void> | null = null;
  let open = () => {};
  const inline = createInlineWarpExecutor();
  const state = {
    failFull: false,
    gesture: false,
    session: { layerId: 'a' } as { layerId: string; processing?: boolean } | null,
    warp: trapezoid(domain) as LayerWarp | null,
  };
  const executor: WarpRasterExecutor = {
    ...inline,
    render: async (key, job, signal) => {
      await held;
      return state.failFull && !isDraft(job) ? { status: 'error' } : inline.render(key, job, signal);
    },
  };
  const service = createWarpRasterService({
    createExecutor: () => executor,
    reserve: (bytes) => memory.reserveOperation(bytes, { purpose: 'warp' }),
  });
  const renders: WarpRenderRequest[] = [];
  const loads = vi.fn();
  const layers = createLayerCacheStore(backend);
  layers.getOrCreateRect('a', domain);
  layers.publishPixels('a');
  const invalidate = vi.fn();
  const controller = createWarpPreviewController({
    backend,
    derivedSurfaces: createDerivedSurfaceCache(),
    displayedVersion: () => undefined,
    getAdjustedSurface: () => null,
    getLayer: (layerId) => (layerId === 'a' ? layer : null),
    getSession: () => state.session,
    getWarp: () => state.warp,
    invalidate,
    isGestureActive: () => state.gesture,
    layerCache: layers,
    memory,
    service: {
      load: (key, source, options) => {
        loads(key);
        return service.load(key, source, options);
      },
      render: (key, request) => {
        renders.push(request);
        return service.render(key, request);
      },
      reserve: (bytes) => service.reserve(bytes),
      unload: (key) => service.unload(key),
    },
  });
  disposers.push(
    () => controller.dispose(),
    () => service.dispose()
  );
  const frame = { layerToScreen: identity(), screenRect: { height: 600, width: 800, x: 0, y: 0 } };
  return {
    controller,
    frame,
    get: () => controller.get(frame),
    hold: () => {
      held = new Promise((resolve) => {
        open = () => {
          held = null;
          resolve();
        };
      });
    },
    invalidate,
    layers,
    loads,
    memory,
    open: () => open(),
    renders,
    service,
    state,
  };
};

const SMALL: Rect = { height: 100, width: 200, x: 0, y: 0 };
// Exactly the warped bounds at one preview pixel per layer-local unit.
const SMALL_PREVIEW = { height: 100, rect: { height: 100, width: 200, x: 0, y: 0 }, width: 200 };

describe('warp preview', () => {
  it('holds nothing without a session or for an identity warp', async () => {
    const h = setup(SMALL);
    h.state.session = null;
    expect(h.get()).toBeNull();
    h.state.session = { layerId: 'a' };
    h.state.warp = createWarp(SMALL);
    expect(h.get()).toBeNull();
    await settle();
    expect(h.loads).not.toHaveBeenCalled();
    expect(h.memory.snapshot().detachedBytes).toBe(0);
  });

  it('shows the warped layer once rendered, loading its source once per change', async () => {
    const h = setup(SMALL);
    expect(h.get()).toBeNull();
    h.get();
    await settle();
    expect(h.loads).toHaveBeenCalledTimes(1);
    expect(h.invalidate).toHaveBeenCalledWith('a', SMALL_PREVIEW.rect);
    const shown = h.get()!;
    expect(shown.layerId).toBe('a');
    expect(shown.preview).toMatchObject({ displayed: true, rect: SMALL_PREVIEW.rect });
    expect(shown.preview.surface).toMatchObject({ height: SMALL_PREVIEW.height, width: SMALL_PREVIEW.width });

    h.layers.publishPixels('a');
    h.get();
    await settle();
    expect(h.loads).toHaveBeenCalledTimes(2);
    expect(h.get()!.preview.version).toBeGreaterThan(shown.preview.version!);
  });

  it('renders drafts while a gesture runs and full quality once it ends', async () => {
    const domain = { height: 600, width: 1000, x: 0, y: 0 };
    const h = setup(domain);
    h.state.gesture = true;
    h.get();
    await settle();
    const draft = h.renders.at(-1)!;
    expect(isDraft(draft)).toBe(true);

    h.state.gesture = false;
    h.controller.gestureEnded();
    await settle();
    expect(h.renders.at(-1)).toMatchObject({ height: 600, width: 1000 });
    expect(h.get()!.preview.surface).toMatchObject({ height: 600, width: 1000 });
  });

  it('renders each new warp as a draft first, then full quality on the next frame', async () => {
    const domain = { height: 600, width: 1000, x: 0, y: 0 };
    const h = setup(domain);
    h.get();
    await settle();
    expect(isDraft(h.renders.at(-1)!)).toBe(true);

    h.get();
    await settle();
    expect(h.renders.at(-1)).toMatchObject({ height: 600, width: 1000 });
    expect(h.get()!.preview.surface).toMatchObject({ height: 600, width: 1000 });

    h.state.warp = trapezoid({ ...domain, width: 990 });
    h.get();
    await settle();
    expect(isDraft(h.renders.at(-1)!)).toBe(true);
  });

  it('falls back to the committed pixels without retrying when the full render fails', async () => {
    const h = setup({ height: 600, width: 1000, x: 0, y: 0 });
    h.state.failFull = true;
    for (let frame = 0; frame < 4; frame++) {
      h.get();
      await settle();
    }
    expect(h.renders.map(isDraft)).toEqual([true, false]);
    expect(h.get()).toBeNull();
  });

  it('drops a result that lands after the session ended', async () => {
    const h = setup(SMALL);
    h.hold();
    h.get();
    await settle();
    expect(h.renders).toHaveLength(1);
    h.state.session = null;
    h.open();
    await settle();
    expect(h.invalidate).not.toHaveBeenCalled();
    expect(h.memory.snapshot().detachedBytes).toBe(0);
  });

  it('reloads a source the worker lost', async () => {
    const h = setup(SMALL);
    h.get();
    await settle();
    const before = h.get()!.preview.version!;
    h.service.unload('preview');
    h.state.warp = trapezoid({ ...SMALL, width: 190 });
    h.get();
    await settle();
    expect(h.loads).toHaveBeenCalledTimes(2);
    expect(h.get()!.preview.version).toBeGreaterThan(before);
  });

  it('releases the worker source and the preview bytes', async () => {
    const h = setup(SMALL);
    h.get();
    await settle();
    expect(h.memory.snapshot().detachedBytes).toBe(SMALL_PREVIEW.width * SMALL_PREVIEW.height * 4);

    h.controller.release();
    expect(h.memory.snapshot().detachedBytes).toBe(0);
    expect(h.memory.snapshot().reservedBytes).toBe(0);
    const probe = await h.service.render('preview', { ...h.renders[0]!, signal: undefined });
    expect(probe.status).toBe('missing');
  });

  it('admits the source before reading it, so a load past the budget reads nothing', async () => {
    const h = setup(SMALL, SMALL.width * SMALL.height * 4 - 1);
    h.get();
    await settle();

    expect(h.get()).toBeNull();
    expect(h.loads).not.toHaveBeenCalled();
    const surface = h.layers.peek('a')!.surface as StubRasterSurface;
    expect(surface.callLog.some(({ op }) => op === 'getImageData')).toBe(false);
  });

  it('keeps showing the last preview without its worker source while the session processes, reloading after', async () => {
    const h = setup(SMALL);
    h.get();
    await settle();
    const shown = h.get()!;

    h.state.session = { layerId: 'a', processing: true };
    h.controller.releaseSource();
    expect(h.memory.snapshot().reservedBytes).toBe(0);
    expect(h.get()!.preview).toBe(shown.preview);
    await settle();
    expect(h.loads).toHaveBeenCalledTimes(1);

    h.state.session = { layerId: 'a' };
    h.get();
    await settle();
    expect(h.loads).toHaveBeenCalledTimes(2);
    expect(h.get()!.preview).toBe(shown.preview);
    expect(h.renders).toHaveLength(1);
  });

  it('clips warped bounds over the full budget to the padded viewport footprint', async () => {
    const h = setup({ height: 2100, width: 2100, x: 0, y: 0 });
    h.get();
    await settle();
    h.get();
    await settle();
    // The 800×600 screen padded by a quarter on each side, clipped by the warped bounds at x = y = 0.
    expect(h.renders.at(-1)).toMatchObject({ height: 750, width: 1000 });
    expect(h.get()!.preview.rect).toEqual({ height: 750, width: 1000, x: 0, y: 0 });
  });
});
