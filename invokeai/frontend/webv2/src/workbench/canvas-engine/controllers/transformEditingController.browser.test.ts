import type { CanvasRasterLayerContractV2 } from '@workbench/canvas-engine/contracts';
import type { TransformSession, TransformWarpEdit } from '@workbench/canvas-engine/engineStores';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { Rect } from '@workbench/canvas-engine/types';

import { RasterMemoryBudgetController } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import { documentFrom, layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { getDocumentLayer } from '@workbench/canvas-engine/document/documentIndex';
import { TRANSFORM_WARP_EDIT_AT_REST } from '@workbench/canvas-engine/engineStores';
import { fromTRS } from '@workbench/canvas-engine/math/mat2d';
import { createAdjustedSurfaceCache } from '@workbench/canvas-engine/render/adjustedSurfaceCache';
import { createDomRasterBackend, type RasterSurface } from '@workbench/canvas-engine/render/raster';
import { createSpatialAdjustmentService } from '@workbench/canvas-engine/render/spatial/spatialAdjustmentService';
import { createWarpRasterService } from '@workbench/canvas-engine/render/warp/warpRasterService';
import { describe, expect, it, vi } from 'vitest';

import { createLayerOperationHarness } from './layerOperationHarness.testing';
import { TransformEditingController } from './transformEditingController';

const NOISE = {
  amount: 0.3,
  distribution: 'gaussian',
  grain: 'color',
  id: 'grain',
  isEnabled: true,
  response: 'flat',
  seed: 13,
  size: 1,
  type: 'noise',
} as const;
const COLOR = { brightness: 0.1, contrast: 0.2, id: 'bc', isEnabled: true, type: 'brightness-contrast' } as const;
const TRANSFORM = { rotation: Math.PI / 9, scaleX: 0.6, scaleY: 1.3, x: 11, y: 5 };
const RECT = { x: -3, y: 4, width: 32, height: 24 };

describe('Transform adjustment bakes', () => {
  it.each([
    ['noise', true],
    ['noise', false],
    ['spatial', true],
    ['spatial', false],
  ] as const)(
    'bakes settled %s pixels before dropping the stack (smoothing %s), with raw undo',
    async (kind, smoothing) => {
      const backend = createDomRasterBackend();
      const memory = new RasterMemoryBudgetController({ budgetBytes: 64 * 1024 * 1024 });
      const service = createSpatialAdjustmentService({
        reserve: (bytes) => memory.reserveOperation(bytes, { purpose: 'spatial-adjustment' }),
      });
      const layer = {
        ...layerContract('layer'),
        adjustments:
          kind === 'noise'
            ? [NOISE, COLOR]
            : [
                { amount: 120, id: 'clarity', isEnabled: true, size: 6, type: 'clarity' },
                COLOR,
                { amount: 80, id: 'dehaze', isEnabled: true, type: 'dehaze' },
              ],
        source: {
          type: 'paint',
          bitmap: { imageName: 'source.png', width: RECT.width, height: RECT.height },
          offset: { x: RECT.x, y: RECT.y },
        },
      } as CanvasRasterLayerContractV2;
      const h = createLayerOperationHarness(documentFrom([layer], layer.id), { backend });
      let session: TransformSession | null = null;
      const source = backend.createSurface(RECT.width, RECT.height);
      const raw = source.ctx.createImageData(RECT.width, RECT.height);
      for (let y = 0; y < RECT.height; y++) {
        for (let x = 0; x < RECT.width; x++) {
          const offset = (y * RECT.width + x) * 4;
          raw.data.set([(x * 41 + y * 13) % 256, (x * 19 + y * 43) % 256, (x * 7 + y * 29) % 256, 255], offset);
        }
      }
      source.ctx.putImageData(raw, 0, 0);
      const entry = h.layers.publishRasterized(layer.id, RECT, source);
      const display = createAdjustedSurfaceCache(backend, undefined, {
        spatial: { run: (request) => service.run(request) },
      });
      const refusal = vi.fn();
      try {
        await vi.waitFor(
          () => {
            display.get(layer.id, entry, layer.adjustments);
            expect(display.peek(layer.id, entry, layer.adjustments)).not.toBeNull();
          },
          { timeout: 10_000, interval: 20 }
        );
        const adjusted = display.peek(layer.id, entry, layer.adjustments)!;
        expect([...adjusted.ctx.getImageData(0, 0, RECT.width, RECT.height).data]).not.toEqual([...raw.data]);
        const expectedTransformed = (rect: Rect, ratio: number) => {
          const target = backend.createSurface(rect.width * ratio, rect.height * ratio);
          const matrix = fromTRS(
            { x: TRANSFORM.x, y: TRANSFORM.y },
            TRANSFORM.rotation,
            TRANSFORM.scaleX,
            TRANSFORM.scaleY
          );
          target.ctx.setTransform(
            matrix.a * ratio,
            matrix.b * ratio,
            matrix.c * ratio,
            matrix.d * ratio,
            (matrix.e - rect.x) * ratio,
            (matrix.f - rect.y) * ratio
          );
          target.ctx.drawImage(adjusted.canvas, RECT.x, RECT.y);
          return target;
        };
        let expectedPixels: ImageData | null = null;
        const resample = vi.fn((surface: RasterSurface, rect: { width: number; height: number }) => {
          const worldRect = {
            ...rect,
            x: Math.floor(11 - 3 * Math.cos(Math.PI / 9) * 0.6 - 28 * Math.sin(Math.PI / 9) * 1.3),
            y: Math.floor(5 - 3 * Math.sin(Math.PI / 9) * 0.6 + 4 * Math.cos(Math.PI / 9) * 1.3),
          };
          const reference = expectedTransformed(worldRect, 2);
          expect([...surface.ctx.getImageData(0, 0, surface.width, surface.height).data]).toEqual([
            ...reference.ctx.getImageData(0, 0, reference.width, reference.height).data,
          ]);
          const output = backend.createSurface(rect.width, rect.height);
          output.ctx.drawImage(reference.canvas, 0, 0, rect.width, rect.height);
          expectedPixels = output.ctx.getImageData(0, 0, rect.width, rect.height);
          return Promise.resolve(expectedPixels);
        });
        const controller = new TransformEditingController({
          backend,
          ctx: h.ctx,
          canEdit: () => true,
          commitStructural: vi.fn(),
          enterTool: vi.fn(),
          getCache: (id) => h.layers.get(id) ?? null,
          cacheVersion: (id) => h.layers.version(id),
          getDocument: h.document,
          getOptions: () => ({
            aspectLinked: true,
            fitMode: 'contain',
            referencePoint: 'center',
            resampleMode: 'lanczos',
            smoothing,
            warpGuides: true,
          }),
          getUserToolId: () => 'transform',
          hasFloatingSelection: () => false,
          getFloatingSelection: () => null,
          setFloatingTransform: () => false,
          invalidate: vi.fn(),
          isGestureActive: () => false,
          peekCacheRect: (id) => h.layers.peek(id)?.rect,
          pending: { get: () => null, set: vi.fn() },
          rebaseLineEnd: vi.fn(),
          reportRefusal: refusal,
          resample,
          runSpatial: (request) => service.run(request),
          select: vi.fn(),
          session: {
            get: () => session,
            set: (next) => {
              session = next;
            },
          },
          setOverride: vi.fn(),
          endControlView: vi.fn(),
          forgetLineEnd: vi.fn(),
          readLayerPixels: vi.fn(),
          warp: { get: () => null, set: vi.fn() },
          warpEdit: { get: () => TRANSFORM_WARP_EDIT_AT_REST, set: vi.fn() },
          warpRaster: {} as never,
        });
        controller.begin(layer.id);
        controller.update(TRANSFORM);
        controller.apply();
        await vi.waitFor(() => expect(h.history.canUndo()).toBe(true), { timeout: 10_000, interval: 20 });
        expect(refusal).not.toHaveBeenCalled();
        expect(resample).toHaveBeenCalledTimes(smoothing ? 1 : 0);
        expect(getDocumentLayer(h.document(), layer.id)).not.toHaveProperty('adjustments');
        const baked = h.layers.get(layer.id)!;
        if (!smoothing) {
          expectedPixels = expectedTransformed(baked.rect, 1).ctx.getImageData(
            0,
            0,
            baked.rect.width,
            baked.rect.height
          );
        }
        expect([...baked.surface.ctx.getImageData(0, 0, baked.rect.width, baked.rect.height).data]).toEqual([
          ...expectedPixels!.data,
        ]);
        expect(await h.history.undo()).toEqual({ status: 'applied' });
        expect(getDocumentLayer(h.document(), layer.id)).toEqual(layer);
        expect([...h.layers.get(layer.id)!.surface.ctx.getImageData(0, 0, RECT.width, RECT.height).data]).toEqual([
          ...raw.data,
        ]);
        expect(await h.history.redo()).toEqual({ status: 'applied' });
        expect(getDocumentLayer(h.document(), layer.id)).not.toHaveProperty('adjustments');
        controller.dispose();
      } finally {
        display.dispose();
        service.dispose();
      }
    }
  );
});

describe('Transform warp bake', () => {
  it('lands a perspective warp where the homography maps it, and undo and redo swap the pixels', async () => {
    const SIZE = 16;
    const backend = createDomRasterBackend();
    const memory = new RasterMemoryBudgetController({ budgetBytes: 64 * 1024 * 1024 });
    const service = createWarpRasterService({
      reserve: (bytes) => memory.reserveOperation(bytes, { purpose: 'warp' }),
    });
    const layer = {
      ...layerContract('layer'),
      source: {
        bitmap: { height: SIZE, imageName: 'quadrants.png', width: SIZE },
        offset: { x: 0, y: 0 },
        type: 'paint',
      },
    } as CanvasRasterLayerContractV2;
    const h = createLayerOperationHarness(documentFrom([layer], layer.id), { backend });
    const RED = [255, 0, 0, 255];
    const GREEN = [0, 255, 0, 255];
    const BLUE = [0, 0, 255, 255];
    const WHITE = [255, 255, 255, 255];
    const source = backend.createSurface(SIZE, SIZE);
    const raw = source.ctx.createImageData(SIZE, SIZE);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const left = x < SIZE / 2;
        raw.data.set(y < SIZE / 2 ? (left ? RED : GREEN) : left ? WHITE : BLUE, (y * SIZE + x) * 4);
      }
    }
    source.ctx.putImageData(raw, 0, 0);
    h.layers.publishRasterized(layer.id, { height: SIZE, width: SIZE, x: 0, y: 0 }, source);
    let session: TransformSession | null = null;
    let warp: LayerWarp | null = null;
    let warpEdit: TransformWarpEdit = TRANSFORM_WARP_EDIT_AT_REST;
    const refusal = vi.fn();
    const controller = new TransformEditingController({
      backend,
      canEdit: () => true,
      commitStructural: vi.fn(),
      ctx: h.ctx,
      endControlView: vi.fn(),
      enterTool: vi.fn(),
      forgetLineEnd: vi.fn(),
      getCache: (id) => h.layers.get(id) ?? null,
      cacheVersion: (id) => h.layers.version(id),
      getDocument: h.document,
      getFloatingSelection: () => null,
      getUserToolId: () => 'transform',
      hasFloatingSelection: () => false,
      invalidate: vi.fn(),
      isGestureActive: () => false,
      peekCacheRect: (id) => h.layers.peek(id)?.rect,
      pending: { get: () => null, set: vi.fn() },
      readLayerPixels: (id) => {
        const entry = h.layers.get(id)!;
        const leased = getDocumentLayer(h.document(), id)!;
        const guard = {
          cacheVersion: entry.version,
          documentGeneration: 0,
          layer: leased,
          layerId: id,
          projectId: 'p',
        };
        return Promise.resolve({
          guard,
          rect: { ...entry.rect },
          release: vi.fn(),
          status: 'ok',
          surface: entry.surface,
        });
      },
      rebaseLineEnd: vi.fn(),
      reportRefusal: refusal,
      select: vi.fn(),
      session: { get: () => session, set: (next) => (session = next) },
      setFloatingTransform: () => false,
      setOverride: vi.fn(),
      warp: { get: () => warp, set: (next) => (warp = next) },
      warpEdit: { get: () => warpEdit, set: (next) => (warpEdit = next) },
      warpRaster: service,
    });
    try {
      controller.begin(layer.id, { mode: 'perspective' });
      controller.update({ rotation: 0, scaleX: 1, scaleY: 1, x: 5, y: 3 });
      // A symmetric trapezoid: its sides meet at (16, 32), so the source's middle row lands at y = 32/3, not 8.
      const quad = [
        { x: 0, y: 0 },
        { x: 32, y: 0 },
        { x: 24, y: 16 },
        { x: 8, y: 16 },
      ] as const;
      controller.updateWarp({ ...warp!, quad });
      expect(warp!.quad).toEqual(quad);
      controller.apply();
      await vi.waitFor(() => expect(h.history.canUndo()).toBe(true), { timeout: 10_000, interval: 20 });
      expect(refusal).not.toHaveBeenCalled();
      expect(getDocumentLayer(h.document(), layer.id)?.transform).toEqual({
        rotation: 0,
        scaleX: 1,
        scaleY: 1,
        x: 0,
        y: 0,
      });

      const baked = h.layers.get(layer.id)!;
      const bakedPixels = baked.surface.ctx.getImageData(0, 0, baked.rect.width, baked.rect.height).data;
      // Layer-local probes, offset by the session's translation into document pixels.
      const at = (x: number, y: number) => {
        const offset = ((Math.floor(y + 3) - baked.rect.y) * baked.rect.width + Math.floor(x + 5) - baked.rect.x) * 4;
        return Array.from(bakedPixels.subarray(offset, offset + 4));
      };
      expect(at(12.5, 9.5)).toEqual(RED);
      expect(at(20.5, 5.5)).toEqual(GREEN);
      expect(at(20.5, 14.5)).toEqual(BLUE);
      expect(at(12.5, 14.5)).toEqual(WHITE);
      expect(at(3.5, 14.5)[3]).toBe(0);

      expect(await h.history.undo()).toEqual({ status: 'applied' });
      expect(getDocumentLayer(h.document(), layer.id)).toEqual(layer);
      const restored = h.layers.get(layer.id)!;
      expect(restored.rect).toEqual({ height: SIZE, width: SIZE, x: 0, y: 0 });
      expect([...restored.surface.ctx.getImageData(0, 0, SIZE, SIZE).data]).toEqual([...raw.data]);
      expect(await h.history.redo()).toEqual({ status: 'applied' });
      const redone = h.layers.get(layer.id)!;
      expect([...redone.surface.ctx.getImageData(0, 0, baked.rect.width, baked.rect.height).data]).toEqual([
        ...bakedPixels,
      ]);
    } finally {
      controller.dispose();
      service.dispose();
    }
  });
});
