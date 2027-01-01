import type { CanvasDocumentContractV3, CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { Rect } from '@workbench/canvas-engine/types';

import { RasterMemoryBudgetController } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import { stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { identity } from '@workbench/canvas-engine/math/mat2d';
import { compositeDocument } from '@workbench/canvas-engine/render/compositor';
import { createDerivedSurfaceCache } from '@workbench/canvas-engine/render/derivedSurfaceCache';
import { createLayerCacheStore } from '@workbench/canvas-engine/render/layerCache';
import { createDomRasterBackend } from '@workbench/canvas-engine/render/raster';
import { createWarpRasterService } from '@workbench/canvas-engine/render/warp/warpRasterService';
import { createInlineWarpExecutor } from '@workbench/canvas-engine/render/warp/warpRasterService.testing';
import { createWarp } from '@workbench/canvas-engine/transform/warp/warpMap';
import { expect, it } from 'vitest';

import { createWarpPreviewController } from './warpPreview';

const SIZE = 40;

const layer: CanvasLayerContract = {
  blendMode: 'normal',
  id: 'a',
  isEnabled: true,
  isLocked: false,
  name: 'a',
  opacity: 1,
  source: { image: { height: SIZE, imageName: 'a', width: SIZE }, type: 'image' },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'raster',
};

const doc: CanvasDocumentContractV3 = {
  background: 'transparent',
  bbox: { height: 64, width: 64, x: 0, y: 0 },
  height: 64,
  selectedLayerId: 'a',
  stacks: stacksFrom([layer]),
  version: 3,
  width: 64,
};

// Perspective: the top edge shrinks to its middle half, the bottom edge stays.
const warp: LayerWarp = {
  ...createWarp({ height: SIZE, width: SIZE, x: 0, y: 0 }),
  quad: [
    { x: 10, y: 0 },
    { x: 30, y: 0 },
    { x: SIZE, y: SIZE },
    { x: 0, y: SIZE },
  ],
};

/** Composites the session layer previewed under `shownWarp` from a red cache filling `cacheRect`. */
const composite = async (cacheRect: Rect, shownWarp: LayerWarp) => {
  const backend = createDomRasterBackend();
  const caches = createLayerCacheStore(backend);
  const entry = caches.getOrCreateRect('a', cacheRect);
  entry.surface.ctx.fillStyle = '#ff0000';
  entry.surface.ctx.fillRect(0, 0, cacheRect.width, cacheRect.height);
  caches.publishPixels('a');
  const memory = new RasterMemoryBudgetController();
  const service = createWarpRasterService({
    createExecutor: createInlineWarpExecutor,
    reserve: (bytes) => memory.reserveOperation(bytes, { purpose: 'warp' }),
  });
  let landed!: () => void;
  const rendered = new Promise<void>((resolve) => {
    landed = resolve;
  });
  const controller = createWarpPreviewController({
    backend,
    derivedSurfaces: createDerivedSurfaceCache(),
    displayedVersion: () => undefined,
    getDisplay: () => ({ adjusted: null, adjustmentsKey: '', kind: 'raster' }),
    getSession: () => ({ layerId: 'a' }),
    getWarp: () => shownWarp,
    invalidate: () => landed(),
    isGestureActive: () => false,
    layerCache: caches,
    memory,
    service,
  });
  const frame = { layerToScreen: identity(), screenRect: { height: 64, width: 64, x: 0, y: 0 } };
  try {
    controller.get(frame);
    await rendered;
    const shown = controller.get(frame)!;
    const target = backend.createSurface(64, 64);
    compositeDocument(target, doc, caches, identity(), {
      backend,
      layerPreviews: new Map([[shown.layerId, shown.preview]]),
    });
    return (x: number, y: number) => target.ctx.getImageData(x, y, 1, 1).data[3];
  } finally {
    controller.dispose();
    service.dispose();
  }
};

it('composites the session layer warped by its perspective quad', async () => {
  const alphaAt = await composite({ height: SIZE, width: SIZE, x: 0, y: 0 }, warp);
  expect(alphaAt(20, 20)).toBe(255);
  expect(alphaAt(20, 2)).toBe(255);
  expect(alphaAt(3, 3)).toBe(0);
  expect(alphaAt(36, 3)).toBe(0);
  expect(alphaAt(20, 50)).toBe(0);
});

it('leaves the domain transparent where the cache has no pixels', async () => {
  const domain = { height: SIZE, width: SIZE, x: 0, y: 0 };
  const stretched: LayerWarp = {
    ...createWarp(domain),
    quad: [
      { x: 0, y: 0 },
      { x: 60, y: 0 },
      { x: 60, y: SIZE },
      { x: 0, y: SIZE },
    ],
  };
  // Content at x 10..30 lands at 15..45 once the domain is half as wide again.
  const alphaAt = await composite({ height: 20, width: 20, x: 10, y: 10 }, stretched);
  expect(alphaAt(30, 20)).toBe(255);
  expect(alphaAt(5, 20)).toBe(0);
  expect(alphaAt(52, 20)).toBe(0);
  expect(alphaAt(30, 35)).toBe(0);
});
