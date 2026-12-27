import type { StubRasterSurface } from '@workbench/canvas-engine/render/raster.testStub';

import { layerPointToDocument } from '@workbench/canvas-engine/api';
import { createLayerCacheStore } from '@workbench/canvas-engine/render/layerCache';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { rasterizeGradientSource } from '@workbench/canvas-engine/render/rasterizers/gradientRasterizer';
import { describe, expect, it } from 'vitest';

import { gradientDialFrame } from './gradientAngle';

const turn = (degrees: number) => ((degrees % 360) + 360) % 360;

describe('gradientDialFrame', () => {
  it.each([
    ['untransformed', { rotation: 0, scaleX: 1, scaleY: 1 }],
    ['rotated', { rotation: 0.7, scaleX: 1, scaleY: 1 }],
    ['flipped', { rotation: -0.3, scaleX: -2, scaleY: 2 }],
    ['stretched', { rotation: 0.4, scaleX: 3, scaleY: -1 }],
  ])('points the needle from the first stop to the last as an %s layer draws them', async (_name, linear) => {
    const backend = createTestStubRasterBackend();
    const deps = {
      backend,
      documentSize: { height: 200, width: 300 },
      resolver: () => Promise.resolve(new Blob()),
      store: createLayerCacheStore(backend),
    };
    const frame = gradientDialFrame(linear);
    for (const angle of [-200, 0, 30, 90, 215, 400]) {
      const { surface } = await rasterizeGradientSource(
        { angle, kind: 'linear', stops: [{ color: '#000000', offset: 0 }], type: 'gradient' },
        deps
      );
      const [x0, y0, x1, y1] = (surface as StubRasterSurface).callLog.find(
        (call) => call.op === 'createLinearGradient'
      )!.args as [number, number, number, number];
      const from = layerPointToDocument({ ...linear, x: 5, y: 9 }, { x: x0, y: y0 });
      const to = layerPointToDocument({ ...linear, x: 5, y: 9 }, { x: x1, y: y1 });
      const needle = (frame.toNeedle(angle) * Math.PI) / 180;
      const length = Math.hypot(to.x - from.x, to.y - from.y);
      expect((to.x - from.x) / length).toBeCloseTo(Math.sin(needle));
      expect((to.y - from.y) / length).toBeCloseTo(-Math.cos(needle));
      expect(turn(frame.toValue(frame.toNeedle(angle)))).toBeCloseTo(turn(angle));
    }
  });
});
