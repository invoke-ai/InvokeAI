import { createVectorLayer } from '@workbench/canvas-engine/document/vectorLayerFactories';
import { anchorsToBezierPoints } from '@workbench/canvas-engine/math/bezierPath';
import { identity } from '@workbench/canvas-engine/math/mat2d';
import { expect, it } from 'vitest';

import type { OverlayState } from './overlayRenderer';

import { createDomRasterBackend } from './raster';
import { createVectorStrokePreviewRenderer } from './vectorStrokePreview';

it('rasterizes a marked taper and replaces its pixels when the live path moves', () => {
  const backend = createDomRasterBackend();
  const overlay = backend.createSurface(120, 100);
  const renderer = createVectorStrokePreviewRenderer(backend);
  const layer = {
    ...createVectorLayer({ id: 'preview', name: 'Preview' }),
    strokeWidth: 20,
    strokeOpacity: 50,
    traceTaperMode: 'marked' as const,
    traceTaper: 100,
  };
  const pathAt = (y: number) => {
    const points = anchorsToBezierPoints([
      { x: 10, y },
      { x: 110, y },
    ]);
    points[0]!.taperMarked = true;
    return { id: 'path', name: null, points, isClosed: false };
  };
  const screen: OverlayState = {
    view: identity(),
    dpr: 1,
    bbox: { x: 0, y: 0, width: 120, height: 100 },
    viewportSize: { width: 120, height: 100 },
  };
  const otherLayer = { ...layer, id: 'other', strokeColor: '#ff0000', strokeOpacity: 100 };
  const render = (paths?: ReturnType<typeof pathAt>[], includeOther = false) => {
    overlay.ctx.clearRect(0, 0, 120, 100);
    renderer.draw(overlay.ctx, {
      ...screen,
      vectorStrokePreviews: [
        ...(paths ? [{ layer, paths, matrix: identity() }] : []),
        ...(includeOther ? [{ layer: otherLayer, paths: [pathAt(25)], matrix: identity() }] : []),
      ],
    });
  };
  const alpha = (x: number, y: number) => overlay.ctx.getImageData(x, y, 1, 1).data[3];
  render();
  expect(alpha(95, 25)).toBe(0);
  render([pathAt(25)]);
  expect(alpha(95, 30)).toBe(128);
  expect(alpha(25, 30)).toBe(0);
  render([pathAt(70)]);
  expect(alpha(95, 30)).toBe(0);
  expect(alpha(95, 75)).toBe(128);
  render([pathAt(70)], true);
  expect(alpha(95, 75)).toBe(128);
  expect(alpha(95, 30)).toBe(255);
  render(undefined, true);
  expect(alpha(95, 75)).toBe(0);
  expect(alpha(95, 30)).toBe(255);
  render();
  expect(alpha(95, 75)).toBe(0);
});
