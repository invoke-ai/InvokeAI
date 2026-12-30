import { createDomRasterBackend } from '@workbench/canvas-engine/render/raster';
import { createSelectionState } from '@workbench/canvas-engine/selection/selectionState';
import { expect, it } from 'vitest';

it('replaceMask keeps exact partial coverage, isolated from later edits to the source surface', () => {
  const backend = createDomRasterBackend();
  const selection = createSelectionState({
    backend,
    createPath2D: (d) => new Path2D(d),
    getDocumentSize: () => ({ height: 100, width: 100 }),
    onChange: () => undefined,
    reserveRaster: () => ({ release: () => undefined }),
  });
  const source = backend.createSurface(2, 2);
  const pixels = source.ctx.createImageData(2, 2);
  [0, 64, 255, 0].forEach((alpha, index) => {
    pixels.data.set([255, 255, 255, alpha], index * 4);
  });
  source.ctx.putImageData(pixels, 0, 0);

  selection.replaceMask({ rect: { height: 2, width: 2, x: 7, y: -3 }, surface: source });
  source.ctx.clearRect(0, 0, 2, 2);

  const mask = selection.mask()!;
  expect(mask.rect).toEqual({ height: 2, width: 2, x: 7, y: -3 });
  const alpha = [...mask.surface.ctx.getImageData(0, 0, 2, 2).data].filter((_, index) => index % 4 === 3);
  expect(alpha).toEqual([0, 64, 255, 0]);
});

it('applyMask adds and subtracts placed coverage, growing the mask to take an added surface', () => {
  const backend = createDomRasterBackend();
  const selection = createSelectionState({
    backend,
    createPath2D: (d) => new Path2D(d),
    getDocumentSize: () => ({ height: 100, width: 100 }),
    onChange: () => undefined,
    reserveRaster: () => ({ release: () => undefined }),
  });
  const opaque = (width: number, height: number) => {
    const surface = backend.createSurface(width, height);
    surface.ctx.fillRect(0, 0, width, height);
    return surface;
  };
  const alphaAt = (x: number, y: number) => {
    const { rect, surface } = selection.mask()!;
    return surface.ctx.getImageData(x - rect.x, y - rect.y, 1, 1).data[3];
  };

  expect(selection.applyMask({ rect: { height: 2, width: 2, x: 0, y: 0 }, surface: opaque(2, 2) }, 'subtract')).toBe(
    'no-selection'
  );
  expect(
    selection.applyMask({ rect: { height: 2, width: 2, x: 0, y: 0 }, surface: backend.createSurface(2, 2) }, 'replace')
  ).toBe('empty');
  expect(selection.hasSelection()).toBe(false);
  selection.applyMask({ rect: { height: 2, width: 2, x: 0, y: 0 }, surface: opaque(2, 2) }, 'add');
  selection.applyMask({ rect: { height: 2, width: 2, x: 4, y: 4 }, surface: opaque(2, 2) }, 'add');
  expect(selection.bounds()).toEqual({ height: 6, width: 6, x: 0, y: 0 });
  expect([alphaAt(1, 1), alphaAt(5, 5), alphaAt(3, 3)]).toEqual([255, 255, 0]);

  selection.applyMask({ rect: { height: 1, width: 1, x: 1, y: 1 }, surface: opaque(1, 1) }, 'subtract');
  expect([alphaAt(0, 0), alphaAt(1, 1), alphaAt(5, 5)]).toEqual([255, 0, 255]);
});
