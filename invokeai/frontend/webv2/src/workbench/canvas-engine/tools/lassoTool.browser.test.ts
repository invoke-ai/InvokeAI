import type { CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { PointerInput } from '@workbench/canvas-engine/types';

import { documentFrom, layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { createLayerCacheStore } from '@workbench/canvas-engine/render/layerCache';
import { createDomRasterBackend } from '@workbench/canvas-engine/render/raster';
import { describe, expect, it, vi } from 'vitest';

import type { ToolContext } from './tool';

import { createLassoTool } from './lassoTool';
import { createRecordingStrokeEdit } from './strokeEdit.testStub';

const pointer = (x: number, y: number, timeStamp = 0, ctrl = false): PointerInput => ({
  buttons: 1,
  documentPoint: { x, y },
  modifiers: { alt: false, ctrl, meta: false, shift: false },
  pointerType: 'mouse',
  pressure: 0.5,
  screenPoint: { x, y },
  timeStamp,
});

const harness = (mask: CanvasLayerContract, prefill = false) => {
  const backend = createDomRasterBackend();
  const layers = createLayerCacheStore(backend);
  if (prefill) {
    const entry = layers.getOrCreateRect(mask.id, { x: 0, y: 0, width: 100, height: 100 });
    entry.stale = false;
    entry.surface.ctx.fillStyle = '#fff';
    entry.surface.ctx.fillRect(0, 0, 100, 100);
  }
  const stores = createEngineStores();
  const strokeEdit = createRecordingStrokeEdit();
  const ctx = {
    backend,
    beginStrokeEdit: () => strokeEdit.edit,
    createPath2D: (d?: string) => new Path2D(d),
    getDocument: () => documentFrom([layerContract('paint', 'raster'), mask], 'paint'),
    invalidate: vi.fn(),
    layers,
    notifyLayerPainted: vi.fn(),
    stores,
    updateCursor: vi.fn(),
    viewport: { documentToScreen: (p: { x: number; y: number }) => p },
  } as unknown as ToolContext;
  const tool = createLassoTool('maskLasso');
  const draw = (shape: 'freehand' | 'polygon', ctrl = false) => {
    stores.lassoOptions.set({ ...stores.lassoOptions.get(), shape });
    if (shape === 'polygon') {
      for (const point of [
        pointer(20, 20, 0),
        pointer(80, 20, 1000),
        pointer(80, 60, 2000),
        pointer(20, 20, 3000, ctrl),
      ]) {
        tool.onPointerDown?.(ctx, point);
        tool.onPointerUp?.(ctx, point);
      }
    } else {
      tool.onPointerDown?.(ctx, pointer(20, 20));
      for (const point of [pointer(80, 20), pointer(80, 60)]) {
        tool.onPointerMove?.(ctx, point, [point]);
      }
      tool.onPointerUp?.(ctx, pointer(80, 60, 0, ctrl));
    }
  };
  const alphaAt = (x: number, y: number) => {
    const entry = layers.get(mask.id);
    if (
      !entry ||
      x < entry.rect.x ||
      y < entry.rect.y ||
      x >= entry.rect.x + entry.rect.width ||
      y >= entry.rect.y + entry.rect.height
    ) {
      return 0;
    }
    return entry.surface.ctx.getImageData(x - entry.rect.x, y - entry.rect.y, 1, 1).data[3];
  };
  return { alphaAt, ctx, draw, strokeEdit, tool };
};

describe('lasso direct inpaint mask pixels', () => {
  it.each(['freehand', 'polygon'] as const)('fills a %s outline', (shape) => {
    const h = harness(layerContract('mask', 'inpaint_mask'));
    h.draw(shape);
    expect(h.alphaAt(72, 40)).toBe(255);
    expect(h.alphaAt(25, 55)).toBe(0);
    expect(h.alphaAt(90, 40)).toBe(0);
    expect(h.strokeEdit.record.commits).toEqual([expect.objectContaining({ layerId: 'mask', tool: 'lasso-mask' })]);
  });

  it.each(['freehand', 'polygon'] as const)('erases only the %s footprint with Ctrl', (shape) => {
    const h = harness(layerContract('mask', 'inpaint_mask'), true);
    h.draw(shape, true);
    expect(h.alphaAt(72, 40)).toBe(0);
    expect(h.alphaAt(25, 55)).toBe(255);
    expect(h.alphaAt(90, 40)).toBe(255);
    expect(h.strokeEdit.record.commits).toEqual([
      expect.objectContaining({ layerId: 'mask', tool: 'lasso-mask-cutout' }),
    ]);
  });

  it('fills a small protrusion made of closely spaced polygon vertices', () => {
    const h = harness(layerContract('mask', 'inpaint_mask'));
    const { lassoOptions } = h.ctx.stores;
    lassoOptions.set({ ...lassoOptions.get(), shape: 'polygon' });
    const points = [
      [10, 10],
      [40, 10],
      [40, 40],
      [39.4, 40.5],
      [38.8, 41],
      [38.2, 41.5],
      [37.6, 42],
      [10, 40],
    ] as const;
    points.forEach(([x, y], index) => {
      const input = pointer(x, y, index * 1000);
      h.tool.onPointerDown?.(h.ctx, input);
      h.tool.onPointerUp?.(h.ctx, input);
    });
    h.tool.onKeyCommand?.(h.ctx, 'apply');
    expect(h.alphaAt(37, 40)).toBe(255);
    expect(h.alphaAt(37, 43)).toBe(0);
  });

  it.each(['replace', 'intersect'] as const)('applies %s only within the pixel selection', (maskMode) => {
    const h = harness(layerContract('mask', 'inpaint_mask'), true);
    h.ctx.layers.peek('mask')!.surface.ctx.clearRect(68, 36, 8, 8);
    const selection = h.ctx.backend.createSurface(70, 70);
    selection.ctx.fillRect(0, 0, 70, 70);
    h.ctx.getSelectionMask = () => ({ rect: { x: 10, y: 10, width: 70, height: 70 }, surface: selection });
    const { lassoOptions } = h.ctx.stores;
    lassoOptions.set({ ...lassoOptions.get(), maskMode });
    h.draw('polygon');
    expect(h.alphaAt(72, 40)).toBe(maskMode === 'replace' ? 255 : 0);
    expect(h.alphaAt(25, 55)).toBe(0);
    expect(h.alphaAt(90, 40)).toBe(255);
    expect(h.strokeEdit.record.commits).toHaveLength(1);
  });

  it('keeps the existing mask when a Replace polygon has no enclosed area', () => {
    const h = harness(layerContract('mask', 'inpaint_mask'), true);
    const { lassoOptions } = h.ctx.stores;
    lassoOptions.set({ ...lassoOptions.get(), maskMode: 'replace', shape: 'polygon' });
    for (const point of [pointer(20, 20, 0), pointer(40, 40, 1000), pointer(60, 60, 2000)]) {
      h.tool.onPointerDown?.(h.ctx, point);
      h.tool.onPointerUp?.(h.ctx, point);
    }
    h.tool.onKeyCommand?.(h.ctx, 'apply');
    expect(h.alphaAt(40, 30)).toBe(255);
    expect(h.strokeEdit.record.commits).toHaveLength(0);
  });

  it('refuses a locked enabled mask without changing pixels or history', () => {
    const h = harness({ ...layerContract('mask', 'inpaint_mask'), isLocked: true }, true);
    const report = vi.fn();
    h.ctx.reportEditRefusal = report;
    h.draw('freehand');
    expect(report).toHaveBeenCalledWith({ layerId: 'mask', layerName: 'mask', status: 'layer-locked' });
    expect(h.strokeEdit.record.commits).toHaveLength(0);
    expect(h.alphaAt(72, 40)).toBe(255);
  });

  it('requests uncached durable pixels and refuses to overwrite them', () => {
    const mask = layerContract('mask', 'inpaint_mask');
    if (mask.type !== 'inpaint_mask') {
      throw new Error('mask fixture');
    }
    const h = harness({ ...mask, mask: { ...mask.mask, bitmap: { imageName: 'saved.png', width: 100, height: 100 } } });
    const request = vi.fn();
    const report = vi.fn();
    h.ctx.requestLayerRasterization = request;
    h.ctx.reportEditRefusal = report;
    h.draw('polygon');
    expect(request).toHaveBeenCalledWith('mask');
    expect(report).toHaveBeenCalledWith({ layerId: 'mask', layerName: 'mask', status: 'layer-loading' });
    expect(h.strokeEdit.record.commits).toHaveLength(0);
    expect(h.alphaAt(72, 40)).toBe(0);
  });

  it('restores existing mask pixels when publication refuses the stroke', () => {
    const h = harness(layerContract('mask', 'inpaint_mask'), true);
    h.ctx.beginStrokeEdit = () => ({ cancel: vi.fn(), commit: () => false, grow: () => true });
    h.draw('freehand', true);
    expect(h.alphaAt(72, 40)).toBe(255);
    expect(h.alphaAt(25, 55)).toBe(255);
  });

  it('maps the outline through the mask transform', () => {
    const mask = layerContract('mask', 'inpaint_mask');
    const h = harness({ ...mask, transform: { rotation: 0, scaleX: 2, scaleY: 2, x: 10, y: 10 } });
    h.draw('freehand');
    // Document 72,40 maps to local 31,15; the lower-left outside point maps to 8,23.
    expect(h.alphaAt(31, 15)).toBe(255);
    expect(h.alphaAt(8, 23)).toBe(0);
  });
});
