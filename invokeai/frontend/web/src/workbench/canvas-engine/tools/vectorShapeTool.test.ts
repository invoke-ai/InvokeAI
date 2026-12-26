import type { PointerInput } from '@workbench/canvas-engine/types';

import { documentFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createTestInsertionAnchorCapture } from '@workbench/canvas-engine/document/insertionAnchors.testStub';
import { createVectorLayer } from '@workbench/canvas-engine/document/vectorLayerFactories';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { createViewport } from '@workbench/canvas-engine/viewport';
import { describe, expect, it, vi } from 'vitest';

import type { ToolContext } from './tool';

import { createVectorShapeTool } from './vectorShapeTool';

const pointer = (x: number, y: number, timeStamp = 0): PointerInput => ({
  buttons: 1,
  documentPoint: { x, y },
  screenPoint: { x, y },
  pressure: 0.5,
  pointerType: 'mouse',
  timeStamp,
  modifiers: { alt: false, ctrl: false, meta: false, shift: false },
});
const harness = () => {
  const layer = createVectorLayer({ id: 'v', name: 'Vector' }),
    doc = documentFrom([layer], layer.id);
  const stores = createEngineStores();
  stores.shapeOptions.set({ ...stores.shapeOptions.get(), target: 'selected', kind: 'rect' });
  let nextId = 0;
  const commit = vi.fn<ToolContext['commitStructural']>(() => ({ status: 'committed' }));
  const ctx = {
    getDocument: () => doc,
    stores,
    viewport: createViewport(),
    commitStructural: commit,
    createLayerId: () => `path-${++nextId}`,
    captureInsertionAnchor: createTestInsertionAnchorCapture('p'),
    scheduleFrame: (task: () => void) => {
      task();
      return () => {};
    },
    invalidate: vi.fn(),
    updateCursor: vi.fn(),
    reportEditRefusal: vi.fn(),
  } as unknown as ToolContext;
  return { tool: createVectorShapeTool(), ctx, commit, stores };
};
describe('vector Shapes draft safety', () => {
  it('keeps a refused shape visible, reports the reason and retries it with Enter', () => {
    const h = harness();
    h.commit.mockReturnValueOnce({ status: 'over-budget' });
    h.tool.onPointerDown!(h.ctx, pointer(10, 10));
    h.tool.onPointerMove!(h.ctx, pointer(100, 50), [pointer(100, 50)]);
    h.tool.onPointerUp!(h.ctx, pointer(100, 50));
    expect(h.tool.hasSession()).toBe(true);
    expect(h.stores.vectorShapePreview.get()?.points).toHaveLength(4);
    expect(h.ctx.reportEditRefusal).toHaveBeenCalledWith('over-budget');
    h.tool.onKeyCommand!(h.ctx, 'apply');
    expect(h.commit).toHaveBeenCalledTimes(2);
    expect(h.tool.hasSession()).toBe(false);
  });
  it('pans a polygon draft once per movement even when the viewport refreshes hover synchronously', () => {
    const { ctx, stores, tool } = harness();
    stores.shapeOptions.set({ ...stores.shapeOptions.get(), kind: 'polygon' });
    tool.onPointerDown!(ctx, pointer(20, 20));
    tool.onPointerUp!(ctx, { ...pointer(20, 20), buttons: 0 });

    const screenPoint = { x: 32, y: 13 };
    const move = () => {
      const input = {
        ...pointer(screenPoint.x, screenPoint.y),
        buttons: 0,
        documentPoint: ctx.viewport.screenToDocument(screenPoint),
      };
      tool.onPointerMove!(ctx, input, [input]);
    };
    let notifications = 0;
    ctx.viewport.subscribe(() => {
      expect(++notifications).toBe(1);
      move();
    });

    expect(tool.onModifierKey!(ctx, 'Space', true)).toBe(true);
    expect(ctx.viewport.getState().pan).toEqual({ x: 0, y: 0 });
    move();
    expect(ctx.viewport.getState().pan).toEqual({ x: 12, y: -7 });
    move();
    tool.onModifierKey!(ctx, 'Space', false);
    expect(notifications).toBe(1);
    expect(stores.vectorShapePreview.get()?.points[0]?.anchor).toEqual({ x: 20, y: 20 });
  });

  it('continues a polyline between presses until Enter and drops canceled geometry without commits', () => {
    const h = harness();
    h.stores.shapeOptions.set({ ...h.stores.shapeOptions.get(), kind: 'polygon' });
    for (const [x, y, time] of [
      [0, 0, 0],
      [100, 0, 1000],
      [100, 100, 2000],
    ]) {
      h.tool.onPointerDown!(h.ctx, pointer(x!, y!, time));
      h.tool.onPointerUp!(h.ctx, pointer(x!, y!, time));
      expect(h.tool.hasSession()).toBe(true);
    }
    expect(h.commit).not.toHaveBeenCalled();
    h.tool.onKeyCommand!(h.ctx, 'apply');
    const mutation = h.commit.mock.calls[0]![1];
    expect(mutation.type).toBe('updateCanvasLayerConfig');
    if (mutation.type !== 'updateCanvasLayerConfig' || mutation.config.layerType !== 'vector') {
      throw new Error('Expected vector');
    }
    expect(mutation.config.paths?.[0]).toMatchObject({ isClosed: false });
    expect(mutation.config.paths?.[0]?.points).toHaveLength(3);
    h.tool.onPointerDown!(h.ctx, pointer(20, 20, 3000));
    h.tool.onPointerCancel!(h.ctx);
    expect(h.tool.hasSession()).toBe(false);
    expect(h.commit).toHaveBeenCalledTimes(1);
  });
});
