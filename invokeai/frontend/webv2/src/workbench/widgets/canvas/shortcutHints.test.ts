import type { CanvasEngine, CanvasInteractionState } from '@workbench/canvas-engine/api';

import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { createShortcutHintSources } from '@workbench/hotkeys/hintSources';
import { describe, expect, it, vi } from 'vitest';

import { createCanvasShortcutHintSource, getCanvasShortcutHints } from './shortcutHints';

vi.mock('@workbench/canvas-operations/api', () => ({
  getCanvasOperations: () => ({
    getOperationState: () => ({ status: 'idle' }),
    getSamSessionState: () => null,
    subscribeOperation: () => () => {},
    subscribeSamSession: () => () => {},
  }),
}));

const state = {
  activeTool: 'brush' as const,
  canUndo: false,
  hasSelection: false,
  hasTransform: false,
  lassoShape: 'freehand',
  operation: null,
  samVisual: false,
  shapeKind: 'rect',
  transformMode: null,
  canWarp: false,
};
const hintLabels = (input: Parameters<typeof getCanvasShortcutHints>[0]) =>
  getCanvasShortcutHints(input).hints.map((hint) => ('commandId' in hint ? hint.commandId : hint.labelKey));

describe('Canvas gesture guidance', () => {
  it('teaches the active View gestures without the temporary-tool Pan duplicate', () => {
    expect(getCanvasShortcutHints({ ...state, activeTool: 'view' }).hints).toEqual([
      { labelKey: 'workbench.shortcuts.actions.pan', parts: [], pointerKey: 'workbench.shortcuts.pointer.drag' },
      { labelKey: 'workbench.shortcuts.actions.zoom', parts: [], pointerKey: 'workbench.shortcuts.pointer.scroll' },
    ]);
  });

  it('keeps one registered source through tool changes, caches equal inputs and releases all notifications', () => {
    const stores = createEngineStores('brush');
    const engine = {
      interaction: {
        get: (key: keyof CanvasInteractionState) => stores[key].get(),
        subscribe: (key: keyof CanvasInteractionState, listener: () => void) => stores[key].subscribe(listener),
      },
    } as unknown as CanvasEngine;
    const source = createCanvasShortcutHintSource(engine, 'one', 'canvas');
    const sources = createShortcutHintSources();
    const release = sources.register(source);
    let notifications = 0;
    const unsubscribe = sources.subscribe(() => notifications++);
    const brush = source.getSnapshot();
    expect(source.getSnapshot()).toBe(brush);
    stores.lassoOptions.set({ shape: 'freehand', mode: 'add' });
    expect(source.getSnapshot()).toBe(brush);
    stores.activeTool.set('view');
    expect(sources.get('one', 'canvas')).toBe(source);
    expect(source.getSnapshot().titleKey).toBe('widgets.canvas.tools.view');
    expect(source.getSnapshot().hints).toHaveLength(2);
    const toView = notifications;
    expect(toView).toBeGreaterThan(0);
    stores.activeTool.set('brush');
    expect(source.getSnapshot().titleKey).toBe('widgets.canvas.tools.brush');
    release();
    expect(sources.get('one', 'canvas')).toBeNull();
    const afterRelease = notifications;
    stores.activeTool.set('view');
    expect(notifications).toBe(afterRelease);
    unsubscribe();
  });
  it('teaches the Shape modifiers each kind honors', () => {
    const shape = { ...state, activeTool: 'shape' as const };
    const center = 'workbench.shortcuts.actions.drawFromCenter';
    const cutOut = 'workbench.shortcuts.actions.cutOutShape';
    expect(hintLabels({ ...shape, shapeKind: 'ellipse' })).toEqual(expect.arrayContaining([center, cutOut]));
    for (const shapeKind of ['polygon', 'freehand']) {
      const labels = hintLabels({ ...shape, shapeKind });
      expect(labels).toContain(cutOut);
      expect(labels).not.toContain(center);
      expect(labels).not.toContain('workbench.shortcuts.actions.constrain');
    }
  });

  it('removes painting/session instructions during prompt-mode object selection and Filter', () => {
    expect(hintLabels({ ...state, operation: 'select-object', samVisual: false })).toEqual([
      'workbench.shortcuts.actions.pan',
      'workbench.shortcuts.actions.zoom',
    ]);
    expect(hintLabels({ ...state, operation: 'filter', hasSelection: true, canUndo: true })).not.toContain(
      'canvas.undo'
    );
  });

  it('prioritizes active transform completion and teaches marquee modifier timing without sampling', () => {
    expect(hintLabels({ ...state, activeTool: 'transform', hasTransform: true }).slice(0, 2)).toEqual([
      'workbench.shortcuts.actions.apply',
      'workbench.shortcuts.actions.cancel',
    ]);
    expect(hintLabels({ ...state, activeTool: 'transform', hasTransform: false })).not.toContain(
      'workbench.shortcuts.actions.apply'
    );
    const marquee = hintLabels({ ...state, activeTool: 'marquee' });
    expect(marquee).toContain('workbench.shortcuts.actions.addBeforeDrag');
    expect(marquee).toContain('workbench.shortcuts.actions.constrainDuringDrag');
    expect(marquee).not.toContain('workbench.shortcuts.actions.sample');
  });

  it('teaches each transform mode its own drags, and the Mod shortcuts only where the layer can warp', () => {
    const transform = { ...state, activeTool: 'transform' as const, hasTransform: true };
    const distortCorner = 'workbench.shortcuts.actions.distortCorner';
    expect(hintLabels({ ...transform, canWarp: true, transformMode: 'free' })).toContain(distortCorner);
    expect(hintLabels({ ...transform, canWarp: false, transformMode: 'free' })).not.toContain(distortCorner);
    const warp = hintLabels({ ...transform, canWarp: true, transformMode: 'warp' });
    expect(warp.slice(0, 2)).toEqual(['workbench.shortcuts.actions.apply', 'workbench.shortcuts.actions.cancel']);
    expect(warp).toContain('workbench.shortcuts.actions.splitWarp');
    expect(warp).not.toContain('workbench.shortcuts.actions.scaleCenter');
    expect(hintLabels({ ...transform, canWarp: true, transformMode: 'perspective' })).toContain(
      'workbench.shortcuts.actions.slideSide'
    );
  });

  it('replaces freehand instructions for polygons and restores selection/history commands only when available', () => {
    const polygon = hintLabels({
      ...state,
      activeTool: 'lasso',
      lassoShape: 'polygon',
      canUndo: true,
      hasSelection: true,
    });
    expect(polygon.slice(0, 3)).toEqual([
      'workbench.shortcuts.actions.placePoint',
      'workbench.shortcuts.actions.closePolygon',
      'workbench.shortcuts.actions.cancel',
    ]);
    expect(polygon).toContain('canvas.deselect');
    expect(polygon).toContain('canvas.undo');
    const sam = hintLabels({ ...state, operation: 'select-object', samVisual: true, canUndo: true });
    expect(sam).toContain('workbench.shortcuts.actions.samOppositePoint');
    expect(sam).not.toContain('canvas.undo');
    expect(sam).not.toContain('workbench.shortcuts.actions.apply');
  });

  it('teaches the brush line, the frame and move gestures, and the C hold and tap', () => {
    const brush = hintLabels(state);
    expect(brush).toContain('workbench.shortcuts.actions.straightLine');
    const bbox = hintLabels({ ...state, activeTool: 'bbox' });
    expect(bbox.slice(0, 2)).toEqual([
      'workbench.shortcuts.actions.moveFrame',
      'workbench.shortcuts.actions.resizeFrame',
    ]);
    expect(bbox).toContain('workbench.shortcuts.actions.ignoreGrid');
    expect(bbox).toContain('workbench.shortcuts.actions.frameKey');
    const moveHints = hintLabels({ ...state, activeTool: 'move' });
    expect(moveHints[0]).toBe('workbench.shortcuts.actions.moveLayer');
    expect(moveHints).toContain('canvas.nudgeRight');
    expect([...bbox, ...moveHints]).not.toContain('workbench.shortcuts.actions.sample');
  });
});
