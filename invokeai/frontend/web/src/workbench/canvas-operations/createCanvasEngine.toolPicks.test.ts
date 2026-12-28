import type { CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { ToolId } from '@workbench/canvas-engine/types';

import { layerContract, stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { createEmptyCanvasDocument } from '@workbench/canvasMigration';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { createCanvasEngine } from './createCanvasEngine';
import { getCanvasOperations } from './operationAccess';

describe('canvas tool picks', () => {
  let engine: ReturnType<typeof createCanvasEngine>;
  const setup = (layers: CanvasLayerContract[] = []) => {
    const store = createWorkbenchStore();
    const projectId = store.getState().activeProjectId;
    store.commands.canvas.apply(projectId, {
      document: { ...createEmptyCanvasDocument(), stacks: stacksFrom(layers) },
      type: 'replaceCanvasDocument',
    });
    engine = createCanvasEngine({
      backend: createTestStubRasterBackend(),
      ensureProjectOnServer: () => Promise.resolve(),
      imageResolver: () => Promise.resolve(new Blob()),
      mutationPort: createCanvasProjectMutationPort(store, projectId),
      projectId,
      reportError: () => undefined,
    });
    const operations = getCanvasOperations(engine);
    const picks: string[] = [];
    operations.subscribePickedTool(() => picks.push(operations.getPickedTool()));
    const select = (id: string) => store.commands.canvas.apply(projectId, { id, type: 'setCanvasSelectedLayer' });
    return { operations, picks, select };
  };

  /** `setup` on an attached surface the pointer is over, driven by real key events. */
  const setupWithKeys = () => {
    vi.useFakeTimers();
    const listeners: [string, (event: object) => void][] = [];
    const listen = (type: string, listener: (event: object) => void) => listeners.push([type, listener]);
    const fire = (type: string, event: object) =>
      listeners.forEach(([name, listener]) => name === type && listener({ preventDefault: () => {}, type, ...event }));
    const key = (type: string, pressed: string) => fire(type, { code: pressed, key: pressed, target: null });
    vi.stubGlobal('addEventListener', listen);
    vi.stubGlobal('removeEventListener', () => {});
    const harness = setup();
    const { ctx } = createTestStubRasterBackend().createSurface(100, 100);
    const canvas = () =>
      ({
        addEventListener: listen,
        getBoundingClientRect: () => ({ height: 100, left: 0, top: 0, width: 100 }),
        getContext: () => ctx,
        height: 100,
        removeEventListener: () => {},
        width: 100,
      }) as unknown as HTMLCanvasElement;
    engine.surface.attach(canvas(), canvas());
    fire('pointerenter', {});
    return { ...harness, key };
  };

  afterEach(() => {
    engine.lifecycle.dispose();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('follows real tool choices, not temporary holds, their release, or an eyedropper sample', () => {
    const { picks } = setup();

    engine.tools.setTool('brush');
    engine.tools.setTool('view', { temporary: true });
    engine.tools.setTool('brush', { temporary: true });
    void engine.tools.requestColorSample();
    engine.tools.handleEscapePriority({ gestureWasActive: false });
    engine.tools.setTool('eraser');

    expect(picks).toEqual(['brush', 'eraser']);
    engine.tools.setTool('colorPicker');
    engine.tools.setTool('eraser');
    expect(picks).toEqual(['brush', 'eraser', 'colorPicker', 'eraser']);
  });

  it('reports picking the picked tool again, but not a hold, a settled sample or a pick of a held tool', () => {
    const { key, picks } = setupWithKeys();
    engine.tools.setTool('shape');
    void engine.tools.requestColorSample();
    key('keydown', 'Escape');
    key('keydown', 'Space');
    engine.tools.setTool('view');
    key('keyup', 'Space');
    expect(engine.stores.activeTool.get()).toBe('shape');
    expect(picks).toEqual(['shape']);

    engine.tools.setTool('shape');
    expect(picks).toEqual(['shape', 'shape']);
  });

  it('reports a C tap while the frame tool is picked, but not a C hold', () => {
    const { key, picks } = setupWithKeys();
    engine.tools.setTool('bbox');
    key('keydown', 'KeyC');
    vi.advanceTimersByTime(1000);
    key('keyup', 'KeyC');
    expect(picks).toEqual(['bbox']);

    key('keydown', 'KeyC');
    key('keyup', 'KeyC');
    expect(picks).toEqual(['bbox', 'bbox']);
  });

  it('reports every Transform command, but not the session a new selection opens', () => {
    const source = { fill: '#fff', height: 4, kind: 'rect', stroke: null, strokeWidth: 0, type: 'shape', width: 4 };
    const { picks, select } = setup(['a', 'b'].map((id) => layerContract(id, 'raster', { source } as never)));
    expect(engine.layers.beginTransform('a')).toBe('started');
    select('b');
    expect(engine.stores.transformSession.get()?.layerId).toBe('b');
    expect(picks).toEqual(['transform']);

    engine.layers.beginTransform('b');
    expect(picks).toEqual(['transform', 'transform']);
  });

  it('keeps a sample armed through a temporary hold, so Escape still returns to the picked tool', async () => {
    const { operations } = setup();
    engine.tools.setTool('brush');
    let sampled: string | null | undefined;
    void engine.tools.requestColorSample().then((hex) => {
      sampled = hex;
    });

    engine.tools.setTool('view', { temporary: true });
    engine.tools.setTool('colorPicker', { temporary: true });
    await Promise.resolve();
    expect(sampled).toBeUndefined();
    expect(operations.getPickedTool()).toBe('brush');

    engine.tools.handleEscapePriority({ gestureWasActive: false });
    await Promise.resolve();
    expect(sampled).toBeNull();
    expect(engine.stores.activeTool.get()).toBe('brush');
    expect(operations.getPickedTool()).toBe('brush');
  });

  it('counts picking the Color Picker during a sample as a pick, ending the sample', async () => {
    const { operations } = setup();
    engine.tools.setTool('brush');
    const sampled = engine.tools.requestColorSample();
    engine.tools.setTool('colorPicker');

    await expect(sampled).resolves.toBeNull();
    expect(engine.stores.activeTool.get()).toBe('colorPicker');
    expect(operations.getPickedTool()).toBe('colorPicker');
  });

  it.each<{ armedFrom: ToolId; code: string; end: 'Escape' | ToolId; landsOn: ToolId }>([
    { armedFrom: 'view', code: 'Space', end: 'Escape', landsOn: 'view' },
    { armedFrom: 'bbox', code: 'KeyC', end: 'Escape', landsOn: 'bbox' },
    { armedFrom: 'view', code: 'Space', end: 'colorPicker', landsOn: 'colorPicker' },
    { armedFrom: 'brush', code: 'Space', end: 'view', landsOn: 'view' },
  ])(
    'lands on $landsOn when $end ends a sample armed from $armedFrom during a $code hold',
    async ({ armedFrom, code, end, landsOn }) => {
      const { key, operations } = setupWithKeys();
      engine.tools.setTool(armedFrom);
      const sampled = engine.tools.requestColorSample();

      key('keydown', code);
      expect(engine.stores.activeTool.get()).toBe(code === 'Space' ? 'view' : 'bbox');
      // Past the quick tap that would pick the frame tool.
      vi.advanceTimersByTime(1000);
      if (end === 'Escape') {
        key('keydown', 'Escape');
      } else {
        engine.tools.setTool(end);
      }
      key('keyup', code);

      await expect(sampled).resolves.toBeNull();
      expect(engine.stores.activeTool.get()).toBe(landsOn);
      expect(operations.getPickedTool()).toBe(landsOn);
    }
  );

  it('returns to the picked tool after a second sample request replaces the first', () => {
    const { operations } = setup();
    engine.tools.setTool('brush');
    void engine.tools.requestColorSample();
    void engine.tools.requestColorSample();
    engine.tools.handleEscapePriority({ gestureWasActive: false });

    expect(engine.stores.activeTool.get()).toBe('brush');
    expect(operations.getPickedTool()).toBe('brush');
  });
});
