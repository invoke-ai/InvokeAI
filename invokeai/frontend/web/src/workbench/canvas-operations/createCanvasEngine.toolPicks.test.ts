import type { ToolId } from '@workbench/canvas-engine/types';

import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { createCanvasEngine } from './createCanvasEngine';
import { getCanvasOperations } from './operationAccess';

describe('canvas tool picks', () => {
  let engine: ReturnType<typeof createCanvasEngine>;
  const setup = () => {
    const store = createWorkbenchStore();
    const projectId = store.getState().activeProjectId;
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
    return { operations, picks };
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
      vi.useFakeTimers();
      const listeners: [string, (event: object) => void][] = [];
      const listen = (type: string, listener: (event: object) => void) => listeners.push([type, listener]);
      const fire = (type: string, event: object) =>
        listeners.forEach(
          ([name, listener]) => name === type && listener({ preventDefault: () => {}, type, ...event })
        );
      const key = (type: string, pressed: string) => fire(type, { code: pressed, key: pressed, target: null });
      vi.stubGlobal('addEventListener', listen);
      vi.stubGlobal('removeEventListener', () => {});
      const { operations } = setup();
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
