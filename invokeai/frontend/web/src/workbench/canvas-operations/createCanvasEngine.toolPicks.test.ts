import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { describe, expect, it } from 'vitest';

import { createCanvasEngine } from './createCanvasEngine';
import { getCanvasOperations } from './operationAccess';

describe('canvas tool picks', () => {
  it('follows real tool choices, not temporary holds, their release, or an eyedropper sample', () => {
    const store = createWorkbenchStore();
    const projectId = store.getState().activeProjectId;
    const engine = createCanvasEngine({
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
    engine.lifecycle.dispose();
  });
});
