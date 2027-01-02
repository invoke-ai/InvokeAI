import type { ModelConfig } from '@features/models';
import type { CanvasRasterLayerContractV2 } from '@workbench/canvas-engine/contracts';
import type { StubRasterBackend, StubRasterSurface } from '@workbench/canvas-engine/render/raster.testStub';

import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { createEmptyCanvasDocument } from '@workbench/canvasMigration';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { canvasApplicationPort } from './applicationPort';
import { createCanvasEngine } from './createCanvasEngine';
import { getCanvasOperations } from './operationAccess';

const SIZE = 64;

const source: CanvasRasterLayerContractV2 = {
  blendMode: 'normal',
  id: 'source',
  isEnabled: true,
  isLocked: false,
  name: 'Source',
  opacity: 1,
  source: { fill: '#fff', height: SIZE, kind: 'rect', stroke: null, strokeWidth: 0, type: 'shape', width: SIZE },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 10, y: 20 },
  type: 'raster',
};

const detectorModel = {
  base: 'any',
  hash: 'h',
  key: 'faces',
  labels: ['face'],
  name: 'Faces',
  type: 'object_detector',
} as unknown as ModelConfig;

const objects = {
  bounding_boxes: [
    { label: 'face', x_max: 12, x_min: 4, y_max: 14, y_min: 6 },
    { label: 'face', x_max: 30, x_min: 20, y_max: 40, y_min: 16 },
  ],
  collection: [{ image_name: 'one.png' }, { image_name: 'two.png' }],
};

afterEach(() => {
  vi.restoreAllMocks();
  setModelsSnapshotForTests({ error: null, models: [], status: 'idle' });
});

describe('Select Object detection in a real engine', () => {
  it('takes up an arriving detector and cuts the single mask out of the preview in place', async () => {
    setModelsSnapshotForTests({ error: null, models: [], status: 'loaded' });
    const store = createWorkbenchStore();
    const projectId = store.getState().activeProjectId;
    store.commands.canvas.apply(projectId, {
      document: { ...createEmptyCanvasDocument(), selectedLayerId: source.id, stacks: stacksFrom([source]) },
      type: 'replaceCanvasDocument',
    });
    const stub = createTestStubRasterBackend();
    const surfaces: StubRasterSurface[] = [];
    const backend: StubRasterBackend = {
      ...stub,
      createImageBitmap: () =>
        Promise.resolve({ close: () => undefined, height: SIZE, width: SIZE } as unknown as ImageBitmap),
      createSurface: (width, height) => {
        const surface = stub.createSurface(width, height);
        surfaces.push(surface);
        return surface;
      },
    };
    vi.spyOn(canvasApplicationPort, 'uploadImage').mockResolvedValue({
      height: 34,
      imageName: 'union-crop.png',
      width: 26,
    } as Awaited<ReturnType<typeof canvasApplicationPort.uploadImage>>);
    const engine = createCanvasEngine({
      backend,
      ensureProjectOnServer: () => Promise.resolve(),
      imageResolver: () => Promise.resolve(new Blob()),
      mutationPort: createCanvasProjectMutationPort(store, projectId),
      projectId,
      reportError: () => undefined,
      selectObjectDeps: {
        runGraph: () =>
          Promise.resolve({ height: SIZE, imageName: 'union.png', results: { 'sam-objects': objects }, width: SIZE }),
        uploadIntermediate: () => Promise.resolve({ height: SIZE, imageName: 'source.png', width: SIZE }),
      },
    });
    const operations = getCanvasOperations(engine);
    const input = () => {
      const current = operations.getSamSessionState()!.input;
      if (current.type !== 'detect') {
        throw new Error('expected detect input');
      }
      return current;
    };

    await expect(engine.previews.requestLayerThumbnail(source.id)).resolves.toBe('ready');
    expect(operations.startSelectObject(source.id)).toBe('started');
    operations.updateSelectObjectSession({ autoProcess: false });
    operations.updateSelectObjectSession({ inputType: 'detect' });
    expect(input().detector).toBeNull();
    setModelsSnapshotForTests({ models: [detectorModel] });
    expect(input().detector?.key).toBe('faces');

    operations.updateSelectObjectSession({ input: { ...input(), labels: ['face'] } });
    operations.updateSelectObjectSession({ separateObjects: false });
    await expect(operations.processSelectObjectSession()).resolves.toBe('published');
    await expect(operations.saveSelectObjectSession('inpaint_mask', () => Promise.resolve())).resolves.toMatchObject({
      status: 'committed',
    });

    // The objects' union starts at (14, 26) in the document; the preview starts at the layer, (10, 20).
    const crop = surfaces.find((surface) => surface.width === 26 && surface.height === 34)!;
    const drawn = crop.callLog.find(({ op }) => op === 'drawImage')!;
    expect(drawn.args.slice(1)).toEqual([-4, -6]);
    engine.lifecycle.dispose();
  });
});
