import type { CanvasRasterLayerContractV2 } from '@workbench/canvas-engine/contracts';
import type { LayerExportGuard } from '@workbench/canvas-engine/engine';
import type { RasterSurface } from '@workbench/canvas-engine/render/raster';

import { createCanvasOperationController } from '@workbench/canvas-operations/operationController';
import { createCanvasOperationStores } from '@workbench/canvas-operations/operationStores';
import { describe, expect, it, vi } from 'vitest';

import type { CanvasSelectObjectCoordinatorDeps } from './contracts';

import { createSelectObjectOperationCoordinator } from './SelectObjectCoordinator';

const layer: CanvasRasterLayerContractV2 = {
  blendMode: 'normal',
  id: 'source',
  isEnabled: true,
  isLocked: false,
  name: 'Source',
  opacity: 1,
  source: { fill: '#fff', height: 12, kind: 'rect', stroke: null, strokeWidth: 0, type: 'shape', width: 16 },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'raster',
};
const guard: LayerExportGuard = { cacheVersion: 1, documentGeneration: 1, layer, layerId: layer.id, projectId: 'p1' };

const createCoordinator = (
  readAutoUpdatePreference: () => boolean,
  overrides: Partial<CanvasSelectObjectCoordinatorDeps> = {}
) => {
  const stores = createCanvasOperationStores();
  const deps: CanvasSelectObjectCoordinatorDeps = {
    captureGuard: () => guard,
    clearOtherOperation: vi.fn(),
    clearPreview: vi.fn(),
    cropPreview: vi.fn(),
    commitGenerated: vi.fn(),
    commitMask: vi.fn(),
    controller: createCanvasOperationController({ isGuardCurrent: (candidate) => candidate === guard }),
    decodePreview: vi.fn(),
    exportSource: vi.fn(),
    invalidateOverlay: vi.fn(),
    isGuardCurrent: (candidate) => candidate === guard,
    isSamToolActive: () => true,
    prepareStart: () => ({
      guard,
      layerId: layer.id,
      layerName: layer.name,
      layerType: 'raster',
      sourceRect: { height: 12, width: 16, x: 0, y: 0 },
      status: 'ready',
    }),
    projectId: 'p1',
    publishPreview: vi.fn(),
    readAutoUpdatePreference,
    replaceSelection: vi.fn(),
    replaceTemporaryRestoreTool: vi.fn(),
    resolveDetector: (current) => current,
    runGraph: vi.fn(),
    selectLayer: vi.fn(),
    setSamTool: vi.fn(),
    setViewTool: vi.fn(),
    stores,
    subscribeModels: () => () => undefined,
    uploadIntermediate: vi.fn(),
    ...overrides,
  };
  return { coordinator: createSelectObjectOperationCoordinator(deps), deps, stores };
};

describe('createSelectObjectOperationCoordinator', () => {
  it('starts each session from the Auto Process preference as it stands at that start', () => {
    let preference = true;
    const { coordinator, stores } = createCoordinator(() => preference);

    expect(coordinator.start(layer.id)).toBe('started');
    expect(stores.samSession.get()?.autoProcess).toBe(true);

    coordinator.cancel();
    preference = false;

    expect(coordinator.start(layer.id)).toBe('started');
    expect(stores.samSession.get()?.autoProcess).toBe(false);
    coordinator.cancel();
  });

  it('starts on visual input, restores each input type across switches, and Reset empties both', () => {
    const { coordinator, stores } = createCoordinator(() => false);
    const emptyVisual = { bbox: null, excludePoints: [], includePoints: [], type: 'visual' };
    coordinator.start(layer.id);
    expect(stores.samSession.get()?.input).toEqual(emptyVisual);

    coordinator.update({ input: { bbox: null, excludePoints: [], includePoints: [{ x: 1, y: 2 }], type: 'visual' } });
    coordinator.update({ inputType: 'prompt' });
    coordinator.update({ input: { prompt: 'cat', type: 'prompt' } });
    coordinator.update({ inputType: 'visual' });
    expect(stores.samSession.get()?.input).toMatchObject({ includePoints: [{ x: 1, y: 2 }], type: 'visual' });
    coordinator.update({ inputType: 'prompt' });
    expect(stores.samSession.get()?.input).toEqual({ prompt: 'cat', type: 'prompt' });

    expect(coordinator.reset()).toBe('updated');
    expect(stores.samSession.get()?.input).toEqual(emptyVisual);
    coordinator.update({ inputType: 'prompt' });
    expect(stores.samSession.get()?.input).toEqual({ prompt: '', type: 'prompt' });
    coordinator.cancel();
  });
});

describe('createSelectObjectOperationCoordinator in detect mode', () => {
  const detector = (key: string) => ({
    base: 'any',
    hash: key,
    key,
    labels: ['face', 'hand'],
    name: key,
    type: 'object_detector' as const,
  });
  const surface = {} as RasterSurface;

  const setup = (overrides: Partial<CanvasSelectObjectCoordinatorDeps> = {}) => {
    const results = {
      'sam-objects': {
        bounding_boxes: [
          { label: 'face', x_max: 4, x_min: 1, y_max: 5, y_min: 2 },
          { label: 'hand', x_max: 12, x_min: 8, y_max: 10, y_min: 6 },
        ],
        collection: [{ image_name: 'face.png' }, { image_name: 'hand.png' }],
      },
    };
    const commitMask = vi.fn(() => Promise.resolve({ layerId: 'new', status: 'committed' as const }));
    const cropPreview = vi.fn(() => Promise.resolve({ height: 8, imageName: 'union-crop.png', width: 11 }));
    const harness = createCoordinator(() => false, {
      commitMask,
      cropPreview,
      decodePreview: () => Promise.resolve(surface),
      resolveDetector: (current) => current ?? detector('first'),
      exportSource: () =>
        Promise.resolve({
          blob: new Blob(),
          guard,
          rect: { height: 12, width: 16, x: 0, y: 0 },
          status: 'ok' as const,
        }),
      // Only the nodes the run asks for report their results, as the queue does.
      runGraph: ({ resultNodeIds = [] }) =>
        Promise.resolve({
          height: 12,
          imageName: 'union.png',
          results: Object.fromEntries(Object.entries(results).filter(([id]) => resultNodeIds.includes(id))),
          width: 16,
        }),
      uploadIntermediate: () => Promise.resolve({ height: 12, imageName: 'source.png', width: 16 }),
      ...overrides,
    });
    harness.coordinator.start(layer.id);
    harness.coordinator.update({ inputType: 'detect' });
    const detectorOnSwitch = (() => {
      const input = harness.stores.samSession.get()!.input;
      return input.type === 'detect' ? input.detector?.key : undefined;
    })();
    const detect = async () => {
      const input = harness.stores.samSession.get()!.input;
      if (input.type !== 'detect') {
        throw new Error('expected detect input');
      }
      harness.coordinator.update({ input: { ...input, labels: ['face', 'hand'] } });
      await harness.coordinator.process();
    };
    const durable = vi.fn((_imageName: string) => Promise.resolve());
    return { ...harness, commitMask, cropPreview, detect, detectorOnSwitch, durable };
  };

  it('has its detector as soon as the session switches to detect', () => {
    expect(setup().detectorOnSwitch).toBe('first');
  });

  it('adds one mask per object, each made durable, and ends the session', async () => {
    const h = setup();
    await h.detect();
    expect(h.stores.samSession.get()).toMatchObject({ hasPreview: true, objectCount: 2 });

    await expect(h.coordinator.apply(h.durable)).resolves.toMatchObject({ status: 'committed' });

    expect(h.commitMask).toHaveBeenCalledExactlyOnceWith(
      expect.anything(),
      [
        {
          image: { height: 3, imageName: 'face.png', width: 3 },
          name: 'face',
          rect: { height: 3, width: 3, x: 1, y: 2 },
        },
        {
          image: { height: 4, imageName: 'hand.png', width: 4 },
          name: 'hand',
          rect: { height: 4, width: 4, x: 8, y: 6 },
        },
      ],
      'inpaint_mask',
      expect.any(AbortSignal)
    );
    expect(h.durable.mock.calls.flat()).toEqual(['face.png', 'hand.png']);
    expect(h.deps.commitGenerated).not.toHaveBeenCalled();
    expect(h.stores.samSession.get()).toBeNull();
  });

  it('saves one mask cut to the painted area of all objects and stays open', async () => {
    const h = setup();
    await h.detect();
    h.coordinator.update({ separateObjects: false });

    await h.coordinator.save('regional_guidance', h.durable);

    const painted = { height: 8, width: 11, x: 1, y: 2 };
    expect(h.cropPreview).toHaveBeenCalledWith(expect.anything(), painted, expect.any(AbortSignal));
    expect(h.commitMask).toHaveBeenCalledWith(
      expect.anything(),
      [{ image: { height: 8, imageName: 'union-crop.png', width: 11 }, rect: painted }],
      'regional_guidance',
      expect.any(AbortSignal)
    );
    expect(h.durable.mock.calls.flat()).toEqual(['union-crop.png']);
    expect(h.stores.samSession.get()).toMatchObject({ hasPreview: true });
  });

  it('commits nothing when the preview is superseded while its images are made durable', async () => {
    const h = setup();
    await h.detect();
    const releases: Array<() => void> = [];
    const pending = h.coordinator.apply(
      () =>
        new Promise<void>((resolve) => {
          releases.push(resolve);
        })
    );
    await vi.waitFor(() => expect(releases).toHaveLength(2));

    h.coordinator.reset();
    releases.forEach((release) => release());

    await expect(pending).resolves.toEqual({ status: 'stale' });
    expect(h.commitMask).not.toHaveBeenCalled();
  });

  it('picks up a detector that arrives later and replaces one that is uninstalled', () => {
    let installed: ReturnType<typeof detector>[] = [];
    let changed = () => {};
    const unsubscribe = vi.fn();
    const h = setup({
      resolveDetector: (current) => installed.find(({ key }) => key === current?.key) ?? installed[0] ?? null,
      subscribeModels: (listener) => {
        changed = listener;
        return unsubscribe;
      },
    });
    const current = () => {
      const input = h.stores.samSession.get()!.input;
      return input.type === 'detect' ? input.detector?.key : undefined;
    };
    expect(current()).toBeUndefined();

    installed = [detector('first'), detector('second')];
    changed();
    expect(current()).toBe('first');
    installed = [installed[1]!];
    changed();
    expect(current()).toBe('second');

    h.coordinator.cancel();
    expect(unsubscribe).toHaveBeenCalledOnce();
  });
});
