import type { CanvasRasterLayerContractV2 } from '@workbench/canvas-engine/contracts';
import type { LayerExportGuard } from '@workbench/canvas-engine/engine';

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
  defaultBirefnetModel?: CanvasSelectObjectCoordinatorDeps['defaultBirefnetModel'],
  subscribeModels?: CanvasSelectObjectCoordinatorDeps['subscribeModels'],
  promptModel?: CanvasSelectObjectCoordinatorDeps['promptModel'],
  availableModel?: CanvasSelectObjectCoordinatorDeps['availableModel']
) => {
  const stores = createCanvasOperationStores();
  const deps: CanvasSelectObjectCoordinatorDeps = {
    captureGuard: () => guard,
    clearOtherOperation: vi.fn(),
    clearPreview: vi.fn(),
    commitGenerated: vi.fn(),
    commitMask: vi.fn(),
    controller: createCanvasOperationController({ isGuardCurrent: (candidate) => candidate === guard }),
    defaultBirefnetModel,
    availableModel,
    promptModel,
    subscribeModels,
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
    runGraph: vi.fn(),
    selectLayer: vi.fn(),
    setSamTool: vi.fn(),
    setViewTool: vi.fn(),
    stores,
    uploadIntermediate: vi.fn(),
  };
  return { coordinator: createSelectObjectOperationCoordinator(deps), stores };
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

  it('starts in automatic mode with the default model, or without one when none is installed', () => {
    const model = { base: 'any', hash: 'h1', key: 'bg-1', name: 'BiRefNet General', type: 'birefnet' as const };
    const withModel = createCoordinator(
      () => false,
      () => model
    );
    expect(withModel.coordinator.start(layer.id, 'automatic')).toBe('started');
    expect(withModel.stores.samSession.get()?.input).toEqual({ model, type: 'automatic' });
    withModel.coordinator.update({ inputType: 'visual' });
    withModel.coordinator.update({ inputType: 'automatic' });
    expect(withModel.stores.samSession.get()?.input).toEqual({ model, type: 'automatic' });
    withModel.coordinator.cancel();

    const without = createCoordinator(
      () => false,
      () => null
    );
    without.coordinator.start(layer.id, 'automatic');
    expect(without.stores.samSession.get()?.input).toEqual({ model: null, type: 'automatic' });
    without.coordinator.cancel();
  });

  it('picks up the default model once the library loads after start, and stops listening on cancel', () => {
    const model = { base: 'any', hash: 'h1', key: 'bg-1', name: 'BiRefNet General', type: 'birefnet' as const };
    let installed: typeof model | null = null;
    const listeners = new Set<() => void>();
    const { coordinator, stores } = createCoordinator(
      () => false,
      () => installed,
      (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      }
    );
    coordinator.start(layer.id, 'automatic');
    expect(stores.samSession.get()?.input).toEqual({ model: null, type: 'automatic' });

    installed = model;
    listeners.forEach((listener) => listener());
    expect(stores.samSession.get()?.input).toEqual({ model, type: 'automatic' });

    coordinator.cancel();
    expect(listeners.size).toBe(0);
  });

  it('adopts the remembered prompt model when entering prompt mode and leaves SAM 3 out of visual mode', () => {
    const sam3 = { base: 'any', hash: 'h3', key: 'sam3-1', name: 'SAM 3', type: 'sam3' as const };
    const { coordinator, stores } = createCoordinator(
      () => false,
      undefined,
      undefined,
      () => sam3
    );
    coordinator.start(layer.id);
    expect(stores.samSession.get()?.model).toBe('segment-anything-2-large');

    coordinator.update({ inputType: 'prompt' });
    expect(stores.samSession.get()?.model).toEqual(sam3);

    coordinator.update({ inputType: 'visual' });
    expect(stores.samSession.get()?.model).toBe('segment-anything-2-large');

    // An explicit model in the same update wins over the remembered one.
    coordinator.update({ inputType: 'prompt', model: 'segment-anything-huge' });
    expect(stores.samSession.get()?.model).toBe('segment-anything-huge');
    coordinator.cancel();

    coordinator.start(layer.id, 'prompt');
    expect(stores.samSession.get()?.model).toEqual(sam3);
    coordinator.cancel();
  });

  it('adopts the remembered SAM 3 model once the library loads, but never over an explicit pick', () => {
    const sam3 = { base: 'any', hash: 'h3', key: 'sam3-1', name: 'SAM 3', type: 'sam3' as const };
    let remembered: typeof sam3 | 'segment-anything-2-large' = 'segment-anything-2-large';
    const listeners = new Set<() => void>();
    const subscribe = (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    };
    const notify = () => listeners.forEach((listener) => listener());

    const waiting = createCoordinator(
      () => false,
      undefined,
      subscribe,
      () => remembered
    );
    waiting.coordinator.start(layer.id, 'prompt');
    expect(waiting.stores.samSession.get()?.model).toBe('segment-anything-2-large');
    remembered = sam3;
    notify();
    expect(waiting.stores.samSession.get()?.model).toEqual(sam3);
    waiting.coordinator.cancel();

    remembered = 'segment-anything-2-large';
    const picked = createCoordinator(
      () => false,
      undefined,
      subscribe,
      () => remembered
    );
    picked.coordinator.start(layer.id, 'prompt');
    picked.coordinator.update({ model: 'segment-anything-huge' });
    remembered = sam3;
    notify();
    expect(picked.stores.samSession.get()?.model).toBe('segment-anything-huge');
    picked.coordinator.cancel();
  });

  it('drops a SAM 3 model uninstalled mid-session to SAM 2 and leaves a still-installed one alone', () => {
    const sam3 = { base: 'any', hash: 'h3', key: 'sam3-1', name: 'SAM 3', type: 'sam3' as const };
    let installed = true;
    const listeners = new Set<() => void>();
    const { coordinator, stores } = createCoordinator(
      () => false,
      undefined,
      (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      () => (installed ? sam3 : 'segment-anything-2-large'),
      (model) => (typeof model === 'object' && !installed ? 'segment-anything-2-large' : model)
    );
    coordinator.start(layer.id, 'prompt');
    expect(stores.samSession.get()?.model).toEqual(sam3);

    listeners.forEach((listener) => listener());
    expect(stores.samSession.get()?.model).toEqual(sam3);

    installed = false;
    listeners.forEach((listener) => listener());
    expect(stores.samSession.get()?.model).toBe('segment-anything-2-large');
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
