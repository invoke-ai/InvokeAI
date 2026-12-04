import type { CanvasControlLayerContract, CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { ExportLayerPixelsResult } from '@workbench/canvas-engine/controllers/rasterExportController';
import type { TransformSession, TransformWarpEdit } from '@workbench/canvas-engine/engineStores';
import type { CanvasProjectMutation } from '@workbench/canvas-engine/mutationContracts';
import type { FloatingSelection } from '@workbench/canvas-engine/selection/floatingSelection';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { Rect, ToolId } from '@workbench/canvas-engine/types';

import { createCanvasMutationContext } from '@workbench/canvas-engine/controllers/mutationContext';
import { RasterMemoryBudgetController } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import { documentFrom, layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { restoreControlOriginal, withDetectedMap } from '@workbench/canvas-engine/document/controlDerivation';
import { getDocumentLayer } from '@workbench/canvas-engine/document/documentIndex';
import { createDocumentMirror } from '@workbench/canvas-engine/document/documentMirror';
import { TRANSFORM_WARP_EDIT_AT_REST } from '@workbench/canvas-engine/engineStores';
import { createHistory } from '@workbench/canvas-engine/history/history';
import { createLayerCacheStore } from '@workbench/canvas-engine/render/layerCache';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { WARP_PREVIEW_FULL_PIXELS } from '@workbench/canvas-engine/render/warp/warpPreview';
import { createWarpRasterService } from '@workbench/canvas-engine/render/warp/warpRasterService';
import { createInlineWarpExecutor } from '@workbench/canvas-engine/render/warp/warpRasterService.testing';
import { composeLayerTransforms } from '@workbench/canvas-engine/transform/transformMath';
import { createWarp, isWarpIdentity, isWarpValid } from '@workbench/canvas-engine/transform/warp/warpMap';
import { meshCols } from '@workbench/canvas-engine/transform/warp/warpMesh';
import { applyCanvasProjectMutation } from '@workbench/canvasProjectMutations';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { describe, expect, it, vi } from 'vitest';

import { TransformEditingController, type TransformResampler } from './transformEditingController';

const MOVED = { rotation: 0, scaleX: 1, scaleY: 1, x: 12, y: 4 };

const createHarness = (
  layers: CanvasLayerContract | CanvasLayerContract[],
  options: {
    byteBudget?: number;
    commitStatus?: 'committed' | 'busy';
    resample?: TransformResampler;
    /** One raster budget for the edit and the warp service, and the cache extent it holds. */
    memory?: { budget: RasterMemoryBudgetController; cacheRect: Rect; releasePreviewSource: () => void };
  } = {}
) => {
  const [layer] = Array.isArray(layers) ? layers : [layers];
  if (!layer) {
    throw new Error('expected a layer');
  }
  let project = applyCanvasProjectMutation(createInitialWorkbenchState().projects[0]!, {
    document: documentFrom(Array.isArray(layers) ? layers : [layers], layer.id),
    type: 'replaceCanvasDocument',
  });
  const history = createHistory({ byteBudget: options.byteBudget });
  const backend = createTestStubRasterBackend();
  let notifyLayerChanged = (_layerId: string): void => undefined;
  // As the engine routes cache version changes through the editing controller.
  const caches = createLayerCacheStore(backend, { onVersionChange: (layerId) => notifyLayerChanged(layerId) });
  const cache = caches.getOrCreateRect(layer.id, options.memory?.cacheRect ?? { height: 4, width: 4, x: 0, y: 0 });
  cache.stale = false;
  cache.hasPublishedPixels = true;
  const listeners = new Set<() => void>();
  const publication = { mode: 'normal' as 'normal' | 'reject' | 'rollback' | 'unsafe', gesture: false };
  const dispatch = (action: CanvasProjectMutation): boolean => {
    if (action.type === 'replaceCanvasLayer' && publication.mode !== 'normal') {
      if (publication.mode === 'reject') {
        publication.mode = 'normal';
        return false;
      }
      const unsafe = publication.mode === 'unsafe';
      publication.mode = unsafe ? 'reject' : 'normal';
      action = { ...action, layer: { ...action.layer, name: 'Unexpected reducer result' } };
    }
    project = applyCanvasProjectMutation(project, action);
    for (const listener of listeners) {
      listener();
    }
    return true;
  };
  const rasterFits = { value: true };
  const releaseRaster = vi.fn();
  const reportMutationFailure = vi.fn();
  let notifyDocumentChanged = (): void => undefined;
  const documentNotifications = vi.fn(() => notifyDocumentChanged());
  const mirror = createDocumentMirror(
    {
      getCanvasState: () => project.canvas,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => {
          listeners.delete(listener);
        };
      },
    },
    project.id,
    {
      onBboxChanged: () => undefined,
      onDocumentChanged: documentNotifications,
      onDocumentReplaced: () => undefined,
      onLayerOrderChanged: () => undefined,
      onLayersChanged: () => undefined,
    }
  );
  const ctx = createCanvasMutationContext({
    commitEdit: vi.fn(),
    createLayerId: () => 'unused',
    dispatch,
    editOwner: Symbol('owner'),
    editingLocked: { get: () => false, subscribe: () => () => undefined },
    getDocument: () => mirror.getDocument(),
    getReducerDocument: () => project.canvas.document,
    history,
    installPrepared: (prepared) => {
      caches.installReplacement(prepared);
      calls.restoreCache(prepared.layerId, prepared.rect, prepared.surface);
    },
    isGestureActive: () => publication.gesture,
    isGuardCurrent: () => true,
    preparePixels: (layerId, rect, pixels) => caches.prepareReplacement(layerId, rect, pixels),
    projectId: project.id,
    report: reportMutationFailure,
    refreshMirror: () => mirror.refresh(),
    reserveRaster: (bytes) =>
      options.memory
        ? options.memory.budget.reserveOperation(bytes, { purpose: 'layer-operation' })
        : rasterFits.value
          ? { lease: { release: releaseRaster }, status: 'ok' }
          : { availableBytes: 0, requestedBytes: 1, status: 'over-budget' },
    subscribeReducer: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  });
  let session: TransformSession | null = null;
  let warp: LayerWarp | null = null;
  let warpEdit: TransformWarpEdit = TRANSFORM_WARP_EDIT_AT_REST;
  let pending: string | null = null;
  const state = {
    canEdit: true,
    float: null as FloatingSelection | null,
    floating: false,
    gesture: false,
    tool: 'brush' as ToolId,
  };
  const calls = {
    commitStructural: vi.fn(() => ({ status: options.commitStatus ?? ('committed' as const) })),
    endControlView: vi.fn(),
    enterTool: vi.fn(() => {
      state.tool = 'transform';
    }),
    forgetLineEnd: vi.fn(),
    rebaseLineEnd: vi.fn(),
    reportRefusal: vi.fn(),
    restoreCache: vi.fn(),
    select: vi.fn((layerId: string) => dispatch({ id: layerId, type: 'setCanvasSelectedLayer' })),
    setFloatingTransform: vi.fn(() => true),
    setOverride: vi.fn(),
  };
  const warpRaster = createWarpRasterService({
    createExecutor: createInlineWarpExecutor,
    reserve: (bytes) =>
      options.memory
        ? options.memory.budget.reserveOperation(bytes, { purpose: 'warp' })
        : { lease: { release: () => undefined }, status: 'ok' },
  });
  const readLayerPixels = vi.fn((layerId: string): Promise<ExportLayerPixelsResult> => {
    const entry = caches.get(layerId);
    const leased = getDocumentLayer(mirror.getDocument(), layerId);
    if (!entry || !leased) {
      return Promise.resolve({ status: 'missing' });
    }
    const guard = { cacheVersion: entry.version, documentGeneration: 0, layer: leased, layerId, projectId: project.id };
    return Promise.resolve({
      guard,
      rect: { ...entry.rect },
      release: () => undefined,
      status: 'ok',
      surface: entry.surface,
    });
  });
  const controller = new TransformEditingController({
    backend,
    getOptions: () => ({
      aspectLinked: true,
      fitMode: 'contain',
      referencePoint: 'center',
      resampleMode: 'lanczos',
      smoothing: !!options.resample,
      warpGuides: true,
    }),
    resample: options.resample,
    canEdit: () => state.canEdit,
    commitStructural: calls.commitStructural,
    ctx,
    endControlView: calls.endControlView,
    enterTool: calls.enterTool,
    forgetLineEnd: calls.forgetLineEnd,
    getCache: (layerId) => caches.get(layerId) ?? null,
    cacheVersion: (layerId) => caches.version(layerId),
    getDocument: () => mirror.getDocument(),
    getUserToolId: () => state.tool,
    hasFloatingSelection: () => state.floating,
    getFloatingSelection: () => state.float,
    setFloatingTransform: calls.setFloatingTransform,
    invalidate: vi.fn(),
    isGestureActive: () => state.gesture,
    peekCacheRect: (layerId) => caches.peek(layerId)?.rect,
    pending: { get: () => pending, set: (value) => (pending = value) },
    readLayerPixels,
    releasePreviewSource: options.memory?.releasePreviewSource,
    reportRefusal: calls.reportRefusal,
    rebaseLineEnd: calls.rebaseLineEnd,
    select: calls.select,
    session: { get: () => session, set: (value) => (session = value) },
    setOverride: calls.setOverride,
    warp: { get: () => warp, set: (value) => (warp = value) },
    warpEdit: { get: () => warpEdit, set: (value) => (warpEdit = value) },
    warpRaster,
  });
  notifyDocumentChanged = () => controller.onDocumentChanged();
  notifyLayerChanged = (layerId) => controller.onLayerChanged(layerId);
  return {
    documentNotifications,
    backend,
    caches,
    calls,
    ctx,
    controller,
    dispatch,
    document: () => project.canvas.document,
    history,
    layer: () => getDocumentLayer(project.canvas.document, layer.id),
    pending: () => pending,
    rasterFits,
    readLayerPixels,
    publication,
    releaseRaster,
    reportMutationFailure,
    session: () => session,
    state,
    warp: () => warp,
    warpEdit: () => warpEdit,
    warpRaster,
  };
};

type HarnessState = ReturnType<typeof createHarness>['state'];

const shape = layerContract('shape', 'raster', {
  source: { fill: '#fff', height: 10, kind: 'rect', stroke: null, strokeWidth: 0, type: 'shape', width: 10 },
} as Partial<CanvasLayerContract>);
const paint = layerContract('paint', 'raster', {
  source: { bitmap: { height: 4, imageName: 'paint.png', width: 4 }, type: 'paint' },
} as Partial<CanvasLayerContract>);

describe('TransformEditingController', () => {
  it('commits a parametric transform as a structural edit and ends the session', () => {
    const h = createHarness(shape);
    h.controller.begin('shape');
    h.controller.update(MOVED);
    h.controller.apply();

    expect(h.calls.commitStructural).toHaveBeenCalledWith(
      'Transform layer',
      expect.objectContaining({ id: 'shape', patch: { transform: MOVED } }),
      expect.objectContaining({ id: 'shape', patch: { transform: expect.objectContaining({ x: 0 }) } })
    );
    expect(h.session()).toBeNull();
    expect(h.calls.setOverride).toHaveBeenLastCalledWith('shape', null);
  });

  it.each([
    ['an inpaint mask', 'inpaint_mask'],
    ['a regional guidance layer', 'regional_guidance'],
  ] as const)('commits %s transform as a structural edit, never baking its coverage', (_, type) => {
    const mask = layerContract('mask', type, {
      mask: { bitmap: { height: 4, imageName: 'mask.png', width: 4 }, fill: { color: '#e07575', style: 'diagonal' } },
    } as Partial<CanvasLayerContract>);
    const h = createHarness(mask);
    expect(h.controller.request('mask')).toBe('started');
    expect(h.session()).toMatchObject({ layerId: 'mask' });
    h.controller.update(MOVED);
    h.controller.apply();

    expect(h.calls.commitStructural).toHaveBeenCalledWith(
      'Transform layer',
      expect.objectContaining({ id: 'mask', patch: { transform: MOVED } }),
      expect.objectContaining({ id: 'mask', patch: { transform: expect.objectContaining({ x: 0 }) } })
    );
    expect(h.calls.restoreCache).not.toHaveBeenCalled();
    expect(h.session()).toBeNull();
  });

  it('flips a live float on the layer as a preview, leaving the layer alone', () => {
    const h = createHarness(shape);
    h.state.float = {
      layerId: 'shape',
      pixels: { rect: { height: 2, width: 4, x: 0, y: 0 } },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 3, y: 0 },
    } as FloatingSelection;

    expect(h.controller.flip('shape', 'horizontal', 'Flip horizontal')).toEqual({ status: 'previewed' });
    expect(h.calls.setFloatingTransform).toHaveBeenCalledWith(expect.objectContaining({ scaleX: -1, x: 7, y: 0 }));
    expect(h.calls.commitStructural).not.toHaveBeenCalled();
    expect(h.layer()?.transform).toEqual(shape.transform);
  });

  it('keeps the session open and reports a refused commit', () => {
    const h = createHarness(shape, { commitStatus: 'busy' });
    h.controller.begin('shape');
    h.controller.update(MOVED);
    h.controller.apply();

    expect(h.calls.reportRefusal).toHaveBeenCalledWith('busy');
    expect(h.session()).toMatchObject({ layerId: 'shape', transform: MOVED });
  });

  it('bakes a paint transform into one step that undo and redo replay as a unit', async () => {
    const h = createHarness(paint);
    h.controller.begin('paint');
    h.controller.update(MOVED);
    h.controller.apply();

    expect(h.session()).toBeNull();
    expect(h.layer()?.transform).toMatchObject({ x: 0, y: 0 });
    expect(h.calls.restoreCache).toHaveBeenLastCalledWith(
      'paint',
      { height: 4, width: 4, x: 12, y: 4 },
      expect.anything()
    );
    expect(h.history.entries().past).toEqual(['Transform layer']);

    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.calls.restoreCache).toHaveBeenLastCalledWith(
      'paint',
      { height: 4, width: 4, x: 0, y: 0 },
      expect.anything()
    );
    expect(await h.history.redo()).toEqual({ status: 'applied' });
    expect(h.calls.restoreCache).toHaveBeenCalledTimes(3);
  });

  it('refuses a bake too large to undo before changing the layer', () => {
    const h = createHarness(paint, { byteBudget: 10 });
    h.controller.begin('paint');
    h.controller.update(MOVED);
    h.controller.apply();

    expect(h.calls.reportRefusal).toHaveBeenCalledWith('over-budget');
    expect(h.calls.restoreCache).not.toHaveBeenCalled();
    expect(h.session()).toMatchObject({ transform: MOVED });
    expect(h.history.canUndo()).toBe(false);
  });

  it('keeps the step in place when the pixels it restores do not fit', async () => {
    const h = createHarness(paint);
    h.controller.begin('paint');
    h.controller.update(MOVED);
    h.controller.apply();
    h.rasterFits.value = false;

    expect(await h.history.undo()).toMatchObject({ status: 'failed' });
    expect(h.layer()?.transform).toMatchObject({ x: 0, y: 0 });
    expect(h.calls.restoreCache).toHaveBeenCalledOnce();
    h.rasterFits.value = true;
    expect(await h.history.undo()).toEqual({ status: 'applied' });
  });

  it('leaves the step in place when its layer can no longer take the transform', async () => {
    const h = createHarness(paint);
    h.controller.begin('paint');
    h.controller.update(MOVED);
    h.controller.apply();
    h.dispatch({ ids: ['paint'], type: 'removeCanvasLayers' });

    expect(await h.history.undo()).toMatchObject({ status: 'failed' });
    expect(h.history.entries().past).toEqual(['Transform layer']);
    expect(h.calls.restoreCache).toHaveBeenCalledOnce();
  });

  it("moves a detected control layer's original with the baked map, in the same undo step", async () => {
    const depth = { settings: {}, type: 'depth_anything_depth_estimation' };
    const originalTransform = { rotation: 0, scaleX: 1, scaleY: 1, x: 2, y: 3 };
    const detected: CanvasControlLayerContract = {
      adapter: { beginEndStepPct: [0, 1], controlMode: 'balanced', kind: 'controlnet', model: null, weight: 1 },
      blendMode: 'normal',
      controlType: 'depth',
      detection: depth,
      filter: depth,
      id: 'control',
      isEnabled: true,
      isLocked: false,
      name: 'Depth 1',
      opacity: 1,
      original: { image: { height: 4, imageName: 'photo', width: 4 }, type: 'image' },
      originalTransform,
      source: { bitmap: { height: 4, imageName: 'map.png', width: 4 }, type: 'paint' },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 10, y: 0 },
      type: 'control',
      withTransparencyEffect: true,
    };
    const applied = { rotation: 0, scaleX: 2, scaleY: 2, x: 12, y: 4 };
    const h = createHarness(detected);
    h.controller.begin('control');
    h.controller.update(applied);
    h.controller.apply();

    const baked = h.layer() as CanvasControlLayerContract;
    expect(baked.transform).toEqual({ rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 });
    expect(baked).toMatchObject({ controlType: 'depth', detection: depth, original: detected.original });
    const placed = composeLayerTransforms(applied, originalTransform);
    expect(restoreControlOriginal(baked).transform).toEqual(placed);
    const map = { image: { height: 4, imageName: 'next-map', width: 4 }, rect: { height: 4, width: 4, x: 0, y: 0 } };
    expect(withDetectedMap(baked, map, depth)?.transform).toEqual(placed);
    expect(h.history.entries().past).toEqual(['Transform layer']);

    await h.history.undo();
    expect(h.layer()).toEqual(detected);
  });

  it('holds the original a shearing bake detaches, so undo can restore it', async () => {
    const depth = { settings: {}, type: 'depth_anything_depth_estimation' };
    const detected: CanvasControlLayerContract = {
      adapter: { beginEndStepPct: [0, 1], controlMode: 'balanced', kind: 'controlnet', model: null, weight: 1 },
      blendMode: 'normal',
      controlType: 'depth',
      detection: depth,
      filter: depth,
      id: 'control',
      isEnabled: true,
      isLocked: false,
      name: 'Depth 1',
      opacity: 1,
      original: { image: { height: 4, imageName: 'photo', width: 4 }, type: 'image' },
      originalTransform: { rotation: Math.PI / 4, scaleX: 1, scaleY: 1, x: 0, y: 0 },
      source: { bitmap: { height: 4, imageName: 'map.png', width: 4 }, type: 'paint' },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
      type: 'control',
      withTransparencyEffect: true,
    };
    const h = createHarness(detected);
    h.controller.begin('control');
    h.controller.update({ rotation: 0, scaleX: 2, scaleY: 1, x: 0, y: 0 });
    h.controller.apply();

    expect(h.layer()).not.toHaveProperty('original');
    expect(h.layer()).toMatchObject({ detection: null });
    expect(h.history.heldAssetRefs().images).toContain('photo');

    await h.history.undo();
    expect(h.layer()).toEqual(detected);
  });
});

describe('TransformEditingController.request', () => {
  const persistedPaint = (id: string) =>
    layerContract(id, 'raster', {
      source: { bitmap: { height: 4, imageName: `${id}.png`, width: 4 }, type: 'paint' },
    } as Partial<CanvasLayerContract>);
  const a = persistedPaint('a');
  const b = persistedPaint('b');

  it('selects the layer, enters the tool and opens its session', () => {
    const h = createHarness([a, b]);

    expect(h.controller.request('b')).toBe('started');
    expect(h.document()?.selectedLayerId).toBe('b');
    expect(h.calls.enterTool).toHaveBeenCalledOnce();
    expect(h.session()?.layerId).toBe('b');
    expect(h.pending()).toBeNull();
  });

  it('cancels a session on another layer, dropping its preview, before opening one on the target', () => {
    const h = createHarness([a, b]);
    h.controller.begin('a');
    h.controller.update(MOVED);

    expect(h.controller.request('b')).toBe('started');
    expect(h.calls.setOverride).toHaveBeenCalledWith('a', null);
    expect(h.session()).toMatchObject({ layerId: 'b', transform: { scaleX: 1, x: 0, y: 0 } });
    expect(getDocumentLayer(h.document(), 'a')?.transform.x).toBe(0);
  });

  it.each([
    ['a locked leaf', { ...b, isLocked: true }, 'locked'],
    ['an empty mask', layerContract('b', 'inpaint_mask'), 'ineligible'],
    ['a missing leaf', null, 'missing'],
  ] as const)('refuses %s without selecting or switching tools', (_, target, status) => {
    const h = createHarness(target ? [a, target] : [a]);

    expect(h.controller.request('b')).toBe(status);
    expect(h.calls.select).not.toHaveBeenCalled();
    expect(h.calls.enterTool).not.toHaveBeenCalled();
    expect(h.session()).toBeNull();
    expect(h.pending()).toBeNull();
  });

  it.each([
    ['a gesture runs', (s: HarnessState) => (s.gesture = true)],
    ['a float is live', (s: HarnessState) => (s.floating = true)],
    ['document edits are locked', (s: HarnessState) => (s.canEdit = false)],
  ])('refuses as busy while %s, leaving the selection and tool unchanged', (_, lock) => {
    const h = createHarness([a, b]);
    lock(h.state);

    expect(h.controller.request('b')).toBe('busy');
    expect(h.calls.select).not.toHaveBeenCalled();
    expect(h.calls.enterTool).not.toHaveBeenCalled();
    expect(h.session()).toBeNull();
  });

  it('refuses as busy once disposed', () => {
    const h = createHarness([a, b]);
    h.controller.dispose();
    h.controller.dispose();

    expect(h.controller.request('b')).toBe('busy');
    expect(h.calls.select).not.toHaveBeenCalled();
  });
});

describe('TransformEditingController pending transform', () => {
  const unpersisted = layerContract('stroke', 'raster');
  const other = layerContract('other', 'raster', {
    source: { bitmap: { height: 4, imageName: 'other.png', width: 4 }, type: 'paint' },
  } as Partial<CanvasLayerContract>);

  const requestUnpersisted = () => {
    const h = createHarness([unpersisted, other]);
    expect(h.controller.request('stroke')).toBe('started');
    expect(h.session()).toBeNull();
    expect(h.pending()).toBe('stroke');
    const persist = () => {
      h.dispatch({
        id: 'stroke',
        source: { bitmap: { height: 4, imageName: 'stroke.png', width: 4 }, type: 'paint' },
        type: 'updateCanvasLayerSource',
      });
      h.controller.onDocumentChanged();
    };
    return { ...h, persist };
  };

  it('opens the session once the pixels are persisted, and not before', () => {
    const h = requestUnpersisted();
    h.controller.onDocumentChanged();
    expect(h.pending()).toBe('stroke');

    h.persist();
    expect(h.session()?.layerId).toBe('stroke');
    expect(h.pending()).toBeNull();
  });

  it('keeps waiting through a switch to the transform tool itself', () => {
    const h = requestUnpersisted();
    h.controller.onToolSwitch('transform');
    h.persist();
    expect(h.session()?.layerId).toBe('stroke');
  });

  it.each([
    ['a tool switch', (h: ReturnType<typeof requestUnpersisted>) => h.controller.onToolSwitch('brush')],
    ['Escape', (h: ReturnType<typeof requestUnpersisted>) => expect(h.controller.onEscape()).toBe(true)],
    ['a history replay', (h: ReturnType<typeof requestUnpersisted>) => h.controller.onReplay()],
    ['a document replacement', (h: ReturnType<typeof requestUnpersisted>) => h.controller.onDocumentReplaced()],
    [
      'a selection change',
      (h: ReturnType<typeof requestUnpersisted>) => {
        h.dispatch({ id: 'other', type: 'setCanvasSelectedLayer' });
        h.controller.onDocumentChanged();
        h.dispatch({ id: 'stroke', type: 'setCanvasSelectedLayer' });
      },
    ],
    [
      'leaving transform for a tool the user is on',
      (h: ReturnType<typeof requestUnpersisted>) => {
        h.state.tool = 'brush';
        h.controller.onDocumentChanged();
        h.state.tool = 'transform';
      },
    ],
    [
      'another session opening',
      (h: ReturnType<typeof requestUnpersisted>) => {
        h.controller.begin('other');
        h.controller.onDocumentChanged();
        h.controller.cancel();
      },
    ],
    ['disposal', (h: ReturnType<typeof requestUnpersisted>) => h.controller.dispose()],
  ])('stops waiting on %s, silently', (_, end) => {
    const h = requestUnpersisted();
    end(h);
    expect(h.pending()).toBeNull();

    h.persist();
    expect(h.session()).toBeNull();
    expect(h.calls.reportRefusal).not.toHaveBeenCalled();
  });

  it('stops waiting when the layer is removed', () => {
    const h = requestUnpersisted();
    h.dispatch({ ids: ['stroke'], type: 'removeCanvasLayers' });
    h.controller.onDocumentChanged();
    expect(h.pending()).toBeNull();
  });

  it('leaves Escape to the next handler when nothing waits', () => {
    const h = createHarness([other]);
    expect(h.controller.onEscape()).toBe(false);
  });

  it('reports not-ready when the waiting layer’s upload fails with no retry to follow', () => {
    const h = requestUnpersisted();
    h.controller.onUploadFailed('other');
    expect(h.pending()).toBe('stroke');
    expect(h.calls.reportRefusal).not.toHaveBeenCalled();

    h.controller.onUploadFailed('stroke');
    expect(h.pending()).toBeNull();
    expect(h.calls.reportRefusal).toHaveBeenCalledExactlyOnceWith('not-ready');
  });
});

describe('Transform resampling', () => {
  const pixels = (width = 4, height = 4) =>
    createTestStubRasterBackend().createSurface(width, height).ctx.getImageData(0, 0, width, height);
  const image = layerContract('image', 'raster', {
    source: { type: 'image', image: { imageName: 'source.png', width: 4, height: 4 } },
  } as Partial<CanvasLayerContract>);

  it('releases the raster reservation when a pending resample is cancelled', async () => {
    const h = createHarness(paint, {
      resample: (_surface, _size, _mode, signal) =>
        new Promise((_resolve, reject) => {
          signal.addEventListener('abort', () => reject(signal.reason), { once: true });
        }),
    });
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    expect(h.session()?.processing).toBe(true);
    expect(h.releaseRaster).not.toHaveBeenCalled();
    h.controller.cancel();
    await vi.waitFor(() => expect(h.releaseRaster).toHaveBeenCalledOnce());
    expect(h.history.canUndo()).toBe(false);
    expect(h.layer()).toEqual(paint);
  });

  it.each([paint, image])('supersamples $id and restores its source and pixels in one undo step', async (layer) => {
    const resample = vi.fn(() => Promise.resolve(pixels()));
    const h = createHarness(layer, { resample });
    h.controller.begin(layer.id);
    h.controller.update(MOVED);
    h.controller.apply();
    h.controller.apply();
    expect(h.session()?.processing).toBe(true);
    expect(resample).toHaveBeenCalledTimes(1);
    expect(resample.mock.calls[0]).toMatchObject([
      { width: 8, height: 8 },
      { width: 4, height: 4, x: 12, y: 4 },
      'lanczos',
      expect.any(AbortSignal),
      expect.any(Function),
    ]);
    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.layer()?.transform).toMatchObject({ x: 0, y: 0, scaleX: 1 });
    expect(h.layer()).toMatchObject({ source: { type: 'paint', offset: { x: 12, y: 4 } } });
    expect(h.history.entries().past).toEqual(['Transform layer']);
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.layer()).toEqual(layer);
    expect(await h.history.redo()).toEqual({ status: 'applied' });
    expect(h.layer()).toMatchObject({ source: { type: 'paint' } });
    expect(h.calls.restoreCache).toHaveBeenCalledTimes(3);
  });

  it.each(['cancel', 'dispose', 'onReplay', 'onDocumentReplaced'] as const)(
    'discards a late response after %s',
    async (end) => {
      let resolve!: (value: ImageData) => void;
      const result = new Promise<ImageData>((done) => {
        resolve = done;
      });
      const resample = vi.fn<TransformResampler>(() => result);
      const h = createHarness(paint, { resample });
      h.controller.begin(paint.id);
      h.controller.update(MOVED);
      h.controller.apply();
      h.controller[end]();
      expect(resample.mock.calls[0]?.[3].aborted).toBe(true);
      resolve(pixels());
      await result;
      await Promise.resolve();
      expect(h.calls.restoreCache).not.toHaveBeenCalled();
      expect(h.history.canUndo()).toBe(false);
      expect(h.layer()).toEqual(paint);
    }
  );

  it('refuses unloaded image pixels without starting the graph', () => {
    const resample = vi.fn<TransformResampler>();
    const h = createHarness(image, { resample });
    h.caches.get(image.id)!.stale = true;
    h.controller.begin(image.id);
    h.controller.update(MOVED);
    h.controller.apply();
    expect(resample).not.toHaveBeenCalled();
    expect(h.calls.reportRefusal).toHaveBeenCalledWith('not-ready');
    expect(h.session()?.transform).toEqual(MOVED);
  });

  it('keeps the preview recoverable after a failed resize, and permits retry', async () => {
    const resample = vi
      .fn<TransformResampler>()
      .mockRejectedValueOnce(new Error('queue unavailable'))
      .mockResolvedValueOnce(pixels());
    const h = createHarness(paint, { resample });
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    await vi.waitFor(() => expect(h.session()?.processing).toBe(false));
    expect(h.calls.reportRefusal).toHaveBeenCalledWith('not-ready');
    expect(h.session()).toMatchObject({ transform: MOVED, applyFailed: true });
    expect(h.history.canUndo()).toBe(false);
    h.controller.apply();
    expect(h.session()).toMatchObject({
      transform: MOVED,
      processing: true,
      applyFailed: false,
      processingPhase: 'preparing',
    });
    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.history.canUndo()).toBe(true);
  });

  it('does not publish when source pixels changed while the graph ran', async () => {
    let resolve!: (value: ImageData) => void;
    const result = new Promise<ImageData>((done) => {
      resolve = done;
    });
    const h = createHarness(paint, { resample: () => result });
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    h.caches.get(paint.id)!.version++;
    resolve(pixels());
    await result;
    await Promise.resolve();
    expect(h.calls.restoreCache).not.toHaveBeenCalled();
    expect(h.history.canUndo()).toBe(false);
  });
});

describe('resampled detected control', () => {
  it('moves the kept original and undoes the bake as one step', async () => {
    const originalTransform = { rotation: 0, scaleX: 1, scaleY: 1, x: 2, y: 3 };
    const control = {
      ...layerContract('map', 'control'),
      controlType: 'depth',
      detection: { type: 'depth_anything_depth_estimation', settings: {} },
      filter: { type: 'depth_anything_depth_estimation', settings: {} },
      source: { type: 'paint', bitmap: { imageName: 'map.png', width: 4, height: 4 } },
      original: { type: 'image', image: { imageName: 'original.png', width: 4, height: 4 } },
      originalTransform,
    } as CanvasControlLayerContract;
    const resample: TransformResampler = (_, size) =>
      Promise.resolve(
        createTestStubRasterBackend()
          .createSurface(size.width, size.height)
          .ctx.getImageData(0, 0, size.width, size.height)
      );
    const h = createHarness(control, { resample });
    const transform = { ...MOVED, scaleX: 2, scaleY: 2 };
    h.controller.begin(control.id);
    h.controller.update(transform);
    h.controller.apply();
    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(restoreControlOriginal(h.layer() as CanvasControlLayerContract).transform).toEqual(
      composeLayerTransforms(transform, originalTransform)
    );
    expect(h.history.heldAssetRefs().images).toContain('original.png');
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.layer()).toEqual(control);
    expect(await h.history.redo()).toEqual({ status: 'applied' });
    expect(h.history.entries().past).toEqual(['Transform layer']);
  });
});

describe('prepared transform pixels', () => {
  it.each([false, true])(
    'leaves the source, cache and history intact on preparation failure (smoothing %s)',
    async (smoothing) => {
      const resample: TransformResampler = (_, size) =>
        Promise.resolve(
          createTestStubRasterBackend()
            .createSurface(size.width, size.height)
            .ctx.getImageData(0, 0, size.width, size.height)
        );
      const h = createHarness(paint, { resample: smoothing ? resample : undefined });
      const original = h.caches.get(paint.id);
      const prepare = vi.spyOn(h.ctx, 'preparePixels').mockImplementationOnce(() => {
        throw new Error('allocation failed');
      });
      h.controller.begin(paint.id);
      h.controller.update(MOVED);
      h.controller.apply();
      await vi.waitFor(() => expect(prepare).toHaveBeenCalledOnce());
      expect(h.layer()).toEqual(paint);
      expect(h.caches.get(paint.id)).toBe(original);
      expect(h.calls.restoreCache).not.toHaveBeenCalled();
      expect(h.history.canUndo()).toBe(false);
      expect(h.session()?.transform).toEqual(MOVED);
    }
  );

  it('prepares undo and redo before mutating, even when the old cache was evicted', async () => {
    const h = createHarness(paint);
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    const baked = h.layer();
    h.caches.delete(paint.id);
    const prepare = vi.spyOn(h.ctx, 'preparePixels').mockImplementationOnce(() => {
      throw new Error('allocation failed');
    });
    expect(await h.history.undo()).toMatchObject({ status: 'failed' });
    expect(h.layer()).toBe(baked);
    expect(h.caches.get(paint.id)).toBeUndefined();
    expect(h.history.entries().past).toEqual(['Transform layer']);
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.layer()).toEqual(paint);
    const restored = h.caches.get(paint.id);
    prepare.mockImplementationOnce(() => {
      throw new Error('allocation failed');
    });
    expect(await h.history.redo()).toMatchObject({ status: 'failed' });
    expect(h.layer()).toEqual(paint);
    expect(h.caches.get(paint.id)).toBe(restored);
    expect(h.history.entries().future).toEqual(['Transform layer']);
    expect(await h.history.redo()).toEqual({ status: 'applied' });
  });
});

describe('transform progress fencing', () => {
  it('keeps the preview while queued and executing, and ignores callbacks from an abandoned request', async () => {
    let rejectFirst!: (reason: unknown) => void;
    const first = new Promise<ImageData>((_resolve, reject) => {
      rejectFirst = reject;
    });
    let resolveSecond!: (pixels: ImageData) => void;
    const second = new Promise<ImageData>((resolve) => {
      resolveSecond = resolve;
    });
    const resample = vi.fn<TransformResampler>().mockReturnValueOnce(first).mockReturnValueOnce(second);
    const h = createHarness(paint, { resample });
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    const progress = resample.mock.calls[0]![4]!;
    expect(h.session()).toMatchObject({ transform: MOVED, processingPhase: 'preparing' });
    progress('queued');
    expect(h.session()).toMatchObject({ transform: MOVED, processingPhase: 'queued' });
    progress('resampling');
    expect(h.session()).toMatchObject({ transform: MOVED, processingPhase: 'resampling' });
    expect(h.calls.setOverride).toHaveBeenLastCalledWith(paint.id, MOVED);
    h.controller.cancel();
    h.controller.begin(paint.id);
    h.controller.update({ ...MOVED, x: 20 });
    h.controller.apply();
    progress('queued');
    rejectFirst(new Error('Late backend failure'));
    await Promise.resolve();
    await Promise.resolve();
    expect(h.session()).toMatchObject({ transform: { x: 20 }, processingPhase: 'preparing', applyFailed: false });
    expect(h.calls.reportRefusal).not.toHaveBeenCalled();
    resolveSecond(h.backend.createSurface(4, 4).ctx.getImageData(0, 0, 4, 4));
    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.history.entries().past).toEqual(['Transform layer']);
  });
});

describe('resampled publication recovery', () => {
  it.each(['reject', 'rollback', 'gesture'] as const)('retains the preview and retries after %s', async (failure) => {
    const resample: TransformResampler = (_, size) =>
      Promise.resolve(
        createTestStubRasterBackend()
          .createSurface(size.width, size.height)
          .ctx.getImageData(0, 0, size.width, size.height)
      );
    const h = createHarness(paint, { resample });
    const original = h.caches.get(paint.id);
    if (failure === 'gesture') {
      const prepare = h.ctx.preparePixels.bind(h.ctx);
      vi.spyOn(h.ctx, 'preparePixels').mockImplementationOnce((...args) => {
        const prepared = prepare(...args);
        h.publication.gesture = true;
        return prepared;
      });
    } else {
      h.publication.mode = failure;
    }
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    await vi.waitFor(() =>
      expect(h.session()).toMatchObject({ applyFailed: true, processing: false, transform: MOVED })
    );
    expect(h.layer()).toEqual(paint);
    if (failure === 'rollback') {
      expect(h.documentNotifications).toHaveBeenCalledTimes(2);
    }
    expect(h.caches.get(paint.id)).toBe(original);
    expect(h.calls.restoreCache).not.toHaveBeenCalled();
    expect(h.history.entries().past).toEqual([]);
    expect(h.calls.setOverride).not.toHaveBeenLastCalledWith(paint.id, null);
    h.publication.gesture = false;
    h.controller.apply();
    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.history.entries().past).toEqual(['Transform layer']);
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.layer()).toEqual(paint);
  });

  it('cancels on an external replacement notified by the document mirror while waiting', async () => {
    let resolve!: (pixels: ImageData) => void;
    const resample: TransformResampler = () =>
      new Promise((done) => {
        resolve = done;
      });
    const h = createHarness(paint, { resample });
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    h.dispatch({ type: 'replaceCanvasLayer', layerId: paint.id, layer: { ...paint, name: 'External edit' } });
    expect(h.documentNotifications).toHaveBeenCalledOnce();
    expect(h.session()).toBeNull();
    resolve(createTestStubRasterBackend().createSurface(4, 4).ctx.getImageData(0, 0, 4, 4));
    await Promise.resolve();
    expect(h.history.canUndo()).toBe(false);
    expect(h.calls.restoreCache).not.toHaveBeenCalled();
    expect(h.layer()?.name).toBe('External edit');
  });

  it('cancels an unsafe unreverted preview without recording history', async () => {
    const resample: TransformResampler = (_, size) =>
      Promise.resolve(
        createTestStubRasterBackend()
          .createSurface(size.width, size.height)
          .ctx.getImageData(0, 0, size.width, size.height)
      );
    const h = createHarness(paint, { resample });
    h.publication.mode = 'unsafe';
    h.controller.begin(paint.id);
    h.controller.update(MOVED);
    h.controller.apply();
    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.history.canUndo()).toBe(false);
    expect(h.calls.restoreCache).not.toHaveBeenCalled();
    expect(h.calls.setOverride).toHaveBeenLastCalledWith(paint.id, null);
    expect(h.reportMutationFailure).toHaveBeenCalledWith(
      expect.objectContaining({ outcome: 'unreverted' }),
      'Transform layer'
    );
  });
});

describe('TransformEditingController warp session', () => {
  const ARC = { bend: 10, horizontal: 0, orientation: 'horizontal', style: 'arc', vertical: 0 } as const;
  const stretched = (warp: LayerWarp, x: number): LayerWarp => ({
    ...warp,
    quad: [
      { x: 0, y: 0 },
      { x, y: 0 },
      { x, y: 10 },
      { x: 0, y: 10 },
    ],
  });

  it('opens in free mode, without a warp, on a layer that cannot warp', () => {
    const vector = layerContract('vector', 'vector', {
      paths: [
        {
          id: 'p',
          isClosed: false,
          name: null,
          points: [
            { x: 0, y: 0 },
            { x: 8, y: 8 },
          ].map((anchor) => ({ anchor, inHandle: null, outHandle: null, type: 'corner' as const })),
        },
      ],
    } as Partial<CanvasLayerContract>);
    const h = createHarness(vector);
    h.controller.begin('vector', { mode: 'warp' });

    expect(h.session()).toMatchObject({ layerId: 'vector', mode: 'free' });
    expect(h.warp()).toBeNull();
    expect(h.controller.setMode('perspective')).toBe(false);
    expect(h.controller.setWarpGrid(3, 3)).toBe(false);
  });

  it('keeps a live warp request inside the valid set instead of storing it', () => {
    const h = createHarness(shape);
    h.controller.begin('shape', { mode: 'distort' });
    h.controller.updateWarp(stretched(h.warp()!, 200));

    // The warped bounds may span at most eight times the 10 px domain, so the drag stops near 80.
    const warp = h.warp()!;
    expect(isWarpValid(warp)).toBe(true);
    expect(warp.quad[1].x).toBeGreaterThan(79);
    expect(warp.quad[1].x).toBeLessThanOrEqual(80);
  });

  it('records commands as session steps that undo and redo restore with the transform', () => {
    const h = createHarness(shape);
    h.controller.begin('shape');
    h.controller.update(MOVED);
    h.controller.recordStep();
    expect(h.controller.setWarpGrid(3, 3)).toBe(true);
    expect(h.session()).toMatchObject({ canRedo: false, canUndo: true });

    expect(h.controller.undo()).toBe(true);
    expect(h.warp()?.mesh).toBeNull();
    expect(h.session()?.transform).toEqual(MOVED);
    expect(h.controller.undo()).toBe(true);
    expect(h.session()).toMatchObject({ canRedo: true, canUndo: false, transform: shape.transform });
    expect(h.calls.setOverride).toHaveBeenLastCalledWith('shape', shape.transform);
    expect(h.controller.undo()).toBe(false);

    h.controller.redo();
    h.controller.redo();
    expect(h.session()).toMatchObject({ canRedo: false, transform: MOVED });
    expect(meshCols(h.warp()!.mesh!)).toBe(3);
  });

  it('folds preset changes sharing a coalesce key into one step', () => {
    const h = createHarness(shape);
    h.controller.begin('shape', { mode: 'warp' });
    for (const bend of [10, 20, 30]) {
      expect(h.controller.setWarpPreset({ ...ARC, bend }, { coalesceKey: 'bend:1' })).toBe(true);
    }
    for (const bend of [40, 50]) {
      h.controller.setWarpPreset({ ...ARC, bend }, { coalesceKey: 'bend:2' });
    }
    h.controller.setWarpPreset({ ...ARC, bend: 60 });
    h.controller.setWarpPreset({ ...ARC, bend: 70 });

    const bends: (number | undefined)[] = [];
    while (h.controller.undo()) {
      bends.push(h.warp()?.preset?.bend);
    }
    expect(bends).toEqual([60, 50, 30, undefined]);
    expect(isWarpIdentity(h.warp()!)).toBe(true);
  });

  it('keeps only existing anchors selected and drops the armed split when undo removes them', () => {
    const h = createHarness(shape);
    h.controller.begin('shape', { mode: 'warp' });
    h.controller.setWarpGrid(3, 3);
    h.controller.setWarpSelection([15, 0, 0, 99]);
    expect(h.warpEdit().selection).toEqual([0, 15]);
    h.controller.armWarpSplit('vertical');

    h.controller.undo();
    expect(h.warpEdit()).toEqual({ armedSplit: null, selection: [0] });
  });

  it('removes the split lines through the selected anchors and clears the selection', () => {
    const h = createHarness(shape);
    h.controller.begin('shape', { mode: 'warp' });
    h.controller.setWarpGrid(3, 3);
    // Anchor 5 sits on the first interior column and row of the 4 × 4 anchor grid.
    h.controller.setWarpSelection([5]);

    expect(h.controller.removeSelectedWarpSplits()).toBe(true);
    expect(meshCols(h.warp()!.mesh!)).toBe(2);
    expect(h.warpEdit().selection).toEqual([]);
  });

  it('suspends a changed session on a tool switch and resumes it on the unchanged layer', () => {
    const h = createHarness(shape);
    h.controller.begin('shape', { mode: 'warp' });
    h.controller.update(MOVED);
    h.controller.recordStep();
    h.controller.setWarpGrid(3, 3);

    h.controller.onToolSwitch('brush');
    expect(h.session()).toBeNull();
    expect(h.warp()).toBeNull();
    expect(h.calls.setOverride).toHaveBeenLastCalledWith('shape', null);

    h.controller.begin('shape');
    expect(h.session()).toMatchObject({ canUndo: true, mode: 'warp', transform: MOVED });
    expect(meshCols(h.warp()!.mesh!)).toBe(3);
  });

  const SHAPE_RECT = { height: 10, width: 10, x: 0, y: 0 };
  const GROWN = { height: 16, width: 16, x: 0, y: 0 };

  it.each([
    [
      'the layer changed',
      (h: ReturnType<typeof createHarness>) =>
        h.dispatch({ id: 'a', patch: { opacity: 0.5 }, type: 'updateCanvasLayer' }),
      SHAPE_RECT,
    ],
    [
      'Cancel on a later session',
      (h: ReturnType<typeof createHarness>) => {
        h.controller.begin('b');
        h.controller.cancel();
      },
      SHAPE_RECT,
    ],
    // Strokes change the cache, not the contract object, until their upload lands.
    ['a stroke on its pixels', (h: ReturnType<typeof createHarness>) => h.caches.publishPixels('a'), SHAPE_RECT],
    ['its pixels grew', (h: ReturnType<typeof createHarness>) => h.caches.growToRect('a', GROWN), GROWN],
  ])('does not resume after %s', (_, end, domain) => {
    const a = { ...shape, id: 'a' };
    const h = createHarness([a, { ...shape, id: 'b' }]);
    h.controller.begin('a');
    h.controller.update(MOVED);
    h.controller.suspend();
    end(h);

    h.controller.begin('a');
    expect(h.session()).toMatchObject({ canUndo: false, layerId: 'a', transform: a.transform });
    expect(h.warp()).toEqual(createWarp(domain));
  });

  it('moves an open session that never warped to grown content, out of reach of Undo', () => {
    const h = createHarness(shape);
    h.controller.begin('shape');
    h.controller.update(MOVED);
    h.controller.recordStep();

    h.caches.growToRect('shape', GROWN);
    expect(h.session()).toMatchObject({ canUndo: true, layerId: 'shape', transform: MOVED });
    expect(h.warp()).toEqual(createWarp(GROWN));
    h.controller.undo();
    expect(h.warp()).toEqual(createWarp(GROWN));
  });

  it('ends a warped open session once its content leaves the domain, not while it stays inside', () => {
    const h = createHarness(paint);
    h.caches.growToRect('paint', { height: 8, width: 8, x: 0, y: 0 });
    h.controller.begin('paint', { mode: 'distort' });
    const warp = h.warp()!;
    h.controller.updateWarp({ ...warp, quad: [warp.quad[0], warp.quad[1], warp.quad[2], { x: 1, y: 7 }] });
    h.controller.recordStep();

    h.caches.shrinkToRect('paint', { height: 6, width: 6, x: 0, y: 0 });
    expect(h.session()).toMatchObject({ layerId: 'paint' });
    h.caches.growToRect('paint', GROWN);
    expect(h.session()).toBeNull();
    expect(h.warp()).toBeNull();
  });

  it('flips a warped session about the warped frame', () => {
    const h = createHarness(shape);
    h.controller.begin('shape', { mode: 'distort' });
    expect(h.warp()?.domain).toEqual({ height: 10, width: 10, x: 0, y: 0 });
    h.controller.updateWarp(stretched(h.warp()!, 20));
    h.controller.recordStep();

    expect(h.controller.flip('shape', 'horizontal', 'Flip horizontal')).toEqual({ status: 'previewed' });
    expect(h.session()?.transform).toMatchObject({ scaleX: -1, x: 20 });
    h.controller.undo();
    expect(h.session()?.transform).toEqual(shape.transform);
  });
});

describe('warp bake', () => {
  const image = layerContract('image', 'raster', {
    source: { image: { height: 4, imageName: 'photo.png', width: 4 }, type: 'image' },
  } as Partial<CanvasLayerContract>);
  const mask = layerContract('mask', 'inpaint_mask', {
    mask: { bitmap: { height: 4, imageName: 'mask.png', width: 4 }, fill: { color: '#e07575', style: 'diagonal' } },
  } as Partial<CanvasLayerContract>);

  /** Opens a session whose bottom-left corner leans in, so Apply bakes a warp. */
  const warpedSession = (layer: CanvasLayerContract, transform = MOVED) => {
    const h = createHarness(layer);
    h.controller.begin(layer.id, { mode: 'distort' });
    h.controller.update(transform);
    const warp = h.warp()!;
    h.controller.updateWarp({ ...warp, quad: [warp.quad[0], warp.quad[1], warp.quad[2], { x: 1, y: 4 }] });
    h.controller.recordStep();
    return { ...h, bent: h.warp() };
  };

  it('bakes an image layer-local into paint that keeps the session transform, with one entry undo restores', async () => {
    const h = warpedSession(image);
    h.controller.apply();
    expect(h.session()).toMatchObject({ processing: true });

    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.layer()).toMatchObject({ source: { bitmap: null, type: 'paint' }, transform: MOVED });
    expect(h.history.entries().past).toEqual(['Transform layer']);
    expect(h.history.heldAssetRefs().images).toContain('photo.png');
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.layer()).toEqual(image);
    expect(await h.history.redo()).toEqual({ status: 'applied' });
    expect(h.layer()).toMatchObject({ source: { type: 'paint' }, transform: MOVED });
  });

  it('bakes paint into document space with the identity transform and forgets its brush line end', async () => {
    const h = warpedSession(paint);
    h.controller.apply();

    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.layer()?.transform).toEqual({ rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 });
    expect(h.calls.forgetLineEnd).toHaveBeenCalledWith('paint');
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.layer()).toEqual(paint);
    expect(h.calls.restoreCache).toHaveBeenLastCalledWith(
      'paint',
      { height: 4, width: 4, x: 0, y: 0 },
      expect.anything()
    );
  });

  it('gives a mask new coverage, keeping its fill and transform', async () => {
    const h = warpedSession(mask);
    h.controller.apply();

    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.layer()).toMatchObject({
      mask: { bitmap: null, fill: { color: '#e07575', style: 'diagonal' } },
      transform: MOVED,
      type: 'inpaint_mask',
    });
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect(h.layer()).toEqual(mask);
  });

  it('refuses a bake whose memory does not fit before loading anything, keeping the warp', () => {
    const h = warpedSession(paint);
    const load = vi.spyOn(h.warpRaster, 'load');
    h.rasterFits.value = false;
    h.controller.apply();

    expect(h.calls.reportRefusal).toHaveBeenCalledWith('over-budget');
    expect(load).not.toHaveBeenCalled();
    expect(h.readLayerPixels).not.toHaveBeenCalled();
    expect(h.session()).toMatchObject({ layerId: 'paint', transform: MOVED });
    expect(h.warp()).toBe(h.bent);
  });

  it('bakes a 4096² paint layer within 512 MiB beside its cache and preview, refusing past it before any read', async () => {
    const MIB = 1024 * 1024;
    const side = 4096;
    const big = layerContract('big', 'raster', {
      source: { bitmap: { height: side, imageName: 'big.png', width: side }, type: 'paint' },
    } as Partial<CanvasLayerContract>);
    const open = async (otherCacheBytes: number) => {
      const budget = new RasterMemoryBudgetController({ budgetBytes: 512 * MIB });
      budget.setCategoryBytes('base', side * side * 4 + otherCacheBytes);
      budget.trackDetached(WARP_PREVIEW_FULL_PIXELS * 4);
      const memory = { budget, cacheRect: { height: side, width: side, x: 0, y: 0 }, releasePreviewSource: vi.fn() };
      const h = createHarness(big, { memory });
      // The live preview's worker copy of the layer, which the bake must unload before admitting its own.
      const preview = { height: side, pixels: new Uint8ClampedArray(side * side * 4), width: side };
      expect(await h.warpRaster.load('preview', preview)).toBe('ok');
      memory.releasePreviewSource.mockImplementation(() => h.warpRaster.unload('preview'));
      h.controller.begin('big', { mode: 'distort' });
      const warp = h.warp()!;
      h.controller.updateWarp({ ...warp, quad: [warp.quad[0], warp.quad[1], warp.quad[2], { x: 1, y: side }] });
      h.controller.recordStep();
      return { ...h, budget, releasePreviewSource: memory.releasePreviewSource };
    };

    const refused = await open(128 * MIB);
    refused.controller.apply();
    expect(refused.calls.reportRefusal).toHaveBeenCalledWith('over-budget');
    expect(refused.readLayerPixels).not.toHaveBeenCalled();
    expect(refused.budget.snapshot().reservedBytes).toBe(0);
    expect(refused.session()).toMatchObject({ layerId: 'big' });
    expect(refused.session()?.processing).toBeFalsy();

    // 399 MiB of bake and resident pixels plus 64 MiB of other caches fit only once the preview's copy is unloaded.
    const h = await open(64 * MIB);
    h.controller.apply();
    expect(h.releasePreviewSource).toHaveBeenCalledTimes(1);
    await vi.waitFor(() => expect(h.session()).toBeNull(), { timeout: 30_000 });
    expect(h.calls.reportRefusal).not.toHaveBeenCalled();
    expect(h.history.entries().past).toEqual(['Transform layer']);
    expect(h.budget.snapshot().reservedBytes).toBe(0);
  }, 60_000);

  it('keeps the session and its warp when the paint upload lands mid-bake, and lands on retry', async () => {
    const h = warpedSession(paint);
    h.controller.apply();
    h.dispatch({
      id: 'paint',
      source: { bitmap: { height: 4, imageName: 'uploaded.png', width: 4 }, type: 'paint' },
      type: 'updateCanvasLayerSource',
    });

    await vi.waitFor(() => expect(h.session()).toMatchObject({ applyFailed: true, processing: false }));
    expect(h.warp()).toBe(h.bent);
    expect(h.calls.reportRefusal).toHaveBeenCalledWith('not-ready');
    expect(h.history.canUndo()).toBe(false);

    h.controller.apply();
    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.history.entries().past).toEqual(['Transform layer']);
  });

  it('ends the session once a bake that did not land finds content outside the domain, so Retry cannot use it', async () => {
    const h = warpedSession(paint);
    h.controller.apply();
    h.caches.growToRect('paint', { height: 16, width: 16, x: 0, y: 0 });
    expect(h.session()).toMatchObject({ processing: true });

    await vi.waitFor(() => expect(h.session()).toBeNull());
    expect(h.warp()).toBeNull();
    expect(h.history.canUndo()).toBe(false);
  });

  it('aborts the bake and suspends the warped session when the user leaves mid-bake', async () => {
    const h = warpedSession(paint);
    h.controller.apply();
    expect(h.session()).toMatchObject({ processing: true });

    h.controller.onToolSwitch('brush');
    expect(h.session()).toBeNull();
    await new Promise((resolve) => {
      setTimeout(resolve, 20);
    });
    expect(h.history.canUndo()).toBe(false);
    expect(h.calls.reportRefusal).not.toHaveBeenCalled();

    h.controller.begin('paint');
    expect(h.session()).toMatchObject({ canUndo: true, layerId: 'paint', mode: 'distort', transform: MOVED });
    expect(h.session()?.processing || h.session()?.applyFailed).toBeFalsy();
    expect(h.warp()).toEqual(h.bent);
  });

  it('aborts the worker job and unloads its source on Cancel', async () => {
    const h = warpedSession(paint);
    const render = vi.spyOn(h.warpRaster, 'render');
    const unload = vi.spyOn(h.warpRaster, 'unload');
    h.controller.apply();
    // Microtasks only: a timer-paced wait would let the inline render finish first.
    while (render.mock.calls.length === 0) {
      await Promise.resolve();
    }
    const [key, request] = render.mock.calls[0]!;

    h.controller.cancel();
    expect(request.signal?.aborted).toBe(true);
    await vi.waitFor(() => expect(unload).toHaveBeenCalledWith(key));
    expect(h.layer()).toEqual(paint);
    expect(h.history.canUndo()).toBe(false);
  });
});
