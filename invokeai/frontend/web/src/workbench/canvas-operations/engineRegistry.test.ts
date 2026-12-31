import type {
  CanvasControlLayerContract,
  CanvasDocumentContractV3,
  CanvasRegionalGuidanceLayerContract,
} from '@workbench/canvas-engine/contracts';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { getDocumentLeaves } from '@workbench/canvas-engine/api';
import {
  documentFrom,
  layerContract,
  stacksFrom,
} from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createBitmapStore } from '@workbench/canvas-engine/document/bitmapStore';
import { stackTopAnchor } from '@workbench/canvas-engine/document/insertionAnchors.testStub';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import {
  createCompositeDedupeCache,
  executeControlComposite,
  executeRegionalMaskComposite,
} from '@workbench/canvas-operations/compositeForGeneration';
import {
  planControlComposites,
  planRegionalMaskComposites,
} from '@workbench/canvas-operations/generationCompositePlan';
import { createEmptyCanvasDocument } from '@workbench/canvasMigration';
import { applyCanvasProjectMutation } from '@workbench/canvasProjectMutations';
import { createLiveCanvasEngines } from '@workbench/projects/projectAssets';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { describe, expect, it, vi } from 'vitest';

import type { EngineDeps, RegistryTimers } from './engineRegistry';

import { createCanvasEngine } from './createCanvasEngine';
import {
  createEngineRegistry as createRegistry,
  getCanvasEngine,
  getOrCreateEngine as acquireDefault,
  isBlankCanvasDocument,
  releaseEngine,
} from './engineRegistry';
import { TOOL_MEMORY_WRITE_DELAY_MS } from './toolMemory';

const getOrCreateEngine = (projectId: string, deps: EngineDeps) => acquireDefault(projectId, deps, createCanvasEngine);

const createEngineRegistry = (options?: Parameters<typeof createRegistry>[0]) => {
  const registry = createRegistry(options);
  return {
    ...registry,
    getOrCreateEngine: (projectId: string, deps: EngineDeps) =>
      registry.getOrCreateEngine(projectId, deps, createCanvasEngine),
    prepareEngine: (projectId: string, deps: EngineDeps) => registry.prepareEngine(projectId, deps, createCanvasEngine),
  };
};

const createDeferred = <T>() => {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
};

const drainUntil = async (predicate: () => boolean, maxTicks = 50): Promise<void> => {
  for (let tick = 0; tick < maxTicks && !predicate(); tick += 1) {
    await Promise.resolve();
  }
};

const createFakeDeps = (): EngineDeps => {
  let project = createInitialWorkbenchState().projects[0]!;
  const listeners = new Set<() => void>();
  return {
    backend: createTestStubRasterBackend(),
    ensureProjectOnServer: () => Promise.resolve(),
    imageResolver: () => Promise.resolve(new Blob()),
    mutationPort: {
      commitEdit: () => undefined,
      dispatch: (mutation) => {
        const before = project.canvas;
        project = applyCanvasProjectMutation(project, mutation);
        for (const listener of listeners) {
          listener();
        }
        return project.canvas !== before;
      },
      getCanvasState: () => project.canvas,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    },
    reportError: vi.fn(),
  };
};

const controlLayer = (id: string): CanvasControlLayerContract => ({
  adapter: {
    beginEndStepPct: [0, 1],
    controlMode: 'balanced',
    kind: 'controlnet',
    model: null,
    weight: 0.75,
  },
  blendMode: 'normal',
  id,
  isEnabled: true,
  isLocked: false,
  name: id,
  opacity: 1,
  source: { image: { height: 64, imageName: `${id}.png`, width: 64 }, type: 'image' },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'control',
  withTransparencyEffect: true,
});

const regionalLayer = (id: string): CanvasRegionalGuidanceLayerContract => ({
  autoNegative: false,
  blendMode: 'normal',
  id,
  isEnabled: true,
  isLocked: false,
  mask: {
    bitmap: { height: 64, imageName: `${id}-mask.png`, width: 64 },
    fill: { color: '#ff0000', style: 'solid' },
  },
  name: id,
  negativePrompt: null,
  opacity: 1,
  positivePrompt: 'regional prompt',
  referenceImages: [],
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'regional_guidance',
});

const invocationDocument = (): CanvasDocumentContractV3 => ({
  background: 'transparent',
  bbox: { height: 64, width: 64, x: 0, y: 0 },
  height: 64,
  stacks: stacksFrom([controlLayer('control-a'), regionalLayer('regional-a')]),
  selectedLayerId: 'control-a',
  version: 3,
  width: 64,
});

const createFakeTimers = (): { timers: RegistryTimers; flush: () => void; pending: () => number } => {
  let nextHandle = 0;
  const scheduled = new Map<number, () => void>();
  return {
    flush: () => {
      const callbacks = [...scheduled.values()];
      scheduled.clear();
      for (const callback of callbacks) {
        callback();
      }
    },
    pending: () => scheduled.size,
    timers: {
      clearTimeout: (handle) => {
        scheduled.delete(handle);
      },
      setTimeout: (handler) => {
        nextHandle += 1;
        scheduled.set(nextHandle, handler);
        return nextHandle;
      },
    },
  };
};

describe('createEngineRegistry', () => {
  it('disposes the process registry synchronously when its account expires', () => {
    accountLifecycle.activate('user-a');
    const liveEngines = createLiveCanvasEngines();
    expect(getCanvasEngine('shared-project-id')).toBeUndefined();
    const engine = getOrCreateEngine('shared-project-id', { ...createFakeDeps(), liveEngines });
    const dispose = vi.spyOn(engine.lifecycle, 'dispose');
    expect(getCanvasEngine('shared-project-id')).toBe(engine);
    expect(liveEngines.heldAssets('shared-project-id')).toEqual({ images: [], videos: [] });
    releaseEngine('shared-project-id');
    expect(getCanvasEngine('shared-project-id')).toBe(engine);

    accountLifecycle.invalidate();

    expect(getCanvasEngine('shared-project-id')).toBeUndefined();
    expect(liveEngines.heldAssets('shared-project-id')).toBeUndefined();
    expect(dispose).toHaveBeenCalledOnce();
  });

  it('does not expose an isolated registry through the default engine lookup', () => {
    const registry = createEngineRegistry();
    try {
      const engine = registry.getOrCreateEngine('isolated-project', createFakeDeps());
      expect(registry.getEngine('isolated-project')).toBe(engine);
      expect(getCanvasEngine('isolated-project')).toBeUndefined();
    } finally {
      registry.disposeAll();
    }
  });

  it('keeps a released engine for its own Workbench but replaces it for a remounted one', () => {
    const { flush, timers } = createFakeTimers();
    const registry = createEngineRegistry({ timers });
    const first = createLiveCanvasEngines();
    const second = createLiveCanvasEngines();
    const onHeldChange = vi.fn();
    first.subscribe(onHeldChange);

    const engine = registry.getOrCreateEngine('p1', { ...createFakeDeps(), liveEngines: first });
    registry.releaseEngine('p1');
    expect(registry.getOrCreateEngine('p1', { ...createFakeDeps(), liveEngines: first })).toBe(engine);
    registry.releaseEngine('p1');
    const dispose = vi.spyOn(engine.lifecycle, 'dispose');
    onHeldChange.mockClear();

    const replacement = registry.getOrCreateEngine('p1', { ...createFakeDeps(), liveEngines: second });
    expect(replacement).not.toBe(engine);
    expect(dispose).toHaveBeenCalledOnce();
    expect(first.heldAssets('p1')).toBeUndefined();
    expect(onHeldChange).toHaveBeenCalled();
    expect(second.heldAssets('p1')).toEqual({ images: [], videos: [] });
    flush();
    expect(registry.getEngine('p1')).toBe(replacement);
    registry.disposeAll();
  });

  it('refuses an engine another Workbench still uses instead of sharing or replacing it', () => {
    const registry = createEngineRegistry();
    const first = createLiveCanvasEngines();
    const engine = registry.getOrCreateEngine('p1', { ...createFakeDeps(), liveEngines: first });

    expect(() =>
      registry.getOrCreateEngine('p1', { ...createFakeDeps(), liveEngines: createLiveCanvasEngines() })
    ).toThrow(/another Workbench/);
    expect(registry.getEngine('p1')).toBe(engine);
    expect(first.heldAssets('p1')).toEqual({ images: [], videos: [] });
    registry.disposeAll();
  });

  it('returns the same instance per project id and distinct instances across ids', () => {
    const registry = createEngineRegistry();
    const deps = createFakeDeps();

    const first = registry.getOrCreateEngine('p1', deps);
    const again = registry.getOrCreateEngine('p1', deps);
    const other = registry.getOrCreateEngine('p2', deps);

    expect(again).toBe(first);
    expect(other).not.toBe(first);
    expect(registry.getEngine('p1')).toBe(first);

    first.lifecycle.dispose();
    other.lifecycle.dispose();
  });

  it('keeps everything of the canvas opened last until another one opens, not merely is prepared', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    const engine = registry.getOrCreateEngine('p1', createFakeDeps());
    const releasePixels = vi.spyOn(engine.lifecycle, 'releaseReconstructible');
    const settle = () =>
      new Promise<void>((resolve) => {
        setTimeout(resolve);
      });

    registry.releaseEngine('p1');
    await settle();
    expect(fakeTimers.pending()).toBe(0);
    expect(releasePixels).not.toHaveBeenCalled();

    registry.getOrCreateEngine('p2', createFakeDeps());
    await settle();
    expect(releasePixels).toHaveBeenCalledOnce();
    fakeTimers.flush();
    await settle();
    expect(registry.getEngine('p1')).toBeUndefined();

    registry.releaseEngine('p2');
    registry.prepareEngine('p3', createFakeDeps());
    const prepared = registry.peekEngine('p3', undefined);
    expect(prepared).toBeDefined();
    await settle();
    expect(fakeTimers.pending()).toBe(0);
    expect(registry.getOrCreateEngine('p3', createFakeDeps())).toBe(prepared);
    fakeTimers.flush();
    await settle();
    expect(registry.getEngine('p2')).toBeUndefined();
    registry.disposeAll();
  });

  it('retires the last canvas with its Workbench', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    const liveEngines = createLiveCanvasEngines();
    registry.getOrCreateEngine('p1', { ...createFakeDeps(), liveEngines });
    registry.releaseEngine('p1');

    liveEngines.close();
    fakeTimers.flush();
    await drainUntil(() => registry.getEngine('p1') === undefined);
    expect(registry.getEngine('p1')).toBeUndefined();
  });

  it('keeps retrying when an upload fails after its grace period', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    const engine = registry.getOrCreateEngine('p1', createFakeDeps());
    const upload = createDeferred<'cooled' | 'dirty'>();
    const beginCooldown = vi
      .spyOn(engine.lifecycle, 'beginCooldown')
      .mockReturnValueOnce(upload.promise)
      .mockResolvedValueOnce('dirty');

    registry.releaseEngine('p1');
    registry.getOrCreateEngine('p2', createFakeDeps());
    fakeTimers.flush();
    upload.resolve('dirty');
    await drainUntil(() => beginCooldown.mock.calls.length === 2);
    fakeTimers.flush();
    await drainUntil(() => beginCooldown.mock.calls.length === 3);
    fakeTimers.flush();
    await drainUntil(() => registry.getEngine('p1') === undefined);
    expect(registry.getEngine('p1')).toBeUndefined();
    registry.disposeAll();
  });

  it('disposes the engine of a closed project, at once when idle and otherwise with its last lease', () => {
    const registry = createEngineRegistry({ timers: createFakeTimers().timers });
    const open = (projectId: string) => {
      const deps = createFakeDeps();
      const { dispatch, getCanvasState } = deps.mutationPort;
      let isClosed = false;
      const port = { ...deps.mutationPort, getCanvasState: () => (isClosed ? null : getCanvasState()) };
      registry.getOrCreateEngine(projectId, { ...deps, mutationPort: port });
      return () => {
        isClosed = true;
        dispatch({ document: createEmptyCanvasDocument(), type: 'replaceCanvasDocument' });
      };
    };

    const closeIdle = open('idle');
    registry.releaseEngine('idle');
    closeIdle();
    expect(registry.getEngine('idle')).toBeUndefined();

    open('shown')();
    expect(registry.getEngine('shown')).toBeDefined();
    registry.releaseEngine('shown');
    expect(registry.getEngine('shown')).toBeUndefined();
  });

  it('starts a blank canvas with nothing selected on the Brush, and one with content or a selected mask on View', () => {
    const registry = createEngineRegistry();
    expect(registry.getOrCreateEngine('blank', createFakeDeps()).interaction.get('activeTool')).toBe('brush');
    const deps = createFakeDeps();
    deps.mutationPort.dispatch({ document: documentFrom([layerContract('r1')]), type: 'replaceCanvasDocument' });
    expect(registry.getOrCreateEngine('painted', deps).interaction.get('activeTool')).toBe('view');
    // Older projects keep their empty inpaint mask selected: a first stroke must not paint it unasked.
    const maskDeps = createFakeDeps();
    const blank = createEmptyCanvasDocument();
    const mask = layerContract('mask', 'inpaint_mask');
    maskDeps.mutationPort.dispatch({
      document: { ...blank, selectedLayerId: mask.id, stacks: stacksFrom([mask]) },
      type: 'replaceCanvasDocument',
    });
    expect(isBlankCanvasDocument(maskDeps.mutationPort.getCanvasState()!.document)).toBe(true);
    expect(registry.getOrCreateEngine('selected-mask', maskDeps).interaction.get('activeTool')).toBe('view');
    registry.disposeAll();
  });

  it('hands a disposed engine’s tool, bookmark and dropped undo steps to its project’s next engine', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ gracePeriodMs: 30_000, timers: fakeTimers.timers });
    const deps = createFakeDeps();
    const engine = registry.getOrCreateEngine('p1', deps);
    engine.tools.setTool('eraser');
    engine.interaction.set('layerQuickSwitch', { bookmarkedLayerId: 'kept', previousLayerId: null });
    const bbox = deps.mutationPort.getCanvasState()!.document.bbox;
    for (const x of [8, 16]) {
      engine.layers.commitStructural(
        'Move frame',
        { bbox: { ...bbox, x }, type: 'setCanvasBbox' },
        {
          bbox,
          type: 'setCanvasBbox',
        }
      );
    }
    expect(engine.history.getEntries().dropped).toBeUndefined();

    registry.releaseEngine('p1');
    registry.getOrCreateEngine('other', createFakeDeps());
    fakeTimers.flush();
    await drainUntil(() => registry.getEngine('p1') === undefined);
    expect(registry.getEngine('p1')).toBeUndefined();

    const next = registry.getOrCreateEngine('p1', deps);
    expect(next).not.toBe(engine);
    expect(next.interaction.get('activeTool')).toBe('eraser');
    expect(next.interaction.get('layerQuickSwitch').bookmarkedLayerId).toBe('kept');
    expect(next.history.getEntries().dropped).toBe(2);
    // Only the engine that followed the disposal says so; another project's engine dropped nothing.
    expect(registry.getOrCreateEngine('p2', createFakeDeps()).history.getEntries().dropped).toBeUndefined();
    // Clearing the history ends the note with the steps it was about.
    next.history.clearHistory();
    expect(next.history.getEntries().dropped).toBeUndefined();
    registry.disposeAll();
  });

  it.each(['sam', 'transform'] as const)('reopens a canvas closed on the %s tool on View', async (tool) => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ gracePeriodMs: 30_000, timers: fakeTimers.timers });
    const deps = createFakeDeps();
    deps.mutationPort.dispatch({ document: documentFrom([layerContract('r1')]), type: 'replaceCanvasDocument' });
    const engine = registry.getOrCreateEngine('p1', deps);
    engine.tools.setTool(tool);
    expect(engine.interaction.get('activeTool')).toBe(tool);

    registry.releaseEngine('p1');
    registry.getOrCreateEngine('other', createFakeDeps());
    fakeTimers.flush();
    await drainUntil(() => registry.getEngine('p1') === undefined);

    expect(registry.getOrCreateEngine('p1', deps).interaction.get('activeTool')).toBe('view');
    registry.disposeAll();
  });

  it('picks the tool of a prepared canvas when it opens, and keeps one unopened canvas at most', async () => {
    const registry = createEngineRegistry({ timers: createFakeTimers().timers });
    const deps = createFakeDeps();

    registry.getOrCreateEngine('left', createFakeDeps());
    const releasePixels = vi.spyOn(registry.getEngine('left')!.lifecycle, 'releaseReconstructible');
    registry.releaseEngine('left');
    registry.prepareEngine('p1', createFakeDeps());
    registry.prepareEngine('p2', deps);
    await Promise.resolve();
    expect(registry.peekEngine('p1', undefined)).toBeUndefined();
    expect(releasePixels).not.toHaveBeenCalled();

    const prepared = registry.peekEngine('p2', undefined)!;
    expect(registry.getEngine('p2')).toBeUndefined();
    deps.mutationPort.dispatch({ document: documentFrom([layerContract('r1')]), type: 'replaceCanvasDocument' });
    expect(registry.getOrCreateEngine('p2', deps)).toBe(prepared);
    expect(prepared.interaction.get('activeTool')).toBe('view');

    prepared.tools.setTool('eraser');
    registry.prepareEngine('p2', deps);
    registry.releaseEngine('p2');
    expect(registry.getOrCreateEngine('p2', deps).interaction.get('activeTool')).toBe('eraser');
    registry.disposeAll();
  });

  it('records a frame resize asked for outside the canvas as one canvas undo step', () => {
    const registry = createEngineRegistry();
    const liveEngines = createLiveCanvasEngines();
    const deps = createFakeDeps();
    const engine = registry.getOrCreateEngine('p1', { ...deps, liveEngines });
    const from = deps.mutationPort.getCanvasState()!.document.bbox;
    const to = { ...from, width: from.width / 2, x: from.width / 4 };

    expect(liveEngines.commitFrame('p1', from, to, 'Resize frame')).toBe(true);
    expect(deps.mutationPort.getCanvasState()!.document.bbox).toEqual(to);
    expect(engine.history.getEntries().past).toEqual(['Resize frame']);
    registry.disposeAll();
  });

  it('retains a dirty engine and retries cooldown before releasing and disposing it', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ gracePeriodMs: 30_000, timers: fakeTimers.timers });
    const engine = registry.getOrCreateEngine('p1', createFakeDeps());
    const disposeSpy = vi.spyOn(engine.lifecycle, 'dispose');
    const releasePixels = vi.spyOn(engine.lifecycle, 'releaseReconstructible');
    const cooldownSpy = vi
      .spyOn(engine.lifecycle, 'beginCooldown')
      .mockResolvedValueOnce('dirty')
      .mockResolvedValueOnce('cooled');

    registry.releaseEngine('p1');
    registry.getOrCreateEngine('p2', createFakeDeps());
    await Promise.resolve();
    await Promise.resolve();
    releasePixels.mockClear();
    fakeTimers.flush();
    await Promise.resolve();
    await Promise.resolve();

    expect(registry.getEngine('p1')).toBe(engine);
    expect(releasePixels).toHaveBeenCalledOnce();
    expect(disposeSpy).not.toHaveBeenCalled();
    expect(cooldownSpy).toHaveBeenCalledTimes(2);
    expect(fakeTimers.pending()).toBe(1);

    fakeTimers.flush();
    await Promise.resolve();
    await Promise.resolve();

    expect(registry.getEngine('p1')).toBeUndefined();
    expect(disposeSpy).toHaveBeenCalledOnce();
  });

  it('keeps tool options in step between a warm engine and the canvas opened meanwhile (A, B, back to A)', () => {
    vi.useFakeTimers();
    try {
      let stored: Readonly<Record<string, unknown>> = {};
      const listeners = new Set<() => void>();
      const toolMemory: NonNullable<EngineDeps['toolMemory']> = {
        read: () => stored,
        subscribe: (listener) => {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
        // As the preferences store does: the changed tools merge into the stored record.
        write: (changed) => {
          stored = { ...stored, ...changed };
          listeners.forEach((listener) => listener());
        },
      };
      const registry = createEngineRegistry({ timers: createFakeTimers().timers });
      const a = registry.getOrCreateEngine('a', { ...createFakeDeps(), toolMemory });
      a.interaction.set('brushOptions', { ...a.interaction.get('brushOptions'), size: 64 });
      vi.advanceTimersByTime(TOOL_MEMORY_WRITE_DELAY_MS);
      registry.releaseEngine('a');

      const b = registry.getOrCreateEngine('b', { ...createFakeDeps(), toolMemory });
      expect(b.interaction.get('brushOptions').size).toBe(64);
      b.interaction.set('shapeOptions', { ...b.interaction.get('shapeOptions'), strokeWidth: 9 });
      vi.advanceTimersByTime(TOOL_MEMORY_WRITE_DELAY_MS);
      registry.releaseEngine('b');

      // Still warm: A is reused, with B's shape, and B's save kept A's brush.
      expect(registry.getOrCreateEngine('a', { ...createFakeDeps(), toolMemory })).toBe(a);
      expect(a.interaction.get('shapeOptions').strokeWidth).toBe(9);
      expect(stored).toMatchObject({ brush: { size: 64 }, shape: { strokeWidth: 9 } });
      registry.disposeAll();
    } finally {
      vi.useRealTimers();
    }
  });

  it('cancels the pending disposal when the engine is re-acquired', () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    const engine = registry.getOrCreateEngine('p1', createFakeDeps());
    const disposeSpy = vi.spyOn(engine.lifecycle, 'dispose');
    const activateSpy = vi.spyOn(engine.lifecycle, 'activate');

    registry.getOrCreateEngine('p2', createFakeDeps());
    registry.releaseEngine('p1');
    expect(fakeTimers.pending()).toBe(1);

    const reacquired = registry.getOrCreateEngine('p1', createFakeDeps());
    expect(reacquired).toBe(engine);
    expect(fakeTimers.pending()).toBe(0);
    expect(activateSpy).toHaveBeenCalledOnce();

    fakeTimers.flush();
    expect(disposeSpy).not.toHaveBeenCalled();

    registry.disposeAll();
  });

  it('synchronously disposes every active and cooling engine', () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    const cooling = registry.getOrCreateEngine('cooling', createFakeDeps());
    const active = registry.getOrCreateEngine('active', createFakeDeps());
    const activeDispose = vi.spyOn(active.lifecycle, 'dispose');
    const coolingDispose = vi.spyOn(cooling.lifecycle, 'dispose');

    registry.releaseEngine('cooling');
    expect(fakeTimers.pending()).toBe(1);

    registry.disposeAll();

    expect(registry.getEngine('active')).toBeUndefined();
    expect(registry.getEngine('cooling')).toBeUndefined();
    expect(fakeTimers.pending()).toBe(0);
    expect(activeDispose).toHaveBeenCalledOnce();
    expect(coolingDispose).toHaveBeenCalledOnce();
  });

  it('continues disposing account-owned engines after one disposal fails', () => {
    const registry = createEngineRegistry();
    const first = registry.getOrCreateEngine('first', createFakeDeps());
    const second = registry.getOrCreateEngine('second', createFakeDeps());
    const failure = new Error('first engine cleanup failed');
    const firstDispose = vi.spyOn(first.lifecycle, 'dispose').mockImplementationOnce(() => {
      throw failure;
    });
    const secondDispose = vi.spyOn(second.lifecycle, 'dispose');

    expect(() => registry.disposeAll()).toThrow(failure);

    expect(firstDispose).toHaveBeenCalledOnce();
    expect(secondDispose).toHaveBeenCalledOnce();
    expect(registry.getEngine('first')).toBeUndefined();
    expect(registry.getEngine('second')).toBeUndefined();
  });

  it('continues control and regional composites from a detached snapshot after a project switch', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    const projectADeps = createFakeDeps();
    projectADeps.mutationPort.dispatch({ document: invocationDocument(), type: 'replaceCanvasDocument' });
    const projectAEngine = registry.getOrCreateEngine('project-a', projectADeps);
    const documentSnapshot = projectAEngine.document.captureSnapshot();
    expect(documentSnapshot).not.toBeNull();

    const capture = await projectAEngine.exports.captureRasterSnapshot(documentSnapshot!, ['control-a', 'regional-a']);
    expect(capture.status).toBe('ok');
    if (capture.status !== 'ok') {
      throw new Error('Expected a detached raster snapshot');
    }

    registry.releaseEngine('project-a');
    const projectBEngine = registry.getOrCreateEngine('project-b', createFakeDeps());
    await drainUntil(() => projectAEngine.lifecycle.getLifecycleState() === 'cool');

    expect(projectAEngine.lifecycle.getLifecycleState()).toBe('cool');
    expect(registry.getEngine('project-a')).toBe(projectAEngine);
    expect(registry.getEngine('project-b')).toBe(projectBEngine);
    expect(capture.snapshot.layerSurfaces.size).toBe(2);

    const frozenDocument = capture.snapshot.canvas.document;
    const controlPlan = planControlComposites(frozenDocument, frozenDocument.bbox)[0];
    const regionalPlan = planRegionalMaskComposites(frozenDocument, frozenDocument.bbox)[0];
    expect(controlPlan).toBeDefined();
    expect(regionalPlan).toBeDefined();

    const surfaceRequests: string[] = [];
    const uploadImage = vi.fn((blob: Blob) => {
      void blob;
      return Promise.resolve({ height: 64, imageName: `snapshot-${surfaceRequests.length}.png`, width: 64 });
    });
    const executorDeps = {
      ...projectAEngine.exports.getCompositeExecutorDeps(),
      dedupe: createCompositeDedupeCache(),
      getLayerSurface: (layerId: string) => {
        surfaceRequests.push(layerId);
        const detached = capture.snapshot.layerSurfaces.get(layerId);
        if (!detached) {
          throw new Error(`Detached snapshot is missing ${layerId}`);
        }
        return Promise.resolve({ ...detached, release: () => undefined });
      },
      hashBlob: (blob: Blob) => blob.text(),
      uploadImage,
    };

    await executeControlComposite(controlPlan!.entry, executorDeps);
    await executeRegionalMaskComposite(regionalPlan!.entry, executorDeps);

    expect(surfaceRequests).toEqual(['control-a', 'regional-a']);
    expect(uploadImage).toHaveBeenCalledTimes(1);
    expect(capture.snapshot.layerSurfaces.size).toBe(2);

    capture.snapshot.release();
    registry.releaseEngine('project-b');
    fakeTimers.flush();
    await drainUntil(
      () => registry.getEngine('project-a') === undefined && registry.getEngine('project-b') === undefined
    );
  });

  it('keeps a pending bitmap upload alive when the engine reaches zero references and is reacquired', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    let project = createInitialWorkbenchState().projects[0]!;
    project = applyCanvasProjectMutation(project, {
      document: createEmptyCanvasDocument(),
      type: 'replaceCanvasDocument',
    });
    project = applyCanvasProjectMutation(project, {
      anchor: stackTopAnchor(project.id),
      layer: {
        blendMode: 'normal',
        id: 'pending-layer',
        isEnabled: true,
        isLocked: false,
        name: 'Pending layer',
        opacity: 1,
        source: { bitmap: null, type: 'paint' },
        transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
        type: 'raster',
      },
      type: 'addCanvasLayer',
    });
    const listeners = new Set<() => void>();
    const mutationPort = {
      commitEdit: () => undefined,
      dispatch: (mutation: Parameters<typeof applyCanvasProjectMutation>[1]) => {
        const before = project.canvas;
        project = applyCanvasProjectMutation(project, mutation);
        for (const listener of listeners) {
          listener();
        }
        return project.canvas !== before;
      },
      getCanvasState: () => project.canvas,
      subscribe: (listener: () => void) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const uploaded = createDeferred<{ height: number; imageName: string; width: number }>();
    const uploadImage = vi.fn(() => uploaded.promise);
    const surface = createTestStubRasterBackend().createSurface(8, 8);
    const bitmapStore = createBitmapStore({
      debounceMs: 60_000,
      dispatch: mutationPort.dispatch,
      encodeSurface: () => Promise.resolve(new Blob(['pending-pixels'], { type: 'image/png' })),
      getLayerSource: () => {
        const layer = getDocumentLeaves(project.canvas.document).find((candidate) => candidate.id === 'pending-layer');
        return layer?.type === 'raster' && layer.source.type === 'paint' ? layer.source : null;
      },
      getLayerSurface: () => ({ offset: { x: 0, y: 0 }, surface }),
      hashBlob: () => Promise.resolve('pending-pixels'),
      uploadImage,
    });
    const deps: EngineDeps = {
      backend: createTestStubRasterBackend(),
      bitmapStore,
      ensureProjectOnServer: () => Promise.resolve(),
      imageResolver: () => Promise.resolve(new Blob()),
      mutationPort,
      reportError: vi.fn(),
    };
    const engine = registry.getOrCreateEngine(project.id, deps);
    bitmapStore.markLayerDirty('pending-layer');

    registry.releaseEngine(project.id);
    await drainUntil(() => uploadImage.mock.calls.length === 1);

    const reacquired = registry.getOrCreateEngine(project.id, deps);
    expect(reacquired).toBe(engine);

    uploaded.resolve({ height: 8, imageName: 'persisted-after-reacquire.png', width: 8 });
    await bitmapStore.flushPendingUploads();

    const layer = getDocumentLeaves(project.canvas.document).find((candidate) => candidate.id === 'pending-layer');
    expect(layer?.type === 'raster' && layer.source.type === 'paint' ? layer.source.bitmap?.imageName : null).toBe(
      'persisted-after-reacquire.png'
    );
    engine.lifecycle.dispose();
  });

  it('only schedules disposal when the last reference is released', async () => {
    const fakeTimers = createFakeTimers();
    const registry = createEngineRegistry({ timers: fakeTimers.timers });
    const deps = createFakeDeps();

    registry.getOrCreateEngine('p1', deps);
    registry.getOrCreateEngine('p1', deps);
    registry.getOrCreateEngine('p2', deps);

    registry.releaseEngine('p1');
    expect(fakeTimers.pending()).toBe(0);

    registry.releaseEngine('p1');
    expect(fakeTimers.pending()).toBe(1);

    fakeTimers.flush();
    await Promise.resolve();
    await Promise.resolve();
    expect(registry.getEngine('p1')).toBeUndefined();
  });
});
