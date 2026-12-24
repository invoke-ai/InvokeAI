import type { SocketHub } from '@platform/transport/socketHub';
import type { CanvasRecallControlDetectionDeps } from '@workbench/canvas-operations/api';
import type { WorkbenchState } from '@workbench/projectContracts';
import type { WorkbenchQueueItem } from '@workbench/queueHistoryContracts';
import type { WorkbenchCommands } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { ensureGalleryBoardDestinations } from '@features/gallery/queries';
import { queryClient } from '@platform/query/client';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import {
  getDocumentLeaves,
  isControlMapCurrent,
  needsControlDetection,
  nextMaskFillColor,
} from '@workbench/canvas-engine/api';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { createCanvasEngine } from '@workbench/canvas-operations/createCanvasEngine';
import { getOrCreateEngine, releaseEngine } from '@workbench/canvas-operations/engineRegistry';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { CONTROL_ADAPTER_DEFAULTS } from '@workbench/controlAdapters';
import { createLiveCanvasEngines } from '@workbench/projects/projectAssets';
import { runNotificationUndo } from '@workbench/shell/notifications/undoRegistry';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  CANVAS_RECALL_REQUESTED_EVENT,
  CANVAS_RECALL_RESULT_EVENT,
  createCanvasRecallRequestRuntime,
} from './canvasRecallRequestRuntime';

const listedBoards = vi.hoisted(() => ({ ids: ['board-7'] }));
const installedModels = vi.hoisted(() => ({ models: [] as Record<string, unknown>[] }));

vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  // What the server holds at the time: boards, installed models and the capability table; other reads (Uncategorized
  // totals, missing models) find nothing.
  apiFetchJson: async (path: string) => {
    if (path.startsWith('/api/v1/boards/')) {
      return listedBoards.ids.map((id) => ({
        archived: false,
        asset_count: 0,
        board_id: id,
        board_name: id,
        cover_image_name: null,
        image_count: 0,
        video_count: 0,
      }));
    }
    if (path === '/api/v2/models/') {
      return { models: installedModels.models };
    }
    if (path === '/api/v2/models/capabilities') {
      return (await import('@features/models/core/architectureCapabilities.testing')).architectureCapabilitiesFixture;
    }
    return { total: 0 };
  },
}));

type SocketHandler = (payload: never) => void;

const t = ((key: string) => key) as unknown as TFunction;

const request = (overrides: Record<string, unknown> = {}) => ({
  bbox: null,
  board_id: null,
  fit_viewport: false,
  inpaint_masks: [],
  layout_edit: false,
  mode: 'append',
  project_id: null,
  queue_id: 'default',
  raster_layers: [],
  regional_guidance: [],
  request_id: 'request-1',
  timestamp: 1,
  user_id: 'owner',
  ...overrides,
});

const placement = (imageName: string, x: number, y: number, name: string | null = null) => ({
  height: 64,
  image_name: imageName,
  name,
  width: 128,
  x,
  y,
});

const rasterLayer = (name: string) => ({ ...placement(`${name}.png`, 0, 0, name), scale_x: 1, scale_y: 1 });

const MAIN_XL = { base: 'sdxl', key: 'main-xl', name: 'Main XL', type: 'main' };
const MAIN_Z = { base: 'z-image', key: 'main-z', name: 'Main Z', type: 'main' };
const CONTROL_MODELS = [
  { base: 'sdxl', key: 'canny-xl', name: 'Canny XL', type: 'controlnet' },
  { base: 'sdxl', key: 'sketch-xl', name: 'Sketch XL', type: 't2i_adapter' },
  { base: 'sd-1', key: 'canny-sd1', name: 'Canny SD1', type: 'controlnet' },
  { base: 'sdxl', key: 'vae-xl', name: 'VAE XL', type: 'vae' },
  { base: 'z-image', key: 'union-z', name: 'Union Z', type: 'controlnet' },
];

const controlLayer = (modelKey: string, overrides: Record<string, unknown> = {}) => ({
  ...placement('pose.png', 8, 16),
  begin_step_percent: null,
  end_step_percent: null,
  filter: null,
  model_key: modelKey,
  scale_x: 1,
  scale_y: 1,
  weight: null,
  ...overrides,
});

const DEPTH_FILTER = { model_size: 'small', type: 'depth_anything_depth_estimation' };

/** Filters as the backend would, answering with a map named after the request's image. */
const stubDetection = (run: () => Promise<void> = () => Promise.resolve()) => {
  const runs: { graph: unknown; signal?: AbortSignal }[] = [];
  const durable: string[] = [];
  const deps: CanvasRecallControlDetectionDeps = {
    makeDurable: (imageName) => {
      durable.push(imageName);
      return Promise.resolve();
    },
    runFilterGraph: async ({ graph, signal }) => {
      runs.push({ graph, signal });
      await run();
      return { height: 64, imageName: `map-${String(runs.length)}.png`, width: 128 };
    },
  };
  return { deps, durable, runs };
};

/** A run still going for the canvas as it is in `state`; a replacement would stop it. */
const withCanvasRun = (state: WorkbenchState): WorkbenchState => {
  const project = state.projects[0]!;
  // Only the fields the canvas-run cancellation reads; the compiled graph plays no part.
  const run = {
    backendBatchId: 'run-backend',
    backendItemIds: [1],
    cancellable: true,
    id: 'canvas-run',
    snapshot: {
      canvas: { document: project.canvas.document, documentRevision: project.canvas.documentRevision },
      destination: 'canvas',
      presentation: { batchCount: 1, height: 64, width: 64 },
      sourceId: 'canvas',
      submittedAt: '2026-07-16T00:00:00.000Z',
    },
    status: 'running',
  } as unknown as WorkbenchQueueItem;
  return {
    ...state,
    projects: [{ ...project, queue: { ...project.queue, items: [run] } }, ...state.projects.slice(1)],
  };
};

const setup = ({
  controlDetection,
  engineWaitMs = 0,
  loadLayoutPresetWidgets = () => Promise.resolve(),
  state = createInitialWorkbenchState(),
  withCommands = (commands) => commands,
  withEngine = false,
}: {
  /** Runs control filters in place of the backend queue. */
  controlDetection?: CanvasRecallControlDetectionDeps;
  engineWaitMs?: number;
  loadLayoutPresetWidgets?: () => Promise<unknown>;
  /** Two Workbenches built from one state hold the same project id. */
  state?: WorkbenchState;
  /** Wraps the store's commands, e.g. to make one of them fail. */
  withCommands?: (commands: WorkbenchCommands) => WorkbenchCommands;
  withEngine?: boolean;
} = {}) => {
  const store = createWorkbenchStore(state, { loadLayoutPresetWidgets });
  const commands = withCommands(store.commands);
  const projectId = store.queries.getSnapshot().activeProject.id;
  const liveEngines = createLiveCanvasEngines();
  const handlers = new Set<SocketHandler>();
  const results: unknown[] = [];
  const hub: Pick<SocketHub, 'emit' | 'on'> = {
    emit: (event, payload) => {
      if (event === CANVAS_RECALL_RESULT_EVENT) {
        results.push(payload);
      }
    },
    on: (event, handler) => {
      if (event !== CANVAS_RECALL_REQUESTED_EVENT) {
        return () => undefined;
      }
      handlers.add(handler);
      return () => handlers.delete(handler);
    },
  };
  /** Mounts this Workbench's Canvas: an engine leased by it and writing to its store. */
  const mountEngine = () =>
    getOrCreateEngine(
      projectId,
      {
        backend: createTestStubRasterBackend(),
        ensureProjectOnServer: () => Promise.resolve(),
        imageResolver: () => Promise.resolve(new Blob()),
        liveEngines,
        mutationPort: createCanvasProjectMutationPort({ ...store, commands }, projectId),
        reportError: () => undefined,
      },
      createCanvasEngine
    );
  const engine = withEngine ? mountEngine() : null;
  const runtime = createCanvasRecallRequestRuntime({
    commands,
    controlDetection,
    engineWaitMs,
    getSessionUserId: () => 'owner',
    hub,
    liveEngines,
    maxOutstanding: 8,
    queries: store.queries,
    reveal: { getWidgetsForRegion: () => [], isEditingText: () => false },
    t,
  });
  const deliver = (payload: unknown): void => {
    for (const handler of handlers) {
      handler(payload as never);
    }
  };
  const send = async (payload: unknown, answers = results.length + 1): Promise<void> => {
    deliver(payload);
    await vi.waitFor(() => expect(results).toHaveLength(answers));
  };
  const project = () => store.queries.getProject(projectId)!;
  const layerNames = (stack: 'raster' | 'regional_guidance' | 'inpaint_mask' | 'control') =>
    project().canvas.document.stacks[stack].map((node) => node.name);
  /** Picks the main model as the generate widget would. */
  const selectMain = (model: Record<string, unknown>) =>
    store.commands.widgets.patchValues('generate', { model }, projectId);

  return { deliver, engine, layerNames, mountEngine, project, projectId, results, runtime, selectMain, send, store };
};

/** A Workbench state whose canvas holds `names` (bottom to top), recalled by another Workbench whose Canvas closed. */
const canvasWith = async (names: string[]) => {
  const seeded = setup({ withEngine: true });
  await seeded.send(request({ raster_layers: names.map(rasterLayer), request_id: 'seed' }));
  seeded.runtime.dispose();
  releaseEngine(seeded.projectId);
  return { ids: (seeded.results[0] as { layer_ids: string[] }).layer_ids, seeded, state: seeded.store.getState() };
};

/** An overlay that takes synthetic pointer events, so a test can drag on the canvas like a user. */
const createPointerSurface = (width = 100, height = 100) => {
  const listeners = new Map<string, Set<(event: Event) => void>>();
  const surface = createTestStubRasterBackend().createSurface(width, height);
  const element = {
    addEventListener: (type: string, handler: (event: Event) => void) => {
      listeners.set(type, (listeners.get(type) ?? new Set()).add(handler));
    },
    getBoundingClientRect: () => ({ bottom: height, height, left: 0, right: width, top: 0, width, x: 0, y: 0 }),
    getContext: () => surface.ctx,
    height,
    releasePointerCapture: () => undefined,
    removeEventListener: (type: string, handler: (event: Event) => void) => listeners.get(type)?.delete(handler),
    setPointerCapture: () => undefined,
    width,
  } as unknown as HTMLCanvasElement;
  const drag = (from: [number, number], to: [number, number]): void => {
    const fire = (type: string, [x, y]: [number, number], buttons: number) => {
      const event = { button: 0, buttons, clientX: x, clientY: y, pointerId: 1, pointerType: 'mouse', pressure: 0.5 };
      for (const handler of listeners.get(type) ?? []) {
        handler({
          altKey: false,
          ctrlKey: false,
          metaKey: false,
          preventDefault: () => undefined,
          shiftKey: false,
          timeStamp: 0,
          ...event,
        } as unknown as Event);
      }
    };
    fire('pointerdown', from, 1);
    fire('pointermove', to, 1);
    fire('pointerup', to, 0);
  };
  return { drag, element };
};

type Engine = NonNullable<ReturnType<typeof setup>['engine']>;
type Draft = 'text draft' | 'transform' | 'floating selection';

/** Paints a stroke on the selected layer through a mounted surface, returning the pointer overlay. */
const paintStroke = (engine: Engine) => {
  vi.stubGlobal('requestAnimationFrame', () => 0);
  vi.stubGlobal('cancelAnimationFrame', () => undefined);
  vi.stubGlobal(
    'Path2D',
    class {
      closePath() {}
      lineTo() {}
      moveTo() {}
      quadraticCurveTo() {}
    }
  );
  const overlay = createPointerSurface();
  engine.surface.attach(createPointerSurface().element, overlay.element);
  engine.tools.setTool('brush');
  overlay.drag([20, 20], [40, 40]);
  return overlay;
};

/** Prepares the canvas for a draft and returns what opens it, as a user would mid-edit. */
const draftOpeners: Record<Draft, (engine: Engine) => () => void> = {
  'floating selection': (engine) => {
    const overlay = paintStroke(engine);
    return () => {
      engine.selection.selectAll();
      engine.tools.setTool('move');
      overlay.drag([30, 30], [45, 35]);
    };
  },
  'text draft': (engine) => {
    engine.tools.setTool('text');
    return () => engine.layers.openTextCreate({ x: 10, y: 20 });
  },
  transform: (engine) => {
    const layerId = getDocumentLeaves(engine.document.getDocument()!).find((layer) => layer.name === 'Old')!.id;
    return () => expect(engine.layers.beginTransform(layerId)).toBe('started');
  },
};

const draftOpen: Record<Draft, (engine: Engine) => boolean> = {
  'floating selection': (engine) => engine.interaction.get('hasFloatingSelection'),
  'text draft': (engine) => engine.interaction.get('textEditSession')?.mode === 'create',
  transform: (engine) => engine.interaction.get('transformSession') !== null,
};

describe('createCanvasRecallRequestRuntime', () => {
  beforeEach(() => {
    accountLifecycle.activate('owner');
  });

  afterEach(() => {
    // Disposes the engines the default registry holds.
    accountLifecycle.invalidate();
    queryClient.clear();
    listedBoards.ids = ['board-7'];
    installedModels.models = [];
    vi.unstubAllGlobals();
  });

  it('appends raster, regional and mask layers as one undo step, then the frame as another', async () => {
    const { engine, layerNames, project, results, runtime, send } = setup({ withEngine: true });

    const before = project().canvas.document;
    await send(
      request({
        bbox: { height: 512, width: 768, x: 16, y: 32 },
        inpaint_masks: [placement('mask.png', 5, 6, 'Hole')],
        raster_layers: [
          { ...placement('base.png', 10, 20, 'Base'), scale_x: 2, scale_y: 0.5 },
          { ...placement('top.png', 0, 0), scale_x: 1, scale_y: 1 },
        ],
        regional_guidance: [
          { ...placement('region.png', 40, 50, 'Sky'), negative_prompt: null, positive_prompt: 'a blue sky' },
        ],
      })
    );

    expect(results).toEqual([
      {
        layer_ids: expect.any(Array),
        layers_added: 4,
        layers_missing: [],
        layers_removed: 0,
        layers_updated: 0,
        reason: null,
        request_id: 'request-1',
        status: 'applied',
      },
    ]);
    // Stacks list topmost first; each request list runs bottom to top.
    expect(layerNames('raster')[0]).not.toBe('Base');
    expect(layerNames('raster')[1]).toBe('Base');
    const leaves = getDocumentLeaves(project().canvas.document);
    // The created layers' canvas ids, in request order.
    const nameOf = (id: string) => leaves.find((layer) => layer.id === id)?.name;
    expect((results[0] as { layer_ids: string[] }).layer_ids.map(nameOf)).toEqual([
      'Base',
      layerNames('raster')[0],
      'Sky',
      'Hole',
    ]);
    const base = leaves.find((layer) => layer.name === 'Base');
    expect(base).toMatchObject({
      source: { image: { height: 64, imageName: 'base.png', width: 128 }, type: 'image' },
      transform: { rotation: 0, scaleX: 2, scaleY: 0.5, x: 10, y: 20 },
      type: 'raster',
    });
    expect(leaves.find((layer) => layer.name === 'Sky')).toMatchObject({
      mask: { bitmap: { imageName: 'region.png' }, offset: { x: 40, y: 50 } },
      negativePrompt: null,
      positivePrompt: 'a blue sky',
      type: 'regional_guidance',
    });
    expect(leaves.find((layer) => layer.name === 'Hole')).toMatchObject({
      mask: { bitmap: { imageName: 'mask.png' }, offset: { x: 5, y: 6 } },
      type: 'inpaint_mask',
    });
    expect(project().canvas.document.bbox).toEqual({ height: 512, width: 768, x: 16, y: 32 });
    expect(engine!.history.getEntries().past).toEqual([
      'widgets.canvas.externalRecall.layersStep',
      'widgets.canvas.externalRecall.bboxStep',
    ]);

    await engine!.history.undo();
    expect(project().canvas.document.bbox).toEqual(before.bbox);
    expect(getDocumentLeaves(project().canvas.document)).toHaveLength(leaves.length);
    await engine!.history.undo();
    expect(getDocumentLeaves(project().canvas.document).map((layer) => layer.id)).toEqual(
      getDocumentLeaves(before).map((layer) => layer.id)
    );
    runtime.dispose();
  });

  it('colors regions as requested, and only regions without a color take, and advance, the next mask color', async () => {
    const { project, results, runtime, send } = setup({ withEngine: true });
    const region = (name: string, fillColor?: string) => ({
      ...placement(`${name}.png`, 0, 0, name),
      negative_prompt: null,
      positive_prompt: null,
      ...(fillColor === undefined ? {} : { fill_color: fillColor }),
    });
    const rotated = nextMaskFillColor('regional_guidance', 0, getDocumentLeaves(project().canvas.document));
    const following = nextMaskFillColor('regional_guidance', 1);

    await send(
      request({ regional_guidance: [region('Red', '#E6194B'), region('Rotated'), region('Green', '#00ff00')] })
    );

    expect(results).toEqual([expect.objectContaining({ layers_added: 3, status: 'applied' })]);
    const colorOf = (name: string) => {
      const layer = getDocumentLeaves(project().canvas.document).find((leaf) => leaf.name === name);
      return layer?.type === 'regional_guidance' ? layer.mask.fill.color : null;
    };
    expect(['Red', 'Rotated', 'Green'].map(colorOf)).toEqual(['#e6194b', rotated, '#00ff00']);
    // One region took a rotation color, so the next region added by hand gets the one after it.
    expect(nextMaskFillColor('regional_guidance')).toBe(following);

    const before = project().canvas.document;
    await send(request({ regional_guidance: [region('Bad', 'red')], request_id: 'bad-color' }));
    expect(results.at(-1)).toEqual({ reason: 'invalid_payload', request_id: 'bad-color', status: 'failed' });
    expect(project().canvas.document).toBe(before);
    runtime.dispose();
  });

  it('removes listed layers in the additions’ undo step, skipping ids not on the canvas', async () => {
    const { engine, layerNames, project, results, runtime, send } = setup({ withEngine: true });
    const raster = (name: string) => ({ ...placement(`${name}.png`, 0, 0, name), scale_x: 1, scale_y: 1 });
    await send(
      request({
        inpaint_masks: [placement('old-mask.png', 0, 0, 'Old mask')],
        raster_layers: [raster('Old 1'), raster('Old 2')],
      })
    );
    const [old1, , oldMask] = (results[0] as { layer_ids: string[] }).layer_ids;
    const before = project().canvas.document;

    await send(
      request({
        raster_layers: [raster('New')],
        remove_layer_ids: [old1, oldMask, 'not-on-canvas', old1],
        request_id: 'sync',
      })
    );

    const added = getDocumentLeaves(project().canvas.document).find((layer) => layer.name === 'New')!;
    expect(results.at(-1)).toEqual({
      layer_ids: [added.id],
      layers_added: 1,
      layers_missing: [],
      layers_removed: 2,
      layers_updated: 0,
      reason: null,
      request_id: 'sync',
      status: 'applied',
    });
    expect(layerNames('raster').slice(0, 2)).toEqual(['New', 'Old 2']);
    expect(layerNames('raster')).not.toContain('Old 1');
    expect(layerNames('inpaint_mask')).not.toContain('Old mask');
    expect(engine!.history.getEntries().past).toEqual([
      'widgets.canvas.externalRecall.layersStep',
      'widgets.canvas.externalRecall.layersStep',
    ]);

    // One undo brings the removed layers back where they were and drops the new one.
    await engine!.history.undo();
    expect(project().canvas.document.stacks).toEqual(before.stacks);
    runtime.dispose();
  });

  it('removes a selected group with its listed child as one undoable step on a mounted canvas', async () => {
    const { engine, layerNames, project, results, runtime, send } = setup({ withEngine: true });
    const raster = (name: string) => ({ ...placement(`${name}.png`, 0, 0, name), scale_x: 1, scale_y: 1 });
    await send(request({ raster_layers: [raster('A'), raster('B'), raster('C')] }));
    const [a, b] = (results[0] as { layer_ids: string[] }).layer_ids;
    // Grouping selects the new group.
    const grouped = engine!.document.model()!.prepare({ groupId: 'group-1', ids: [a!, b!], name: 'G', type: 'group' });
    if (grouped.status !== 'prepared') {
      throw new Error(`grouping was ${grouped.status}`);
    }
    expect(engine!.layers.commitStructural('Group', grouped.edit.forward, grouped.edit.inverse)).toEqual({
      status: 'committed',
    });
    const before = project().canvas.document;
    expect(before.selectedLayerId).toBe('group-1');

    await send(request({ remove_layer_ids: ['group-1', a], request_id: 'remove-group' }));

    expect(results.at(-1)).toEqual({
      layer_ids: [],
      layers_added: 0,
      layers_missing: [],
      layers_removed: 2,
      layers_updated: 0,
      reason: null,
      request_id: 'remove-group',
      status: 'applied',
    });
    const leafNames = getDocumentLeaves(project().canvas.document).map((layer) => layer.name);
    expect(leafNames).toContain('C');
    expect(leafNames).not.toContain('A');
    expect(leafNames).not.toContain('B');
    expect(layerNames('raster')).not.toContain('G');
    expect(project().canvas.document.selectedLayerId).not.toBe('group-1');
    expect(engine!.history.getEntries().past.at(-1)).toBe('widgets.canvas.externalRecall.layersStep');

    await engine!.history.undo();
    expect(project().canvas.document.stacks).toEqual(before.stacks);
    expect(project().canvas.document.selectedLayerId).toBe('group-1');
    runtime.dispose();
  });

  it('refuses to remove a locked layer, changing nothing', async () => {
    const { project, projectId, results, runtime, send, store } = setup({ withEngine: true });
    await send(request({ raster_layers: [rasterLayer('Locked')] }));
    const [locked] = (results[0] as { layer_ids: string[] }).layer_ids;

    store.commands.canvas.apply(projectId, {
      enabledUpdates: [],
      lockedUpdates: [{ id: locked!, isLocked: true }],
      type: 'applyCanvasLayerStackMutation',
    });
    const before = project().canvas.document;
    await send(request({ raster_layers: [rasterLayer('New')], remove_layer_ids: [locked], request_id: 'locked' }));

    expect(results.at(-1)).toEqual({ reason: 'layers_locked', request_id: 'locked', status: 'failed' });
    expect(project().canvas.document).toBe(before);
    runtime.dispose();
  });

  describe('layer updates', () => {
    const update = (id: string, fields: Record<string, unknown>) => ({
      fill_color: null,
      id,
      is_enabled: null,
      is_hidden: null,
      negative_prompt: null,
      positive_prompt: null,
      ...fields,
    });
    /** A canvas holding a raster layer `Old`, a region `Sky` and an inpaint mask `Hole`; returns their ids. */
    const seed = async ({ send, results }: Pick<ReturnType<typeof setup>, 'send' | 'results'>) => {
      await send(
        request({
          inpaint_masks: [placement('mask.png', 0, 0, 'Hole')],
          raster_layers: [rasterLayer('Old')],
          regional_guidance: [
            { ...placement('region.png', 4, 8, 'Sky'), negative_prompt: 'fog', positive_prompt: 'a blue sky' },
          ],
          request_id: 'seed',
        })
      );
      const [old, sky, hole] = (results[0] as { layer_ids: string[] }).layer_ids;
      return { hole: hole!, old: old!, sky: sky! };
    };
    const leaf = (project: ReturnType<typeof setup>['project'], id: string) =>
      getDocumentLeaves(project().canvas.document).find((layer) => layer.id === id);

    it('changes existing layers with the additions and removals in one undo step, skipping ids not on the canvas', async () => {
      const { engine, layerNames, project, results, runtime, send } = setup({ withEngine: true });
      const { hole, old, sky } = await seed({ results, send });
      const before = project().canvas.document;

      await send(
        request({
          raster_layers: [rasterLayer('New')],
          remove_layer_ids: [old],
          request_id: 'sync',
          update_layers: [
            update(sky, { fill_color: '#E6194B', is_hidden: true, negative_prompt: '', positive_prompt: 'a red sky' }),
            update('gone', { is_enabled: false }),
            update(hole, { is_hidden: true }),
          ],
        })
      );

      const added = getDocumentLeaves(project().canvas.document).find((layer) => layer.name === 'New')!;
      expect(results.at(-1)).toEqual({
        layer_ids: [added.id],
        layers_added: 1,
        layers_missing: ['gone'],
        layers_removed: 1,
        layers_updated: 2,
        reason: null,
        request_id: 'sync',
        status: 'applied',
      });
      expect(layerNames('raster')).not.toContain('Old');
      // Hidden, not disabled: the region still takes part in generation; its mask bitmap is kept as it was.
      expect(leaf(project, sky)).toMatchObject({
        isEnabled: true,
        isHidden: true,
        mask: { bitmap: { imageName: 'region.png' }, fill: { color: '#e6194b' }, offset: { x: 4, y: 8 } },
        negativePrompt: null,
        positivePrompt: 'a red sky',
      });
      expect(leaf(project, hole)).toMatchObject({ isEnabled: true, isHidden: true });
      expect(engine!.history.getEntries().past).toEqual([
        'widgets.canvas.externalRecall.layersStep',
        'widgets.canvas.externalRecall.layersStep',
      ]);

      await engine!.history.undo();
      expect(project().canvas.document.stacks).toEqual(before.stacks);
      runtime.dispose();
    });

    it('applies a request that only updates layers, counting a layer already holding the values', async () => {
      const { engine, project, results, runtime, send } = setup({ withEngine: true });
      const { hole, sky } = await seed({ results, send });

      await send(
        request({
          request_id: 'hide',
          update_layers: [update(sky, { is_hidden: true }), update(hole, { is_enabled: true })],
        })
      );

      expect(results.at(-1)).toEqual(
        expect.objectContaining({ layers_added: 0, layers_missing: [], layers_updated: 2, status: 'applied' })
      );
      expect(leaf(project, sky)).toMatchObject({ isEnabled: true, isHidden: true });
      expect(engine!.history.getEntries().past).toHaveLength(2);
      runtime.dispose();
    });

    it.each([
      ['a prompt on a raster layer', (ids: { old: string }) => update(ids.old, { positive_prompt: 'x' })],
      ['a color on an inpaint mask', (ids: { hole: string }) => update(ids.hole, { fill_color: '#00ff00' })],
      ['hiding a raster layer', (ids: { old: string }) => update(ids.old, { is_hidden: true })],
    ])('refuses %s, changing nothing', async (_, change) => {
      const { project, results, runtime, send } = setup({ withEngine: true });
      const ids = await seed({ results, send });
      const before = project().canvas.document;

      await send(
        request({
          raster_layers: [rasterLayer('New')],
          remove_layer_ids: [ids.sky],
          request_id: 'mismatch',
          update_layers: [change(ids)],
        })
      );

      expect(results.at(-1)).toEqual({ reason: 'layer_type_mismatch', request_id: 'mismatch', status: 'failed' });
      expect(project().canvas.document).toBe(before);
      runtime.dispose();
    });

    it('refuses a prompt change on a locked region but still hides it', async () => {
      const { project, projectId, results, runtime, send, store } = setup({ withEngine: true });
      const { sky } = await seed({ results, send });
      store.commands.canvas.apply(projectId, {
        enabledUpdates: [],
        lockedUpdates: [{ id: sky, isLocked: true }],
        type: 'applyCanvasLayerStackMutation',
      });
      const before = project().canvas.document;

      await send(request({ request_id: 'prompt', update_layers: [update(sky, { positive_prompt: 'x' })] }));
      expect(results.at(-1)).toEqual({ reason: 'layers_locked', request_id: 'prompt', status: 'failed' });
      expect(project().canvas.document).toBe(before);

      await send(request({ request_id: 'hide', update_layers: [update(sky, { is_hidden: true })] }));
      expect(results.at(-1)).toEqual(expect.objectContaining({ layers_updated: 1, status: 'applied' }));
      expect(leaf(project, sky)).toMatchObject({ isHidden: true, isLocked: true, positivePrompt: 'a blue sky' });
      runtime.dispose();
    });
  });

  it('replaces the canvas behind a restore point with the requested layers and frame', async () => {
    const { layerNames, project, results, runtime, send } = setup({ withEngine: true });
    await send(request({ raster_layers: [{ ...placement('old.png', 0, 0, 'Old'), scale_x: 1, scale_y: 1 }] }));

    await send(
      request({
        bbox: { height: 256, width: 256, x: 0, y: 0 },
        inpaint_masks: [placement('mask.png', 0, 0, 'New mask')],
        mode: 'replace',
        raster_layers: [{ ...placement('new.png', 0, 0, 'New'), scale_x: 1, scale_y: 1 }],
        request_id: 'request-2',
      })
    );

    expect(results.at(-1)).toEqual({
      layer_ids: expect.any(Array),
      layers_added: 2,
      layers_missing: [],
      layers_removed: 0,
      layers_updated: 0,
      reason: null,
      request_id: 'request-2',
      status: 'applied',
    });
    expect(layerNames('raster')).toEqual(['New']);
    // The request's masks supersede the blank canvas's empty one.
    expect(layerNames('inpaint_mask')).toEqual(['New mask']);
    expect(project().canvas.document.bbox).toEqual({ height: 256, width: 256, x: 0, y: 0 });
    const [restorePoint] = project().canvas.snapshots;
    expect(restorePoint).toMatchObject({ kind: 'clear-canvas', name: 'widgets.canvas.externalRecall.beforeReplace' });
    expect(getDocumentLeaves(restorePoint!.document).map((layer) => layer.name)).toContain('Old');
    runtime.dispose();
  });

  it('offers Clear’s Undo for a replace, even one adding no layers, restoring the canvas only while unedited', async () => {
    const state = createInitialWorkbenchState();
    const project0 = state.projects[0]!;
    const staged = {
      height: 64,
      imageName: 'staged.png',
      imageUrl: '',
      placement: { height: 64, opacity: 1, width: 64, x: 0, y: 0 },
      queuedAt: '2026-07-16T00:00:00.000Z',
      sourceQueueItemId: 'earlier-run',
      thumbnailUrl: '',
      width: 64,
    };
    const { layerNames, project, results, runtime, send, store } = setup({
      state: {
        ...state,
        projects: [
          {
            ...project0,
            canvas: { ...project0.canvas, stagingArea: { ...project0.canvas.stagingArea, pendingImages: [staged] } },
          },
        ],
      },
      withEngine: true,
    });
    const undoOfLatest = () => {
      const action = store.queries.getSnapshot().notifications[0]?.actions?.find(({ kind }) => kind === 'undo');
      return action && 'undoId' in action ? action.undoId : undefined;
    };
    await send(request({ raster_layers: [rasterLayer('Old')], request_id: 'seed' }));

    await send(request({ mode: 'replace', request_id: 'replace' }));
    expect(results.at(-1)).toMatchObject({ layers_added: 0, request_id: 'replace', status: 'applied' });
    expect(layerNames('raster')).toEqual([]);
    expect(project().canvas.stagingArea.pendingImages).toEqual([]);
    runNotificationUndo(undoOfLatest()!);
    await vi.waitFor(() => expect(layerNames('raster')).toEqual(['Old']));
    expect(project().canvas.stagingArea.pendingImages).toEqual([staged]);

    await send(request({ mode: 'replace', raster_layers: [rasterLayer('New')], request_id: 'again' }));
    const undo = undoOfLatest()!;
    await send(request({ raster_layers: [rasterLayer('Later')], request_id: 'later' }));
    runNotificationUndo(undo);
    await vi.waitFor(() =>
      expect(store.queries.getSnapshot().notifications[0]).toMatchObject({
        message: 'widgets.canvas.restorePoints.changedSinceMessage',
        title: 'widgets.canvas.restorePoints.notRestored',
      })
    );
    expect(layerNames('raster')).toEqual(['Later', 'New']);
    runtime.dispose();
  });

  it('offers no Undo for a replace of a blank canvas', async () => {
    const { project, runtime, send, store } = setup({ withEngine: true });

    await send(request({ mode: 'replace', raster_layers: [rasterLayer('New')] }));

    expect(project().canvas.snapshots).toEqual([]);
    expect(store.queries.getSnapshot().notifications[0]).toMatchObject({ kind: 'success' });
    expect(store.queries.getSnapshot().notifications[0]?.actions ?? []).toEqual([]);
    runtime.dispose();
  });

  it.each([
    ['adds layers', (ids: string[]) => ({ raster_layers: [rasterLayer('New')], remove_layer_ids: ids.slice(0, 1) })],
    ['only removes layers', (ids: string[]) => ({ remove_layer_ids: ids.slice(0, 1) })],
    ['only sets the frame', () => ({ bbox: { height: 256, width: 256, x: 8, y: 8 } })],
  ])('refuses an append that %s while its Canvas is not mounted, changing nothing', async (_, edit) => {
    const { ids, state } = await canvasWith(['Old']);
    const { project, results, runtime, send, store } = setup({ engineWaitMs: 20, state: withCanvasRun(state) });
    const before = project().canvas;

    await send(request({ ...edit(ids), board_id: 'board-7' }));

    expect(results).toEqual([{ reason: 'canvas_unavailable', request_id: 'request-1', status: 'failed' }]);
    expect(project().canvas).toBe(before);
    expect(project().queue.items.map((item) => [item.id, item.status])).toEqual([['canvas-run', 'running']]);
    // Refused before anything changed: the board stays as it was too.
    expect(getProjectWidgetValues(project(), 'gallery').selectedBoardId).not.toBe('board-7');
    expect(store.queries.getSnapshot().notifications[0]).toMatchObject({
      message: 'widgets.canvas.externalRecall.failedCanvasUnavailable',
    });
    runtime.dispose();
  });

  it('applies through the Canvas the Edit layout mounts, so Undo takes back the frame, then the layer changes', async () => {
    const { ids, seeded } = await canvasWith(['Old 1', 'Old 2']);
    const [old1, old2] = ids;
    seeded.store.commands.canvas.apply(seeded.projectId, {
      enabledUpdates: [],
      selectedLayerId: old1!,
      type: 'applyCanvasLayerStackMutation',
    });
    const { deliver, layerNames, mountEngine, project, results, runtime } = setup({
      engineWaitMs: 5000,
      state: seeded.store.getState(),
    });
    const before = project().canvas.document;
    expect(before.selectedLayerId).toBe(old1);

    deliver(
      request({
        bbox: { height: 256, width: 256, x: 8, y: 8 },
        layout_edit: true,
        raster_layers: [rasterLayer('New')],
        remove_layer_ids: [old2],
      })
    );
    await vi.waitFor(() => expect(project().layout.presetId).toBe('edit'));
    const engine = mountEngine();
    await vi.waitFor(() => expect(results).toHaveLength(1));

    expect(results[0]).toMatchObject({ layers_added: 1, layers_removed: 1, status: 'applied' });
    expect(layerNames('raster')).toEqual(['New', 'Old 1']);
    expect(engine.history.getEntries().past).toEqual([
      'widgets.canvas.externalRecall.layersStep',
      'widgets.canvas.externalRecall.bboxStep',
    ]);
    await engine.history.undo();
    expect(project().canvas.document.bbox).toEqual(before.bbox);
    expect(layerNames('raster')).toEqual(['New', 'Old 1']);
    await engine.history.undo();
    expect(project().canvas.document.stacks).toEqual(before.stacks);
    expect(project().canvas.document.selectedLayerId).toBe(old1);
    runtime.dispose();
  });

  it('replaces the canvas without a mounted Canvas, keeping the replaced one in a restore point Undo brings back', async () => {
    const { state } = await canvasWith(['Old']);
    const { layerNames, project, results, runtime, send, store } = setup({ state });
    const before = project().canvas.document;

    await send(
      request({ bbox: { height: 256, width: 256, x: 8, y: 8 }, mode: 'replace', raster_layers: [rasterLayer('New')] })
    );

    expect(results[0]).toMatchObject({ layers_added: 1, status: 'applied' });
    expect(layerNames('raster')).toEqual(['New']);
    const undo = store.queries.getSnapshot().notifications[0]?.actions?.find(({ kind }) => kind === 'undo');
    runNotificationUndo(undo && 'undoId' in undo ? undo.undoId : '');
    await vi.waitFor(() => expect(layerNames('raster')).toEqual(['Old']));
    expect(project().canvas.document.bbox).toEqual(before.bbox);
    runtime.dispose();
  });

  it('keeps committed layers applied when the canvas refuses the frame afterwards', async () => {
    const { layerNames, project, results, runtime, send, store } = setup({
      withCommands: (commands) => ({
        ...commands,
        canvas: {
          ...commands.canvas,
          apply: (projectId, mutation, origin) =>
            mutation.type !== 'setCanvasBbox' && commands.canvas.apply(projectId, mutation, origin),
        },
      }),
      withEngine: true,
    });
    const before = project().canvas.document.bbox;

    await send(
      request({
        bbox: { height: 512, width: 512, x: 0, y: 0 },
        raster_layers: [{ ...placement('a.png', 0, 0, 'Kept'), scale_x: 1, scale_y: 1 }],
      })
    );
    await send(request({ bbox: { height: 512, width: 512, x: 0, y: 0 }, request_id: 'frame-only' }));

    expect(results).toEqual([
      {
        layer_ids: [expect.any(String)],
        layers_added: 1,
        layers_missing: [],
        layers_removed: 0,
        layers_updated: 0,
        reason: 'bbox_refused',
        request_id: 'request-1',
        status: 'applied',
      },
      // Nothing reached the canvas, so this one did fail.
      { reason: 'error', request_id: 'frame-only', status: 'failed' },
    ]);
    expect(layerNames('raster')).toContain('Kept');
    expect(project().canvas.document.bbox).toEqual(before);
    expect(store.queries.getSnapshot().notifications.map((notice) => [notice.kind, notice.title])).toEqual(
      expect.arrayContaining([['info', 'widgets.canvas.externalRecall.bboxRefusedTitle']])
    );
    runtime.dispose();
  });

  it('keeps a request applied when a step after its canvas commit throws, and answers the next one', async () => {
    const { engine, layerNames, results, runtime, send } = setup({
      withCommands: (commands) => ({
        ...commands,
        gallery: {
          ...commands.gallery,
          selectBoard: () => {
            throw new Error('board selection crashed');
          },
        },
      }),
      withEngine: true,
    });
    const commitStructural = engine!.layers.commitStructural;
    vi.spyOn(engine!.layers, 'commitStructural').mockImplementation((label, forward, inverse) => {
      if (forward.type === 'setCanvasBbox') {
        throw new Error('frame commit crashed');
      }
      return commitStructural(label, forward, inverse);
    });
    const raster = (name: string) => [{ ...placement(`${name}.png`, 0, 0, name), scale_x: 1, scale_y: 1 }];

    await send(request({ bbox: { height: 512, width: 512, x: 0, y: 0 }, raster_layers: raster('First') }));
    await send(request({ board_id: 'board-7', raster_layers: raster('Second'), request_id: 'request-2' }));

    expect(results).toEqual([
      {
        layer_ids: [expect.any(String)],
        layers_added: 1,
        layers_missing: [],
        layers_removed: 0,
        layers_updated: 0,
        reason: 'post_commit_error',
        request_id: 'request-1',
        status: 'applied',
      },
      {
        layer_ids: [expect.any(String)],
        layers_added: 1,
        layers_missing: [],
        layers_removed: 0,
        layers_updated: 0,
        reason: 'post_commit_error',
        request_id: 'request-2',
        status: 'applied',
      },
    ]);
    expect(layerNames('raster')).toEqual(expect.arrayContaining(['First', 'Second']));
    runtime.dispose();
  });

  it('opens the Edit layout and makes the board both the shown one and the destination', async () => {
    const { project, results, runtime, send } = setup();

    await send(request({ board_id: 'board-7', layout_edit: true }));

    expect(results).toEqual([
      {
        layer_ids: [],
        layers_added: 0,
        layers_missing: [],
        layers_removed: 0,
        layers_updated: 0,
        reason: null,
        request_id: 'request-1',
        status: 'applied',
      },
    ]);
    expect(project().layout.presetId).toBe('edit');
    expect(getProjectWidgetValues(project(), 'gallery')).toMatchObject({
      autoAddBoardId: 'board-7',
      selectedBoardId: 'board-7',
    });
    runtime.dispose();
  });

  it.each([false, true])(
    'routes the next run to a board created after its listing was read (following the selected board: %s)',
    async (followSelectedBoard) => {
      const { project, projectId, results, runtime, send, store } = setup();
      store.commands.gallery.updateSettings({ followSelectedBoard }, projectId);
      await ensureGalleryBoardDestinations(queryClient);
      listedBoards.ids = ['board-new', 'board-7'];

      await send(request({ board_id: 'board-new' }));
      store.commands.generation.submitModelOnlyUpscale({
        backendSupportsCancellation: true,
        image: { height: 64, image_name: 'input.png', width: 64 },
        projectId,
        scale: 'native',
        sourceMetadata: {},
        upscaleModel: {
          base: 'any',
          file_size: 1,
          format: 'checkpoint',
          hash: 'upscaler-hash',
          key: 'upscaler',
          name: 'upscaler',
          path: 'upscaler',
          scale: 4,
          source: 'upscaler',
          source_type: 'path',
          type: 'spandrel_image_to_image',
        },
      });

      expect(results).toEqual([
        {
          layer_ids: [],
          layers_added: 0,
          layers_missing: [],
          layers_removed: 0,
          layers_updated: 0,
          reason: null,
          request_id: 'request-1',
          status: 'applied',
        },
      ]);
      expect(project().queue.items[0]?.snapshot).toMatchObject({ galleryBoardId: 'board-new' });
      runtime.dispose();
    }
  );

  it('does not count a recall applied in full when new results still would not reach its board', async () => {
    const { results, runtime, send } = setup();

    await send(request({ board_id: 'board-unlisted' }));

    expect(results).toEqual([
      expect.objectContaining({ reason: 'post_commit_error', request_id: 'request-1', status: 'applied' }),
    ]);
    runtime.dispose();
  });

  it.each([
    [
      'the user stays on the current preset',
      (store: ReturnType<typeof setup>['store']) => {
        store.commands.layout.cancelPresetActivation();
      },
    ],
    [
      'the user picks another preset',
      (store: ReturnType<typeof setup>['store']) => {
        void store.commands.layout.activatePreset('automate');
      },
    ],
    [
      'the project switches away and back',
      (store: ReturnType<typeof setup>['store'], projectId: string) => {
        store.commands.projects.create();
        store.commands.projects.switchTo(projectId);
      },
    ],
  ])('refuses a replace whose Edit layout was dropped because %s', async (_, interrupt) => {
    const loads: (() => void)[] = [];
    const { deliver, layerNames, project, projectId, results, runtime, send, store } = setup({
      loadLayoutPresetWidgets: () =>
        new Promise<void>((resolve) => {
          loads.push(resolve);
        }),
      state: withCanvasRun(createInitialWorkbenchState()),
      withEngine: true,
    });
    await send(request({ raster_layers: [rasterLayer('Old')], request_id: 'seed' }));
    const before = project().canvas.document;

    deliver(request({ layout_edit: true, mode: 'replace', raster_layers: [rasterLayer('New')] }));
    await vi.waitFor(() => expect(loads).toHaveLength(1));
    interrupt(store, projectId);
    for (const load of loads) {
      load();
    }
    await vi.waitFor(() => expect(results).toHaveLength(2));

    expect(results[1]).toEqual({ reason: 'stale_document', request_id: 'request-1', status: 'failed' });
    expect(project().layout.presetId).not.toBe('edit');
    expect(layerNames('raster')).toEqual(['Old']);
    expect(project().canvas.document).toBe(before);
    expect(project().canvas.snapshots).toEqual([]);
    expect(project().queue.items.map((item) => [item.id, item.status])).toEqual([['canvas-run', 'running']]);
    runtime.dispose();
  });

  it('rejects requests beyond its bound at once while one holds the canvas, then applies the accepted ones in order', async () => {
    const { deliver, engine, layerNames, results, runtime, send } = setup({ withEngine: true });
    let releaseBarrier: () => void = () => undefined;
    vi.spyOn(engine!.lifecycle, 'flushPendingUploads').mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          releaseBarrier = resolve;
        })
    );
    const raster = (index: number) => request({ raster_layers: [rasterLayer(`R${index}`)], request_id: `r${index}` });

    deliver(request({ mode: 'replace', raster_layers: [rasterLayer('New')], request_id: 'r1' }));
    for (let index = 2; index <= 10; index += 1) {
      deliver(raster(index));
    }
    // The backend gives up on accepted requests after its timeout; the editor must not take more in their place.
    await new Promise((resolve) => {
      setTimeout(resolve, 30);
    });
    await send(raster(11));

    const busy = (index: number) => ({ reason: 'editor_busy', request_id: `r${index}`, status: 'failed' });
    expect(results).toEqual([busy(9), busy(10), busy(11)]);

    releaseBarrier();
    await vi.waitFor(() => expect(results).toHaveLength(11));
    expect(results.slice(3).map((result) => (result as { request_id: string; status: string }).request_id)).toEqual([
      'r1',
      'r2',
      'r3',
      'r4',
      'r5',
      'r6',
      'r7',
      'r8',
    ]);
    expect(results.slice(3)).toEqual(Array(8).fill(expect.objectContaining({ status: 'applied' })));
    expect(layerNames('raster')).toEqual(['R8', 'R7', 'R6', 'R5', 'R4', 'R3', 'R2', 'New']);

    await send(raster(12));
    expect(results.at(-1)).toMatchObject({ request_id: 'r12', status: 'applied' });
    runtime.dispose();
  });

  it('answers each refused request once without changing the canvas', async () => {
    const { project, results, runtime, send } = setup();
    const before = project().canvas;

    await send(request({ project_id: 'another-project', request_id: 'mismatch' }));
    await send(request({ raster_layers: [{ image_name: 'broken.png' }], request_id: 'invalid' }));
    await send(request({ request_id: 'other-user', user_id: 'intruder' }));
    await new Promise((resolve) => {
      setTimeout(resolve, 0);
    });

    expect(results).toEqual([
      { reason: 'project_mismatch', request_id: 'mismatch', status: 'failed' },
      { reason: 'invalid_payload', request_id: 'invalid', status: 'failed' },
      { reason: 'account_changed', request_id: 'other-user', status: 'failed' },
    ]);
    expect(project().canvas).toBe(before);
    runtime.dispose();
  });

  it('refuses while an operation holds the canvas', async () => {
    const { engine, project, results, runtime, send } = setup({ withEngine: true });
    engine!.stores.documentEditingLocked.set(true);
    const before = project().canvas.document;

    await send(request({ raster_layers: [{ ...placement('a.png', 0, 0), scale_x: 1, scale_y: 1 }] }));

    expect(results).toEqual([{ reason: 'editing_locked', request_id: 'request-1', status: 'failed' }]);
    expect(project().canvas.document).toBe(before);
    runtime.dispose();
  });

  it('writes only to its own Workbench when another released an engine for the same project', async () => {
    const state = createInitialWorkbenchState();
    const previous = setup({ state, withEngine: true });
    previous.runtime.dispose();
    releaseEngine(previous.projectId);
    const before = previous.project().canvas.document;
    const { deliver, mountEngine, project, projectId, results, runtime, send } = setup({ engineWaitMs: 5000, state });
    expect(projectId).toBe(previous.projectId);

    await send(request({ raster_layers: [rasterLayer('Headless')] }));
    // Opening Edit mounts this Workbench's Canvas; the request waits for that engine, not the released one.
    deliver(request({ layout_edit: true, raster_layers: [rasterLayer('Mounted')], request_id: 'edit' }));
    await vi.waitFor(() => expect(project().layout.presetId).toBe('edit'));
    const engine = mountEngine();
    await vi.waitFor(() => expect(results).toHaveLength(2));

    expect(results).toEqual([
      // The released engine is not this Workbench's: without its own Canvas the append is refused.
      { reason: 'canvas_unavailable', request_id: 'request-1', status: 'failed' },
      expect.objectContaining({ layers_added: 1, request_id: 'edit', status: 'applied' }),
    ]);
    expect(previous.project().canvas.document).toBe(before);
    const leaves = getDocumentLeaves(project().canvas.document);
    const nameOf = (id: string) => leaves.find((layer) => layer.id === id)?.name;
    expect((results[1] as { layer_ids: string[] }).layer_ids.map(nameOf)).toEqual(['Mounted']);
    expect(engine.history.getEntries().past).toEqual(['widgets.canvas.externalRecall.layersStep']);
    runtime.dispose();
  });

  it.each(
    (['text draft', 'transform', 'floating selection'] as const).flatMap((draft) =>
      (['on arrival', 'while the canvas saves'] as const).map((when) => [draft, when] as const)
    )
  )('refuses to replace the canvas over a %s opened %s, keeping it, the canvas and runs', async (draft, when) => {
    const { state: seeded } = await canvasWith(['Old']);
    // With nothing selected, a brush stroke paints a new layer of its own rather than the recalled image.
    const [project0, ...others] = seeded.projects;
    const state = withCanvasRun({
      ...seeded,
      projects: [
        {
          ...project0!,
          canvas: { ...project0!.canvas, document: { ...project0!.canvas.document, selectedLayerId: null } },
        },
        ...others,
      ],
    });
    const { engine, project, results, runtime, send } = setup({ state, withEngine: true });
    const openDraft = draftOpeners[draft](engine!);
    // The document as the user left it once the draft is open; opening a transform selects its layer.
    let before = project().canvas.document;
    if (when === 'on arrival') {
      openDraft();
      before = project().canvas.document;
    } else {
      vi.spyOn(engine!.lifecycle, 'flushPendingUploads').mockImplementation(() => {
        openDraft();
        before = project().canvas.document;
        return Promise.resolve();
      });
    }
    expect(engine!.document.holdsUnfinishedEdit()).toBe(when === 'on arrival');

    await send(request({ mode: 'replace', raster_layers: [rasterLayer('New')] }));

    expect(results).toEqual([{ reason: 'editing_locked', request_id: 'request-1', status: 'failed' }]);
    expect(draftOpen[draft](engine!)).toBe(true);
    expect(project().canvas.document).toBe(before);
    expect(project().canvas.snapshots).toEqual([]);
    expect(project().queue.items.map((item) => [item.id, item.status])).toEqual([['canvas-run', 'running']]);
    runtime.dispose();
  });

  it('answers a request still applying when it closes, and leaves the canvas alone', async () => {
    const { deliver, project, results, runtime } = setup({ engineWaitMs: 50 });
    const before = project().canvas.document;

    deliver(
      request({ layout_edit: true, raster_layers: [{ ...placement('late.png', 0, 0), scale_x: 1, scale_y: 1 }] })
    );
    await vi.waitFor(() => expect(project().layout.presetId).toBe('edit'));
    runtime.dispose();

    expect(results).toEqual([{ reason: 'error', request_id: 'request-1', status: 'failed' }]);
    await new Promise((resolve) => {
      setTimeout(resolve, 80);
    });
    expect(results).toHaveLength(1);
    expect(project().canvas.document).toBe(before);
  });

  describe('control layers', () => {
    const controlLeaf = (project: ReturnType<typeof setup>['project'], id: string) => {
      const layer = getDocumentLeaves(project().canvas.document).find((leaf) => leaf.id === id);
      if (layer?.type !== 'control') {
        throw new Error(`${id} is no control layer`);
      }
      return layer;
    };

    it('appends control layers last, each of its model’s kind with its defaults or the requested values', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const detection = stubDetection();
      const { engine, project, results, runtime, selectMain, send } = setup({
        controlDetection: detection.deps,
        withEngine: true,
      });
      selectMain(MAIN_XL);
      const before = project().canvas.document;

      await send(
        request({
          control_layers: [
            controlLayer('canny-xl', { name: 'Edges', scale_x: 2, scale_y: 0.5 }),
            controlLayer('sketch-xl', { begin_step_percent: 0.1, end_step_percent: 0.8, weight: 0.5 }),
          ],
          inpaint_masks: [placement('mask.png', 0, 0, 'Hole')],
          raster_layers: [rasterLayer('Base')],
        })
      );

      expect(results).toEqual([
        {
          layer_ids: expect.any(Array),
          layers_added: 4,
          layers_missing: [],
          layers_removed: 0,
          layers_updated: 0,
          reason: null,
          request_id: 'request-1',
          status: 'applied',
        },
      ]);
      const [base, hole, edges, sketch] = (results[0] as { layer_ids: string[] }).layer_ids;
      const leaves = getDocumentLeaves(project().canvas.document);
      expect([base, hole].map((id) => leaves.find((layer) => layer.id === id)?.name)).toEqual(['Base', 'Hole']);
      const edgesLayer = controlLeaf(project, edges!);
      expect(edgesLayer).toMatchObject({
        adapter: { ...CONTROL_ADAPTER_DEFAULTS.controlnet, model: 'canny-xl' },
        name: 'Edges',
        source: { image: { height: 64, imageName: 'pose.png', width: 128 }, type: 'image' },
        transform: { rotation: 0, scaleX: 2, scaleY: 0.5, x: 8, y: 16 },
      });
      // Without a filter the image is the map as is: an untyped layer with nothing to detect.
      expect(edgesLayer.controlType).toBeUndefined();
      expect(edgesLayer.original).toBeUndefined();
      expect(needsControlDetection(edgesLayer)).toBe(false);
      expect(controlLeaf(project, sketch!).adapter).toEqual({
        ...CONTROL_ADAPTER_DEFAULTS.t2i_adapter,
        beginEndStepPct: [0.1, 0.8],
        model: 'sketch-xl',
        weight: 0.5,
      });
      expect(detection.runs).toHaveLength(0);
      expect(engine!.history.getEntries().past).toEqual(['widgets.canvas.externalRecall.layersStep']);

      await engine!.history.undo();
      expect(project().canvas.document.stacks).toEqual(before.stacks);
      runtime.dispose();
    });

    it('filters before committing, landing the layer as a hand-filtered one in the additions’ undo step', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const detection = stubDetection();
      const { engine, project, results, runtime, selectMain, send } = setup({
        controlDetection: detection.deps,
        withEngine: true,
      });
      selectMain(MAIN_XL);
      await send(request({ control_layers: [controlLayer('canny-xl', { name: 'Old control' })], request_id: 'old' }));
      const [old] = (results[0] as { layer_ids: string[] }).layer_ids;
      const before = project().canvas.document;

      await send(
        request({
          control_layers: [controlLayer('canny-xl', { filter: DEPTH_FILTER })],
          raster_layers: [rasterLayer('Base')],
          remove_layer_ids: [old],
        })
      );

      expect(results.at(-1)).toEqual(
        expect.objectContaining({ layers_added: 2, layers_removed: 1, reason: null, status: 'applied' })
      );
      const [, depth] = (results.at(-1) as { layer_ids: string[] }).layer_ids;
      expect(detection.runs).toHaveLength(1);
      expect(JSON.stringify(detection.runs[0]!.graph)).toContain('pose.png');
      expect(detection.durable).toEqual(['map-1.png']);
      const layer = controlLeaf(project, depth!);
      const detected = { settings: { model_size: 'small' }, type: 'depth_anything_depth_estimation' };
      expect(layer).toMatchObject({
        controlType: 'depth',
        detection: detected,
        filter: detected,
        original: { image: { height: 64, imageName: 'pose.png', width: 128 }, type: 'image' },
        source: { bitmap: { imageName: 'map-1.png' }, type: 'paint' },
        transform: { scaleX: 1, scaleY: 1, x: 8, y: 16 },
      });
      expect(layer.name).toContain('widgets.layers.control.types.depth');
      // The canvas never runs the filter again, yet a new choice of filter re-runs it on the kept original.
      expect(isControlMapCurrent(layer)).toBe(true);
      expect(needsControlDetection(layer)).toBe(false);
      expect(needsControlDetection({ ...layer, detection: { settings: {}, type: 'normal_map' } })).toBe(true);
      expect(getDocumentLeaves(project().canvas.document).some((leaf) => leaf.id === old)).toBe(false);
      expect(engine!.history.getEntries().past).toEqual([
        'widgets.canvas.externalRecall.layersStep',
        'widgets.canvas.externalRecall.layersStep',
      ]);

      await engine!.history.undo();
      expect(project().canvas.document.stacks).toEqual(before.stacks);
      runtime.dispose();
    });

    it('replaces the canvas with filtered control layers', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const detection = stubDetection();
      const { layerNames, project, results, runtime, selectMain, send } = setup({
        controlDetection: detection.deps,
        withEngine: true,
      });
      selectMain(MAIN_XL);
      await send(request({ raster_layers: [rasterLayer('Old')] }));

      await send(
        request({
          control_layers: [controlLayer('canny-xl', { filter: DEPTH_FILTER, name: 'Depth' })],
          mode: 'replace',
          raster_layers: [rasterLayer('New')],
          request_id: 'replace',
        })
      );

      expect(results.at(-1)).toEqual(expect.objectContaining({ layers_added: 2, status: 'applied' }));
      expect(layerNames('raster')).toEqual(['New']);
      expect(layerNames('control')).toEqual(['Depth']);
      const [, depth] = (results.at(-1) as { layer_ids: string[] }).layer_ids;
      expect(controlLeaf(project, depth!)).toMatchObject({
        controlType: 'depth',
        source: { bitmap: { imageName: 'map-1.png' }, type: 'paint' },
      });
      expect(detection.durable).toEqual(['map-1.png']);
      runtime.dispose();
    });

    it('fetches the model list again for a model installed since it was read', async () => {
      installedModels.models = [MAIN_XL, CONTROL_MODELS[0]!];
      const { project, results, runtime, selectMain, send } = setup({ withEngine: true });
      selectMain(MAIN_XL);
      await send(request({ control_layers: [controlLayer('canny-xl')] }));
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];

      await send(request({ control_layers: [controlLayer('sketch-xl')], request_id: 'installed' }));

      expect(results.at(-1)).toEqual(expect.objectContaining({ request_id: 'installed', status: 'applied' }));
      const [sketch] = (results.at(-1) as { layer_ids: string[] }).layer_ids;
      expect(controlLeaf(project, sketch!).adapter.model).toBe('sketch-xl');
      runtime.dispose();
    });

    it.each([
      ['a model not installed', MAIN_XL, controlLayer('gone'), 'control_model_unsuitable'],
      ['a model of another base', MAIN_XL, controlLayer('canny-sd1'), 'control_model_unsuitable'],
      ['a model that is no control adapter', MAIN_XL, controlLayer('vae-xl'), 'control_model_unsuitable'],
      ['no main model', null, controlLayer('canny-xl'), 'control_model_unsuitable'],
      [
        'a weight below its kind’s floor',
        MAIN_Z,
        controlLayer('union-z', { weight: -0.5 }),
        'invalid_control_settings',
      ],
      [
        'a lone begin past the default end',
        MAIN_XL,
        controlLayer('canny-xl', { begin_step_percent: 1 }),
        'invalid_control_settings',
      ],
      ['an unknown filter', MAIN_XL, controlLayer('canny-xl', { filter: { type: 'nope' } }), 'invalid_filter'],
      [
        'a filter setting out of its options',
        MAIN_XL,
        controlLayer('canny-xl', { filter: { ...DEPTH_FILTER, model_size: 'huge' } }),
        'invalid_filter',
      ],
      [
        'a filter setting the filter lacks',
        MAIN_XL,
        controlLayer('canny-xl', { filter: { ...DEPTH_FILTER, strength: 1 } }),
        'invalid_filter',
      ],
    ])('refuses %s before changing the layout or canvas', async (_case, main, entry, reason) => {
      installedModels.models = [MAIN_XL, MAIN_Z, ...CONTROL_MODELS];
      const detection = stubDetection();
      const { project, results, runtime, selectMain, send } = setup({
        controlDetection: detection.deps,
        withEngine: true,
      });
      if (main) {
        selectMain(main);
      }
      const before = project();

      await send(
        request({
          control_layers: [entry, controlLayer('canny-xl', { filter: DEPTH_FILTER })],
          layout_edit: true,
          raster_layers: [rasterLayer('Base')],
        })
      );

      expect(results).toEqual([{ reason, request_id: 'request-1', status: 'failed' }]);
      expect(project().canvas.document).toBe(before.canvas.document);
      expect(project().layout.presetId).toBe(before.layout.presetId);
      expect(detection.runs).toHaveLength(0);
      runtime.dispose();
    });

    it('fails a request whose filter fails, leaving the canvas and adopting no map', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const detection = stubDetection(() => Promise.reject(new Error('out of memory')));
      const { project, results, runtime, selectMain, send } = setup({
        controlDetection: detection.deps,
        withEngine: true,
      });
      selectMain(MAIN_XL);
      const before = project().canvas.document;

      await send(
        request({
          control_layers: [controlLayer('canny-xl', { filter: DEPTH_FILTER })],
          raster_layers: [rasterLayer('Base')],
        })
      );

      expect(results).toEqual([{ reason: 'filter_failed', request_id: 'request-1', status: 'failed' }]);
      expect(project().canvas.document).toBe(before);
      expect(detection.durable).toEqual([]);
      runtime.dispose();
    });

    it('stops the other filters once one fails', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const signals: (AbortSignal | undefined)[] = [];
      const controlDetection: CanvasRecallControlDetectionDeps = {
        makeDurable: () => Promise.resolve(),
        runFilterGraph: ({ signal }) => {
          signals.push(signal);
          return signals.length === 1
            ? new Promise((_resolve, reject) => {
                setTimeout(() => reject(new Error('out of memory')), 0);
              })
            : new Promise(() => {});
        },
      };
      const { results, runtime, selectMain, send } = setup({ controlDetection, withEngine: true });
      selectMain(MAIN_XL);

      await send(
        request({
          control_layers: [
            controlLayer('canny-xl', { filter: DEPTH_FILTER }),
            controlLayer('canny-xl', { filter: DEPTH_FILTER }),
          ],
        })
      );

      expect(results).toEqual([{ reason: 'filter_failed', request_id: 'request-1', status: 'failed' }]);
      expect(signals).toHaveLength(2);
      expect(signals[1]?.aborted).toBe(true);
      runtime.dispose();
    });

    it('adopts no map when the canvas refuses the filtered request', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const detection = stubDetection();
      const { project, projectId, results, runtime, selectMain, send, store } = setup({
        controlDetection: detection.deps,
        withEngine: true,
      });
      selectMain(MAIN_XL);
      await send(request({ raster_layers: [rasterLayer('Locked')] }));
      const [locked] = (results[0] as { layer_ids: string[] }).layer_ids;
      store.commands.canvas.apply(projectId, {
        enabledUpdates: [],
        lockedUpdates: [{ id: locked!, isLocked: true }],
        type: 'applyCanvasLayerStackMutation',
      });
      const before = project().canvas.document;

      await send(
        request({
          control_layers: [controlLayer('canny-xl', { filter: DEPTH_FILTER })],
          remove_layer_ids: [locked],
          request_id: 'locked',
        })
      );

      expect(results.at(-1)).toEqual({ reason: 'layers_locked', request_id: 'locked', status: 'failed' });
      expect(detection.runs).toHaveLength(1);
      expect(project().canvas.document).toBe(before);
      expect(detection.durable).toEqual([]);
      runtime.dispose();
    });

    it('keeps a filtered layer applied when adopting its map fails afterwards', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const detection = stubDetection();
      const controlDetection: CanvasRecallControlDetectionDeps = {
        ...detection.deps,
        makeDurable: () => Promise.reject(new Error('offline')),
      };
      const { project, results, runtime, selectMain, send } = setup({ controlDetection, withEngine: true });
      selectMain(MAIN_XL);

      await send(request({ control_layers: [controlLayer('canny-xl', { filter: DEPTH_FILTER })] }));

      expect(results).toEqual([
        expect.objectContaining({ layers_added: 1, reason: 'post_commit_error', status: 'applied' }),
      ]);
      const [depth] = (results[0] as { layer_ids: string[] }).layer_ids;
      expect(controlLeaf(project, depth!).source).toMatchObject({ bitmap: { imageName: 'map-1.png' } });
      runtime.dispose();
    });

    it('stops a filter still running when it closes, and leaves the canvas alone', async () => {
      installedModels.models = [MAIN_XL, ...CONTROL_MODELS];
      const detection = stubDetection(() => new Promise<void>(() => {}));
      const { deliver, project, results, runtime, selectMain } = setup({
        controlDetection: detection.deps,
        withEngine: true,
      });
      selectMain(MAIN_XL);
      const before = project().canvas.document;

      deliver(request({ control_layers: [controlLayer('canny-xl', { filter: DEPTH_FILTER })] }));
      await vi.waitFor(() => expect(detection.runs).toHaveLength(1));
      runtime.dispose();

      expect(results).toEqual([{ reason: 'error', request_id: 'request-1', status: 'failed' }]);
      expect(detection.runs[0]!.signal?.aborted).toBe(true);
      await new Promise((resolve) => {
        setTimeout(resolve, 0);
      });
      expect(results).toHaveLength(1);
      expect(project().canvas.document).toBe(before);
      expect(detection.durable).toEqual([]);
    });

    it.each([
      ['without a model', { model_key: undefined }],
      ['with an empty model key', { model_key: '' }],
      ['with a filter lacking its type', { filter: { model_size: 'small' } }],
      ['with a weight that is no number', { weight: '1' }],
      ['without a scale', { scale_x: undefined }],
    ])('refuses a control layer %s as an invalid payload', async (_case, overrides) => {
      const { project, results, runtime, send } = setup({ withEngine: true });
      const before = project().canvas.document;

      await send(request({ control_layers: [controlLayer('canny-xl', overrides)] }));

      expect(results).toEqual([{ reason: 'invalid_payload', request_id: 'request-1', status: 'failed' }]);
      expect(project().canvas.document).toBe(before);
      runtime.dispose();
    });
  });
});
