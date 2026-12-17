import type { SocketHub } from '@platform/transport/socketHub';
import type { WorkbenchCommands } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { getDocumentLeaves } from '@workbench/canvas-engine/api';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { createCanvasEngine } from '@workbench/canvas-operations/createCanvasEngine';
import { getOrCreateEngine } from '@workbench/canvas-operations/engineRegistry';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  CANVAS_RECALL_REQUESTED_EVENT,
  CANVAS_RECALL_RESULT_EVENT,
  createCanvasRecallRequestRuntime,
} from './canvasRecallRequestRuntime';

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

const setup = ({
  engineWaitMs = 0,
  withCommands = (commands) => commands,
  withEngine = false,
}: {
  engineWaitMs?: number;
  /** Wraps the store's commands, e.g. to make one of them fail. */
  withCommands?: (commands: WorkbenchCommands) => WorkbenchCommands;
  withEngine?: boolean;
} = {}) => {
  const store = createWorkbenchStore(createInitialWorkbenchState(), {
    loadLayoutPresetWidgets: () => Promise.resolve(),
  });
  const projectId = store.queries.getSnapshot().activeProject.id;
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
  const engine = withEngine
    ? getOrCreateEngine(
        projectId,
        {
          backend: createTestStubRasterBackend(),
          ensureProjectOnServer: () => Promise.resolve(),
          imageResolver: () => Promise.resolve(new Blob()),
          mutationPort: createCanvasProjectMutationPort(store, projectId),
          reportError: () => undefined,
        },
        createCanvasEngine
      )
    : null;
  const runtime = createCanvasRecallRequestRuntime({
    commands: withCommands(store.commands),
    engineWaitMs,
    getSessionUserId: () => 'owner',
    hub,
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
  const layerNames = (stack: 'raster' | 'regional_guidance' | 'inpaint_mask') =>
    project().canvas.document.stacks[stack].map((node) => node.name);

  return { deliver, engine, layerNames, project, projectId, results, runtime, send, store };
};

describe('createCanvasRecallRequestRuntime', () => {
  beforeEach(() => {
    accountLifecycle.activate('owner');
  });

  afterEach(() => {
    // Disposes the engines the default registry holds.
    accountLifecycle.invalidate();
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
        layers_removed: 0,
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
      layers_removed: 2,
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
      layers_removed: 2,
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

  it('removes layers without a mounted canvas, and refuses to remove a locked one', async () => {
    const { layerNames, project, projectId, results, runtime, send, store } = setup();
    const raster = (name: string) => ({ ...placement(`${name}.png`, 0, 0, name), scale_x: 1, scale_y: 1 });
    await send(request({ raster_layers: [raster('Gone'), raster('Locked')] }));
    const [gone, locked] = (results[0] as { layer_ids: string[] }).layer_ids;

    await send(request({ remove_layer_ids: [gone], request_id: 'remove' }));
    expect(results.at(-1)).toEqual({
      layer_ids: [],
      layers_added: 0,
      layers_removed: 1,
      reason: null,
      request_id: 'remove',
      status: 'applied',
    });
    expect(layerNames('raster')).not.toContain('Gone');

    store.commands.canvas.apply(projectId, {
      enabledUpdates: [],
      lockedUpdates: [{ id: locked!, isLocked: true }],
      type: 'applyCanvasLayerStackMutation',
    });
    const before = project().canvas.document;
    await send(request({ raster_layers: [raster('New')], remove_layer_ids: [locked], request_id: 'locked' }));

    expect(results.at(-1)).toEqual({ reason: 'layers_locked', request_id: 'locked', status: 'failed' });
    expect(project().canvas.document).toBe(before);
    runtime.dispose();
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
      layers_removed: 0,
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

  it('commits through the project without a mounted canvas', async () => {
    const { layerNames, results, runtime, send } = setup();

    await send(request({ raster_layers: [{ ...placement('a.png', 0, 0, 'Recalled'), scale_x: 1, scale_y: 1 }] }));

    expect(results).toEqual([
      {
        layer_ids: [expect.any(String)],
        layers_added: 1,
        layers_removed: 0,
        reason: null,
        request_id: 'request-1',
        status: 'applied',
      },
    ]);
    expect(layerNames('raster')).toContain('Recalled');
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
        layers_removed: 0,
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
    let failing: 'bbox' | 'board' = 'bbox';
    const { layerNames, results, runtime, send } = setup({
      withCommands: (commands) => ({
        ...commands,
        canvas: {
          ...commands.canvas,
          apply: (projectId, mutation, origin) => {
            if (failing === 'bbox' && mutation.type === 'setCanvasBbox') {
              throw new Error('frame commit crashed');
            }
            return commands.canvas.apply(projectId, mutation, origin);
          },
        },
        gallery: {
          ...commands.gallery,
          selectBoard: () => {
            throw new Error('board selection crashed');
          },
        },
      }),
    });
    const raster = (name: string) => [{ ...placement(`${name}.png`, 0, 0, name), scale_x: 1, scale_y: 1 }];

    await send(request({ bbox: { height: 512, width: 512, x: 0, y: 0 }, raster_layers: raster('First') }));
    failing = 'board';
    await send(request({ board_id: 'board-7', raster_layers: raster('Second'), request_id: 'request-2' }));

    expect(results).toEqual([
      {
        layer_ids: [expect.any(String)],
        layers_added: 1,
        layers_removed: 0,
        reason: 'post_commit_error',
        request_id: 'request-1',
        status: 'applied',
      },
      {
        layer_ids: [expect.any(String)],
        layers_added: 1,
        layers_removed: 0,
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
      { layer_ids: [], layers_added: 0, layers_removed: 0, reason: null, request_id: 'request-1', status: 'applied' },
    ]);
    expect(project().layout.presetId).toBe('edit');
    expect(getProjectWidgetValues(project(), 'gallery')).toMatchObject({
      autoAddBoardId: 'board-7',
      selectedBoardId: 'board-7',
    });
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
});
