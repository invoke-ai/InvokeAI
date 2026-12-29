import type { CanvasEditRefusal } from '@workbench/canvas-engine/capabilities';
import type { CanvasProjectMutation } from '@workbench/canvas-engine/mutationContracts';
import type { ToolContext } from '@workbench/canvas-engine/tools/tool';
import type { PointerInput } from '@workbench/canvas-engine/types';
import type { VectorEditSession, VectorPointRef } from '@workbench/canvas-engine/vectorEditState';

import { documentFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { captureInsertionAnchor } from '@workbench/canvas-engine/document/insertionAnchors';
import { createVectorLayer } from '@workbench/canvas-engine/document/vectorLayerFactories';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { anchorsToBezierPoints } from '@workbench/canvas-engine/math/bezierPath';
import { createViewport } from '@workbench/canvas-engine/viewport';
import { normalizeCanvasDocumentContract } from '@workbench/canvasMigration';
import { applyCanvasProjectMutation } from '@workbench/canvasProjectMutations';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { describe, expect, it, vi } from 'vitest';

import { VectorEditingController } from './vectorEditingController';

const pointer = (x: number, y: number): PointerInput => ({
  documentPoint: { x, y },
  screenPoint: { x, y },
  buttons: 1,
  pressure: 0.5,
  pointerType: 'mouse',
  timeStamp: 0,
  modifiers: { alt: false, shift: false, ctrl: false, meta: false },
});
const harness = () => {
  const stores = createEngineStores();
  stores.snapToGrid.set(false);
  const ctx = { stores, updateCursor: vi.fn() } as unknown as ToolContext;
  const layer = createVectorLayer({ id: 'v', name: 'Vector' });
  Object.assign(layer, {
    guideColor: '#123456',
    fillColor: '#abcdef',
    fillEnabled: true,
    strokeEnabled: false,
    traceTaperEnds: true,
    traceTaper: 250,
  });
  layer.paths = [
    {
      id: 'p',
      name: null,
      isClosed: false,
      points: anchorsToBezierPoints([
        { x: 0, y: 0 },
        { x: 100, y: 0 },
        { x: 100, y: 100 },
      ]),
    },
  ];
  let project = applyCanvasProjectMutation(createInitialWorkbenchState().projects[0]!, {
    type: 'replaceCanvasDocument',
    document: documentFrom([layer], layer.id),
  });
  let session: VectorEditSession | null = null,
    refuse = false,
    nextId = 0;
  const edits: { forward: CanvasProjectMutation; inverse: CanvasProjectMutation }[] = [],
    refusals: CanvasEditRefusal[] = [];
  const viewport = createViewport();
  const controller = new VectorEditingController({
    session: {
      get: () => session,
      set: (value) => {
        session = value;
      },
    },
    getDocument: () => project.canvas.document,
    canEdit: () => true,
    isGestureActive: () => false,
    getToolId: () => 'spline',
    createId: () => `new-${++nextId}`,
    invalidate: vi.fn(),
    viewport,
    reportRefusal: (reason) => refusals.push(reason),
    captureInsertionAnchor: (id) =>
      captureInsertionAnchor(project.canvas.document.stacks, {
        projectId: project.id,
        stack: 'vector',
        editRevision: 0,
        aboveId: id,
      }),
    commit: (_label, forward, inverse) => {
      if (refuse) {
        return { status: 'over-budget' };
      }
      edits.push({ forward, inverse });
      project = applyCanvasProjectMutation(project, forward);
      controller.onDocumentChanged();
      return { status: 'committed' };
    },
  });
  controller.onActivate();
  const apply = (mutation: CanvasProjectMutation) => {
    project = applyCanvasProjectMutation(project, mutation);
    controller.onDocumentChanged();
  };
  return {
    controller,
    ctx,
    edits,
    refusals,
    state: () => session!,
    document: () => project.canvas.document,
    refuse: () => {
      refuse = true;
    },
    apply,
    select: (refs: VectorPointRef[]) => {
      session = { ...session!, selectedPoints: refs };
      controller.refreshAvailability();
    },
    selectEndpoints: () => {
      session = {
        ...session!,
        selectedPoints: [
          { pathId: 'p', pointIndex: 0 },
          { pathId: 'p', pointIndex: 2 },
        ],
      };
      controller.refreshAvailability();
    },
  };
};

describe('permanent vector editing', () => {
  it('toggles an already selected node off on Ctrl-click without recording an edit', () => {
    const h = harness();
    const click = (input: PointerInput) => {
      h.controller.onPointerDown(h.ctx, input);
      h.controller.onPointerUp(h.ctx, { ...input, buttons: 0 });
    };
    click(pointer(0, 0));
    const second = pointer(100, 100);
    const additive = { ...second, modifiers: { ...second.modifiers, ctrl: true } };
    click(additive);
    expect(h.state().selectedPoints.map(({ pointIndex }) => pointIndex)).toEqual([0, 2]);
    click(additive);
    expect(h.state().selectedPoints).toEqual([{ pathId: 'p', pointIndex: 0 }]);
    expect(h.edits).toHaveLength(0);
  });
  it('snaps the dragged Bézier handle in document space only while Ctrl is held', () => {
    const h = harness();
    const layer = h.document().stacks.vector![0]!;
    if (layer.type !== 'vector') {
      throw new Error('Expected vector');
    }
    h.apply({
      type: 'updateCanvasLayer',
      id: layer.id,
      patch: { transform: { ...layer.transform, x: 11, y: 9, scaleX: 2, scaleY: 3 } },
    });
    h.ctx.stores.bboxGrid.set(8);
    h.select([{ pathId: 'p', pointIndex: 0 }]);
    const point = () => h.state().paths[0]!.points[0]!;
    const move = pointer(55, 27);
    const ctrlMove = { ...move, modifiers: { ...move.modifiers, ctrl: true } };

    h.controller.onPointerDown(h.ctx, pointer(39, 9));
    h.controller.onPointerMove(h.ctx, move);
    expect(point().outHandle).toEqual({ x: 22, y: 6 });
    h.controller.onPointerMove(h.ctx, ctrlMove);
    expect(point().outHandle).toEqual({ x: 22.5, y: 5 });

    h.ctx.stores.snapToGrid.set(true);
    h.controller.onPointerMove(h.ctx, move);
    expect(point().outHandle).toEqual({ x: 22, y: 6 });
    h.controller.onPointerMove(h.ctx, ctrlMove);
    h.controller.onPointerUp(h.ctx, { ...ctrlMove, buttons: 0 });
    expect(point()).toMatchObject({ anchor: { x: 0, y: 0 }, outHandle: { x: 22.5, y: 5 } });
    expect(h.edits).toHaveLength(1);
  });

  it('pulls Smooth handles independently and keeps the existing opposite length', () => {
    const h = harness();
    h.select([{ pathId: 'p', pointIndex: 1 }]);
    h.controller.setPointType('smooth');
    const point = () => h.state().paths[0]!.points[1]!;
    const drag = (from: PointerInput, to: PointerInput) => {
      h.controller.onPointerDown(h.ctx, from);
      h.controller.onPointerMove(h.ctx, to);
      h.controller.onPointerUp(h.ctx, { ...to, buttons: 0 });
    };

    drag(pointer(100, 28), pointer(100, 45));
    expect(point()).toMatchObject({ type: 'smooth', inHandle: null, outHandle: { x: 100, y: 45 } });
    drag(pointer(100, -28), pointer(100, -15));
    expect(point()).toMatchObject({ inHandle: { x: 100, y: -15 }, outHandle: { x: 100, y: 45 } });
    drag(pointer(100, 45), pointer(130, 0));
    expect(point()).toMatchObject({ inHandle: { x: 85, y: 0 }, outHandle: { x: 130, y: 0 } });

    h.controller.setPointType('symmetric');
    expect(point()).toMatchObject({ inHandle: { x: 70, y: 0 }, outHandle: { x: 130, y: 0 } });
  });

  it('snaps the last selected node in document space and offsets the whole selection together', () => {
    const h = harness();
    const { ctx } = h;
    const layer = h.document().stacks.vector![0]!;
    if (layer.type !== 'vector') {
      throw new Error('Expected vector');
    }
    h.apply({
      type: 'updateCanvasLayer',
      id: layer.id,
      patch: { transform: { ...layer.transform, x: 11, y: 9, scaleX: 2, scaleY: 3 } },
    });
    h.select([
      { pathId: 'p', pointIndex: 0 },
      { pathId: 'p', pointIndex: 1 },
    ]);
    ctx.stores.snapToGrid.set(true);
    ctx.stores.bboxGrid.set(16);
    const readAnchors = () => h.state().paths[0]!.points.map(({ anchor }) => anchor);
    const down = pointer(11, 9);
    const move = pointer(17.25, 18.25);
    const expectActiveAt = (x: number, y: number) => {
      const active = readAnchors()[1]!;
      expect(11 + 2 * active.x).toBeCloseTo(x);
      expect(9 + 3 * active.y).toBeCloseTo(y);
    };
    h.controller.onPointerDown(ctx, { ...down, modifiers: { ...down.modifiers, ctrl: true } });
    h.controller.onPointerMove(ctx, { ...move, modifiers: { ...move.modifiers, alt: true } });
    expectActiveAt(224, 16);
    h.controller.onPointerMove(ctx, { ...move, modifiers: { ...move.modifiers, ctrl: true, shift: true } });
    expectActiveAt(217.25, 18.25);
    const pixelMove = { ...move, modifiers: { ...move.modifiers, shift: true } };
    h.controller.onPointerMove(ctx, pixelMove);
    expectActiveAt(217, 18);
    ctx.stores.snapToGrid.set(false);
    h.controller.onPointerMove(ctx, { ...move, modifiers: { ...move.modifiers, ctrl: true } });
    expectActiveAt(224, 16);
    h.controller.onPointerMove(ctx, pixelMove);
    expectActiveAt(217, 18);
    ctx.stores.snapToGrid.set(true);
    h.controller.onPointerMove(ctx, move);
    // The active anchor lands at document (224, 16); the grabbed anchor remains off-grid.
    const [grabbed, active, outside] = readAnchors();
    expectActiveAt(224, 16);
    expect(active!.x - grabbed!.x).toBeCloseTo(100);
    expect(active!.y).toBeCloseTo(grabbed!.y);
    expect(outside).toEqual({ x: 100, y: 100 });
    expect(h.state().selectedPoints.at(-1)?.pointIndex).toBe(1);
    h.controller.onPointerUp(ctx, move);
    expect(h.edits).toHaveLength(1);
  });

  it('snaps Extrude preview and placement while a handle drag stays free', () => {
    const h = harness();
    const { ctx } = h;
    ctx.stores.snapToGrid.set(true);
    ctx.stores.bboxGrid.set(8);
    h.controller.onPointerDown(ctx, pointer(100, 100));
    h.controller.onPointerUp(ctx, pointer(100, 100));
    h.controller.extrude(ctx, { x: 109, y: 129 });
    const tip = () => h.state().paths[0]!.points.at(-1)!;
    expect(tip().anchor).toEqual({ x: 112, y: 128 });
    h.controller.onPointerMove(ctx, pointer(116, 138));
    expect(tip().anchor).toEqual({ x: 120, y: 136 });
    const fractional = pointer(119.75, 143.75);
    h.controller.onPointerMove(ctx, { ...fractional, modifiers: { ...fractional.modifiers, ctrl: true } });
    expect(tip().anchor).toEqual({ x: 119.75, y: 143.75 });
    h.controller.onPointerDown(ctx, pointer(116, 138));
    h.controller.onPointerUp(ctx, { ...fractional, modifiers: { ...fractional.modifiers, shift: true } });
    expect(tip().anchor).toEqual({ x: 120, y: 144 });

    // The selected tip offers a virtual incoming handle aimed at the previous anchor.
    h.controller.onPointerDown(ctx, pointer(108, 119));
    h.controller.onPointerMove(ctx, pointer(111, 130));
    h.controller.onPointerUp(ctx, pointer(111, 130));
    expect(tip().anchor).toEqual({ x: 120, y: 144 });
    expect(tip().inHandle?.x).toBeCloseTo(111.4, 0);
    expect(tip().inHandle?.y).toBeCloseTo(129.5, 0);
  });
  it('pastes geometry into a differently transformed vector layer at the original document position', () => {
    const h = harness();
    const source = h.document().stacks.vector![0]!;
    if (source.type !== 'vector') {
      throw new Error('Expected vector');
    }
    const target = createVectorLayer({ id: 'target', name: 'Target' });
    target.transform = { ...target.transform, x: 20, y: 30, scaleX: 2, scaleY: 4 };
    const path = source.paths[0]!;
    const withHandle = {
      ...path,
      points: [{ ...path.points[0]!, outHandle: { x: 40, y: 20 } }, ...path.points.slice(1)],
    };
    h.apply({
      type: 'replaceCanvasDocument',
      document: documentFrom([{ ...source, paths: [withHandle] }, target], 'v'),
    });
    expect(h.controller.targetContextMenu({ x: 50, y: 7.5 })).toEqual({ pointIndex: null });
    expect(h.controller.copySelectedPaths()).toBe(true);
    expect(h.edits).toHaveLength(0);
    h.apply({ type: 'setCanvasSelectedLayer', id: target.id });
    expect(h.controller.pastePaths()).toBe(true);
    const pasted = h.state().paths[0]!;
    expect(pasted.id).not.toBe(path.id);
    expect(pasted.points.map(({ anchor }) => anchor)).toEqual([
      { x: -10, y: -7.5 },
      { x: 40, y: -7.5 },
      { x: 40, y: 17.5 },
    ]);
    expect(pasted.points[0]!.outHandle).toEqual({ x: 10, y: -2.5 });
    expect(h.state().activePathId).toBe(pasted.id);
    expect(h.state().selectedPoints.map(({ pathId }) => pathId)).toEqual([pasted.id, pasted.id, pasted.id]);
    expect(h.edits).toHaveLength(1);
    h.apply(h.edits[0]!.inverse);
    expect(h.state().paths).toEqual([]);
    expect(h.document().stacks.vector?.find(({ id }) => id === 'v')).toMatchObject({ paths: [withHandle] });
  });
  it.each([0, 2])('extends endpoint %i under the pointer and commits once on click', (endpoint) => {
    const h = harness();
    const { ctx } = h;
    const before = h.state().paths[0]!.points.map(({ anchor }) => anchor);
    h.controller.onPointerDown(ctx, pointer(before[endpoint]!.x, before[endpoint]!.y));
    h.controller.onPointerUp(ctx, pointer(before[endpoint]!.x, before[endpoint]!.y));
    expect(h.controller.canExtrude()).toBe(true);

    const anchors = (x: number, y: number) => (endpoint === 0 ? [{ x, y }, ...before] : [...before, { x, y }]);
    const readAnchors = () => h.state().paths[0]!.points.map(({ anchor }) => anchor);
    h.controller.extrude(ctx, { x: 120, y: 130 });
    expect(readAnchors()).toEqual(anchors(120, 130));
    h.controller.extrude(ctx, { x: 180, y: 190 });
    expect(readAnchors()).toEqual(anchors(120, 130));
    h.controller.onPointerMove(ctx, { ...pointer(121, 131), buttons: 0 });
    expect(readAnchors()).toEqual(anchors(121, 131));
    expect(h.edits).toHaveLength(0);

    h.controller.onKeyCommand(ctx, 'cancel');
    expect(readAnchors()).toEqual(before);
    expect(h.state().selectedPoints).toEqual([{ pathId: 'p', pointIndex: endpoint }]);
    h.controller.extrude(ctx, { x: 140, y: 150 });
    h.controller.onPointerDown(ctx, pointer(141, 151));
    expect(h.edits).toHaveLength(0);
    h.controller.onPointerUp(ctx, { ...pointer(142, 152), buttons: 0 });
    expect(readAnchors()).toEqual(anchors(142, 152));
    expect(h.edits).toHaveLength(1);
    h.apply(h.edits[0]!.inverse);
    expect(readAnchors()).toEqual(before);
  });
  it('starts neutral, nudges a selected path through history, then clears activation on Escape', () => {
    const h = harness();
    expect(h.state().activePathId).toBeNull();
    expect(h.controller.targetContextMenu({ x: 50, y: 0 })).toEqual({ pointIndex: null });
    h.controller.nudge(10, 0);
    expect(h.state().paths[0]!.points[0]!.anchor.x).toBe(10);
    expect(h.edits).toHaveLength(1);
    h.apply(h.edits[0]!.inverse);
    expect(h.state().paths[0]!.points[0]!.anchor.x).toBe(0);
    h.apply(h.edits[0]!.forward);
    expect(h.state().paths[0]!.points[0]!.anchor.x).toBe(10);
    h.controller.onKeyCommand({} as ToolContext, 'cancel');
    expect(h.state().activePathId).toBeNull();
  });
  it('keeps the individual transform frame during nudge and cancels an unfinished point drag', () => {
    const h = harness();
    h.controller.targetContextMenu({ x: 50, y: 0 });
    h.controller.transformPath();
    h.controller.nudge(1, 10);
    expect(h.state().pathTransform?.transform).toMatchObject({ x: 1, y: 10 });
    expect(h.state().paths[0]!.points[0]!.anchor).toEqual({ x: 1, y: 10 });
    h.controller.onKeyCommand({} as ToolContext, 'cancel');
    h.controller.onPointerDown({} as ToolContext, pointer(1, 10));
    h.controller.onPointerMove(h.ctx, pointer(20, 20));
    h.controller.onPointerCancel();
    expect(h.state().paths[0]!.points[0]!.anchor).toEqual({ x: 1, y: 10 });
    expect(h.edits).toHaveLength(1);
  });
  it('nudges the group as one history edit and restores all contours when a transform drag is cancelled', () => {
    const h = harness();
    const primary = h.state().paths[0]!;
    const secondary = {
      ...primary,
      id: 'other',
      points: [
        { ...anchorsToBezierPoints([{ x: 10, y: 120 }])[0]!, outHandle: { x: 25, y: 120 } },
        ...anchorsToBezierPoints([{ x: 90, y: 120 }]),
      ],
    };
    h.apply({
      type: 'updateCanvasLayerConfig',
      id: 'v',
      config: { layerType: 'vector', paths: [primary, secondary] },
    });
    h.select(
      [primary, secondary].flatMap((path) => path.points.map((_, pointIndex) => ({ pathId: path.id, pointIndex })))
    );
    h.controller.transformPath();
    expect(h.state().pathTransform?.rect).toEqual({ x: 0, y: 0, width: 100, height: 120 });
    h.controller.nudge(10, 15);
    const nudged = h.state().paths;
    expect(nudged[0]!.points[0]!.anchor).toEqual({ x: 10, y: 15 });
    expect(nudged[1]!.points[0]).toMatchObject({ anchor: { x: 20, y: 135 }, outHandle: { x: 35, y: 135 } });
    h.controller.onPointerDown(h.ctx, pointer(60, 75));
    h.controller.onPointerMove(h.ctx, pointer(70, 95));
    expect(h.state().paths.map((path) => path.points[0]!.anchor)).toEqual([
      { x: 20, y: 35 },
      { x: 30, y: 155 },
    ]);
    h.controller.onPointerCancel();
    expect(h.state().paths).toEqual(nudged);
    expect(h.edits).toHaveLength(1);
    h.apply(h.edits[0]!.inverse);
    expect(h.state().paths).toEqual([primary, secondary]);
    expect(h.state().pathTransform).toBeNull();
  });
  it('uses viewport distance consistently for three-point Join under non-uniform scaling', () => {
    const h = harness();
    const layer = h.document().stacks.vector![0]!;
    if (layer.type !== 'vector') {
      throw new Error('Expected vector');
    }
    h.apply({
      type: 'updateCanvasLayerConfig',
      id: layer.id,
      config: {
        layerType: 'vector',
        paths: [
          {
            ...layer.paths[0]!,
            points: anchorsToBezierPoints([
              { x: 0, y: 0 },
              { x: 5, y: 5 },
              { x: 10, y: 0 },
            ]),
          },
        ],
      },
    });
    h.apply({
      type: 'updateCanvasLayer',
      id: layer.id,
      patch: { transform: { ...layer.transform, scaleX: 100, scaleY: 0.01 } },
    });
    h.selectEndpoints();
    expect(h.state().canJoin).toBe(true);
    h.controller.join();
    expect(h.state().paths[0]!.isClosed).toBe(true);
  });
  it('splits and rejoins endpoints, nudges only a selected point and replays history', () => {
    const h = harness();
    h.controller.targetContextMenu({ x: 100, y: 0 });
    h.controller.nudge(0, 10);
    expect(h.state().paths[0]!.points.map((point) => point.anchor)).toEqual([
      { x: 0, y: 0 },
      { x: 100, y: 10 },
      { x: 100, y: 100 },
    ]);
    h.controller.split();
    expect(h.state().paths).toHaveLength(2);
    const [a, b] = h.state().paths;
    h.select([
      { pathId: a!.id, pointIndex: a!.points.length - 1 },
      { pathId: b!.id, pointIndex: 0 },
    ]);
    expect(h.state().canJoin).toBe(true);
    h.controller.join();
    expect(h.state().paths).toHaveLength(1);
    expect(h.state().paths[0]!.points).toHaveLength(3);
    const last = h.edits.at(-1)!;
    h.apply(last.inverse);
    expect(h.state().paths).toHaveLength(2);
    h.apply(last.forward);
    expect(h.state().paths).toHaveLength(1);
  });
  it.each([false, true])('retains the mark when welding endpoints (two contours: %s)', (separate) => {
    const h = harness();
    const [path] = h.state().paths;
    const points = anchorsToBezierPoints([
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 5 },
    ]);
    points[0]!.taperMarked = true;
    const paths = separate
      ? [
          { ...path!, points: points.slice(0, 2) },
          { ...path!, id: 'target', points: points.slice(2) },
        ]
      : [{ ...path!, points }];
    h.apply({ type: 'updateCanvasLayerConfig', id: 'v', config: { layerType: 'vector', paths } });
    h.select([
      { pathId: 'p', pointIndex: 0 },
      { pathId: separate ? 'target' : 'p', pointIndex: separate ? 1 : 3 },
    ]);
    h.controller.join();
    expect(h.state().paths).toHaveLength(1);
    expect(
      h
        .state()
        .paths[0]!.points.filter((point) => point.taperMarked)
        .map((point) => point.anchor)
    ).toEqual([{ x: 0, y: 5 }]);
  });

  it('snaps a contour group using its last moved node when the active node stays behind', () => {
    const h = harness();
    const [path] = h.state().paths;
    const shifted = (id: string, dy: number) => ({
      ...path!,
      id,
      points: path!.points.map((point) => ({ ...point, anchor: { x: point.anchor.x, y: point.anchor.y + dy } })),
    });
    h.apply({
      type: 'updateCanvasLayerConfig',
      id: 'v',
      config: { layerType: 'vector', paths: [path!, shifted('b', 200), shifted('c', 400)] },
    });
    h.select([
      ...['p', 'b'].flatMap((pathId) => [0, 1, 2].map((pointIndex) => ({ pathId, pointIndex }))),
      { pathId: 'c', pointIndex: 0 },
    ]);
    h.ctx.stores.snapToGrid.set(true);
    h.ctx.stores.bboxGrid.set(16);
    h.controller.onPointerDown(h.ctx, pointer(50, 0));
    h.controller.onPointerMove(h.ctx, pointer(55, 6));
    expect(h.state().paths.map((path) => path.points.map(({ anchor }) => anchor))).toEqual([
      [
        { x: 12, y: 4 },
        { x: 112, y: 4 },
        { x: 112, y: 104 },
      ],
      [
        { x: 12, y: 204 },
        { x: 112, y: 204 },
        { x: 112, y: 304 },
      ],
      [
        { x: 0, y: 400 },
        { x: 100, y: 400 },
        { x: 100, y: 500 },
      ],
    ]);
  });

  it('disables three-point welding when endpoints are close on screen despite a large local distance', () => {
    const h = harness(),
      layer = h.document().stacks.vector![0]!;
    if (layer.type !== 'vector') {
      throw new Error('Expected vector');
    }
    h.apply({
      type: 'updateCanvasLayerConfig',
      id: 'v',
      config: {
        layerType: 'vector',
        paths: [
          {
            ...layer.paths[0]!,
            points: anchorsToBezierPoints([
              { x: 0, y: 0 },
              { x: 5, y: 5 },
              { x: 0, y: 10 },
            ]),
          },
        ],
      },
    });
    h.apply({
      type: 'updateCanvasLayer',
      id: 'v',
      patch: { transform: { ...layer.transform, scaleX: 100, scaleY: 0.01 } },
    });
    h.selectEndpoints();
    expect(h.state().canJoin).toBe(false);
    h.controller.join();
    expect(h.edits).toHaveLength(0);
  });
  it('reports refused edits, restores committed geometry, and extracts a copy without retargeting', () => {
    const h = harness();
    h.apply({
      type: 'updateCanvasLayerConfig',
      id: 'v',
      config: { layerType: 'vector', strokeColor: '#987654', strokeWidth: 19 },
    });
    h.controller.targetContextMenu({ x: 50, y: 0 });
    h.controller.extractPath();
    expect(h.document().selectedLayerId).toBe('v');
    expect(h.document().stacks.vector).toHaveLength(2);
    const copy = h.document().stacks.vector![0]!;
    if (copy.type !== 'vector') {
      throw new Error('Expected vector');
    }
    expect(copy).toMatchObject({ strokeColor: '#987654', strokeWidth: 19 });
    expect(copy.paths[0]!.id).not.toBe('p');
    expect(copy.paths[0]!.points).toEqual(h.state().paths[0]!.points);
    const loaded = normalizeCanvasDocumentContract(JSON.parse(JSON.stringify(h.document())));
    expect(loaded?.version).toBe(7);
    expect(loaded?.stacks.vector?.[0]).toEqual(copy);
    h.refuse();
    h.controller.nudge(10, 0);
    expect(h.refusals).toEqual(['over-budget']);
    expect(h.state().paths[0]!.points[0]!.anchor.x).toBe(0);
  });
});
