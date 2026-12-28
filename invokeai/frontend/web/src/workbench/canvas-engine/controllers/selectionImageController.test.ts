import type { Rect } from '@workbench/canvas-engine/types';

import { createHistory } from '@workbench/canvas-engine/history/history';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { withSelectionHistory } from '@workbench/canvas-engine/selection/selectionHistory';
import { createSelectionState } from '@workbench/canvas-engine/selection/selectionState';
import { describe, expect, it, vi } from 'vitest';

import { SelectionImageController, type SelectionImageControllerOptions } from './selectionImageController';

type Baked = Awaited<ReturnType<SelectionImageControllerOptions['exportBaked']>>;

const at = (x: number): Rect => ({ height: 2, width: 2, x, y: 0 });

const createHarness = () => {
  const backend = createTestStubRasterBackend();
  const history = createHistory();
  const selection = withSelectionHistory(
    createSelectionState({
      backend,
      createPath2D: (d) => ({ d }) as unknown as Path2D,
      getDocumentSize: () => ({ height: 100, width: 100 }),
      onChange: () => undefined,
      reserveRaster: () => ({ release: () => undefined }),
    }),
    history
  );
  const started: string[] = [];
  const exports = new Map<string, { promise: Promise<Baked>; resolve: (baked: Baked) => void }>();
  const exportOf = (layerId: string) => {
    const known = exports.get(layerId);
    if (known) {
      return known;
    }
    let resolve: (baked: Baked) => void = () => undefined;
    const promise = new Promise<Baked>((settle) => {
      resolve = settle;
    });
    const deferred = { promise, resolve };
    exports.set(layerId, deferred);
    return deferred;
  };
  const controller = new SelectionImageController({
    concurrency: {
      canEdit: () => true,
      capturePermit: () => ({ epoch: 0 }),
      getEditRevision: () => 0,
      isGestureActive: () => false,
      isPermitCurrent: () => true,
      projectId: 'p1',
    },
    decodeImage: () => Promise.reject(new Error('unused')),
    exportBaked: (layerId) => {
      started.push(layerId);
      return exportOf(layerId).promise;
    },
    getDocument: () => null,
    isGuardCurrent: () => true,
    selection,
  });
  const release = vi.fn();
  const finishExport = (layerId: string, rect: Rect, surface = backend.createSurface(rect.width, rect.height)) =>
    exportOf(layerId).resolve({
      guard: {} as Extract<Baked, { status: 'ok' }>['guard'],
      rect,
      release,
      status: 'ok',
      surface,
    });
  return { backend, controller, finishExport, history, release, selection, started };
};

describe('SelectionImageController.fromLayer', () => {
  it('keeps the newest replace when an older export finishes last', async () => {
    const { controller, finishExport, history, release, selection } = createHarness();
    const a = controller.fromLayer('a', 'replace');
    const b = controller.fromLayer('b', 'replace');

    finishExport('b', at(10));
    await expect(b).resolves.toEqual({ status: 'selected' });
    finishExport('a', at(1));
    await expect(a).resolves.toEqual({ status: 'superseded' });

    expect(selection.bounds()).toEqual(at(10));
    expect(history.entries().past).toEqual(['Select']);
    expect(release).toHaveBeenCalledTimes(2);
    await history.undo();
    expect(selection.hasSelection()).toBe(false);
    expect(history.canUndo()).toBe(false);
  });

  it.each(['replace', 'add', 'subtract'] as const)('drops a pending %s when the user deselects', async (op) => {
    const { controller, finishExport, history, selection } = createHarness();
    selection.selectAll(at(0));
    const pending = controller.fromLayer('a', op);
    selection.clear();
    finishExport('a', at(1));

    await expect(pending).resolves.toEqual({ status: 'superseded' });
    expect(selection.hasSelection()).toBe(false);
    expect(history.entries().past).toEqual(['Select all', 'Deselect']);
  });

  it.each(['deselect', 'dispose'] as const)('never exports a request retired by %s while it waited', async (how) => {
    const { controller, finishExport, history, release, selection, started } = createHarness();
    selection.selectAll(at(0));
    const requests = ['a', 'b', 'c'].map((layerId) => controller.fromLayer(layerId, 'add'));
    if (how === 'deselect') {
      selection.clear();
    } else {
      controller.dispose();
    }
    const entries = history.entries();
    const bounds = selection.bounds();
    finishExport('a', at(10));

    await expect(Promise.all(requests)).resolves.toEqual(requests.map(() => ({ status: 'superseded' })));
    expect(started).toEqual(['a']);
    expect(release).toHaveBeenCalledOnce();
    expect(selection.bounds()).toEqual(bounds);
    expect(history.entries()).toEqual(entries);
  });

  it('does not queue a new request behind a retired export that is still running', async () => {
    const { controller, finishExport, selection } = createHarness();
    void controller.fromLayer('slow', 'add');
    selection.clear();
    const next = controller.fromLayer('b', 'add');
    finishExport('b', at(10));

    await expect(next).resolves.toEqual({ status: 'selected' });
    expect(selection.bounds()).toEqual(at(10));
  });

  it('applies Add then Subtract in request order when their exports finish in reverse', async () => {
    const { controller, finishExport, history, selection } = createHarness();
    const add = controller.fromLayer('a', 'add');
    const subtract = controller.fromLayer('b', 'subtract');

    finishExport('b', at(10));
    finishExport('a', at(1));

    // Out of order, the Subtract would find nothing to subtract from.
    await expect(Promise.all([add, subtract])).resolves.toEqual([{ status: 'selected' }, { status: 'selected' }]);
    expect(selection.bounds()).toEqual(at(1));
    expect(history.entries().past).toEqual(['Add to selection']);
  });

  it('adds to a pending replace requested before it', async () => {
    const { controller, finishExport, history, selection } = createHarness();
    selection.selectAll(at(50));
    const replace = controller.fromLayer('a', 'replace');
    const add = controller.fromLayer('b', 'add');

    finishExport('b', at(10));
    finishExport('a', at(1));

    await expect(Promise.all([replace, add])).resolves.toEqual([{ status: 'selected' }, { status: 'selected' }]);
    expect(selection.bounds()).toEqual({ height: 2, width: 11, x: 1, y: 0 });
    expect(history.entries().past).toEqual(['Select all', 'Select', 'Add to selection']);
  });

  it('reports a failed publish and still applies the request after it', async () => {
    const { backend, controller, finishExport, history, selection } = createHarness();
    selection.selectAll(at(0));
    const failing = controller.fromLayer('a', 'add');
    const next = controller.fromLayer('b', 'add');
    const unreadable = backend.createSurface(2, 2);
    Object.defineProperty(unreadable.ctx, 'getImageData', {
      value: () => {
        throw new Error('readback failed');
      },
    });

    finishExport('a', at(20), unreadable);
    finishExport('b', at(4));

    await expect(failing).resolves.toEqual({ message: 'readback failed', status: 'failed' });
    await expect(next).resolves.toEqual({ status: 'selected' });
    expect(selection.bounds()).toEqual({ height: 2, width: 6, x: 0, y: 0 });
    expect(history.entries().past).toEqual(['Select all', 'Add to selection']);
  });
});
