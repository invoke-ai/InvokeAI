import type { Rect } from '@workbench/canvas-engine/types';

import { RasterMemoryBudgetController } from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import { createHistory } from '@workbench/canvas-engine/history/history';
import { createTestStubRasterBackend, type StubRasterSurface } from '@workbench/canvas-engine/render/raster.testStub';
import { createSelectionState } from '@workbench/canvas-engine/selection/selectionState';
import { describe, expect, it, vi } from 'vitest';

import { withSelectionHistory } from './selectionHistory';

const DOC = { height: 100, width: 100 };
const rectBounds = (x: number, y: number, w: number, h: number): Rect => ({ height: h, width: w, x, y });
const fakePath = (id: string): Path2D => ({ id }) as unknown as Path2D;

const createRaster = (budgetBytes?: number) => {
  const memory = new RasterMemoryBudgetController({ budgetBytes });
  const reserveRaster = vi.fn((bytes: number) => {
    const reservation = memory.reserveOperation(bytes, { purpose: 'layer-operation' });
    return reservation.status === 'ok' ? reservation.lease : null;
  });
  return { memory, reserveRaster };
};

const createHarness = (
  options: Parameters<typeof createHistory>[0] = {},
  readbackAlpha = 0,
  rasterBudgetBytes?: number
) => {
  const { memory, reserveRaster } = createRaster(rasterBudgetBytes);
  const history = createHistory(options);
  const backend = createTestStubRasterBackend({ readbackAlpha });
  const createSurface = vi.fn(backend.createSurface);
  const onChange = vi.fn();
  const selection = withSelectionHistory(
    createSelectionState({
      backend: { ...backend, createSurface },
      createPath2D: (d) => ({ d }) as unknown as Path2D,
      getDocumentSize: () => DOC,
      onChange,
      reserveRaster,
    }),
    history
  );
  return { createSurface, history, memory, onChange, reserveRaster, selection };
};

describe('withSelectionHistory', () => {
  it('records each selection change as one labelled step', () => {
    const { history, selection } = createHarness();
    selection.selectAll(rectBounds(0, 0, 100, 100));
    selection.commit({ bounds: rectBounds(10, 10, 20, 20), op: 'subtract', path: fakePath('a') });
    selection.invert(rectBounds(0, 0, 100, 100));
    selection.clear();
    expect(history.entries().past).toEqual(['Select all', 'Subtract from selection', 'Invert selection', 'Deselect']);
  });

  it('undo and redo replay the captured selections without recording again', async () => {
    const { history, selection } = createHarness();
    selection.commit({ bounds: rectBounds(10, 10, 20, 20), op: 'replace', path: fakePath('a') });
    selection.commit({ bounds: rectBounds(40, 40, 10, 10), op: 'add', path: fakePath('b') });
    expect(selection.bounds()).toEqual(rectBounds(10, 10, 40, 40));

    await history.undo();
    expect(selection.bounds()).toEqual(rectBounds(10, 10, 20, 20));
    expect(selection.antsPaths()).toHaveLength(1);
    await history.undo();
    expect(selection.hasSelection()).toBe(false);
    expect(selection.antsPaths()).toEqual([]);
    await history.redo();
    await history.redo();
    expect(selection.bounds()).toEqual(rectBounds(10, 10, 40, 40));
    expect(selection.antsPaths()).toHaveLength(2);
    expect(history.entries()).toEqual({ evicted: 0, future: [], past: ['Select', 'Add to selection'] });
  });

  it('records nothing for a call that leaves the selection unchanged', () => {
    const { history, selection } = createHarness();
    selection.clear();
    selection.commit({ bounds: rectBounds(10, 10, 20, 20), op: 'intersect', path: fakePath('a') });
    expect(history.canUndo()).toBe(false);
  });

  it('records a pixel-mask replacement as Select object and undoes it to the prior selection', async () => {
    const { history, selection } = createHarness();
    const backend = createTestStubRasterBackend();
    const surface = backend.createSurface(2, 2);
    const pixels = {
      colorSpace: 'srgb',
      data: new Uint8ClampedArray([0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      height: 2,
      width: 2,
    } as ImageData;
    Object.defineProperty(surface.ctx, 'getImageData', { value: () => pixels });

    selection.replaceMask({ rect: rectBounds(7, -3, 2, 2), surface });

    expect(history.entries().past).toEqual(['Select object']);
    expect(selection.bounds()).toEqual(rectBounds(7, -3, 2, 2));
    await history.undo();
    expect(selection.hasSelection()).toBe(false);
  });

  it('labels a degenerate replace as the deselect it performs', () => {
    const { history, selection } = createHarness();
    selection.selectAll(rectBounds(0, 0, 100, 100));
    selection.commit({ bounds: rectBounds(5, 5, 0, 0), op: 'replace', path: fakePath('tiny') });
    expect(history.entries().past).toEqual(['Select all', 'Deselect']);
    expect(selection.hasSelection()).toBe(false);
  });

  it('charges a plane shared between consecutive steps once', () => {
    const { history, selection } = createHarness();
    selection.selectAll(rectBounds(0, 0, 100, 100));
    expect(history.byteSize()).toBe(100 * 100);
    selection.invert(rectBounds(0, 0, 100, 100));
    expect(history.byteSize()).toBe(2 * 100 * 100);
  });

  it('rolls a change back exactly when its step could never be kept', () => {
    const { history, selection } = createHarness({ byteBudget: 100 });
    selection.selectAll(rectBounds(0, 0, 2, 2));

    // A 100×100 selection plane alone exceeds the whole budget.
    selection.commit({ bounds: rectBounds(0, 0, 100, 100), op: 'replace', path: fakePath('big') });
    expect(selection.bounds()).toEqual(rectBounds(0, 0, 2, 2));
    expect(history.entries().past).toEqual(['Select all']);
  });

  it('refuses a Select all history could never keep without touching the mask surface', () => {
    const { createSurface, history, selection } = createHarness({ byteBudget: 100 });
    selection.selectAll(rectBounds(0, 0, 2, 2));
    const before = selection.snapshot();
    const { callLog } = selection.mask()!.surface as StubRasterSurface;
    const calls = callLog.length;

    selection.selectAll(rectBounds(0, 0, 100, 100));

    expect(createSurface.mock.calls).toEqual([[2, 2]]);
    expect(callLog).toHaveLength(calls);
    expect(selection.snapshot()).toEqual(before);
    expect(history.entries().past).toEqual(['Select all']);
  });

  it('refuses an applyMask replace history could never keep without requesting a surface', () => {
    const { createSurface, history, selection } = createHarness({ byteBudget: 100 });
    const surface = createTestStubRasterBackend().createSurface(20, 20);

    expect(selection.applyMask({ rect: rectBounds(0, 0, 20, 20), surface }, 'replace')).toBe('over-budget');
    expect(createSurface).not.toHaveBeenCalled();
    expect(selection.hasSelection()).toBe(false);
    expect(history.entries().past).toEqual([]);
  });

  it.each(['replace', 'subtract'] as const)(
    'refuses a %s whose outline is too detailed, then selects a solid mask of the same size',
    (op) => {
      const backend = createTestStubRasterBackend();
      const { memory, reserveRaster } = createRaster();
      const history = createHistory();
      const onChange = vi.fn();
      const fragment = (surface: StubRasterSurface): StubRasterSurface => {
        const data = new Uint8ClampedArray(4 * 4 * 4);
        for (let y = 0; y < 4; y += 1) {
          for (let x = y % 2; x < 4; x += 2) {
            data[(y * 4 + x) * 4 + 3] = 255;
          }
        }
        Object.defineProperty(surface.ctx, 'getImageData', {
          value: () => ({ colorSpace: 'srgb', data, height: 4, width: 4 }) as ImageData,
        });
        return surface;
      };
      let fragmented = false;
      const created: StubRasterSurface[] = [];
      const selection = withSelectionHistory(
        createSelectionState({
          backend: {
            ...backend,
            createSurface: (width, height) => {
              const surface = backend.createSurface(width, height);
              created.push(surface);
              return fragmented ? fragment(surface) : surface;
            },
          },
          createPath2D: (d) => ({ d }) as unknown as Path2D,
          getDocumentSize: () => DOC,
          onChange,
          // A solid 4×4 square has 16 edges, a checkerboard of that size 32.
          outlineEdgeLimit: 16,
          reserveRaster,
        }),
        history
      );
      selection.selectAll(rectBounds(0, 0, 4, 4));
      const before = selection.snapshot();
      const priorSurface = selection.mask()!.surface as StubRasterSurface;
      const calls = priorSurface.callLog.length;
      const bytes = history.byteSize();
      onChange.mockClear();

      fragmented = true;
      expect(
        selection.applyMask({ rect: rectBounds(0, 0, 4, 4), surface: fragment(backend.createSurface(4, 4)) }, op)
      ).toBe('too-detailed');

      expect(selection.mask()).toEqual({ rect: rectBounds(0, 0, 4, 4), surface: priorSurface });
      expect(priorSurface.callLog).toHaveLength(calls);
      expect(selection.snapshot()).toEqual(before);
      expect(selection.antsPaths()).toEqual([{ d: 'M 0 0 L 4 0 L 4 4 L 0 4 Z' }]);
      expect(onChange).not.toHaveBeenCalled();
      expect(history.entries()).toEqual({ evicted: 0, future: [], past: ['Select all'] });
      expect(history.byteSize()).toBe(bytes);
      expect(memory.snapshot().reservedBytes).toBe(0);
      expect(created.map(({ height, width }) => [width, height])).toEqual([
        [4, 4],
        [0, 0],
      ]);

      fragmented = false;
      expect(
        selection.applyMask({ rect: rectBounds(10, 0, 4, 4), surface: backend.createSurface(4, 4) }, 'replace')
      ).toBe('applied');
      expect(selection.antsPaths()).toEqual([{ d: 'M 10 0 L 14 0 L 14 4 L 10 4 Z' }]);
      expect(history.entries().past).toEqual(['Select all', 'Select']);
    }
  );

  it('charges an Add after an undo for both planes it retains', async () => {
    const { history, selection } = createHarness({}, 255);
    const apply = (x: number, op: 'add' | 'replace') =>
      selection.applyMask(
        { rect: rectBounds(x, 0, 2, 2), surface: createTestStubRasterBackend().createSurface(2, 2) },
        op
      );
    apply(0, 'replace');
    apply(2, 'add');
    await history.undo();

    expect(apply(4, 'add')).toBe('applied');
    expect(selection.bounds()).toEqual(rectBounds(0, 0, 6, 2));
    expect(history.entries()).toEqual({ evicted: 0, future: [], past: ['Select', 'Add to selection'] });
  });

  it('refuses an Add whose working memory exceeds the raster budget before allocating, then takes a near one', () => {
    // Both budgets are the real ones: the combined alpha plane fits history's 256 MiB exactly, but the RGBA surface alone
    // is 1 GiB against the raster budget's 512 MiB.
    const backend = createTestStubRasterBackend();
    const { memory, reserveRaster } = createRaster();
    const history = createHistory();
    const requested: string[] = [];
    const selection = withSelectionHistory(
      createSelectionState({
        backend: {
          ...backend,
          createSurface: (width, height) => {
            requested.push(`${width}x${height}`);
            if (width * height > 10_000) {
              throw new Error('oversized surface');
            }
            return backend.createSurface(width, height);
          },
        },
        createPath2D: (d) => ({ d }) as unknown as Path2D,
        getDocumentSize: () => DOC,
        onChange: () => undefined,
        reserveRaster,
      }),
      history
    );
    const add = (x: number, y: number, surface = backend.createSurface(2, 2)) =>
      selection.applyMask({ rect: rectBounds(x, y, 2, 2), surface }, 'add');
    expect(add(0, 0)).toBe('applied');
    const before = selection.snapshot();
    const bytes = history.byteSize();
    const { callLog } = selection.mask()!.surface as StubRasterSurface;
    const calls = callLog.length;
    const farSource = backend.createSurface(2, 2);

    expect(add(16_382, 16_382, farSource)).toBe('over-budget');

    // The only surfaces in existence, so no readback or resize was requested anywhere.
    expect(requested).toEqual(['2x2']);
    expect(callLog).toHaveLength(calls);
    expect(farSource.callLog).toEqual([]);
    expect(selection.bounds()).toEqual(rectBounds(0, 0, 2, 2));
    expect(selection.snapshot()).toEqual(before);
    expect(history.entries().past).toEqual(['Add to selection']);
    expect(history.byteSize()).toBe(bytes);
    expect(memory.snapshot().reservedBytes).toBe(0);

    expect(add(2, 0)).toBe('applied');
    expect(selection.bounds()).toEqual(rectBounds(0, 0, 4, 2));
    expect(history.entries().past).toEqual(['Add to selection', 'Add to selection']);
  });

  it('reserves every buffer an applyMask allocates', () => {
    const { reserveRaster, selection } = createHarness({}, 255);
    const apply = (rect: Rect, op: 'add' | 'replace') =>
      selection.applyMask({ rect, surface: createTestStubRasterBackend().createSurface(2, 2) }, op);

    apply(rectBounds(0, 0, 2, 2), 'replace');
    apply(rectBounds(0, 0, 2, 2), 'add');
    apply(rectBounds(2, 0, 2, 2), 'add');
    apply(rectBounds(0.5, 0, 2, 2), 'replace');

    // Source readback + staged surface + staged readback + corner grid + alpha.
    expect(reserveRaster.mock.calls).toEqual([
      [16 + 16 + 0 + 9 + 4], // the source readback serves as the staged one
      [16 + 16 + 16 + 9 + 4], // same extent, but combined with the selection
      [16 + 32 + 32 + 15 + 8], // 4×2
      [16 + 24 + 24 + 12 + 6], // rounded out to 3×2, so the source no longer matches
    ]);
  });

  it('returns the reserved capacity when a mask changes nothing or fails', () => {
    // Exactly one 2×2 replace fits either budget (a 4-byte plane; 45 bytes of readback, surface, corner grid and alpha),
    // so any capacity still held would refuse the last call.
    const { history, memory, selection } = createHarness({ byteBudget: 4 }, 0, 45);
    const rect = rectBounds(0, 0, 2, 2);
    const blank = createTestStubRasterBackend({ readbackAlpha: 0 }).createSurface(2, 2);
    const broken = createTestStubRasterBackend().createSurface(2, 2);
    Object.defineProperty(broken.ctx, 'getImageData', {
      value: () => {
        throw new Error('injected');
      },
    });

    expect(selection.applyMask({ rect, surface: blank }, 'replace')).toBe('empty');
    expect(() => selection.applyMask({ rect, surface: broken }, 'replace')).toThrow('injected');
    expect(history.entries().past).toEqual([]);
    expect(selection.applyMask({ rect, surface: createTestStubRasterBackend().createSurface(2, 2) }, 'replace')).toBe(
      'applied'
    );
    expect(memory.snapshot().reservedBytes).toBe(0);
  });

  it.each(['readback', 'path', 'blank canvas'] as const)(
    'leaves mask, bounds and history alone when an Add fails at %s',
    (failure) => {
      const backend = createTestStubRasterBackend();
      const history = createHistory();
      let failing = false;
      const selection = withSelectionHistory(
        createSelectionState({
          backend: {
            ...backend,
            createSurface: (width, height) => {
              if (failing && failure === 'blank canvas') {
                return createTestStubRasterBackend({ readbackAlpha: 0 }).createSurface(width, height);
              }
              const surface = backend.createSurface(width, height);
              if (failing && failure === 'readback') {
                Object.defineProperty(surface.ctx, 'getImageData', {
                  value: () => {
                    throw new Error('injected');
                  },
                });
              }
              return surface;
            },
          },
          createPath2D: (d) => {
            if (failing && failure === 'path') {
              throw new Error('injected');
            }
            return { d } as unknown as Path2D;
          },
          getDocumentSize: () => DOC,
          onChange: () => undefined,
          reserveRaster: createRaster().reserveRaster,
        }),
        history
      );
      selection.selectAll(rectBounds(0, 0, 2, 2));
      const before = selection.mask()!;
      const priorSurface = before.surface as ReturnType<typeof backend.createSurface>;
      const drawsBefore = priorSurface.callLog.length;
      const outline = selection.antsPaths();
      failing = true;

      expect(() =>
        selection.applyMask({ rect: rectBounds(9, 0, 2, 2), surface: backend.createSurface(2, 2) }, 'add')
      ).toThrow(failure === 'blank canvas' ? 'could not draw' : 'injected');

      expect(selection.mask()).toEqual(before);
      expect(selection.mask()!.surface).toBe(priorSurface);
      expect(priorSurface.callLog).toHaveLength(drawsBefore);
      expect(selection.bounds()).toEqual(rectBounds(0, 0, 2, 2));
      expect(selection.antsPaths()).toEqual(outline);
      expect(history.entries().past).toEqual(['Select all']);
    }
  );

  it('records an applied replace without reading the published mask back', () => {
    const backend = createTestStubRasterBackend();
    const history = createHistory();
    const selection = withSelectionHistory(
      createSelectionState({
        backend: {
          ...backend,
          createSurface: (width, height) => {
            const surface = backend.createSurface(width, height);
            Object.defineProperty(surface.ctx, 'getImageData', {
              value: () => {
                throw new Error('second readback');
              },
            });
            return surface;
          },
        },
        createPath2D: (d) => ({ d }) as unknown as Path2D,
        getDocumentSize: () => DOC,
        onChange: () => undefined,
        reserveRaster: createRaster().reserveRaster,
      }),
      history
    );

    expect(selection.applyMask({ rect: rectBounds(3, 0, 2, 2), surface: backend.createSurface(2, 2) }, 'replace')).toBe(
      'applied'
    );
    expect(selection.bounds()).toEqual(rectBounds(3, 0, 2, 2));
    expect(history.entries().past).toEqual(['Select']);
  });

  it('refuses a change while another step replays', async () => {
    const { history, selection } = createHarness();
    let finish = (): void => undefined;
    history.admit(0)!.publish({
      bytes: 0,
      heldAssetRefs: { images: [], videos: [] },
      label: 'Slow step',
      redo: () => undefined,
      undo: () =>
        new Promise<void>((resolve) => {
          finish = resolve;
        }),
    });
    const replay = history.undo();

    selection.selectAll(rectBounds(0, 0, 100, 100));
    expect(selection.hasSelection()).toBe(false);
    finish();
    await replay;
    expect(history.entries()).toEqual({ evicted: 0, future: ['Slow step'], past: [] });
  });
});
