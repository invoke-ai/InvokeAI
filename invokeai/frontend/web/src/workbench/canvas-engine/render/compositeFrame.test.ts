import type {
  CanvasDocumentContractV3,
  CanvasLayerContract,
  CanvasNodeContract,
} from '@workbench/canvas-engine/contracts';
import type { SamPreviewState } from '@workbench/canvas-engine/controllers/previewStateController';
import type { LayerCacheEntry } from '@workbench/canvas-engine/render/layerCache';
import type { RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { FrameDamage, Mat2d } from '@workbench/canvas-engine/types';

import { PreviewStateController } from '@workbench/canvas-engine/controllers/previewStateController';
import { groupContract, stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { getDocumentLeaves } from '@workbench/canvas-engine/document/documentIndex';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import * as compositor from '@workbench/canvas-engine/render/compositor';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { FloatingSelectionFrame } from './floatingSelectionFrame';

import {
  createCompositeFrame,
  type CreateCompositeFrameDeps,
  isInStagingHiddenStack,
  SMOOTHING_SETTLE_MS,
} from './compositeFrame';

const VIEW = [1, 0, 0, 1, 0, 0] as unknown as Mat2d;

const surface = (width = 64, height = 64): RasterSurface =>
  ({
    canvas: {},
    ctx: { clearRect: vi.fn(), drawImage: vi.fn(), setTransform: vi.fn() },
    height,
    width,
  }) as unknown as RasterSurface;

const layer = (id: string, overrides: Record<string, unknown> = {}): CanvasLayerContract =>
  ({
    id,
    isEnabled: true,
    name: id,
    source: { image: { height: 8, imageName: `${id}.png`, width: 8 }, type: 'image' },
    transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
    type: 'raster',
    ...overrides,
  }) as unknown as CanvasLayerContract;

const documentOf = (layers: CanvasNodeContract[]): CanvasDocumentContractV3 =>
  ({
    bbox: { height: 32, width: 32, x: 4, y: 6 },
    height: 64,
    stacks: stacksFrom(layers),
    width: 64,
  }) as unknown as CanvasDocumentContractV3;

interface Harness {
  deps: CreateCompositeFrameDeps;
  controlView: ReturnType<CreateCompositeFrameDeps['getControlView']>;
  stores: ReturnType<typeof createEngineStores>;
  previews: PreviewStateController;
  overrides: Map<string, { x: number; y: number }>;
  entries: Map<string, LayerCacheEntry>;
  rasterizeLayer: ReturnType<typeof vi.fn>;
  beginFrame: ReturnType<typeof vi.fn>;
  enforce: ReturnType<typeof vi.fn>;
  editingHiddenStack: boolean;
}

let harness: Harness;
let composite: ReturnType<typeof vi.spyOn>;
const FRAME_USAGE = { derivedTick: 3, groupTick: 5 };

const entryFor = (rect = { height: 8, width: 8, x: 0, y: 0 }, stale = false) =>
  ({ rect, stale, surface: surface(8, 8), version: 1 }) as unknown as LayerCacheEntry;

const makeHarness = (): Harness => {
  const stores = createEngineStores();
  const previews = new PreviewStateController();
  const overrides = new Map<string, { x: number; y: number }>();
  const entries = new Map<string, LayerCacheEntry>([['a', entryFor()]]);
  const rasterizeLayer = vi.fn();
  const beginFrame = vi.fn(() => FRAME_USAGE);
  const enforce = vi.fn(() => ({ evictedBaseLayerIds: [] as string[], overageBytes: 0 }));
  const harness: Harness = {
    beginFrame,
    controlView: null,
    deps: {
      backend: {} as CreateCompositeFrameDeps['backend'],
      derivedSurfaceCache: { byteSize: () => 0 } as CreateCompositeFrameDeps['derivedSurfaceCache'],
      diagnostics: {} as CreateCompositeFrameDeps['diagnostics'],
      getAdjustedSurface: () => null,
      getGroupSurface: () => null,
      getCheckerboardTile: () => surface(8, 8),
      getControlView: () => harness.controlView,
      getMaskPatternTile: () => null,
      maskScratch: { getMaskScratch: () => surface(8, 8), releaseMaskScratch: vi.fn() },
      isEditingStagingHiddenStack: () => harness.editingHiddenStack,
      layerCache: {
        byteSize: () => 0,
        get: (id: string) => entries.get(id),
        getOrCreateRect: (id: string) => entries.get(id) ?? entryFor(),
        peek: (id: string) => entries.get(id),
      } as unknown as CreateCompositeFrameDeps['layerCache'],
      previews,
      raster: { beginFrame, enforceBudget: enforce },
      rasterizeLayer,
      requestFullRepaint: vi.fn(),
      stores,
      transformOverrides: overrides,
      viewport: {
        getDpr: () => 2,
        getViewportSize: () => ({ height: 64, width: 64 }),
        getZoom: () => 1,
        screenToDocument: ({ x, y }: { x: number; y: number }) => ({ x, y }),
      } as unknown as CreateCompositeFrameDeps['viewport'],
    },
    editingHiddenStack: false,
    enforce,
    entries,
    overrides,
    previews,
    rasterizeLayer,
    stores,
  };
  return harness;
};

const draw = (
  doc = documentOf([layer('a')]),
  floatFrame: FloatingSelectionFrame | null = null,
  sam: SamPreviewState | null = null
) => createCompositeFrame(harness.deps).draw(surface(), doc, VIEW, floatFrame, sam);

const lastCompositeOptions = () => composite.mock.calls.at(-1)?.[4] as Record<string, unknown>;

beforeEach(() => {
  harness = makeHarness();
  composite = vi.spyOn(compositor, 'compositeDocument').mockImplementation(() => undefined);
});

it('passes the viewport DPR and its mask scratch to the screen compositor', () => {
  draw();
  expect(lastCompositeOptions().screenMask).toEqual({
    dpr: 2,
    getScratch: expect.any(Function),
  });
});

describe('cache preparation', () => {
  it('starts a rasterization for a stale layer the frame demands', () => {
    harness.entries.set('a', entryFor(undefined, true));
    draw();
    expect(harness.rasterizeLayer).toHaveBeenCalledWith(expect.objectContaining({ id: 'a' }), expect.anything());
  });

  it('leaves a fresh cache alone', () => {
    draw();
    expect(harness.rasterizeLayer).not.toHaveBeenCalled();
  });

  it('does not rasterize a disabled layer', () => {
    harness.entries.set('a', entryFor(undefined, true));
    draw(documentOf([layer('a', { isEnabled: false })]));
    expect(harness.rasterizeLayer).not.toHaveBeenCalled();
  });
});

describe('SAM isolation', () => {
  const isolated = (): SamPreviewState =>
    ({
      data: surface(8, 8),
      guard: { layerId: 'a' },
      isolated: true,
      rect: { height: 8, width: 8, x: 0, y: 0 },
    }) as unknown as SamPreviewState;

  it('isolates the layer through the composition plan', () => {
    draw(documentOf([layer('a'), layer('b')]), null, isolated());
    const doc = composite.mock.calls.at(-1)?.[1] as CanvasDocumentContractV3;
    expect(getDocumentLeaves(doc).map((entry) => entry.id)).toEqual(['a', 'b']);
    expect(lastCompositeOptions().isolationLayerId).toBe('a');
  });

  it('clips to the preview rect', () => {
    draw(documentOf([layer('a')]), null, isolated());
    expect(lastCompositeOptions().clipRect).toEqual({ height: 8, width: 8, x: 0, y: 0 });
  });

  it.each(['layerPreviews', 'stagedPreview', 'floatingSelection', 'controlView', 'transformOverrides'])(
    'suppresses %s so nothing but the isolated layer is judged',
    (field) => {
      harness.previews.publishFilter('a', harness.previews.beginGuardedFilter('a'), {
        guard: { layerId: 'a' },
        rect: { height: 8, width: 8, x: 0, y: 0 },
        surface: surface(8, 8),
      } as never);
      harness.previews.publishStaged(harness.previews.nextStagedToken(), {
        height: 8,
        surface: surface(8, 8),
        width: 8,
      } as never);
      harness.overrides.set('a', { x: 5, y: 5 });
      harness.controlView = controlViewOf('a');
      const float = { composite: { layerId: 'a' } } as unknown as FloatingSelectionFrame;
      draw(documentOf([layer('a')]), float, isolated());
      expect(lastCompositeOptions()[field]).toBeNull();
    }
  );

  it('draws the whole document when the SAM preview is not isolated', () => {
    const sam = { ...isolated(), isolated: false } as SamPreviewState;
    draw(documentOf([layer('a'), layer('b')]), null, sam);
    const doc = composite.mock.calls.at(-1)?.[1] as CanvasDocumentContractV3;
    expect(getDocumentLeaves(doc).map((entry) => entry.id)).toEqual(['a', 'b']);
    expect(lastCompositeOptions().clipRect).toBeNull();
  });
});

const controlViewOf = (layerId: string): Harness['controlView'] => ({
  layerId,
  matrix: { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 },
  rect: { height: 8, width: 8, x: 0, y: 0 },
  surface: surface(8, 8),
  view: 'original',
});

describe('the control layer view', () => {
  it('hands the shown original to the compositor', () => {
    draw();
    expect(lastCompositeOptions().controlView).toBeNull();

    const view = controlViewOf('a');
    harness.controlView = view;
    draw();
    expect(lastCompositeOptions().controlView).toBe(view);
  });
});

describe('filter previews', () => {
  it('allocates no snapshot when no layer carries one', () => {
    const snapshot = vi.spyOn(harness.previews, 'filterSnapshot');
    draw();
    expect(lastCompositeOptions().layerPreviews).toBeNull();
    expect(snapshot).not.toHaveBeenCalled();
  });

  it('passes them through when one is active', () => {
    harness.previews.publishFilter('a', harness.previews.beginGuardedFilter('a'), {
      guard: { layerId: 'a' },
      rect: { height: 8, width: 8, x: 0, y: 0 },
      surface: surface(8, 8),
    } as never);
    draw();
    expect(lastCompositeOptions().layerPreviews).toBeInstanceOf(Map);
    expect((lastCompositeOptions().layerPreviews as Map<string, unknown>).has('a')).toBe(true);
  });
});

describe('the warp preview', () => {
  it('asks for the session layer through its live matrix and keeps the layer demanded while only the preview is on screen', () => {
    const preview = {
      displayed: true,
      rect: { height: 8, width: 8, x: -500, y: 0 },
      surface: surface(8, 8),
      version: 3,
    };
    const get = vi.fn(() => ({ layerId: 'a', preview }));
    harness.deps = { ...harness.deps, warpPreview: { get } };
    harness.stores.transformSession.set({ layerId: 'a' } as never);
    harness.overrides.set('a', { x: 500, y: 0 });

    const view: Mat2d = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };
    createCompositeFrame(harness.deps).draw(surface(), documentOf([layer('a')]), view, null, null);
    expect(get).toHaveBeenCalledWith({
      layerToScreen: { a: 1, b: 0, c: 0, d: 1, e: 500, f: 0 },
      screenRect: { height: 64, width: 64, x: 0, y: 0 },
    });
    expect((lastCompositeOptions().layerPreviews as Map<string, unknown>).get('a')).toBe(preview);
    expect((harness.enforce.mock.calls.at(-1)![0] as Set<string>).has('a')).toBe(true);
  });
});

describe('the staged candidate', () => {
  it('lands at its pinned placement, never at the bbox', () => {
    harness.previews.publishStaged(harness.previews.nextStagedToken(), {
      height: 16,
      kind: 'candidate',
      placement: { height: 2, opacity: 0.5, width: 3, x: 20, y: 30 },
      surface: surface(16, 16),
      width: 16,
    });
    draw();
    expect(lastCompositeOptions().stagedPreview).toMatchObject({
      opacity: 0.5,
      rect: { height: 2, width: 3, x: 20, y: 30 },
    });
  });
});

describe('compositor options', () => {
  it('omits the checkerboard while the toggle is off', () => {
    harness.stores.checkerboard.set(false);
    draw();
    expect(lastCompositeOptions().checkerboardTile).toBeNull();
  });

  it('skips a layer with an open text-edit session so the portal is not double-drawn', () => {
    harness.stores.textEditSession.set({ id: 1, layerId: 'a' } as never);
    draw();
    expect(lastCompositeOptions().skipLayerId).toBe('a');
  });

  it('passes transform overrides only when some exist', () => {
    draw();
    expect(lastCompositeOptions().transformOverrides).toBeNull();
    harness.overrides.set('a', { x: 1, y: 1 });
    draw();
    expect(lastCompositeOptions().transformOverrides).toBe(harness.overrides);
  });
});

describe('the screen smoothing filter', () => {
  let zoom: number;
  const stroke = { kind: 'regions', regions: [{ layerId: 'a', rect: { height: 2, width: 2, x: 0, y: 0 } }] } as const;
  const screen = { ...surface(), ctx: { ...surface().ctx, imageSmoothingQuality: 'low' } } as RasterSurface;
  const drawn = () => [
    lastCompositeOptions().imageSmoothingQuality,
    (lastCompositeOptions().damage as FrameDamage).kind,
  ];
  const slowFrame = () => composite.mockImplementationOnce(() => vi.advanceTimersByTime(12));
  const zoomedOutFrame = () => {
    zoom = 0.2;
    harness.deps = { ...harness.deps, viewport: { ...harness.deps.viewport, getZoom: () => zoom } };
    const frame = createCompositeFrame(harness.deps);
    return (damage?: FrameDamage) => frame.draw(screen, documentOf([layer('a')]), VIEW, null, null, damage);
  };

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
    return () => vi.useRealTimers();
  });

  it('falls back after a slow mipmapped frame, repaints whole on each filter change and refines once settled', () => {
    const draw = zoomedOutFrame();
    slowFrame();
    draw(stroke);
    expect(drawn()).toEqual(['medium', 'full']);
    draw(stroke);
    expect(drawn()).toEqual([undefined, 'full']);
    draw(stroke);
    expect(drawn()).toEqual([undefined, 'regions']);

    vi.advanceTimersByTime(SMOOTHING_SETTLE_MS);
    expect(harness.deps.requestFullRepaint).toHaveBeenCalledTimes(1);
    draw();
    expect(drawn()).toEqual(['medium', 'full']);
    vi.advanceTimersByTime(SMOOTHING_SETTLE_MS);
    expect(harness.deps.requestFullRepaint).toHaveBeenCalledTimes(1);

    zoom = 1;
    draw();
    expect(lastCompositeOptions().imageSmoothingQuality).toBeUndefined();
  });

  it('keeps the settled filter through a frame that repaints nothing visible', () => {
    const draw = zoomedOutFrame();
    slowFrame();
    draw();
    draw();
    vi.advanceTimersByTime(SMOOTHING_SETTLE_MS);
    slowFrame();
    draw();
    draw({ kind: 'none' });
    expect(drawn()).toEqual(['medium', 'none']);
    vi.advanceTimersByTime(SMOOTHING_SETTLE_MS);
    expect(harness.deps.requestFullRepaint).toHaveBeenCalledTimes(1);
  });
});

describe('the surface budget', () => {
  const workingSet = () => harness.enforce.mock.calls.at(-1)![0] as Set<string>;

  it('keeps a filter-previewed layer resident while only its preview is on screen', () => {
    const offscreen = documentOf([layer('a', { transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 500, y: 0 } })]);
    draw(offscreen);
    expect(workingSet().has('a')).toBe(false);

    harness.previews.publishFilter('a', harness.previews.beginGuardedFilter('a'), {
      guard: { layerId: 'a' },
      rect: { height: 8, width: 8, x: -500, y: 0 },
      surface: surface(8, 8),
    } as never);
    draw(offscreen);
    expect(workingSet().has('a')).toBe(true);
  });

  it('re-derives a document-sized layer when the document grows around it', () => {
    harness.entries.clear();
    const gradient = layer('g', {
      source: { angle: 0, kind: 'linear', stops: [], type: 'gradient' },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: -100, y: 0 },
    });
    const frame = createCompositeFrame(harness.deps);
    frame.draw(surface(), documentOf([gradient]), VIEW, null, null);
    expect(workingSet().has('g')).toBe(false);

    const grown = { ...documentOf([gradient]), width: 200 } as CanvasDocumentContractV3;
    frame.draw(surface(), grown, VIEW, null, null);
    expect(workingSet().has('g')).toBe(true);
  });

  it('hands the raster owner the layers this frame demanded and the usage captured before drawing', () => {
    draw();
    const [workingSet, usage] = harness.enforce.mock.calls.at(-1) as [Set<string>, typeof FRAME_USAGE];
    expect(workingSet.has('a')).toBe(true);
    expect(usage).toBe(FRAME_USAGE);
    expect(harness.beginFrame.mock.invocationCallOrder[0]).toBeLessThan(composite.mock.invocationCallOrder[0]!);
  });

  it('prunes the thumbnail state of an evicted layer', () => {
    harness.stores.thumbnailVersion.set('gone', 4);
    harness.stores.thumbnailStatus.set('gone', 'ready');
    harness.enforce.mockReturnValue({ evictedBaseLayerIds: ['gone'], overageBytes: 0 });
    draw();
    expect(harness.stores.thumbnailVersion.get('gone')).toBeUndefined();
    expect(harness.stores.thumbnailStatus.get('gone')).toBeUndefined();
  });

  it('enforces the budget after compositing, never before', () => {
    draw();
    expect(composite.mock.invocationCallOrder[0]).toBeLessThan(harness.enforce.mock.invocationCallOrder[0]!);
  });

  it('releases mask scratch after a full repaint without patterns and retains it across bounded damage', () => {
    const doc = documentOf([layer('a')]);
    const frame = createCompositeFrame(harness.deps);
    const screen = surface();
    const release = harness.deps.maskScratch.releaseMaskScratch;
    composite.mockImplementationOnce((...[, , , , options]: Parameters<typeof compositor.compositeDocument>) => {
      options.screenMask!.getScratch(8, 8);
    });
    frame.draw(screen, doc, VIEW, null, null);
    frame.draw(screen, doc, VIEW, null, null, { kind: 'regions', regions: [{ layerId: 'a', rect: entryFor().rect }] });
    expect(release).not.toHaveBeenCalled();
    frame.draw(screen, doc, VIEW, null, null);
    expect(release).toHaveBeenCalledOnce();
  });
});

describe('overlay stacks while a result is staged', () => {
  const mask = (id: string, overrides: Record<string, unknown> = {}) =>
    layer(id, {
      mask: { bitmap: { height: 8, imageName: `${id}.png`, width: 8 }, fill: { color: '#e07575', style: 'solid' } },
      source: undefined,
      type: 'inpaint_mask',
      ...overrides,
    });
  const region = (id: string) => ({ ...mask(id), type: 'regional_guidance' }) as unknown as CanvasLayerContract;
  const control = (id: string) => layer(id, { type: 'control' });
  const doc = documentOf([layer('a'), control('c'), mask('m'), region('r')]);
  const drawnIds = () =>
    (lastCompositeOptions().preparation as compositor.CompositePreparation).leaves.map((leaf) => leaf.id).sort();
  const demandedIds = () => [...(harness.enforce.mock.calls.at(-1)![0] as Set<string>)].sort();
  for (const id of ['c', 'm', 'r']) {
    beforeEach(() => harness.entries.set(id, entryFor()));
  }

  const publishPreview = () =>
    harness.previews.publishStaged(harness.previews.nextStagedToken(), {
      height: 8,
      kind: 'candidate',
      placement: { height: 8, opacity: 1, width: 8, x: 0, y: 0 },
      surface: surface(8, 8),
      width: 8,
    });

  it('hides control, mask and region stacks and the region tint under a shown preview, rebuilding the description per flip', () => {
    const frame = createCompositeFrame(harness.deps);
    const drawFrame = () => frame.draw(surface(), doc, VIEW, null, null);

    const description = () => (lastCompositeOptions().preparation as compositor.CompositePreparation).leaves;
    drawFrame();
    const shown = description();
    expect(drawnIds()).toEqual(['a', 'c', 'm', 'r']);
    expect(lastCompositeOptions().regionOverlays).toBe(true);

    publishPreview();
    drawFrame();
    const hidden = description();
    expect(hidden).not.toBe(shown);
    expect(drawnIds()).toEqual(['a']);
    expect(demandedIds()).toEqual(['a']);
    expect(lastCompositeOptions().regionOverlays).toBe(false);
    drawFrame();
    expect(description()).toBe(hidden);

    harness.previews.clearStaged();
    drawFrame();
    expect(drawnIds()).toEqual(['a', 'c', 'm', 'r']);
    expect(demandedIds()).toEqual(['a', 'c', 'm', 'r']);
  });

  it('keeps them hidden while the staged result is toggled off to compare, until staging ends', () => {
    const frame = createCompositeFrame(harness.deps);
    const drawFrame = (document = doc) => frame.draw(surface(), document, VIEW, null, null);
    const hiddenWhileComparing = () => {
      expect(drawnIds()).toEqual(['a']);
      expect(demandedIds()).toEqual(['a']);
      expect(lastCompositeOptions().regionOverlays).toBe(false);
    };

    publishPreview();
    drawFrame();
    hiddenWhileComparing();
    expect(lastCompositeOptions().stagedPreview).not.toBeNull();

    harness.previews.hideStaged();
    drawFrame();
    hiddenWhileComparing();
    expect(lastCompositeOptions().stagedPreview).toBeNull();

    harness.entries.set('m', entryFor(undefined, true));
    drawFrame({ ...doc, selectedLayerId: 'm' });
    expect(harness.rasterizeLayer).toHaveBeenCalledWith(expect.objectContaining({ id: 'm' }), expect.anything());
    expect(demandedIds()).toEqual(['a', 'm']);
    harness.editingHiddenStack = true;
    drawFrame({ ...doc, selectedLayerId: 'm' });
    expect(drawnIds()).toEqual(['a', 'c', 'm', 'r']);
    harness.editingHiddenStack = false;
    harness.entries.set('m', entryFor());

    publishPreview();
    drawFrame();
    hiddenWhileComparing();
    harness.previews.hideStaged();
    drawFrame();
    hiddenWhileComparing();

    harness.previews.clearStaged();
    drawFrame();
    expect(drawnIds()).toEqual(['a', 'c', 'm', 'r']);
    expect(demandedIds()).toEqual(['a', 'c', 'm', 'r']);
    expect(lastCompositeOptions().regionOverlays).toBe(true);
  });

  it('shows them over the preview only while a gesture edits a control layer, mask or region, whatever is selected', () => {
    const frame = createCompositeFrame(harness.deps);
    publishPreview();
    frame.draw(surface(), { ...doc, selectedLayerId: 'm' }, VIEW, null, null);
    expect(drawnIds()).toEqual(['a']);

    harness.editingHiddenStack = true;
    frame.draw(surface(), { ...doc, selectedLayerId: 'm' }, VIEW, null, null);
    expect(drawnIds()).toEqual(['a', 'c', 'm', 'r']);
    expect(demandedIds()).toEqual(['a', 'c', 'm', 'r']);
    expect(lastCompositeOptions().regionOverlays).toBe(true);
    expect(lastCompositeOptions().stagedPreview).not.toBeNull();

    harness.editingHiddenStack = false;
    frame.draw(surface(), { ...doc, selectedLayerId: 'm' }, VIEW, null, null);
    expect(drawnIds()).toEqual(['a']);
    expect(lastCompositeOptions().regionOverlays).toBe(false);
  });

  it('keeps the selected control layer, mask or region loaded and demanded while hidden, and nothing else', () => {
    const frame = createCompositeFrame(harness.deps);
    publishPreview();
    const drawSelected = (selectedLayerId: string, document = doc) => {
      harness.rasterizeLayer.mockClear();
      frame.draw(surface(), { ...document, selectedLayerId }, VIEW, null, null);
      return harness.rasterizeLayer.mock.calls.map(([layer]) => (layer as CanvasLayerContract).id);
    };

    harness.entries.set('c', entryFor(undefined, true));
    harness.entries.set('m', entryFor(undefined, true));
    harness.entries.set('r', entryFor(undefined, true));
    expect(drawSelected('m')).toEqual(['m']);
    expect(drawnIds()).toEqual(['a']);
    expect(demandedIds()).toEqual(['a', 'm']);
    expect(drawSelected('r')).toEqual(['r']);
    expect(demandedIds()).toEqual(['a', 'r']);
    expect(drawSelected('c')).toEqual(['c']);
    expect(demandedIds()).toEqual(['a', 'c']);

    const disabled = documentOf([layer('a'), control('c'), { ...mask('m'), isEnabled: false }, region('r')]);
    expect(drawSelected('m', disabled)).toEqual([]);
    expect(demandedIds()).toEqual(['a']);
    const grouped = documentOf([layer('a'), control('c'), groupContract('g', [mask('m')]), region('r')]);
    expect(drawSelected('g', grouped)).toEqual([]);
    expect(demandedIds()).toEqual(['a']);

    const offscreen = documentOf([
      layer('a'),
      control('c'),
      mask('m', { transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 500, y: 0 } }),
      region('r'),
    ]);
    expect(drawSelected('m', offscreen)).toEqual([]);
    expect(demandedIds()).toEqual(['a']);

    harness.previews.clearStaged();
    frame.draw(surface(), { ...doc, selectedLayerId: 'm' }, VIEW, null, null);
    expect(demandedIds()).toEqual(['a', 'c', 'm', 'r']);
  });

  it.each([
    ['m', true],
    ['r', true],
    ['c', true],
    ['a', false],
    [null, false],
  ])('counts %s as in a stack the staged view hides: %s', (id, hidden) => {
    expect(isInStagingHiddenStack(doc, id)).toBe(hidden);
  });
});
