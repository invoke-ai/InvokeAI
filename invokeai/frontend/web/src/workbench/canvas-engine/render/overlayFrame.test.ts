import type { CanvasDocumentContractV3, CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { SamPreviewState } from '@workbench/canvas-engine/controllers/previewStateController';
import type { FloatingSelection } from '@workbench/canvas-engine/selection/floatingSelection';
import type { Mat2d, ToolId } from '@workbench/canvas-engine/types';

import { stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createVectorLayer } from '@workbench/canvas-engine/document/vectorLayerFactories';
import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { FloatingSelectionFrame } from './floatingSelectionFrame';

import { createOverlayFrame, type CreateOverlayFrameDeps } from './overlayFrame';

const VIEW = [1, 0, 0, 1, 0, 0] as unknown as Mat2d;
const SCREEN = { dpr: 1, view: VIEW, viewportSize: { height: 64, width: 64 } };

const layer = (id: string, overrides: Record<string, unknown> = {}) => ({
  id,
  isEnabled: true,
  name: id,
  source: { image: { height: 8, imageName: `${id}.png`, width: 8 }, type: 'image' },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'raster',
  ...overrides,
});

const documentOf = (layerIds: readonly string[] = ['a'], overrides: Record<string, unknown> = {}) =>
  ({
    bbox: { height: 32, width: 32, x: 0, y: 0 },
    height: 64,
    stacks: stacksFrom(layerIds.map((id) => layer(id) as unknown as CanvasLayerContract)),
    selectedLayerId: layerIds[0] ?? null,
    width: 64,
    ...overrides,
  }) as unknown as CanvasDocumentContractV3;

interface Harness {
  deps: CreateOverlayFrameDeps;
  stores: ReturnType<typeof createEngineStores>;
  overrides: Map<string, { x: number; y: number; scaleX?: number; scaleY?: number; rotation?: number }>;
  state: {
    tool: ToolId;
    cursor: { point: { x: number; y: number }; radiusDoc: number } | null;
    phase: number;
    pulseTime: number | null;
  };
  float: { value: FloatingSelection | null };
  selection: { hasSelection: ReturnType<typeof vi.fn>; antsPaths: ReturnType<typeof vi.fn> };
}

let harness: Harness;

const makeHarness = (): Harness => {
  const stores = createEngineStores();
  const overrides = new Map<string, { x: number; y: number; scaleX?: number; scaleY?: number; rotation?: number }>();
  const state: Harness['state'] = { cursor: null, phase: 0, pulseTime: null, tool: 'view' };
  const float: Harness['float'] = { value: null };
  const selection = { antsPaths: vi.fn(() => []), hasSelection: vi.fn(() => false) };
  return {
    deps: {
      getActiveToolId: () => state.tool,
      getAntsPhase: () => state.phase,
      getColorLoupe: () => null,
      getSamPulseTime: () => state.pulseTime,
      getFloatingSelection: () => float.value,
      getOverlayCursor: () => state.cursor,
      getStagedRegions: () => [],
      selection: selection as unknown as CreateOverlayFrameDeps['selection'],
      stores,
      transformOverrides: overrides,
    },
    float,
    overrides,
    selection,
    state,
    stores,
  };
};

const describeOverlay = (
  doc = documentOf(),
  floatFrame: FloatingSelectionFrame | null = null,
  sam: Parameters<ReturnType<typeof createOverlayFrame>['describe']>[3] = null
) => createOverlayFrame(harness.deps).describe(doc, SCREEN, floatFrame, sam);

beforeEach(() => {
  harness = makeHarness();
});

describe('the bbox', () => {
  it('shows the committed frame when nothing is being dragged', () => {
    expect(describeOverlay().bbox).toEqual({ height: 32, width: 32, x: 0, y: 0 });
  });

  it('draws handles only while the bbox tool is active', () => {
    expect(describeOverlay().bboxHandles).toBe(false);
    harness.state.tool = 'bbox';
    expect(describeOverlay().bboxHandles).toBe(true);
  });
});

describe('the move outline', () => {
  it('outlines the selected layer under the move tool', () => {
    harness.state.tool = 'move';
    expect(describeOverlay(documentOf(['a', 'b']))?.layerOutline).toBeTruthy();
  });

  it('prefers a layer mid-drag over the committed selection', () => {
    harness.state.tool = 'move';
    harness.overrides.set('b', { x: 100, y: 100 });
    const doc = documentOf(['a', 'b']);
    const dragged = describeOverlay(doc)?.layerOutline;
    harness.overrides.clear();
    const committed = describeOverlay(doc)?.layerOutline;
    expect(dragged).not.toEqual(committed);
  });
});

describe('the transform frame', () => {
  it('frames the open session under the transform tool', () => {
    harness.state.tool = 'transform';
    harness.stores.transformSession.set({
      layerId: 'a',
      start: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
    } as never);
    expect(describeOverlay().transformFrame).toMatchObject({ corners: expect.any(Array) });
  });

  it('frames the float instead when pixels are lifted', () => {
    harness.state.tool = 'transform';
    harness.float.value = {
      layerId: 'a',
      pixels: { rect: { height: 4, width: 4, x: 0, y: 0 } },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
    } as unknown as FloatingSelection;
    expect(describeOverlay().transformFrame).toMatchObject({ corners: expect.any(Array) });
  });
});

it('applies vector layer opacity to spline nodes and handles only', () => {
  const vector = { ...createVectorLayer({ id: 'spline', name: 'Spline' }), opacity: 0.4 };
  const doc = documentOf([], { selectedLayerId: vector.id, stacks: stacksFrom([vector]) });
  harness.state.tool = 'spline';
  harness.stores.vectorEditSession.set({
    layerId: vector.id,
    paths: vector.paths,
    activePathId: null,
    selectedPoints: [],
    canSplit: false,
    canJoin: false,
    selectionRect: null,
    pathTransform: {
      rect: { x: 0, y: 0, width: 10, height: 10 },
      transform: vector.transform,
    },
  });

  const overlay = describeOverlay(doc);
  expect(overlay.vectorEdit?.opacity).toBe(0.4);
  expect(overlay.transformFrame).toMatchObject({ corners: expect.any(Array) });
  expect(overlay.transformFrame).not.toHaveProperty('opacity');
});

it('lets the vector eye hide only guides and restores the preview when the layer is re-enabled', () => {
  const vector = createVectorLayer({ id: 'spline', name: 'Spline' });
  harness.stores.vectorStrokePreviewLayerIds.set(new Set([vector.id]));
  const frame = (overrides: { isEnabled?: boolean; isHidden?: boolean }) =>
    describeOverlay(
      documentOf([], {
        selectedLayerId: vector.id,
        stacks: stacksFrom([{ ...vector, ...overrides }]),
      })
    );

  const visible = frame({});
  expect(visible.vectorGuides).toHaveLength(1);
  expect(visible.vectorStrokePreviews?.map(({ layer }) => layer.id)).toEqual([vector.id]);

  const guidesHidden = frame({ isHidden: true });
  expect(guidesHidden.vectorGuides).toEqual([]);
  expect(guidesHidden.vectorStrokePreviews?.map(({ layer }) => layer.id)).toEqual([vector.id]);

  const disabled = frame({ isHidden: true, isEnabled: false });
  expect(disabled.vectorGuides).toEqual([]);
  expect(disabled.vectorStrokePreviews).toEqual([]);

  const reEnabled = frame({ isHidden: true, isEnabled: true });
  expect(reEnabled.vectorGuides).toEqual([]);
  expect(reEnabled.vectorStrokePreviews?.map(({ layer }) => layer.id)).toEqual([vector.id]);

  const disabledWithGuides = frame({ isEnabled: false });
  expect(disabledWithGuides.vectorGuides).toEqual([]);
  expect(disabledWithGuides.vectorStrokePreviews).toEqual([]);
});

it('keeps enabled stroke previews visible when another layer is selected', () => {
  const a = createVectorLayer({ id: 'a', name: 'A' });
  const b = createVectorLayer({ id: 'b', name: 'B' });
  const stacks = stacksFrom([a, b]);
  const previews = (selectedLayerId: string) =>
    describeOverlay(documentOf([], { stacks, selectedLayerId })).vectorStrokePreviews?.map(({ layer }) => layer.id);

  harness.stores.vectorStrokePreviewLayerIds.set(new Set(['a']));
  expect(previews('a')).toEqual(['a']);
  expect(previews('b')).toEqual(['a']);

  harness.stores.vectorStrokePreviewLayerIds.set(new Set(['a', 'b']));
  expect(previews('b')).toEqual(['b', 'a']);
  expect(previews('a')).toEqual(['b', 'a']);
});

describe('the marching ants', () => {
  it('carry the live phase so an overlay-only tick animates them', () => {
    harness.selection.hasSelection.mockReturnValue(true);
    harness.state.phase = 12;
    expect(describeOverlay().marchingAnts).toMatchObject({ phase: 12 });
  });

  it('ride the float matrix so they track lifted pixels, not the layer', () => {
    harness.selection.hasSelection.mockReturnValue(true);
    const ants = [2, 0, 0, 2, 5, 5] as unknown as Mat2d;
    expect(describeOverlay(documentOf(), { ants } as FloatingSelectionFrame).marchingAnts).toMatchObject({
      matrix: ants,
    });
  });
});

describe('SAM', () => {
  it('passes a visual session through', () => {
    const input = { points: [], type: 'visual' };
    harness.stores.samInteraction.set({ input } as never);
    expect(describeOverlay().samInput).toBe(input);
  });

  it('draws the preview semi-transparent over the region it describes', () => {
    const sam = {
      data: { id: 'mask' },
      rect: { height: 4, width: 4, x: 1, y: 1 },
    } as unknown as SamPreviewState;
    expect(createOverlayFrame(harness.deps).describe(documentOf(), SCREEN, null, sam).samPreview).toEqual({
      opacity: 0.45,
      outline: null,
      phase: 0,
      rect: { height: 4, width: 4, x: 1, y: 1 },
      surface: sam.data,
    });
  });
});

describe('the SAM preview', () => {
  const preview = () =>
    ({
      data: { canvas: {}, ctx: {}, height: 4, width: 4 },
      guard: {},
      isolated: false,
      outline: 'outline-path' as unknown as Path2D,
      rect: { height: 4, width: 4, x: 1, y: 2 },
    }) as unknown as NonNullable<Parameters<ReturnType<typeof createOverlayFrame>['describe']>[3]>;

  it('pulses the opacity from the clock on a 2s cycle', () => {
    harness.state.pulseTime = 500;
    expect(describeOverlay(documentOf(), null, preview()).samPreview?.opacity).toBeCloseTo(0.6, 5);
    harness.state.pulseTime = 1500;
    expect(describeOverlay(documentOf(), null, preview()).samPreview?.opacity).toBeCloseTo(0.3, 5);
    harness.state.pulseTime = 1000;
    expect(describeOverlay(documentOf(), null, preview()).samPreview?.opacity).toBeCloseTo(0.45, 5);
  });
});
