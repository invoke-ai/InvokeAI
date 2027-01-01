import type { CanvasDocumentContractV3, CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { SamPreviewState, StagedRegionState } from '@workbench/canvas-engine/controllers/previewStateController';
import type { EngineStores, TransformSession } from '@workbench/canvas-engine/engineStores';
import type {
  ColorLoupeOverlay,
  OverlayCursor,
  OverlayState,
  TransformFrameOverlay,
  TransformWarpOverlay,
} from '@workbench/canvas-engine/render/overlayRenderer';
import type { FloatingSelection } from '@workbench/canvas-engine/selection/floatingSelection';
import type { SelectionState } from '@workbench/canvas-engine/selection/selectionState';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { WarpAxis } from '@workbench/canvas-engine/transform/warp/warpMesh';
import type { ToolId, Vec2 } from '@workbench/canvas-engine/types';

import {
  compileDocumentLeaves,
  lookupDocumentLayer,
  lookupDocumentLeaf,
} from '@workbench/canvas-engine/document-model/documentModel';
import { getDocumentIndex, type CanvasNodeEntry } from '@workbench/canvas-engine/document/documentIndex';
import { isGroupNode } from '@workbench/canvas-engine/document/documentTree';
import { applyToPoint, fromTRS } from '@workbench/canvas-engine/math/mat2d';
import { hittableLayerRect, layerOutlineCorners } from '@workbench/canvas-engine/tools/moveHitTest';
import { transformFrameRect } from '@workbench/canvas-engine/transform/transformFrame';
import { layerTransformMatrix, transformOverlayGeometry } from '@workbench/canvas-engine/transform/transformMath';
import { warpOverlayGeometry } from '@workbench/canvas-engine/transform/warp/warpHitTest';
import {
  localFromFrame,
  warpGuidePolylines,
  warpMeshOrIdentity,
} from '@workbench/canvas-engine/transform/warp/warpMap';
import { evaluateMesh } from '@workbench/canvas-engine/transform/warp/warpMesh';

import type { FloatingSelectionFrame } from './floatingSelectionFrame';
import type { VectorEditOverlay } from './vectorEditOverlay';
import type { VectorGuideLayer } from './vectorGuides';

/** The SAM preview's resting overlay opacity — it sits over the layer it describes. */
const SAM_PREVIEW_OPACITY = 0.45;
/** Pulse amplitude and full-cycle period, matching legacy's 1s yoyo tween. */
const SAM_PREVIEW_PULSE = 0.15;
const SAM_PULSE_PERIOD_MS = 2000;

const samPreviewOpacity = (pulseTime: number | null): number =>
  pulseTime === null
    ? SAM_PREVIEW_OPACITY
    : SAM_PREVIEW_OPACITY + SAM_PREVIEW_PULSE * Math.sin((pulseTime / SAM_PULSE_PERIOD_MS) * 2 * Math.PI);

/** Matches the guide sampling, so a split lands on the line it previewed. */
const SPLIT_SAMPLES_PER_PATCH = 12;

/** Layer-local polyline of constant `axis` = `t` across the warped surface. */
const meshLine = (warp: LayerWarp, axis: WarpAxis, t: number): Vec2[] => {
  const mesh = warpMeshOrIdentity(warp);
  const across = axis === 'u' ? mesh.vs : mesh.us;
  const params: number[] = [];
  for (let k = 0; k < across.length - 1; k++) {
    for (let s = 0; s < SPLIT_SAMPLES_PER_PATCH; s++) {
      params.push(across[k]! + ((across[k + 1]! - across[k]!) * s) / SPLIT_SAMPLES_PER_PATCH);
    }
  }
  params.push(1);
  return params.map((s) => localFromFrame(warp, axis === 'u' ? evaluateMesh(mesh, t, s) : evaluateMesh(mesh, s, t)));
};

type WarpChrome = Omit<TransformWarpOverlay, 'pendingSplits'>;

/** Document space. Quad modes show the quad alone (straight, with thirds); Warp shows the mesh. */
const warpChrome = (
  session: TransformSession,
  warp: LayerWarp,
  selection: readonly number[],
  guides: boolean
): WarpChrome => {
  const matrix = layerTransformMatrix(session.transform);
  const line = (points: readonly Vec2[]): Vec2[] => points.map((point) => applyToPoint(matrix, point));
  const isWarp = session.mode === 'warp';
  const polylines = warpGuidePolylines(isWarp ? warp : { ...warp, mesh: null, preset: null }, { density: 2 });
  const geometry = warpOverlayGeometry(warp, session.mode, selection);
  return {
    anchors: geometry.anchors.map(({ independent, point, selected }) => ({
      independent,
      point: applyToPoint(matrix, point),
      selected,
    })),
    guides: guides ? polylines.guides.map(line) : [],
    handles: isWarp ? [] : line([...geometry.corners, ...geometry.edgeMidpoints]),
    meshHandles: geometry.handles.map(({ anchor, point }) => ({
      anchor: applyToPoint(matrix, anchor),
      point: applyToPoint(matrix, point),
    })),
    outline: line(polylines.outline),
    splits: polylines.splits.map(line),
  };
};

export type LayerTransformOverrides = ReadonlyMap<
  string,
  { x: number; y: number; scaleX?: number; scaleY?: number; rotation?: number }
>;

export interface CreateOverlayFrameDeps {
  readonly stores: EngineStores;
  readonly selection: SelectionState;
  readonly transformOverrides: LayerTransformOverrides;
  readonly getActiveToolId: () => ToolId;
  readonly getFloatingSelection: () => FloatingSelection | null;
  readonly getOverlayCursor: () => OverlayCursor | null;
  /** The picker's loupe over `doc`, sampled for this frame, or null while hidden. */
  readonly getColorLoupe: (doc: CanvasDocumentContractV3) => ColorLoupeOverlay | null;
  readonly getAntsPhase: () => number;
  /** The clock while the SAM pulse animates, `null` for the static opacity (reduced motion, no preview). */
  readonly getSamPulseTime: () => number | null;
  /** Where pending results land, as the canvas widget last published them. */
  readonly getStagedRegions: () => readonly StagedRegionState[];
}

export interface OverlayFrame {
  /** Everything the overlay renderer draws this frame, gathered from live state. */
  describe(
    doc: CanvasDocumentContractV3,
    screen: OverlayScreen,
    floatFrame: FloatingSelectionFrame | null,
    samPreview: SamPreviewState | null
  ): OverlayState;
}

/** The overlay's screen: document→CSS transform, CSS viewport size and device-pixel ratio. */
export type OverlayScreen = Pick<OverlayState, 'dpr' | 'view' | 'viewportSize'>;

/**
 * Pure projection of engine state into overlay descriptors. Live previews replace committed geometry; stale frames are
 * suppressed. The overlay owns no interaction state.
 */
export const createOverlayFrame = (deps: CreateOverlayFrameDeps): OverlayFrame => {
  const { getActiveToolId, selection, stores, transformOverrides } = deps;
  // Every warp edit replaces the warp object, so identity keys the cache.
  let warpChromeCache: { key: readonly unknown[]; value: WarpChrome } | null = null;

  const transformWarp = (session: TransformSession, warp: LayerWarp): TransformWarpOverlay => {
    const { armedSplit, selection: anchors } = stores.transformWarpEdit.get();
    const guides = stores.transformOptions.get().warpGuides;
    const key = [warp, session.mode, session.transform, anchors, guides];
    const cached =
      warpChromeCache && key.every((part, i) => part === warpChromeCache?.key[i])
        ? warpChromeCache
        : { key, value: warpChrome(session, warp, anchors, guides) };
    warpChromeCache = cached;
    const hover = session.mode === 'warp' && armedSplit ? stores.transformWarpSplitHover.get() : null;
    const pending: Vec2[][] = [];
    if (hover && armedSplit !== 'horizontal') {
      pending.push(meshLine(warp, 'u', hover.x));
    }
    if (hover && armedSplit !== 'vertical') {
      pending.push(meshLine(warp, 'v', hover.y));
    }
    const matrix = layerTransformMatrix(session.transform);
    return {
      ...cached.value,
      pendingSplits: pending.map((line) => line.map((point) => applyToPoint(matrix, point))),
    };
  };

  /** The topmost leaf carrying a live override, resolved from the override ids rather than a leaf scan. */
  const firstOverriddenLayer = (doc: CanvasDocumentContractV3): CanvasLayerContract | null => {
    let first: CanvasNodeEntry | null = null;
    const index = getDocumentIndex(doc);
    for (const id of transformOverrides.keys()) {
      const entry = index.byId.get(id);
      if (entry && !isGroupNode(entry.node) && (first === null || entry.order < first.order)) {
        first = entry;
      }
    }
    return first ? (first.node as CanvasLayerContract) : null;
  };

  /**
   * The selected layer's bounds outline for the move tool. A layer mid-drag (carrying a live override) wins over the
   * committed selection so the marquee tracks the preview rather than lagging a frame behind it.
   */
  const moveOutlineCorners = (doc: CanvasDocumentContractV3): readonly Vec2[] | null => {
    if (getActiveToolId() !== 'move' || stores.vectorEditSession.get()) {
      return null;
    }
    const target =
      firstOverriddenLayer(doc) ?? (doc.selectedLayerId ? lookupDocumentLayer(doc, doc.selectedLayerId) : null);
    if (!target) {
      return null;
    }
    return layerOutlineCorners(target, doc, transformOverrides.get(target.id) ?? null);
  };

  const transformChrome = (
    doc: CanvasDocumentContractV3
  ): { frame: TransformFrameOverlay | null; warp: TransformWarpOverlay | null } => {
    const session =
      getActiveToolId() === 'transform' && !deps.getFloatingSelection() ? stores.transformSession.get() : null;
    const warp = session ? stores.transformWarp.get() : null;
    if (session && warp && session.mode !== 'free' && lookupDocumentLayer(doc, session.layerId)) {
      return { frame: null, warp: transformWarp(session, warp) };
    }
    return { frame: transformFrame(doc), warp: null };
  };

  const transformFrame = (doc: CanvasDocumentContractV3): TransformFrameOverlay | null => {
    if (getActiveToolId() === 'spline') {
      const edit = stores.vectorEditSession.get();
      const frame = edit?.pathTransform;
      const leaf = edit ? lookupDocumentLeaf(doc, edit.layerId) : null;
      if (!frame || !leaf) {
        return null;
      }
      const geometry = transformOverlayGeometry(frame.transform, frame.rect);
      const toDocument = leaf.worldTransform;
      return {
        center: applyToPoint(toDocument, geometry.center),
        corners: geometry.corners.map((point) => applyToPoint(toDocument, point)),
        handles: geometry.handles.map((point) => applyToPoint(toDocument, point)),
        rotationAnchor: applyToPoint(toDocument, geometry.rotationAnchor),
      };
    }
    if (getActiveToolId() !== 'transform') {
      return null;
    }
    const float = deps.getFloatingSelection();
    if (float) {
      // The float frames its own pixels. Its rect and transform are LAYER-LOCAL, so the resulting geometry is projected
      // out through the layer's matrix to reach the document space the overlay draws in.
      const floatLeaf = lookupDocumentLeaf(doc, float.layerId);
      if (!floatLeaf) {
        return null;
      }
      const toDocument = floatLeaf.worldTransform;
      const geometry = transformOverlayGeometry(float.transform, float.pixels.rect);
      return {
        center: applyToPoint(toDocument, geometry.center),
        corners: geometry.corners.map((point) => applyToPoint(toDocument, point)),
        handles: geometry.handles.map((point) => applyToPoint(toDocument, point)),
        rotationAnchor: applyToPoint(toDocument, geometry.rotationAnchor),
      };
    }
    const session = stores.transformSession.get();
    if (!session) {
      return null;
    }
    const layer = lookupDocumentLayer(doc, session.layerId);
    // Frame actual local content bounds, including off-origin pixels.
    const rect = layer ? hittableLayerRect(layer, doc) : null;
    if (!rect) {
      return null;
    }
    return transformOverlayGeometry(session.transform, transformFrameRect(rect, stores.transformWarp.get()));
  };

  return {
    describe: (doc, screen, floatFrame, samPreview) => {
      const activeTool = getActiveToolId();
      const bboxPreview = stores.bboxPreview.get();
      const samSession = stores.samInteraction.get();
      const edit = stores.vectorEditSession.get();
      const transformOverlay = transformChrome(doc);
      let vectorEdit: VectorEditOverlay | null = null;
      const vectorGuides: VectorGuideLayer[] = [];
      // Hover and ants ticks describe every frame; documents without vectors skip the leaf walk.
      for (const leaf of doc.stacks.vector?.length ? compileDocumentLeaves(doc) : []) {
        if (
          leaf.stack !== 'vector' ||
          leaf.layer.type !== 'vector' ||
          !leaf.contributionEnabled ||
          leaf.documentHidden
        ) {
          continue;
        }
        const transform = { ...leaf.layer.transform, ...transformOverrides.get(leaf.id) };
        const matrix = transformOverrides.has(leaf.id)
          ? fromTRS({ x: transform.x, y: transform.y }, transform.rotation, transform.scaleX, transform.scaleY)
          : leaf.worldTransform;
        if (edit?.layerId === leaf.id) {
          vectorEdit = { session: edit, matrix };
        }
        vectorGuides.push({
          paths: edit?.layerId === leaf.id ? edit.paths : leaf.layer.paths,
          matrix,
          opacity: leaf.layer.opacity,
          guideColor: leaf.layer.guideColor,
          ...(edit?.layerId === leaf.id ? { editActivePathId: edit.activePathId } : {}),
        });
      }
      return {
        vectorEdit,
        vectorGuides,
        vectorShapePreview: stores.vectorShapePreview.get(),
        bbox: bboxPreview ?? doc.bbox,
        bboxHandles: activeTool === 'bbox',
        bboxOverlay: stores.bboxOverlay.get(),
        // The checker's darker square is the theme's canvas surround (`bg.inset`).
        bboxOverlayColor: stores.checkerColors.get().a,
        colorLoupe: deps.getColorLoupe(doc),
        cursor: deps.getOverlayCursor(),
        gradientPreview: stores.gradientPreview.get(),
        // Grid spans the viewport at bbox snap size, independent of document bounds.
        gridSize: stores.bboxGrid.get(),
        lassoPreview: stores.lassoPreview.get(),
        layerOutline: moveOutlineCorners(doc),
        // Overlay-only ants ticks use the float matrix to follow lifted pixels.
        marchingAnts: selection.hasSelection()
          ? { matrix: floatFrame?.ants ?? null, paths: selection.antsPaths(), phase: deps.getAntsPhase() }
          : null,
        marqueePreview: stores.marqueePreview.get(),
        ruleOfThirds: stores.ruleOfThirds.get(),
        samInput: samSession?.input.type === 'visual' ? samSession.input : null,
        samPreview: samPreview
          ? {
              opacity: samPreviewOpacity(deps.getSamPulseTime()),
              outline: samPreview.outline ?? null,
              phase: deps.getAntsPhase(),
              rect: samPreview.rect,
              surface: samPreview.data,
            }
          : null,
        shapePreview: stores.shapePreview.get(),
        stagedRegions: deps.getStagedRegions(),
        // The passive bbox frame follows the setting, but always renders while the bbox tool is active so its handles
        // have a frame to attach to.
        showBbox: stores.showBbox.get() || activeTool === 'bbox',
        showGrid: stores.showGrid.get(),
        transformFrame: transformOverlay.frame,
        transformWarp: transformOverlay.warp,
        ...screen,
      };
    },
  };
};
