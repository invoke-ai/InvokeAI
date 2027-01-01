import type {
  BeginTransformResult,
  CanvasEditRefusal,
  FlipLayerResult,
  StructuralCommitResult,
} from '@workbench/canvas-engine/capabilities';
import type { CanvasDocumentContractV3, CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { TransformOptions, TransformSession, TransformWarpEdit } from '@workbench/canvas-engine/engineStores';
import type { CanvasProjectMutation } from '@workbench/canvas-engine/mutationContracts';
import type { LayerCacheEntry } from '@workbench/canvas-engine/render/layerCache';
import type { RasterBackend, RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { FloatingSelection } from '@workbench/canvas-engine/selection/floatingSelection';
import type { LayerTransform } from '@workbench/canvas-engine/transform/transformMath';
import type {
  LayerWarp,
  TransformMode,
  WarpMesh,
  WarpPreset,
} from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { WarpSplitKind } from '@workbench/canvas-engine/transform/warp/warpEdits';
import type { Rect, ToolId, Vec2 } from '@workbench/canvas-engine/types';

import { lookupDocumentLeaf } from '@workbench/canvas-engine/document-model/documentModel';
import { rebaseControlOriginal } from '@workbench/canvas-engine/document/controlDerivation';
import { getDocumentLayer } from '@workbench/canvas-engine/document/documentIndex';
import { isLeafEditable } from '@workbench/canvas-engine/document/layerEligibility';
import { isRenderableLayer } from '@workbench/canvas-engine/document/sources';
import { TRANSFORM_WARP_EDIT_AT_REST } from '@workbench/canvas-engine/engineStores';
import {
  collectHistoryMediaRefs,
  HISTORY_ENTRY_OVERHEAD_BYTES,
  type HeldAssetRefs,
  NO_HELD_ASSET_REFS,
} from '@workbench/canvas-engine/history/history';
import { identity } from '@workbench/canvas-engine/math/mat2d';
import { isEmpty, roundOut, transformBounds } from '@workbench/canvas-engine/math/rect';
import {
  adjustExactly,
  adjustmentRefusal,
  imageDataOf,
  type SpatialRunner,
} from '@workbench/canvas-engine/render/exactAdjustments';
import { hittableLayerRect, hittableLayerSize } from '@workbench/canvas-engine/tools/moveHitTest';
import { isTransformEligible } from '@workbench/canvas-engine/tools/transformTool';
import { transformFrameRect } from '@workbench/canvas-engine/transform/transformFrame';
import { bakeMatrix, flipTransform } from '@workbench/canvas-engine/transform/transformMath';
import {
  applyWarpPreset,
  removeWarpSplits,
  resetWarp,
  setWarpGrid,
  splitWarp,
  toggleWarpAnchorsIndependent,
  toggleWarpSelectionLink,
} from '@workbench/canvas-engine/transform/warp/warpEdits';
import {
  constrainWarp,
  createWarp,
  isWarpIdentity,
  warpMeshOrIdentity,
  warpRasterRect,
  warpSourceRect,
} from '@workbench/canvas-engine/transform/warp/warpMap';
import { anchorCell, anchorIndex, meshCols, meshRows } from '@workbench/canvas-engine/transform/warp/warpMesh';

import type { CanvasMutationContext, EditPublishResult, EditStep, EditTransaction } from './mutationContext';
import type { TransformBakePlan, WarpBakePlan } from './transformBakePlan';

import { replaceLayerStep, rgbaBytes, withReplayReservation } from './editSteps';
import { planTransformBake, warpBakeContract } from './transformBakePlan';
import {
  isWarpBakeWithinLimits,
  renderTransformWarpBake,
  type TransformWarpBakeDeps,
  type TransformWarpBakeResult,
} from './transformWarpBake';

export type TransformResampler = (
  surface: RasterSurface,
  target: { width: number; height: number },
  mode: TransformOptions['resampleMode'],
  signal: AbortSignal,
  onProgress?: (phase: 'queued' | 'resampling') => void
) => Promise<ImageData>;

export interface TransformEditingControllerOptions {
  readonly getOptions?: () => TransformOptions;
  readonly resample?: TransformResampler;
  readonly runSpatial?: SpatialRunner;
  readonly reportFailure?: (layerId: string, error: unknown) => void;
  readonly session: { get(): TransformSession | null; set(value: TransformSession | null): void };
  readonly warp: { get(): LayerWarp | null; set(value: LayerWarp | null): void };
  readonly warpEdit: { get(): TransformWarpEdit; set(value: TransformWarpEdit): void };
  /** A control layer started warping: an unwarped Original/Overlay view beside the warped map would mislead. */
  readonly endControlView: (layerId: string) => void;
  /** A requested session waiting for its layer's pixels to persist; see {@link TransformEditingController.request}. */
  readonly pending: { get(): string | null; set(value: string | null): void };
  readonly backend: RasterBackend;
  readonly ctx: Pick<
    CanvasMutationContext,
    'applyStep' | 'begin' | 'installPrepared' | 'isGuardCurrent' | 'preparePixels' | 'reserveRaster'
  >;
  /** The guarded lease read exports use; a warp bake reads its source through it. */
  readonly readLayerPixels: TransformWarpBakeDeps['readLayerPixels'];
  readonly warpRaster: TransformWarpBakeDeps['raster'];
  /** Unloads the live preview's worker copy of the layer before a warp bake admits its own. */
  readonly releasePreviewSource?: () => void;
  readonly getDocument: () => CanvasDocumentContractV3 | null;
  readonly getCache: (layerId: string) => LayerCacheEntry | null;
  /** 0 without a cache. */
  readonly cacheVersion: (layerId: string) => number;
  /** The live cache extent, read without touching residency order. */
  readonly peekCacheRect: (layerId: string) => Rect | undefined;
  /** Installs or clears the live override and repaints the layer where it was and where it now lands, handles too. */
  readonly setOverride: (layerId: string, transform: LayerTransform | null) => void;
  /** A paint layer's pixels were redrawn from `from`, the session's transform, into its new local space. */
  readonly rebaseLineEnd: (layerId: string, from: LayerTransform) => void;
  /** A warp moved the layer's pixels in a way its remembered brush line end cannot follow. */
  readonly forgetLineEnd: (layerId: string) => void;
  readonly commitStructural: (
    label: string,
    forward: CanvasProjectMutation,
    inverse: CanvasProjectMutation
  ) => StructuralCommitResult;
  readonly reportRefusal: (refusal: CanvasEditRefusal) => void;
  readonly canEdit: () => boolean;
  readonly isGestureActive: () => boolean;
  readonly hasFloatingSelection: () => boolean;
  readonly getFloatingSelection: () => FloatingSelection | null;
  readonly setFloatingTransform: (transform: LayerTransform) => boolean;
  /** The tool the user is on: a Space, Alt or C hold only lends the surface to another tool. */
  readonly getUserToolId: () => ToolId;
  /** Selects `layerId`; selecting suspends a session on another layer. */
  readonly select: (layerId: string) => void;
  /** Switches to the transform tool, which opens a session on an eligible selection. */
  readonly enterTool: () => void;
  /** Repaints the whole layer: a warp reaches beyond the placement `setOverride` repaints. */
  readonly invalidate: (payload: { layers: string[]; overlay: true }) => void;
}

const IDENTITY: LayerTransform = { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 };

/**
 * What a bake step changes on the layer: only its transform, or the whole contract when more than the transform moves
 * with the pixels (a control layer's kept original).
 */
type BakeChange =
  | { readonly kind: 'transform'; readonly from: LayerTransform; readonly to: LayerTransform }
  | { readonly kind: 'contract'; readonly from: CanvasLayerContract; readonly to: CanvasLayerContract };

const reversed = (change: BakeChange): BakeChange =>
  change.kind === 'transform'
    ? { from: change.to, kind: 'transform', to: change.from }
    : { from: change.to, kind: 'contract', to: change.from };

/** Whole-layer pixels a bake step installs, at their layer-local `rect`. */
interface BakePixels {
  readonly rect: Rect;
  readonly pixels: ImageData;
}

/** An asynchronous Apply in flight. */
interface Processing {
  readonly abort: AbortController;
  readonly layer: CanvasLayerContract;
  /** A warp bake survives an edit that keeps its layer selected and editable: the edit aborts it for a retry. */
  readonly warp: boolean;
  /** Set while the bake's own publication notifies the document change it causes. */
  publishing: boolean;
}

const isRefusal = (status: string): status is Extract<CanvasEditRefusal, string> =>
  status === 'busy' || status === 'gesture-active' || status === 'not-ready' || status === 'over-budget';

const unchanged = (left: LayerTransform, right: LayerTransform): boolean =>
  left.x === right.x &&
  left.y === right.y &&
  left.scaleX === right.scaleX &&
  left.scaleY === right.scaleY &&
  left.rotation === right.rotation;

const sameValues = <T>(a: readonly T[], b: readonly T[], equal: (x: T, y: T) => boolean = Object.is): boolean =>
  a.length === b.length && a.every((value, i) => equal(value, b[i]!));

const samePoint = (a: Vec2, b: Vec2): boolean => a.x === b.x && a.y === b.y;

const sameRect = (a: Rect, b: Rect): boolean =>
  a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;

const containsRect = (outer: Rect, inner: Rect): boolean =>
  inner.x >= outer.x &&
  inner.y >= outer.y &&
  inner.x + inner.width <= outer.x + outer.width &&
  inner.y + inner.height <= outer.y + outer.height;

const meshEqual = (a: WarpMesh | null, b: WarpMesh | null): boolean =>
  a === b ||
  (!!a &&
    !!b &&
    sameValues(a.us, b.us) &&
    sameValues(a.vs, b.vs) &&
    sameValues(a.independent, b.independent) &&
    sameValues(a.points, b.points, samePoint));

const presetEqual = (a: WarpPreset | null, b: WarpPreset | null): boolean =>
  a === b ||
  (!!a &&
    !!b &&
    a.style === b.style &&
    a.bend === b.bend &&
    a.horizontal === b.horizontal &&
    a.vertical === b.vertical &&
    a.orientation === b.orientation);

const warpEqual = (a: LayerWarp | null, b: LayerWarp | null): boolean =>
  a === b ||
  (!!a &&
    !!b &&
    sameRect(a.domain, b.domain) &&
    sameValues(a.quad, b.quad, samePoint) &&
    meshEqual(a.mesh, b.mesh) &&
    presetEqual(a.preset, b.preset));

const isWarped = (warp: LayerWarp | null): warp is LayerWarp => warp !== null && !isWarpIdentity(warp);

const anchorCount = (warp: LayerWarp | null): number => {
  if (!warp) {
    return 0;
  }
  const mesh = warpMeshOrIdentity(warp);
  return (meshCols(mesh) + 1) * (meshRows(mesh) + 1);
};

/** Anchors keep their split positions through a split, so each selected one is found again by them. */
const remapSelection = (before: LayerWarp, after: LayerWarp, selection: readonly number[]): number[] => {
  const from = warpMeshOrIdentity(before);
  const to = warpMeshOrIdentity(after);
  return selection.flatMap((anchor) => {
    const { col, row } = anchorCell(from, anchor);
    const nextCol = to.us.indexOf(from.us[col]!);
    const nextRow = to.vs.indexOf(from.vs[row]!);
    return nextCol < 0 || nextRow < 0 ? [] : [anchorIndex(to, nextCol, nextRow)];
  });
};

/** Session steps beyond this drop the oldest. */
const MAX_SESSION_STEPS = 200;

interface SessionStep {
  readonly transform: LayerTransform;
  readonly warp: LayerWarp | null;
  /** Consecutive steps recorded with the same key collapse into one (slider scrubs). */
  readonly key?: string;
}

/** `steps[0]` is the floor Undo stops at; `steps[index]` is the session's current state. */
interface SessionHistory {
  steps: SessionStep[];
  index: number;
}

interface SessionState {
  readonly mode: TransformMode;
  readonly startTransform: LayerTransform;
  readonly transform: LayerTransform;
  readonly warp: LayerWarp | null;
  readonly history: SessionHistory;
}

/**
 * A changed session the user left. Strokes and pixel replays change a layer without replacing its contract object, so
 * it resumes only while the document holds the same `layer` and the cache the same pixels and extent.
 */
interface SuspendedSession extends SessionState {
  readonly layer: CanvasLayerContract;
  readonly cacheVersion: number;
  readonly contentRect: Rect | null;
}

/**
 * Owns transform session state (mode, warp, session-local history, suspension), previews, param commits, paint bakes,
 * and the wait of a session requested on pixels persistence has not acknowledged yet.
 */
export class TransformEditingController {
  private disposed = false;
  private processing: Processing | null = null;
  private warpBakes = 0;
  private history: SessionHistory | null = null;
  private suspended: SuspendedSession | null = null;
  private pendingMode: TransformMode | undefined;
  /** Set while a synchronous Apply publishes: its own pixel install is not a content change under the session. */
  private applying = false;

  constructor(private readonly deps: TransformEditingControllerOptions) {}

  /** Resumes the layer's suspended session when its layer is unchanged; an explicit `mode` wins over its mode. */
  begin(layerId: string, options: { mode?: TransformMode } = {}): void {
    if (this.disposed) {
      return;
    }
    const document = this.deps.getDocument();
    const leaf = lookupDocumentLeaf(document, layerId);
    const layer = leaf?.layer;
    if (!document || !layer || !this.deps.canEdit() || !isLeafEditable(leaf) || !hittableLayerSize(layer, document)) {
      return;
    }
    if (this.deps.session.get()?.layerId === layerId) {
      if (options.mode) {
        this.setMode(options.mode);
      }
      return;
    }
    this.suspend();
    const suspended = this.suspended?.layer.id === layerId ? this.suspended : null;
    const content = this.contentRect(layer, document);
    if (suspended) {
      this.suspended = null;
      if (
        suspended.layer === layer &&
        suspended.cacheVersion === this.deps.cacheVersion(layerId) &&
        suspended.contentRect !== null &&
        content !== null &&
        sameRect(suspended.contentRect, content)
      ) {
        this.open(layerId, { ...suspended, mode: options.mode ?? suspended.mode });
        return;
      }
    }
    const start = { ...layer.transform };
    const warp = layer.type === 'vector' || !content ? null : createWarp(content);
    this.open(layerId, {
      history: { index: 0, steps: [{ transform: start, warp }] },
      mode: options.mode ?? 'free',
      startTransform: start,
      transform: start,
      warp,
    });
  }

  private contentRect(layer: CanvasLayerContract, document: CanvasDocumentContractV3): Rect | null {
    return hittableLayerRect(layer, document, this.deps.peekCacheRect(layer.id));
  }

  private open(layerId: string, state: SessionState): void {
    this.history = state.history;
    this.setWarp(layerId, state.warp);
    this.deps.warpEdit.set(TRANSFORM_WARP_EDIT_AT_REST);
    this.deps.session.set({
      layerId,
      mode: state.warp ? state.mode : 'free',
      startTransform: state.startTransform,
      transform: state.transform,
      ...this.steps(),
    });
    this.deps.setOverride(layerId, state.transform);
    this.deps.invalidate({ layers: [layerId], overlay: true });
  }

  /**
   * Opens a session on `layerId` now, whatever tool is active: selects it, enters the tool and opens the session even
   * when transform is already active, suspending a session on another layer. Every refusal is decided before the
   * selection or tool changes. A leaf whose only content is a stroke persistence has not acknowledged yet (a new paint
   * layer's first upload) has no persisted extent to frame, so the request waits in `pending` and the session opens
   * once the bitmap lands.
   */
  request(layerId: string, options: { mode?: TransformMode } = {}): BeginTransformResult {
    const document = this.deps.getDocument();
    const leaf = lookupDocumentLeaf(document, layerId);
    if (this.disposed || !document || !leaf) {
      return this.disposed ? 'busy' : 'missing';
    }
    if (leaf.effectiveLocked) {
      return 'locked';
    }
    const persisted = isTransformEligible(leaf.layer, document);
    if (!persisted && !isTransformEligible(leaf.layer, document, this.deps.peekCacheRect(layerId))) {
      return 'ineligible';
    }
    if (this.deps.isGestureActive() || this.deps.hasFloatingSelection() || !this.deps.canEdit()) {
      return 'busy';
    }
    if (document.selectedLayerId !== layerId) {
      this.deps.select(layerId);
    }
    this.deps.enterTool();
    if (this.deps.session.get()?.layerId !== layerId) {
      this.suspend();
      if (persisted) {
        this.begin(layerId, options);
      }
      if (this.deps.session.get()?.layerId !== layerId) {
        this.pendingMode = options.mode;
        this.deps.pending.set(layerId);
      }
    } else if (options.mode) {
      this.setMode(options.mode);
    }
    return 'started';
  }

  /**
   * Every document change settles a wait: the session opens once the layer's pixels are persisted, if it is still the
   * selection, transform is the tool the user is on and no session opened meanwhile; otherwise the wait ends.
   */
  onDocumentChanged(): void {
    const processing = this.processing;
    if (processing) {
      const document = this.deps.getDocument();
      const { layer } = processing;
      const live = getDocumentLayer(document, layer.id);
      if (!live || !isLeafEditable(lookupDocumentLeaf(document, layer.id))) {
        this.cancel();
      } else if (document?.selectedLayerId !== layer.id) {
        this.suspend();
      } else if (!processing.publishing && live !== layer) {
        if (processing.warp) {
          processing.abort.abort();
        } else {
          this.cancel();
        }
      }
    }
    if (this.suspended && getDocumentLayer(this.deps.getDocument(), this.suspended.layer.id) !== this.suspended.layer) {
      this.suspended = null;
    }
    const layerId = this.deps.pending.get();
    if (layerId === null) {
      return;
    }
    const document = this.deps.getDocument();
    const layer = getDocumentLayer(document, layerId);
    if (
      !document ||
      !layer ||
      document.selectedLayerId !== layerId ||
      this.deps.getUserToolId() !== 'transform' ||
      this.deps.session.get() !== null
    ) {
      this.deps.pending.set(null);
    } else if (isTransformEligible(layer, document)) {
      this.deps.pending.set(null);
      this.begin(layerId, { mode: this.pendingMode });
    }
  }

  /** A genuine switch to another tool suspends the session and ends the wait; temporary holds never reach here. */
  onToolSwitch(to: ToolId): void {
    if (to !== 'transform') {
      this.suspend();
      this.deps.pending.set(null);
    }
  }

  /**
   * The session layer's pixels or source changed under an open session (a replayed stroke, a merge into it). Its warp
   * samples only its domain, so a session that never warped follows the new content; a warped one ends once content
   * lies outside its domain. A processing session is fenced by its own guards.
   */
  onLayerChanged(layerId: string): void {
    const session = this.deps.session.get();
    const warp = this.deps.warp.get();
    const history = this.history;
    if (this.disposed || this.processing || this.applying || session?.layerId !== layerId || !warp || !history) {
      return;
    }
    const document = this.deps.getDocument();
    const layer = getDocumentLayer(document, layerId);
    const content = document && layer ? this.contentRect(layer, document) : null;
    if (!layer || (content && sameRect(content, warp.domain))) {
      return;
    }
    if (content && !isWarped(warp) && !history.steps.some((step) => isWarped(step.warp))) {
      const { domain, quad } = createWarp(content);
      const rebase = (from: LayerWarp | null): LayerWarp | null => from && { ...from, domain, quad };
      // Every step moves to the new domain, so Undo cannot bring the outgrown one back.
      history.steps = history.steps.map((step) => ({ ...step, warp: rebase(step.warp) }));
      this.setWarp(layerId, rebase(warp));
      this.deps.invalidate({ layers: [layerId], overlay: true });
    } else if (!content || !containsRect(warp.domain, content)) {
      this.cancel();
    }
  }

  /** Disarms an armed split, else ends a wait once no session is open; returns whether it did either. */
  onEscape(): boolean {
    const edit = this.deps.warpEdit.get();
    if (edit.armedSplit !== null && this.deps.session.get()) {
      this.deps.warpEdit.set({ ...edit, armedSplit: null });
      return true;
    }
    if (this.deps.pending.get() === null) {
      return false;
    }
    this.deps.pending.set(null);
    return true;
  }

  /** A replay lands on a document the request and any suspended session never saw. */
  onReplay(): void {
    if (this.processing) {
      this.cancel();
    }
    this.suspended = null;
    this.deps.pending.set(null);
  }

  /** A replaced document drops the session, a suspended one and the wait without restoring anything. */
  onDocumentReplaced(): void {
    this.cancel();
    this.suspended = null;
    this.deps.pending.set(null);
  }

  /** Pixels that could not be persisted, with no retry to follow, will not open a session; say so. */
  onUploadFailed(layerId: string): void {
    if (this.deps.pending.get() === layerId) {
      this.deps.pending.set(null);
      this.deps.reportRefusal('not-ready');
    }
  }

  flip(layerId: string, direction: 'horizontal' | 'vertical', label: string): FlipLayerResult {
    const document = this.deps.getDocument();
    const leaf = lookupDocumentLeaf(document, layerId);
    if (this.disposed || !document) {
      return { status: 'not-ready' };
    }
    if (!leaf) {
      return { status: 'missing' };
    }
    if (leaf.effectiveLocked) {
      return { status: 'locked' };
    }
    const session = this.deps.session.get();
    if (!this.deps.canEdit() || (session?.layerId === layerId && (session.processing || this.processing))) {
      return { status: 'busy' };
    }
    // The float is in its layer's local space, so it mirrors along the layer's axes.
    const float = this.deps.getFloatingSelection();
    if (float?.layerId === layerId) {
      const flipped = flipTransform(float.transform, float.pixels.rect, direction);
      // A drag would overwrite the flip, and a refused float transform reports itself.
      const applied = !this.deps.isGestureActive() && this.deps.setFloatingTransform(flipped);
      return { status: applied ? 'previewed' : 'busy' };
    }
    const rect = hittableLayerRect(leaf.layer, document);
    if (!rect) {
      return { status: 'empty' };
    }
    if (session?.layerId === layerId) {
      this.update(flipTransform(session.transform, transformFrameRect(rect, this.deps.warp.get()), direction));
      this.recordStep();
      return { status: 'previewed' };
    }
    return this.deps.commitStructural(
      label,
      {
        id: layerId,
        patch: { transform: flipTransform(leaf.layer.transform, rect, direction) },
        type: 'updateCanvasLayer',
      },
      { id: layerId, patch: { transform: leaf.layer.transform }, type: 'updateCanvasLayer' }
    );
  }

  /** The live TRS write; a finished edit follows it with {@link recordStep}. */
  update(transform: LayerTransform): void {
    const session = this.deps.session.get();
    if (this.disposed || !session || this.processing) {
      return;
    }
    this.deps.session.set({ ...session, transform, applyFailed: false });
    this.deps.setOverride(session.layerId, transform);
  }

  /** The live warp write gestures use; the controller keeps it valid. */
  updateWarp(requested: LayerWarp): void {
    const session = this.deps.session.get();
    const current = this.deps.warp.get();
    if (!this.disposed && session && current && !this.processing) {
      this.writeWarp(session, constrainWarp(current, requested));
    }
  }

  private writeWarp(session: TransformSession, warp: LayerWarp): void {
    this.setWarp(session.layerId, warp);
    this.deps.session.set({ ...session, applyFailed: false });
    this.deps.invalidate({ layers: [session.layerId], overlay: true });
  }

  private setWarp(layerId: string, warp: LayerWarp | null): void {
    const before = this.deps.warp.get();
    this.deps.warp.set(warp);
    if (isWarped(warp) && !isWarped(before) && getDocumentLayer(this.deps.getDocument(), layerId)?.type === 'control') {
      this.deps.endControlView(layerId);
    }
  }

  private steps(): Pick<TransformSession, 'canUndo' | 'canRedo'> {
    const history = this.history;
    return {
      canRedo: !!history && history.index < history.steps.length - 1,
      canUndo: !!history && history.index > 0,
    };
  }

  /**
   * Records the session's current state as one undo step, unless it equals the current step. A `coalesceKey` equal to
   * the current step's replaces that step instead. Clears redo.
   */
  recordStep(coalesceKey?: string): void {
    const session = this.deps.session.get();
    const history = this.history;
    if (this.disposed || !session || !history || this.processing) {
      return;
    }
    const step: SessionStep = { key: coalesceKey, transform: session.transform, warp: this.deps.warp.get() };
    const top = history.steps[history.index]!;
    if (unchanged(top.transform, step.transform) && warpEqual(top.warp, step.warp)) {
      return;
    }
    history.steps.length = history.index + 1;
    if (coalesceKey !== undefined && history.index > 0 && top.key === coalesceKey) {
      history.steps[history.index] = step;
    } else {
      history.steps.push(step);
      if (history.steps.length > MAX_SESSION_STEPS) {
        history.steps.shift();
      }
      history.index = history.steps.length - 1;
    }
    this.deps.session.set({ ...session, ...this.steps() });
  }

  undo(): boolean {
    return this.stepHistory(-1);
  }

  redo(): boolean {
    return this.stepHistory(1);
  }

  private stepHistory(offset: -1 | 1): boolean {
    const session = this.deps.session.get();
    const history = this.history;
    const target = history?.steps[history.index + offset];
    if (this.disposed || !session || !history || !target || this.processing || this.deps.isGestureActive()) {
      return false;
    }
    history.index += offset;
    this.setWarp(session.layerId, target.warp);
    const count = anchorCount(target.warp);
    this.deps.warpEdit.set({
      armedSplit: null,
      selection: this.deps.warpEdit.get().selection.filter((anchor) => anchor < count),
    });
    this.deps.session.set({ ...session, applyFailed: false, transform: target.transform, ...this.steps() });
    this.deps.setOverride(session.layerId, target.transform);
    this.deps.invalidate({ layers: [session.layerId], overlay: true });
    return true;
  }

  /** Not an undo step. Leaving Warp drops its selection and armed split. */
  setMode(mode: TransformMode): boolean {
    const session = this.deps.session.get();
    if (this.disposed || !session || this.processing || (mode !== 'free' && this.deps.warp.get() === null)) {
      return false;
    }
    if (session.mode !== mode) {
      if (session.mode === 'warp') {
        this.deps.warpEdit.set(TRANSFORM_WARP_EDIT_AT_REST);
      }
      this.deps.session.set({ ...session, mode });
      this.deps.invalidate({ layers: [session.layerId], overlay: true });
    }
    return true;
  }

  private warpTarget(): { session: TransformSession; warp: LayerWarp } | null {
    const session = this.deps.session.get();
    const warp = this.deps.warp.get();
    return !this.disposed && session && warp && !this.processing ? { session, warp } : null;
  }

  /** Writes `edit(warp)`, kept valid, as one step; null when there is no warp to edit or nothing changed. */
  private commitWarp(edit: (warp: LayerWarp) => LayerWarp, coalesceKey?: string): LayerWarp | null {
    const target = this.warpTarget();
    if (!target) {
      return null;
    }
    const next = constrainWarp(target.warp, edit(target.warp));
    if (warpEqual(next, target.warp)) {
      return null;
    }
    this.writeWarp(target.session, next);
    this.recordStep(coalesceKey);
    return next;
  }

  private setWarpSelectionState(selection: readonly number[]): void {
    this.deps.warpEdit.set({ ...this.deps.warpEdit.get(), selection });
  }

  /** Resets the mesh to that grid and clears the selection. */
  setWarpGrid(cols: number, rows: number): boolean {
    const changed = this.commitWarp((warp) => setWarpGrid(warp, cols, rows)) !== null;
    if (changed) {
      this.setWarpSelectionState([]);
    }
    return changed;
  }

  /** Consecutive changes with the same non-empty `coalesceKey` are one step. */
  setWarpPreset(preset: WarpPreset | null, options: { coalesceKey?: string } = {}): boolean {
    const changed = this.commitWarp((warp) => applyWarpPreset(warp, preset), options.coalesceKey || undefined) !== null;
    if (changed) {
      this.setWarpSelectionState([]);
    }
    return changed;
  }

  /** `frame` is a mesh parameter. Always disarms the armed split. */
  splitWarp(frame: Vec2, kind: WarpSplitKind): boolean {
    const before = this.deps.warp.get();
    const after = this.commitWarp((warp) => splitWarp(warp, frame, kind));
    const edit = this.deps.warpEdit.get();
    this.deps.warpEdit.set({
      armedSplit: null,
      selection: before && after ? remapSelection(before, after, edit.selection) : edit.selection,
    });
    return after !== null;
  }

  removeSelectedWarpSplits(): boolean {
    const { selection } = this.deps.warpEdit.get();
    const changed = this.commitWarp((warp) => removeWarpSplits(warp, selection)) !== null;
    if (changed) {
      this.setWarpSelectionState([]);
    }
    return changed;
  }

  toggleWarpAnchors(anchors: readonly number[]): boolean {
    return this.commitWarp((warp) => toggleWarpAnchorsIndependent(warp, anchors)) !== null;
  }

  toggleSelectedWarpAnchors(): boolean {
    const { selection } = this.deps.warpEdit.get();
    return this.commitWarp((warp) => toggleWarpSelectionLink(warp, selection)) !== null;
  }

  resetWarp(): boolean {
    const changed = this.commitWarp(resetWarp) !== null;
    if (changed) {
      this.setWarpSelectionState([]);
    }
    return changed;
  }

  /** Keeps the anchors that exist, sorted and unique. Not an undo step. */
  setWarpSelection(anchors: readonly number[]): void {
    const target = this.warpTarget();
    if (!target) {
      return;
    }
    const count = anchorCount(target.warp);
    const valid = anchors.filter((anchor) => Number.isInteger(anchor) && anchor >= 0 && anchor < count);
    this.setWarpSelectionState([...new Set(valid)].sort((a, b) => a - b));
  }

  /** Not an undo step. */
  armWarpSplit(kind: WarpSplitKind | null): boolean {
    if (!this.warpTarget()) {
      return false;
    }
    this.deps.warpEdit.set({ ...this.deps.warpEdit.get(), armedSplit: kind });
    return true;
  }

  /** Ends the session for good: Escape, Cancel, a finished Apply, a removed layer. Discards a suspended session too. */
  cancel(): void {
    if (this.deps.session.get() || this.processing) {
      this.suspended = null;
    }
    this.end();
  }

  /**
   * Ends the session because the user left it (a real tool switch, another layer selected): a changed one is kept for
   * {@link begin} to resume, replacing any older suspension. A processing Apply is aborted and the session kept as it
   * was before Apply.
   */
  suspend(): void {
    const session = this.deps.session.get();
    if (!session) {
      this.cancel();
      return;
    }
    const document = this.deps.getDocument();
    const layer = getDocumentLayer(document, session.layerId);
    const warp = this.deps.warp.get();
    if (
      document &&
      layer &&
      this.history &&
      (!unchanged(session.transform, session.startTransform) || isWarped(warp))
    ) {
      this.suspended = {
        cacheVersion: this.deps.cacheVersion(layer.id),
        contentRect: this.contentRect(layer, document),
        history: this.history,
        layer,
        mode: session.mode,
        startTransform: session.startTransform,
        transform: session.transform,
        warp,
      };
    }
    this.end();
  }

  private end(): void {
    this.processing?.abort.abort();
    this.processing = null;
    this.history = null;
    const session = this.deps.session.get();
    if (!session) {
      return;
    }
    this.deps.setOverride(session.layerId, null);
    this.deps.session.set(null);
    this.deps.warp.set(null);
    this.deps.warpEdit.set(TRANSFORM_WARP_EDIT_AT_REST);
    this.deps.invalidate({ layers: [session.layerId], overlay: true });
  }

  /** A step that makes `change` and installs matching whole-layer pixels (none: the contract rebuilds them). */
  private bakeStep(layerId: string, change: BakeChange, image: BakePixels | null): EditStep {
    const prepare = ({ pixels, rect }: BakePixels) => {
      const surface = this.deps.backend.createSurface(rect.width, rect.height);
      surface.ctx.putImageData(pixels, 0, 0);
      return this.deps.ctx.preparePixels(layerId, rect, surface);
    };
    const prepared = image ? prepare(image) : null;
    if (change.kind === 'contract') {
      return replaceLayerStep(this.deps.ctx, change.to, prepared, { restore: change.from });
    }
    const hasTransform =
      (transform: LayerTransform) =>
      (document: CanvasDocumentContractV3 | null): boolean => {
        const current = getDocumentLayer(document, layerId);
        return !!current && unchanged(current.transform, transform);
      };
    return {
      accepted: hasTransform(change.to),
      install: prepared ? () => this.deps.ctx.installPrepared(prepared) : undefined,
      mutation: { id: layerId, patch: { transform: change.to }, type: 'updateCanvasLayer' },
      rollback: {
        mutation: { id: layerId, patch: { transform: change.from }, type: 'updateCanvasLayer' },
        restored: hasTransform(change.from),
      },
    };
  }

  /** Publishes one `Transform layer` entry; without `before` pixels undo restores the before-contract alone. */
  private publishBake(
    txn: EditTransaction,
    layerId: string,
    bake: { change: BakeChange; after: BakePixels; before: BakePixels | null; heldAssetRefs: HeldAssetRefs }
  ): EditPublishResult {
    const { after, before, change } = bake;
    const forward = () => this.bakeStep(layerId, change, after);
    const backward = () => this.bakeStep(layerId, reversed(change), before);
    return txn.publish('Transform layer', forward(), {
      bytes: (before?.pixels.data.byteLength ?? 0) + after.pixels.data.byteLength + HISTORY_ENTRY_OVERHEAD_BYTES,
      heldAssetRefs: bake.heldAssetRefs,
      redo: () => this.replay(forward, after.rect),
      undo: () => (before ? this.replay(backward, before.rect) : this.deps.ctx.applyStep(backward())),
    });
  }

  /** The plan {@link apply} would take; null when there is nothing to apply. */
  private planFor(session: TransformSession, layer: CanvasLayerContract): TransformBakePlan | null {
    const warped = isWarped(this.deps.warp.get());
    if (!warped && unchanged(session.transform, session.startTransform)) {
      return null;
    }
    const options = this.deps.getOptions?.();
    return planTransformBake(layer, {
      canResample: !!this.deps.resample,
      resampleMode: options?.resampleMode ?? 'bilinear',
      smoothing: options?.smoothing === true,
      warped,
    });
  }

  /** Whether {@link apply} settles before it returns; staged-result acceptance never starts an asynchronous Apply. */
  appliesSynchronously(): boolean {
    const session = this.deps.session.get();
    if (!session || this.processing) {
      return !session;
    }
    const layer = getDocumentLayer(this.deps.getDocument(), session.layerId);
    const kind = layer ? this.planFor(session, layer)?.kind : undefined;
    return kind !== 'resample' && kind !== 'warp';
  }

  /** Commits the session; a refusal keeps it open and is reported, any other failure ends it. */
  apply(): void {
    if (this.disposed || this.processing || !this.deps.canEdit() || this.deps.isGestureActive()) {
      return;
    }
    const session = this.deps.session.get();
    if (!session) {
      return;
    }
    const document = this.deps.getDocument();
    const layer = getDocumentLayer(document, session.layerId);
    const size = document && layer ? hittableLayerSize(layer, document) : null;
    if (
      !document ||
      !layer ||
      !size ||
      (layer.type !== 'vector' && !isRenderableLayer(layer)) ||
      !isLeafEditable(lookupDocumentLeaf(document, session.layerId))
    ) {
      this.cancel();
      return;
    }
    const plan = this.planFor(session, layer);
    this.applying = true;
    try {
      this.applyPlan(session, layer, plan);
    } finally {
      this.applying = false;
    }
  }

  private applyPlan(session: TransformSession, layer: CanvasLayerContract, plan: TransformBakePlan | null): void {
    switch (plan?.kind) {
      case undefined:
        this.cancel();
        return;
      case 'patch':
        this.settle(
          this.deps.commitStructural(
            'Transform layer',
            { id: session.layerId, patch: { transform: session.transform }, type: 'updateCanvasLayer' },
            { id: session.layerId, patch: { transform: session.startTransform }, type: 'updateCanvasLayer' }
          ).status
        );
        return;
      case 'paint':
        this.applyPaint(session, layer);
        return;
      case 'resample':
        void this.applyRasterized(session, layer, plan);
        return;
      case 'warp':
        this.applyWarp(session, layer, this.deps.warp.get()!, plan);
    }
  }

  private applyPaint(session: TransformSession, layer: CanvasLayerContract): void {
    const cache = this.deps.getCache(layer.id);
    if (!cache || isEmpty(cache.rect)) {
      this.cancel();
      return;
    }
    const beforeRect = { ...cache.rect };
    const matrix = bakeMatrix(session.transform);
    const afterRect = roundOut(transformBounds(matrix, beforeRect));
    const beforeBytes = rgbaBytes(beforeRect);
    const afterBytes = rgbaBytes(afterRect);
    const txn = this.deps.ctx.begin({ historyBytes: beforeBytes + afterBytes + HISTORY_ENTRY_OVERHEAD_BYTES });
    if (!('publish' in txn)) {
      this.settle(txn.status);
      return;
    }
    try {
      // The bake surface lives beside the cache until the step installs its pixels.
      if (!txn.reserveRaster(afterBytes * 3)) {
        this.settle('over-budget');
        return;
      }
      const before = cache.surface.ctx.getImageData(0, 0, beforeRect.width, beforeRect.height);
      const baked = this.deps.backend.createSurface(afterRect.width, afterRect.height);
      const context = baked.ctx;
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, afterRect.width, afterRect.height);
      context.imageSmoothingEnabled = true;
      context.setTransform(matrix.a, matrix.b, matrix.c, matrix.d, matrix.e - afterRect.x, matrix.f - afterRect.y);
      context.drawImage(cache.surface.canvas, beforeRect.x, beforeRect.y);
      context.setTransform(1, 0, 0, 1, 0, 0);
      const after = context.getImageData(0, 0, afterRect.width, afterRect.height);
      // A kept control original moves with the baked pixels (detaching when its frame would shear), in the same step.
      const rebased =
        layer.type === 'control' && layer.original !== undefined
          ? rebaseControlOriginal({ ...layer, transform: { ...IDENTITY } }, session.transform)
          : null;
      const change: BakeChange = rebased
        ? { from: layer, kind: 'contract', to: rebased }
        : { from: { ...session.startTransform }, kind: 'transform', to: IDENTITY };
      const result = this.publishBake(txn, layer.id, {
        after: { pixels: after, rect: afterRect },
        before: { pixels: before, rect: beforeRect },
        change,
        // A contract bake that detaches drops the original from the document; undo restores it, so the entry holds it.
        heldAssetRefs:
          change.kind === 'contract' ? collectHistoryMediaRefs(change.from, change.to) : NO_HELD_ASSET_REFS,
      });
      if (result.status === 'committed') {
        this.deps.rebaseLineEnd(layer.id, session.transform);
      }
      this.settle(result.status);
    } catch (error) {
      this.reportApplyFailure(layer.id, error);
    } finally {
      txn.end();
    }
  }

  private markApplyFailed(): void {
    const session = this.deps.session.get();
    if (session) {
      this.deps.session.set({ ...session, applyFailed: true });
    }
  }

  private reportApplyFailure(layerId: string, error: unknown): void {
    if (this.deps.reportFailure) {
      this.deps.reportFailure(layerId, error);
    } else {
      this.deps.reportRefusal('not-ready');
    }
  }

  private startProcessing(session: TransformSession, layer: CanvasLayerContract, warp: boolean): Processing {
    const pending: Processing = { abort: new AbortController(), layer, publishing: false, warp };
    this.processing = pending;
    this.deps.session.set({ ...session, processing: true, processingPhase: 'preparing', applyFailed: false });
    return pending;
  }

  /** The same session still processes on the same selected, editable layer, whose pixels are at `version`. */
  private isProcessingCurrent(pending: Processing, version: number): boolean {
    const document = this.deps.getDocument();
    const { id } = pending.layer;
    return (
      !this.disposed &&
      this.processing === pending &&
      !pending.abort.signal.aborted &&
      getDocumentLayer(document, id) === pending.layer &&
      document?.selectedLayerId === id &&
      this.deps.session.get()?.layerId === id &&
      this.deps.canEdit() &&
      isLeafEditable(lookupDocumentLeaf(document, id)) &&
      this.deps.getCache(id)?.version === version
    );
  }

  private setPhase(pending: Processing, version: number, phase: TransformSession['processingPhase']): void {
    const active = this.deps.session.get();
    if (active && this.isProcessingCurrent(pending, version)) {
      this.deps.session.set({ ...active, processingPhase: phase });
    }
  }

  /** A session left open (failed, stale or refused) gets the content check processing skipped, so Retry sees it. */
  private finishProcessing(pending: Processing): void {
    if (this.processing === pending) {
      this.processing = null;
      const active = this.deps.session.get();
      if (active) {
        this.deps.session.set({ ...active, processing: false, processingPhase: undefined });
        this.onLayerChanged(active.layerId);
      }
    }
  }

  /** Runs `publish` while its own document notification must not end the processing session. */
  private publishing<T>(pending: Processing, publish: () => T): T {
    pending.publishing = true;
    try {
      return publish();
    } finally {
      pending.publishing = false;
    }
  }

  /** Snapshot before the network wait; no transaction or mutable cache is held across it. */
  private async applyRasterized(
    session: TransformSession,
    layer: CanvasLayerContract,
    plan: Extract<TransformBakePlan, { kind: 'resample' }>
  ): Promise<void> {
    const mode = plan.resampleMode;
    const cache = this.deps.getCache(layer.id);
    if (
      !cache ||
      cache.stale ||
      !cache.hasPublishedPixels ||
      isEmpty(cache.rect) ||
      (mode !== null && !this.deps.resample)
    ) {
      this.markApplyFailed();
      this.deps.reportRefusal('not-ready');
      return;
    }
    const beforeRect = { ...cache.rect };
    const matrix = bakeMatrix(session.transform);
    const afterRect = roundOut(transformBounds(matrix, beforeRect));
    const { bakesAdjustments } = plan;
    // Undo, adjustment input/source, transformed pixels, decode and prepared cache buffers.
    const lease = this.deps.ctx.reserveRaster(
      rgbaBytes(beforeRect) * (bakesAdjustments ? 3 : 1) + rgbaBytes(afterRect) * (mode === null ? 4 : 8)
    );
    if (!lease) {
      this.markApplyFailed();
      this.deps.reportRefusal('over-budget');
      return;
    }
    const version = cache.version;
    const pending = this.startProcessing(session, layer, false);
    const current = () => this.isProcessingCurrent(pending, version);
    try {
      const before = cache.surface.ctx.getImageData(0, 0, beforeRect.width, beforeRect.height);
      let source = cache.surface;
      if (bakesAdjustments && layer.type === 'raster') {
        // A worker may transfer this buffer; the independent raw snapshot remains available to undo.
        const input = cache.surface.ctx.getImageData(0, 0, beforeRect.width, beforeRect.height);
        const adjusted = await adjustExactly(input, layer.adjustments, beforeRect, {
          run: this.deps.runSpatial,
          signal: pending.abort.signal,
        });
        if (!current()) {
          return;
        }
        if (adjusted.status !== 'ok') {
          if (adjusted.status !== 'aborted') {
            this.markApplyFailed();
            this.deps.reportRefusal(adjustmentRefusal(this.deps.getDocument(), layer.id, adjusted.status));
          }
          return;
        }
        source = this.deps.backend.createSurface(beforeRect.width, beforeRect.height);
        source.ctx.putImageData(
          adjusted.data === input.data ? input : imageDataOf(adjusted.data, beforeRect.width, beforeRect.height),
          0,
          0
        );
      }
      const ratio = mode === null ? 1 : 2;
      const surface = this.deps.backend.createSurface(afterRect.width * ratio, afterRect.height * ratio);
      surface.ctx.imageSmoothingEnabled = true;
      surface.ctx.setTransform(
        matrix.a * ratio,
        matrix.b * ratio,
        matrix.c * ratio,
        matrix.d * ratio,
        (matrix.e - afterRect.x) * ratio,
        (matrix.f - afterRect.y) * ratio
      );
      surface.ctx.drawImage(source.canvas, beforeRect.x, beforeRect.y);
      const after =
        mode === null
          ? surface.ctx.getImageData(0, 0, afterRect.width, afterRect.height)
          : await this.deps.resample!(surface, afterRect, mode, pending.abort.signal, (phase) =>
              this.setPhase(pending, version, phase)
            );
      if (!current()) {
        return;
      }
      if (after.width !== afterRect.width || after.height !== afterRect.height) {
        throw new Error('Transform resampling returned unexpected dimensions');
      }
      const txn = this.deps.ctx.begin({
        historyBytes: before.data.byteLength + after.data.byteLength + HISTORY_ENTRY_OVERHEAD_BYTES,
      });
      if (!('publish' in txn)) {
        this.markApplyFailed();
        this.deps.reportRefusal(txn.status);
        return;
      }
      try {
        let paint = {
          ...layer,
          source: { bitmap: null, offset: { x: afterRect.x, y: afterRect.y }, type: 'paint' as const },
          transform: { ...IDENTITY },
        } as CanvasLayerContract;
        if (paint.type === 'raster' && bakesAdjustments) {
          delete paint.adjustments;
        }
        if (paint.type === 'control' && paint.original !== undefined) {
          paint = rebaseControlOriginal(paint, session.transform);
        }
        // Only the layer-identity check waits for publication's verified outcome; selection/locks still cancel.
        const result = this.publishing(pending, () =>
          this.publishBake(txn, layer.id, {
            after: { pixels: after, rect: afterRect },
            before: { pixels: before, rect: beforeRect },
            change: { from: layer, kind: 'contract', to: paint },
            heldAssetRefs: collectHistoryMediaRefs(layer, paint),
          })
        );
        if (result.status === 'committed') {
          this.deps.rebaseLineEnd(layer.id, session.transform);
        }
        this.settleAsync(result);
      } finally {
        txn.end();
      }
    } catch (error) {
      if (current()) {
        this.markApplyFailed();
        this.reportApplyFailure(layer.id, error);
      }
    } finally {
      lease.release();
      this.finishProcessing(pending);
    }
  }

  /**
   * Admits history and raster memory, then bakes in the warp worker. The bake lands as one `Transform layer` entry only
   * while the same session holds the same layer and pixels; otherwise the session stays open for a retry.
   */
  private applyWarp(session: TransformSession, layer: CanvasLayerContract, warp: LayerWarp, plan: WarpBakePlan): void {
    const toDestination = plan.space === 'document' ? bakeMatrix(session.transform) : identity();
    const rect = warpRasterRect(warp, toDestination);
    if (!isWarpBakeWithinLimits(rect)) {
      this.deps.reportRefusal('over-budget');
      return;
    }
    this.deps.releasePreviewSource?.();
    const domain = warpSourceRect(warp);
    const historyBytes = (source: Rect) => (plan.undoKeepsPixels ? rgbaBytes(source) : 0);
    // Main-thread copies beside the worker's domain-sized source: the before-pixels undo keeps, the exactly adjusted
    // source, and the read itself when it is placed into the domain instead of moving to the worker.
    const copyBytes = (source: Rect) =>
      rgbaBytes(source) *
      ((plan.undoKeepsPixels ? 1 : 0) + (plan.bakesAdjustments ? 1 : 0) + (sameRect(source, domain) ? 0 : 1));
    const cacheRect = this.deps.peekCacheRect(layer.id);
    const admitted = cacheRect ? { ...cacheRect } : { height: 0, width: 0, x: 0, y: 0 };
    const afterBytes = rgbaBytes(rect);
    const txn = this.deps.ctx.begin({
      historyBytes: historyBytes(admitted) + afterBytes + HISTORY_ENTRY_OVERHEAD_BYTES,
    });
    if (!('publish' in txn)) {
      this.settle(txn.status);
      return;
    }
    // The surface the step draws the result into and its prepared replacement; the worker's bytes are the service's.
    const source = txn.reserveRaster(copyBytes(admitted) + afterBytes * 2)
      ? this.deps.warpRaster.reserve(rgbaBytes(domain))
      : null;
    const output = source ? this.deps.warpRaster.reserve(afterBytes) : null;
    if (!source || !output) {
      source?.release();
      txn.end();
      this.settle('over-budget');
      return;
    }
    const pending = this.startProcessing(session, layer, true);
    const admitSource = (leased: Rect): boolean => {
      const history = historyBytes(leased) - historyBytes(admitted);
      const raster = copyBytes(leased) - copyBytes(admitted);
      return (history <= 0 || txn.growHistory(history)) && (raster <= 0 || txn.reserveRaster(raster));
    };
    void (async () => {
      let lease: { release(): void } | null = null;
      try {
        const result = await renderTransformWarpBake(
          {
            adjustmentRefusal: (reason) => adjustmentRefusal(this.deps.getDocument(), layer.id, reason),
            raster: this.deps.warpRaster,
            readLayerPixels: this.deps.readLayerPixels,
          },
          {
            adjust:
              plan.bakesAdjustments && layer.type === 'raster'
                ? (pixels, origin, signal) =>
                    adjustExactly(pixels, layer.adjustments, origin, { run: this.deps.runSpatial, signal })
                : null,
            admitSource,
            key: `transform-warp-bake-${String((this.warpBakes += 1))}`,
            layerId: layer.id,
            onRendering: (version) => this.setPhase(pending, version, 'resampling'),
            plan,
            rect,
            reserved: { output, source },
            signal: pending.abort.signal,
            toDestination,
            warp,
          }
        );
        lease = result.status === 'ok' ? result.lease : null;
        if (this.processing !== pending) {
          return;
        }
        if (
          result.status !== 'ok' ||
          !this.isProcessingCurrent(pending, result.guard.cacheVersion) ||
          !this.deps.ctx.isGuardCurrent(result.guard)
        ) {
          this.failWarp(layer.id, result);
          return;
        }
        const baked = warpBakeContract(layer, plan, session.transform, rect);
        const published = this.publishing(pending, () =>
          this.publishBake(txn, layer.id, {
            after: { pixels: result.after, rect },
            before: result.before,
            change: { from: layer, kind: 'contract', to: baked },
            heldAssetRefs: collectHistoryMediaRefs(layer, baked),
          })
        );
        if (published.status === 'committed') {
          this.deps.forgetLineEnd(layer.id);
        }
        this.settleAsync(published);
      } catch (error) {
        if (this.processing === pending) {
          this.markApplyFailed();
          this.reportApplyFailure(layer.id, error);
        }
      } finally {
        lease?.release();
        txn.end();
        this.finishProcessing(pending);
      }
    })();
  }

  /** A warp bake that did not land keeps its session, and its warp, for a retry; a stale one reports `not-ready`. */
  private failWarp(layerId: string, result: TransformWarpBakeResult): void {
    this.markApplyFailed();
    if (result.status === 'failed') {
      this.reportApplyFailure(layerId, result.error);
    } else {
      this.deps.reportRefusal(result.status === 'refused' ? result.refusal : 'not-ready');
    }
  }

  /** Replays a bake step, reserving the whole-layer pixels it installs; throws, leaving it in place, when they do not fit. */
  private replay(step: () => EditStep, rect: Rect): void {
    withReplayReservation(this.deps.ctx, rgbaBytes(rect) * 2, () => this.deps.ctx.applyStep(step()));
  }

  private settleAsync(result: EditPublishResult): void {
    if (result.status === 'committed') {
      this.cancel();
      return;
    }
    if (result.status === 'postcondition-failed' && result.recovered !== 'reverted') {
      // The mutation context reports unsafe rollback failures; its document can no longer support this preview.
      this.cancel();
      return;
    }
    this.markApplyFailed();
    this.deps.reportRefusal(isRefusal(result.status) ? result.status : 'not-ready');
  }

  private settle(status: StructuralCommitResult['status']): void {
    if (isRefusal(status)) {
      this.deps.reportRefusal(status);
      return;
    }
    this.cancel();
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.cancel();
    this.suspended = null;
    this.deps.pending.set(null);
    this.disposed = true;
  }
}
