import type { ObjectDetectorRef } from '@features/models/objectDetectors';
import type { UtilityGraphExecutionStatus } from '@features/queue/utility';
import type {
  CommitGeneratedImageResult,
  LayerExportGuard,
  ReplaceSelectionFromImageResult,
} from '@workbench/canvas-engine/api';
import type { CanvasDocumentContractV3, CanvasImageRef } from '@workbench/canvas-engine/contracts';
import type { CommitRasterFilterResult } from '@workbench/canvas-engine/controllers/filterResultController';
import type {
  CommitMaskImageResult,
  CommitMaskImageResultOptions,
  MaskImageResultTarget,
} from '@workbench/canvas-engine/controllers/maskResultController';
import type { CanvasEditGate } from '@workbench/canvas-engine/editGate';
import type { ExportBakedLayerBlobResult, ExportLayerPixelsResult } from '@workbench/canvas-engine/engine';
import type { RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { Rect, ToolId } from '@workbench/canvas-engine/types';
import type {
  ComposeForGenerationOptions,
  ComposeForGenerationResult,
} from '@workbench/canvas-operations/generationComposite';
import type { SelectedObject } from '@workbench/canvas-operations/layerImageResult';
import type {
  ControlDetectionStatus,
  ControlLayerIntent,
  ControlLayerIntentResult,
  FilterCommitTarget,
  FilterOperationSessionState,
  LayerFilterSettings,
  SamInput,
  SamModel,
  SamSessionError,
  SamSessionSnapshot,
  RetryControlDetectionResult,
} from '@workbench/canvas-operations/operationTypes';
import type { BackendGraphContract } from '@workbench/graphContracts';
import type { WorkbenchState } from '@workbench/projectContracts';

export type StartSelectObjectSessionResult =
  | 'started'
  | 'missing'
  | 'disabled'
  | 'locked'
  | 'unsupported'
  | 'not-ready';
export type StartFilterOperationResult = 'started' | 'missing' | 'disabled' | 'locked' | 'unsupported' | 'not-ready';
export type CanvasOperationActionResult = 'completed' | 'stale';
export type FilterCommitOperationResult = 'committed' | 'blocked' | 'stale';
export type CanvasOperationMutationResult = 'updated' | 'stale';
export type SelectObjectSaveTarget = 'selection' | 'raster' | 'control' | MaskImageResultTarget;
export type SaveSelectObjectSessionResult =
  | CommitGeneratedImageResult
  | CommitMaskImageResult
  | ReplaceSelectionFromImageResult;
export interface SelectObjectSessionUpdate {
  input?: SamInput;
  /** Switch between visual, prompt and detect input; each type keeps its last input until Reset. */
  inputType?: SamInput['type'];
  pointLabel?: 'include' | 'exclude';
  model?: SamModel;
  invert?: boolean;
  applyPolygonRefinement?: boolean;
  autoProcess?: boolean;
  isolatedPreview?: boolean;
  separateObjects?: boolean;
}

/** Intent-oriented application operations attached to one Canvas engine. */
export interface CanvasOperationCapability {
  /** Runs the complete canvas → generation composite pipeline (see `composeForGeneration`). */
  composeForGeneration(options: ComposeForGenerationOptions): Promise<ComposeForGenerationResult>;
  uploadIntermediate(blob: Blob, signal?: AbortSignal): Promise<{ imageName: string }>;
  getOperationState(): CanvasOperationState;
  subscribeOperation(listener: () => void): () => void;
  /** The tool last chosen for real; temporary holds and eyedropper samples leave it unchanged. */
  getPickedTool(): ToolId;
  /** Notifies on every pick, including the picked tool again, and when an operation switches to another tool. */
  subscribePickedTool(listener: () => void): () => void;
  getFilterSessionState(): FilterOperationSessionState | null;
  subscribeFilterSession(listener: () => void): () => void;
  getSamSessionState(): SamSessionSnapshot | null;
  subscribeSamSession(listener: () => void): () => void;
  startSelectObject(layerId: string): StartSelectObjectSessionResult;
  startFilterOperation(layerId: string): StartFilterOperationResult;
  updateFilterOperation(draft: LayerFilterSettings): CanvasOperationMutationResult;
  setFilterOperationAutoProcess(value: boolean): CanvasOperationMutationResult;
  processFilterOperation(): Promise<CanvasOperationActionResult>;
  resetFilterOperation(settings: Record<string, unknown>): CanvasOperationMutationResult;
  commitFilterOperation(
    target: FilterCommitTarget,
    makeImageDurable: (imageName: string) => Promise<void>
  ): Promise<FilterCommitOperationResult>;
  cancelFilterOperation(): void;
  updateSelectObjectSession(changes: SelectObjectSessionUpdate): CanvasOperationMutationResult;
  processSelectObjectSession(): Promise<SelectObjectSessionProcessResult>;
  /** Replaces the layer with the object; in detect mode, adds inpaint masks for the objects instead. */
  applySelectObjectSession(
    makeImageDurable: (imageName: string) => Promise<void>
  ): Promise<CommitGeneratedImageResult | CommitMaskImageResult>;
  saveSelectObjectSession(
    target: SelectObjectSaveTarget,
    makeImageDurable: (imageName: string) => Promise<void>
  ): Promise<SaveSelectObjectSessionResult>;
  resetSelectObjectSession(): CanvasOperationMutationResult;
  cancelSelectObjectSession(): void;
  /** Applies a Layer pane edit to a control layer, then detects its map in the background when needed. */
  applyControlLayerIntent(layerId: string, intent: ControlLayerIntent): ControlLayerIntentResult;
  /** Runs detection again for a layer whose map is stale (after a failure, or undo back to a stale state). */
  retryControlDetection(layerId: string): RetryControlDetectionResult;
  getControlDetectionStatus(layerId: string): ControlDetectionStatus;
  subscribeControlDetectionStatus(layerId: string, listener: () => void): () => void;
}

/** Private composition shape; mutable stores and controller never cross the Canvas interface. */
export interface CanvasOperationImplementation extends CanvasOperationCapability {
  readonly controller: CanvasOperationController;
  readonly stores: CanvasApplicationOperationStores;
}

export type CanvasOperationIdentity =
  | { kind: 'select-object'; projectId: string; layerId: string }
  | { kind: 'filter'; projectId: string; layerId: string };
export type CanvasOperationState =
  | { status: 'idle' }
  | { status: 'active'; identity: CanvasOperationIdentity; phase: 'ready' | 'running' | 'error'; error: string | null };
export type CanvasOperationRunResult = 'published' | 'stale' | 'error';
export interface CanvasOperationSession {
  run<T>(
    work: (signal: AbortSignal) => Promise<T>,
    commitPreview: (result: T) => undefined
  ): Promise<CanvasOperationRunResult>;
  reset(): void;
  interruptProcessing(): void;
  cancel(): void;
}
export interface CanvasOperationController {
  getSnapshot(): CanvasOperationState;
  subscribe(listener: () => void): () => void;
  start(options: {
    identity: CanvasOperationIdentity;
    guard: LayerExportGuard;
    cleanupPreview(): void;
  }): CanvasOperationSession | null;
  reset(): void;
  cancel(): void;
  invalidateSource(projectId: string, layerId: string): void;
  invalidateLayer(projectId: string, layerId: string): void;
  invalidateProject(projectId: string): void;
  invalidateDocument(projectId: string): void;
  dispose(): void;
}

export interface CanvasApplicationScalarStore<T> {
  get(): T;
  set(value: T): void;
  subscribe(listener: () => void): () => void;
}

export interface CanvasApplicationOperationStores {
  readonly filterSession: CanvasApplicationScalarStore<FilterOperationSessionState | null>;
  readonly samSession: CanvasApplicationScalarStore<SamSessionSnapshot | null>;
}

export interface CanvasFilterCoordinatorDeps {
  readonly stores: CanvasApplicationOperationStores;
  readonly controller: CanvasOperationController;
  getDocument(): CanvasDocumentContractV3 | null;
  captureGuard(layerId: string): LayerExportGuard | null;
  selectLayer(layerId: string): void;
  clearOtherOperation(): void;
  clearPreview(layerId: string): void;
  setViewTool(): void;
  encodeSurface(surface: RasterSurface): Promise<Blob>;
  runFilterGraph(options: {
    graph: BackendGraphContract;
    outputNodeId?: string;
    signal?: AbortSignal;
  }): Promise<{ height: number; imageName: string; width: number }>;
  uploadIntermediate(blob: Blob, signal?: AbortSignal): Promise<{ imageName: string }>;
  createSession?(options: CreateFilterSessionOptions): FilterOperationSession | null;
  getSessionDeps(
    layerId: string
  ): Omit<
    CreateFilterSessionOptions['deps'],
    'clearPreview' | 'controller' | 'isDraftValid' | 'makeDurable' | 'runFilter'
  >;
}

export interface CanvasFilterOperationCoordinator {
  start(layerId: string): StartFilterOperationResult;
  updateDraft(draft: LayerFilterSettings): CanvasOperationMutationResult;
  setAutoProcess(value: boolean): CanvasOperationMutationResult;
  process(): Promise<CanvasOperationActionResult>;
  reset(settings: Record<string, unknown>): CanvasOperationMutationResult;
  commit(
    target: FilterCommitTarget,
    makeImageDurable: (imageName: string) => Promise<void>
  ): Promise<FilterCommitOperationResult>;
  cancel(): void;
  isActive(): boolean;
  dispose(): void;
}

export type SelectObjectStartContext =
  | { status: Exclude<StartSelectObjectSessionResult, 'started'> }
  | {
      status: 'ready';
      guard: LayerExportGuard;
      layerId: string;
      layerName: string;
      layerType: 'raster' | 'control';
      sourceRect: Rect;
    };

export interface CanvasSelectObjectCoordinatorDeps {
  readonly stores: CanvasApplicationOperationStores;
  readonly controller: CanvasOperationController;
  readonly projectId: string;
  /** Reads the account's auto-update preference when a session starts; absent starts from the account default. */
  readAutoUpdatePreference?(): boolean;
  /**
   * The detector a detect session uses: `current` as it is installed now, else the default one; null while none is
   * installed. `current` stands while the model library has not loaded.
   */
  resolveDetector(current: ObjectDetectorRef | null): ObjectDetectorRef | null;
  /** Fires when the model library changes, so a session picks up a detector that arrives or replaces one that left. */
  subscribeModels(listener: () => void): () => void;
  /** Cuts the preview to `rect` (document space) and uploads it, for one mask covering every detected object. */
  cropPreview(
    preview: SelectObjectSessionPreview<RasterSurface>,
    rect: Rect,
    signal: AbortSignal
  ): Promise<CanvasImageRef>;
  prepareStart(layerId: string): SelectObjectStartContext;
  selectLayer(layerId: string): void;
  clearOtherOperation(): void;
  setSamTool(): void;
  setViewTool(): void;
  replaceTemporaryRestoreTool(): void;
  isSamToolActive(): boolean;
  captureGuard(layerId: string): LayerExportGuard | null;
  isGuardCurrent(guard: LayerExportGuard): boolean;
  exportSource(layerId: string): Promise<ExportBakedLayerBlobResult>;
  uploadIntermediate(blob: Blob, signal?: AbortSignal): Promise<{ height: number; imageName: string; width: number }>;
  runGraph(options: {
    graph: BackendGraphContract;
    outputNodeId?: string;
    resultNodeIds?: readonly string[];
    signal?: AbortSignal;
  }): Promise<CanvasUtilityGraphResult>;
  decodePreview(result: SelectObjectReadyResult, signal: AbortSignal): Promise<RasterSurface>;
  publishPreview(preview: SelectObjectSessionPreview<RasterSurface>): void;
  clearPreview(): void;
  invalidateOverlay(): void;
  commitGenerated(
    preview: SelectObjectSessionPreview<RasterSurface>,
    options: { mode: 'replace' | 'copy-raster' | 'copy-control'; signal: AbortSignal }
  ): Promise<CommitGeneratedImageResult>;
  commitMask(
    preview: SelectObjectSessionPreview<RasterSurface>,
    images: CommitMaskImageResultOptions['images'],
    target: MaskImageResultTarget,
    signal: AbortSignal
  ): Promise<CommitMaskImageResult>;
  replaceSelection(
    preview: SelectObjectSessionPreview<RasterSurface>,
    signal: AbortSignal
  ): Promise<ReplaceSelectionFromImageResult>;
  createSession?(options: CreateSelectObjectSessionOptions<RasterSurface>): SelectObjectSession<RasterSurface>;
}

export interface CanvasSelectObjectOperationCoordinator {
  start(layerId: string): StartSelectObjectSessionResult;
  update(changes: SelectObjectSessionUpdate): CanvasOperationMutationResult;
  process(): Promise<SelectObjectSessionProcessResult>;
  apply(
    makeImageDurable: (imageName: string) => Promise<void>
  ): Promise<CommitGeneratedImageResult | CommitMaskImageResult>;
  save(
    target: SelectObjectSaveTarget,
    makeImageDurable: (imageName: string) => Promise<void>
  ): Promise<SaveSelectObjectSessionResult>;
  reset(): CanvasOperationMutationResult;
  cancel(): void;
  isActive(): boolean;
  dispose(): void;
}

export interface FilterOperationSession {
  getSnapshot(): FilterOperationSessionState;
  subscribe(listener: () => void): () => void;
  updateDraft(draft: LayerFilterSettings): void;
  setAutoProcess(value: boolean): void;
  process(): Promise<CanvasOperationRunResult>;
  reset(settings: Record<string, unknown>): void;
  commit(target: FilterCommitTarget): Promise<'committed' | 'blocked' | 'stale'>;
  cancel(): void;
  dispose(): void;
}

export type SelectObjectSessionStatus =
  | 'ready'
  | 'scheduled'
  | 'preparing-source'
  | 'uploading'
  | 'processing-sam'
  | 'rendering-preview'
  | 'error';
export interface SelectObjectSessionPreview<T> {
  data: T;
  guard: LayerExportGuard;
  image: CanvasImageRef;
  inputHash: string;
  previewId: number;
  isolated: boolean;
  rect: Rect;
  sourceImageName: string;
  objects?: readonly SelectedObject[];
}
export interface SelectObjectSessionState<T> {
  input: SamInput;
  model: SamModel;
  invert: boolean;
  applyPolygonRefinement: boolean;
  autoProcess: boolean;
  isolatedPreview: boolean;
  separateObjects: boolean;
  status: SelectObjectSessionStatus;
  error: SamSessionError | null;
  /** A run asked for after a failed run is still in flight. */
  retrying: boolean;
  preview: SelectObjectSessionPreview<T> | null;
  sourceGuard: LayerExportGuard | null;
}
export type SelectObjectSessionProcessResult = CanvasOperationRunResult | 'deduped' | 'invalid';
export interface SelectObjectSession<T> {
  getSnapshot(): SelectObjectSessionState<T>;
  subscribe(listener: () => void): () => void;
  update(
    changes: Partial<
      Pick<
        SelectObjectSessionState<T>,
        'applyPolygonRefinement' | 'autoProcess' | 'input' | 'invert' | 'isolatedPreview' | 'model' | 'separateObjects'
      >
    > & { inputType?: SamInput['type'] }
  ): void;
  process(): Promise<SelectObjectSessionProcessResult>;
  reportError(error: SamSessionError | string): void;
  reset(): void;
  cancel(): void;
  dispose(): void;
}

export interface CanvasUtilityGraphResult {
  imageName: string;
  width: number;
  height: number;
  /** Raw results of the requested `resultNodeIds`, by node id. */
  results?: Readonly<Record<string, unknown>>;
}
export interface LayerFilterResult {
  imageName: string;
  width: number;
  height: number;
  origin: { x: number; y: number };
}

export interface CreateFilterSessionOptions {
  deps: {
    controller: CanvasOperationController;
    exportPixels(): Promise<ExportLayerPixelsResult>;
    runFilter(options: {
      filterType: string;
      input: { surface: RasterSurface; rect: Rect };
      settings: Record<string, unknown>;
      signal: AbortSignal;
    }): Promise<LayerFilterResult>;
    publishPreview(
      imageName: string,
      rect: Rect,
      guard: LayerExportGuard,
      filterType: string
    ): Promise<'shown' | 'missing' | 'stale'>;
    clearPreview(): void;
    isGuardCurrent(guard: LayerExportGuard): boolean;
    isDraftValid(draft: LayerFilterSettings): boolean;
    makeDurable(imageName: string): Promise<void>;
    commit(options: {
      draft: LayerFilterSettings;
      guard: LayerExportGuard;
      image: { imageName: string; width: number; height: number };
      origin: { x: number; y: number };
      rect: Rect;
      signal: AbortSignal;
      target: FilterCommitTarget;
    }): Promise<CommitRasterFilterResult>;
  };
  guard: LayerExportGuard;
  initialFilter: LayerFilterSettings | null;
  initialDraft?: LayerFilterSettings;
  layerName?: string;
  layerType: 'raster' | 'control';
}

export interface SelectObjectReadyResult {
  status: 'ready';
  image: CanvasImageRef;
  rect: Rect;
  guard: LayerExportGuard;
  objects?: readonly SelectedObject[];
}
export interface CreateSelectObjectSessionOptions<T> {
  deps: {
    captureGuard(): LayerExportGuard | null;
    controller: CanvasOperationController;
    exportSource(): Promise<ExportBakedLayerBlobResult>;
    uploadIntermediate(blob: Blob, signal?: AbortSignal): Promise<{ height: number; imageName: string; width: number }>;
    runGraph(options: {
      graph: BackendGraphContract;
      outputNodeId?: string;
      resultNodeIds?: readonly string[];
      signal?: AbortSignal;
    }): Promise<CanvasUtilityGraphResult>;
    decodePreview(result: SelectObjectReadyResult, signal: AbortSignal): Promise<T>;
    publishPreview(preview: SelectObjectSessionPreview<T>): undefined;
    cleanupPreview(): void;
    isGuardCurrent(guard: LayerExportGuard): boolean;
  };
  initialAutoProcess: boolean;
  operation: CanvasOperationSession;
}

export interface CanvasApplicationPort {
  createFilterCoordinator(deps: CanvasFilterCoordinatorDeps): CanvasFilterOperationCoordinator;
  createSelectObjectCoordinator(deps: CanvasSelectObjectCoordinatorDeps): CanvasSelectObjectOperationCoordinator;
  createOperationStores(): CanvasApplicationOperationStores;
  createOperationController(deps: {
    edits: CanvasEditGate;
    isGuardCurrent(guard: LayerExportGuard): boolean;
  }): CanvasOperationController;
  runGraph(options: {
    onStatus?: (status: UtilityGraphExecutionStatus) => void;
    prepend?: boolean;
    graph: BackendGraphContract;
    outputNodeId?: string;
    resultNodeIds?: readonly string[];
    signal?: AbortSignal;
  }): Promise<CanvasUtilityGraphResult>;
  uploadImage(
    blob: Blob,
    options?: { isIntermediate?: boolean; projectId?: string; signal?: AbortSignal }
  ): Promise<{ height: number; imageName: string; width: number }>;
  getSelectedModelBase(state: WorkbenchState, projectId: string): string | null;
}
