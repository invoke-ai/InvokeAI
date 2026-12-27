/** Restore points for wholesale canvas losses; each acts on one project captured by its caller. */

import type {
  CanvasDocumentContractV3,
  CanvasProjectMutation,
  CanvasSnapshotKind,
  CanvasStateContractV3,
} from '@workbench/canvas-engine/api';
import type { WorkbenchQueueItem as QueueItem } from '@workbench/queueHistoryContracts';

import {
  getDefaultGenerateSettings,
  isArchitectureDescribed,
  isGenerateModelConfig,
  isModelIdentifierConfig,
} from '@features/generation/settings';
import { areJsonValuesStructurallyEqual } from '@platform/core/json';
import { createNewCanvasState } from '@workbench/canvasMigration';
import { isCancellableQueueItem } from '@workbench/canvasStagingView';

/** The project's canvas engine as restore points use it: the owner of document swaps and of the paint barrier. */
export interface RestorePointEngine {
  readonly document: {
    replaceDocument(document: CanvasDocumentContractV3): boolean;
    restoreSnapshot(snapshotId: string, keepCurrentAs?: { id: string; name: string; createdAt: string }): boolean;
  };
  readonly lifecycle: { flushPendingUploads(options?: { readonly waitForHeldPixels?: boolean }): Promise<void> };
}

export interface RestorePointPorts {
  /** Applies a mutation to the caller's project; false when it changed nothing (the project closed). */
  apply(mutation: CanvasProjectMutation): boolean;
  /** The project's live canvas engine; null once its canvas closed. */
  engine(): RestorePointEngine | null;
  /** Whether the canvas holds nothing to bring back: no layer but empty masks, no staged result. */
  isBlank(): boolean;
  /** Why a document swap must wait: an operation (`editing`) or a run or review (`canvas`); null when free. */
  lockReason(): 'editing' | 'canvas' | null;
  createId(): string;
  now(): string;
}

/** Keeps a restore point of the canvas as it is now, its staged results included. Null when the project is gone. */
export const saveRestorePoint = (ports: RestorePointPorts, kind: CanvasSnapshotKind, name: string): string | null => {
  const id = ports.createId();
  return ports.apply({ createdAt: ports.now(), id, includeStaging: true, kind, name, type: 'saveCanvasSnapshot' })
    ? id
    : null;
};

/** The canvas generations still queued or running for this canvas session; a Clear canvas would drop their results. */
export const getInFlightCanvasItems = (
  canvas: Pick<CanvasStateContractV3, 'documentRevision'>,
  queueItems: readonly QueueItem[]
): QueueItem[] =>
  queueItems.filter(
    (item) =>
      item.snapshot.destination === 'canvas' &&
      item.snapshot.canvas.documentRevision === canvas.documentRevision &&
      isCancellableQueueItem(item)
  );

/** Saves the strokes still uploading; false when they cannot be, so a swap now would lose them. */
const crossPaintBarrier = async (engine: RestorePointEngine): Promise<boolean> => {
  try {
    await engine.lifecycle.flushPendingUploads({ waitForHeldPixels: false });
    return true;
  } catch {
    return false;
  }
};

/** A cleared canvas's size: the selected model's default, as Generate's Reset size gives it; null without a model. */
export const getClearedCanvasSize = (
  generateValues: Record<string, unknown>,
  modelsByKey: ReadonlyMap<string, unknown>
): Pick<CanvasDocumentContractV3, 'height' | 'width'> | null => {
  const stored = generateValues.model;
  if (!isModelIdentifierConfig(stored)) {
    return null;
  }
  // The catalog's record carries defaults edited in the Model Manager; one missing from it stays chosen, as in Generate.
  const live = modelsByKey.get(stored.key);
  const model = isGenerateModelConfig(live) ? live : stored;
  if (!isGenerateModelConfig(model) || !isArchitectureDescribed(model)) {
    return null;
  }
  const { height, width } = getDefaultGenerateSettings(model);
  return { height, width };
};

export interface ClearCanvasRequest {
  readonly ports: RestorePointPorts;
  readonly name: string;
  /** The canvas now, the new one's size (its frame fills it) and queue items to stop, read after strokes save. */
  readonly readTarget: () => {
    readonly document: Pick<CanvasDocumentContractV3, 'bbox' | 'height' | 'width'>;
    readonly size: Pick<CanvasDocumentContractV3, 'height' | 'width'>;
    readonly stop: readonly string[];
  } | null;
  readonly cancelQueueItem: (queueItemId: string) => void;
}

export type ClearCanvasOutcome =
  /** `restorePointId` is null for a blank canvas the clear left its size and frame; `stopped` counts items stopped. */
  | { status: 'cleared'; restorePointId: string | null; stopped: number }
  /** The latest strokes could not be saved, so clearing would lose them; nothing changed. */
  | { status: 'unsaved' }
  /** The canvas did not take the new document; its restore point is withdrawn, nothing changed. */
  | { status: 'failed' }
  /** The project or its canvas closed before the canvas could be cleared. */
  | { status: 'gone' };

/** Whether a Clear canvas keeps a restore point: unless the canvas is blank and keeps its size and frame. */
export const clearKeepsRestorePoint = (
  isBlank: boolean,
  document: Pick<CanvasDocumentContractV3, 'bbox' | 'height' | 'width'>,
  size: Pick<CanvasDocumentContractV3, 'height' | 'width'>
): boolean => {
  const { bbox } = document;
  // The new canvas's frame fills it from the origin.
  const changesGeometry =
    document.width !== size.width ||
    document.height !== size.height ||
    bbox.x !== 0 ||
    bbox.y !== 0 ||
    bbox.width !== size.width ||
    bbox.height !== size.height;
  return !isBlank || changesGeometry;
};

/** Clears the canvas behind a restore point; a blank canvas keeping its size and frame has nothing to keep. */
export const clearCanvasWithRestorePoint = async (request: ClearCanvasRequest): Promise<ClearCanvasOutcome> => {
  const engine = request.ports.engine();
  if (!engine) {
    return { status: 'gone' };
  }
  if (!(await crossPaintBarrier(engine))) {
    return { status: 'unsaved' };
  }
  // Everything from here runs synchronously, so nothing can be enqueued or resized between this read and the swap.
  const target = request.readTarget();
  if (!target) {
    return { status: 'gone' };
  }
  const keeps = clearKeepsRestorePoint(request.ports.isBlank(), target.document, target.size);
  const restorePointId = keeps ? saveRestorePoint(request.ports, 'clear-canvas', request.name) : null;
  if (keeps && restorePointId === null) {
    return { status: 'gone' };
  }
  for (const queueItemId of target.stop) {
    request.cancelQueueItem(queueItemId);
  }
  const replaced = engine.document.replaceDocument(
    createNewCanvasState(target.size.width, target.size.height).document
  );
  if (!replaced) {
    if (restorePointId) {
      request.ports.apply({ snapshotId: restorePointId, type: 'deleteCanvasSnapshot' });
    }
    return { status: 'failed' };
  }
  return { restorePointId, status: 'cleared', stopped: target.stop.length };
};

export type RestoreOutcome =
  /** The kept canvas that undoes a canvas restore; null for Discard all or a blank replaced canvas. */
  | { status: 'restored'; undoPointId: string | null }
  | { status: 'locked'; reason: 'editing' | 'canvas' }
  | { status: 'unsaved' }
  /** The canvas was edited since the swap this restore undoes, strokes saved by the barrier included; nothing changed. */
  | { status: 'changed' }
  /** A Discard all point whose results are all staged already; it stays. */
  | { status: 'nothing' }
  | { status: 'gone' };

/** Restores a point; a canvas point waits for the canvas before and after the paint barrier. */
export const restoreFromPoint = async (
  ports: RestorePointPorts,
  point: { id: string; kind?: CanvasSnapshotKind },
  beforeName: string,
  isEditedSince: () => boolean = () => false
): Promise<RestoreOutcome> => {
  const restagesOnly = point.kind === 'discard-results';
  if (isEditedSince()) {
    return { status: 'changed' };
  }
  const lock = restagesOnly ? null : ports.lockReason();
  if (lock) {
    return { reason: lock, status: 'locked' };
  }
  const engine = ports.engine();
  if (!engine) {
    return { status: 'gone' };
  }
  if (restagesOnly) {
    return engine.document.restoreSnapshot(point.id)
      ? { status: 'restored', undoPointId: null }
      : { status: 'nothing' };
  }
  if (!(await crossPaintBarrier(engine))) {
    return { status: 'unsaved' };
  }
  // A run enqueued or a result staged while the strokes saved would be thrown away by the swap, which runs
  // synchronously from here on.
  const lockAfterBarrier = ports.lockReason();
  if (lockAfterBarrier) {
    return { reason: lockAfterBarrier, status: 'locked' };
  }
  if (isEditedSince()) {
    return { status: 'changed' };
  }
  if (ports.isBlank()) {
    if (!engine.document.restoreSnapshot(point.id)) {
      return { status: 'gone' };
    }
    // Used up as a kept canvas would be, with nothing worth keeping in its place.
    ports.apply({ snapshotId: point.id, type: 'deleteCanvasSnapshot' });
    return { status: 'restored', undoPointId: null };
  }
  const undoPointId = ports.createId();
  return engine.document.restoreSnapshot(point.id, { createdAt: ports.now(), id: undoPointId, name: beforeName })
    ? { status: 'restored', undoPointId }
    : { status: 'gone' };
};

/** The canvas a Clear canvas or a restore left, which its Undo must still find. */
export type CanvasEditFence = Pick<CanvasStateContractV3, 'document' | 'documentRevision'>;

/** Edited since `fence`; selection and bbox moves do not count, since an Undo replacing them loses no work. */
export const isCanvasEditedSince = (fence: CanvasEditFence, canvas: CanvasEditFence): boolean => {
  if (canvas.documentRevision !== fence.documentRevision) {
    return true;
  }
  const before = fence.document;
  const now = canvas.document;
  return (
    now !== before &&
    (now.width !== before.width ||
      now.height !== before.height ||
      !areJsonValuesStructurallyEqual(now.background, before.background) ||
      !areJsonValuesStructurallyEqual(now.stacks, before.stacks))
  );
};
