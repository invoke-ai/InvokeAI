/** Restore points for wholesale canvas losses, and the Undo a swap offers through one; each acts on one project captured by its caller. */

import type {
  CanvasDocumentContractV3,
  CanvasProjectMutation,
  CanvasSnapshotKind,
  CanvasStateContractV3,
} from '@workbench/canvas-engine/api';
import type { Project } from '@workbench/projectContracts';
import type { LiveCanvasEngines } from '@workbench/projects/projectAssets';
import type { WorkbenchQueueItem as QueueItem } from '@workbench/queueHistoryContracts';
import type { Notify } from '@workbench/useNotify';
import type { TFunction } from 'i18next';

import { createItemId } from '@platform/browser/randomUuid';
import { areJsonValuesStructurallyEqual } from '@platform/core/json';
import { createProjectDocumentEngine, getCanvasEngine, isBlankCanvasDocument } from '@workbench/canvas-operations/api';
import { createNewCanvasState } from '@workbench/canvasMigration';
import { hasPendingCanvasResults, isCancellableQueueItem } from '@workbench/canvasStagingView';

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

export interface ClearCanvasRequest {
  readonly ports: RestorePointPorts;
  readonly name: string;
  /** The size source and queue items to stop, read after strokes save; null when the project closed. */
  readonly readTarget: () => {
    readonly document: Pick<CanvasDocumentContractV3, 'height' | 'width'>;
    readonly stop: readonly string[];
  } | null;
  readonly cancelQueueItem: (queueItemId: string) => void;
  /** The document that replaces the canvas, built from the blank one; the blank canvas itself when absent. */
  readonly compose?: (blank: CanvasDocumentContractV3) => CanvasDocumentContractV3;
}

export type ClearCanvasOutcome =
  /** `restorePointId` is null for a blank canvas, which had nothing to keep; `stopped` counts the items stopped. */
  | { status: 'cleared'; restorePointId: string | null; stopped: number }
  /** The latest strokes could not be saved, so clearing would lose them; nothing changed. */
  | { status: 'unsaved' }
  /** The canvas did not take the new document; its restore point is withdrawn, nothing changed. */
  | { status: 'failed' }
  /** The project or its canvas closed before the canvas could be cleared. */
  | { status: 'gone' };

/** Clears the canvas behind a restore point; a blank canvas has nothing to keep. */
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
  const isBlank = request.ports.isBlank();
  const restorePointId = isBlank ? null : saveRestorePoint(request.ports, 'clear-canvas', request.name);
  if (!isBlank && restorePointId === null) {
    return { status: 'gone' };
  }
  for (const queueItemId of target.stop) {
    request.cancelQueueItem(queueItemId);
  }
  const blank = createNewCanvasState(target.document.width, target.document.height).document;
  const replaced = engine.document.replaceDocument(request.compose ? request.compose(blank) : blank);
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

/** One project's canvas swaps: a newer swap's Undo withdraws an older one's, which would restore past it. */
const restoreUndoKey = (projectId: string): string => `canvas-restore:${projectId}`;

/** Edited since the swap that offered an Undo, read when it runs, since painting does not withdraw it. */
export const readEditedSince = (
  getProject: (projectId: string) => Project | null,
  projectId: string
): (() => boolean) => {
  const canvas = getProject(projectId)?.canvas;
  // Only the document: the closure may wait a whole session, and the rest of the canvas state is not compared.
  const fence = canvas && { document: canvas.document, documentRevision: canvas.documentRevision };
  return () => {
    const current = getProject(projectId)?.canvas;
    return !!fence && !!current && isCanvasEditedSince(fence, current);
  };
};

/**
 * One project's restore-point ports. The engine is looked up when an action runs: an Undo may come after the canvas
 * that offered it closed. Only `owner`'s engine counts; with `withoutCanvas`, a closed canvas swaps through the
 * project's document instead of being gone.
 */
export const createRestorePointPorts = ({
  applyCanvasMutation,
  getProject,
  owner,
  projectId,
  withoutCanvas = false,
}: {
  applyCanvasMutation: (projectId: string, mutation: CanvasProjectMutation) => boolean;
  getProject: (projectId: string) => Project | null;
  owner: LiveCanvasEngines;
  projectId: string;
  withoutCanvas?: boolean;
}): RestorePointPorts => {
  const apply = (mutation: CanvasProjectMutation): boolean => applyCanvasMutation(projectId, mutation);
  return {
    apply,
    createId: () => createItemId('restore-point'),
    engine: () =>
      getCanvasEngine(projectId, owner) ??
      (withoutCanvas && getProject(projectId) ? createProjectDocumentEngine(apply) : null),
    isBlank: () => {
      const project = getProject(projectId);
      return (
        !!project &&
        project.canvas.stagingArea.pendingImages.length === 0 &&
        isBlankCanvasDocument(project.canvas.document)
      );
    },
    lockReason: () => {
      const project = getProject(projectId);
      if (getCanvasEngine(projectId, owner)?.interaction.get('documentEditingLocked')) {
        return 'editing';
      }
      return project && hasPendingCanvasResults(project.canvas, project.queue.items) ? 'canvas' : null;
    },
    now: () => new Date().toISOString(),
  };
};

/** Says why a restore changed nothing; nothing when it did. */
export const explainRestore = (outcome: RestoreOutcome, notify: Notify, t: TFunction): void => {
  switch (outcome.status) {
    case 'restored':
      return;
    case 'locked':
      notify.info(
        t('widgets.canvas.restorePoints.notRestored'),
        outcome.reason === 'editing'
          ? t('widgets.canvas.controls.operationRunning')
          : t('widgets.canvas.restorePoints.lockedByGeneration')
      );
      return;
    case 'unsaved':
      notify.error(t('widgets.canvas.restorePoints.notRestored'), t('widgets.canvas.restorePoints.unsavedMessage'));
      return;
    case 'nothing':
      notify.info(t('widgets.canvas.restorePoints.alreadyStaged'));
      return;
    case 'changed':
      notify.info(t('widgets.canvas.restorePoints.notRestored'), t('widgets.canvas.restorePoints.changedSinceMessage'));
      return;
    case 'gone':
      notify.error(t('widgets.canvas.restorePoints.unavailable'), t('widgets.canvas.restorePoints.unavailableMessage'));
  }
};

/** Undoes a swap like the History pane, unless the canvas was edited since. */
const undoWithPoint = async (
  ports: RestorePointPorts,
  pointId: string,
  pointName: string,
  isEditedSince: () => boolean,
  notify: Notify,
  t: TFunction
): Promise<void> => {
  const outcome = await restoreFromPoint(
    ports,
    { id: pointId, kind: 'clear-canvas' },
    t('widgets.canvas.restorePoints.beforeRestore', { name: pointName }),
    isEditedSince
  );
  explainRestore(outcome, notify, t);
  if (outcome.status === 'restored' && outcome.undoPointId) {
    notify.success(
      t('widgets.canvas.restorePoints.restored', { name: pointName }),
      t('widgets.canvas.restorePoints.keptReplaced')
    );
  }
};

/**
 * Reports a canvas swap with an Undo that restores `pointId` (named `pointName`), only while the canvas is as
 * `isEditedSince` was fenced: capture that right after the swap.
 */
export const offerRestorePointUndo = ({
  isEditedSince,
  message,
  notify,
  pointId,
  pointName,
  ports,
  projectId,
  t,
  title,
}: {
  isEditedSince: () => boolean;
  message?: string;
  notify: Notify;
  pointId: string;
  pointName: string;
  ports: RestorePointPorts;
  projectId: string;
  t: TFunction;
  title: string;
}): void =>
  notify.undoable(title, {
    message,
    onUndo: () => void undoWithPoint(ports, pointId, pointName, isEditedSince, notify, t),
    projectId,
    supersedes: restoreUndoKey(projectId),
  });
