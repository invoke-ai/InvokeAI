/** The Undo a canvas swap offers through its restore point; every Undo captures its project id. */

import type { CanvasProjectMutation } from '@workbench/canvas-engine/api';
import type { Project } from '@workbench/projectContracts';
import type { LiveCanvasEngines } from '@workbench/projects/projectAssets';
import type { Notify } from '@workbench/useNotify';
import type { TFunction } from 'i18next';

import { createItemId } from '@platform/browser/randomUuid';
import { createProjectDocumentEngine, getCanvasEngine, isBlankCanvasDocument } from '@workbench/canvas-operations/api';
import { hasPendingCanvasResults } from '@workbench/canvasStagingView';

import {
  isCanvasEditedSince,
  restoreFromPoint,
  type RestoreOutcome,
  type RestorePointPorts,
} from './canvasRestorePoints';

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
