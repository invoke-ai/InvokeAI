import type { AccountScope } from '@platform/state/accountLifecycle';
import type { SocketHub } from '@platform/transport/socketHub';
import type { CanvasLayerRecallOutcome, CanvasLayerRecallRequest } from '@workbench/canvas-operations/api';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { createLogger } from '@platform/logging/logger';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { commitCanvasLayerRecall, getCanvasEngine, waitForCanvasEngine } from '@workbench/canvas-operations/api';
import { getProjectWidgetValues } from '@workbench/widgetState';

import type { PendingRecallEvent, RecallRevealContext, RecallRuntime } from './recallEventRuntime';

import { bringRecallWidgetToFront } from './recallEventRuntime';

export const CANVAS_RECALL_REQUESTED_EVENT = 'canvas_recall_requested';
export const CANVAS_RECALL_RESULT_EVENT = 'canvas_recall_result';

interface CanvasRecallEventPlacement {
  image_name: string;
  /** The image's native size. */
  width: number;
  height: number;
  x: number;
  y: number;
  name: string | null;
}

interface CanvasRecallEventRasterLayer extends CanvasRecallEventPlacement {
  scale_x: number;
  scale_y: number;
}

interface CanvasRecallEventRegionalGuidance extends CanvasRecallEventPlacement {
  positive_prompt: string | null;
  negative_prompt: string | null;
}

/** Wire payload of the backend's `canvas_recall_requested` socket event, sent to the one editor it targets. */
export interface CanvasRecallRequestedEvent {
  queue_id: string;
  user_id: string;
  request_id: string;
  timestamp: number | string;
  /** The project the request is for; null applies it to the active project. */
  project_id: string | null;
  layout_edit: boolean;
  /** `none` is Uncategorized. */
  board_id: string | null;
  mode: 'append' | 'replace';
  bbox: { x: number; y: number; width: number; height: number } | null;
  fit_viewport: boolean;
  /** Each list runs bottom to top. */
  raster_layers: CanvasRecallEventRasterLayer[];
  regional_guidance: CanvasRecallEventRegionalGuidance[];
  inpaint_masks: CanvasRecallEventPlacement[];
  /** Layers an append removes in the same undo step; absent means none. */
  remove_layer_ids?: string[];
}

export type CanvasRecallFailureReason =
  | 'project_mismatch'
  | 'no_active_project'
  | 'editing_locked'
  | 'account_changed'
  | 'invalid_payload'
  | 'stale_document'
  | 'layers_locked'
  | 'error';

/**
 * Why an applied request is not fully applied. Its layers are on the canvas either way: `bbox_refused` left the frame
 * as it was, `post_commit_error` failed a step after the canvas commit (board, viewport, reveal).
 */
export type CanvasRecallAppliedReason = 'bbox_refused' | 'post_commit_error';

/**
 * Wire payload of `canvas_recall_result`; exactly one answers each request. `failed` means nothing reached the canvas
 * (for `error`, nothing is known to have), so the backend may discard the request's images.
 */
export type CanvasRecallResult =
  | {
      request_id: string;
      status: 'applied';
      layers_added: number;
      /** The created layers' canvas ids, in request order; a later request can remove them by these. */
      layer_ids: string[];
      /** The distinct requested removals that were on the canvas. */
      layers_removed: number;
      reason: CanvasRecallAppliedReason | null;
    }
  | { request_id: string; status: 'failed'; reason: CanvasRecallFailureReason };

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isFiniteNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

const isPositiveNumber = (value: unknown): value is number => isFiniteNumber(value) && value > 0;

const isNullableString = (value: unknown): value is string | null => value === null || typeof value === 'string';

const isPlacement = (value: unknown): value is CanvasRecallEventPlacement =>
  isRecord(value) &&
  typeof value.image_name === 'string' &&
  value.image_name.length > 0 &&
  isPositiveNumber(value.width) &&
  isPositiveNumber(value.height) &&
  isFiniteNumber(value.x) &&
  isFiniteNumber(value.y) &&
  isNullableString(value.name);

const isRasterLayer = (value: unknown): value is CanvasRecallEventRasterLayer =>
  isRecord(value) && isPositiveNumber(value.scale_x) && isPositiveNumber(value.scale_y) && isPlacement(value);

const isRegionalGuidance = (value: unknown): value is CanvasRecallEventRegionalGuidance =>
  isRecord(value) &&
  isNullableString(value.positive_prompt) &&
  isNullableString(value.negative_prompt) &&
  isPlacement(value);

const isListOf = <T>(value: unknown, isItem: (item: unknown) => item is T): value is T[] =>
  Array.isArray(value) && value.every(isItem);

const isLayerId = (value: unknown): value is string => typeof value === 'string' && value.length > 0;

const isBbox = (value: unknown): value is NonNullable<CanvasRecallRequestedEvent['bbox']> =>
  isRecord(value) &&
  isFiniteNumber(value.x) &&
  isFiniteNumber(value.y) &&
  isPositiveNumber(value.width) &&
  isPositiveNumber(value.height);

export const isCanvasRecallRequestedEvent = (payload: unknown): payload is CanvasRecallRequestedEvent =>
  isRecord(payload) &&
  typeof payload.queue_id === 'string' &&
  typeof payload.user_id === 'string' &&
  typeof payload.request_id === 'string' &&
  (typeof payload.timestamp === 'string' || isFiniteNumber(payload.timestamp)) &&
  isNullableString(payload.project_id) &&
  typeof payload.layout_edit === 'boolean' &&
  isNullableString(payload.board_id) &&
  (payload.mode === 'append' || payload.mode === 'replace') &&
  (payload.bbox === null || isBbox(payload.bbox)) &&
  typeof payload.fit_viewport === 'boolean' &&
  isListOf(payload.raster_layers, isRasterLayer) &&
  isListOf(payload.regional_guidance, isRegionalGuidance) &&
  isListOf(payload.inpaint_masks, isPlacement) &&
  (payload.remove_layer_ids === undefined || isListOf(payload.remove_layer_ids, isLayerId));

const toLayerRequest = (event: CanvasRecallRequestedEvent): CanvasLayerRecallRequest => {
  const placement = (entry: CanvasRecallEventPlacement) => ({
    image: { height: entry.height, imageName: entry.image_name, width: entry.width },
    name: entry.name,
    x: entry.x,
    y: entry.y,
  });
  return {
    bbox: event.bbox,
    inpaintMasks: event.inpaint_masks.map(placement),
    mode: event.mode,
    raster: event.raster_layers.map((entry) => ({ ...placement(entry), scaleX: entry.scale_x, scaleY: entry.scale_y })),
    regionalGuidance: event.regional_guidance.map((entry) => ({
      ...placement(entry),
      negativePrompt: entry.negative_prompt,
      positivePrompt: entry.positive_prompt,
    })),
    removeLayerIds: event.mode === 'append' ? (event.remove_layer_ids ?? []) : [],
  };
};

const FAILURE_MESSAGES: Partial<Record<CanvasRecallFailureReason, string>> = {
  editing_locked: 'widgets.canvas.externalRecall.failedEditingLocked',
  error: 'widgets.canvas.externalRecall.failedError',
  invalid_payload: 'widgets.canvas.externalRecall.failedInvalid',
  layers_locked: 'widgets.canvas.externalRecall.failedLayersLocked',
  project_mismatch: 'widgets.canvas.externalRecall.failedProjectMismatch',
  stale_document: 'widgets.canvas.externalRecall.failedStale',
};

/** How long a request that opens the Edit layout waits for its Canvas to mount before committing without it. */
const DEFAULT_ENGINE_WAIT_MS = 2000;

type Failure = { failed: CanvasRecallFailureReason; message?: string };
type Applied = {
  layerIds: string[];
  removed: number;
  reason: CanvasRecallAppliedReason | null;
  replaced: boolean;
};

/**
 * Apply `canvas_recall_requested` events to their arrival-time project through the canvas's own commits, strictly in
 * arrival order, and answer each with exactly one `canvas_recall_result`: a request is never deferred or replayed
 * later, since the backend waits for this tab's answer. Buffered replay events run first.
 */
export const createCanvasRecallRequestRuntime = ({
  commands,
  engineWaitMs = DEFAULT_ENGINE_WAIT_MS,
  getSessionUserId = () => null,
  hub,
  queries,
  replay = [],
  reveal,
  t,
}: {
  commands: Pick<WorkbenchCommands, 'canvas' | 'gallery' | 'layout' | 'notifications' | 'queue' | 'widgets'>;
  engineWaitMs?: number;
  /** The signed-in user in multi-user mode, or `null` to accept every event. */
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'emit' | 'on'>;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot' | 'isActiveProject'>;
  replay?: readonly PendingRecallEvent[];
  reveal: RecallRevealContext;
  t: TFunction;
}): RecallRuntime => {
  let disposed = false;
  let chain: Promise<void> = Promise.resolve();
  /** Answers of requests not settled yet; disposal fails them at once, before the editor unregisters. */
  const unanswered = new Set<() => void>();

  const notifyFailure = (failure: Failure): void => {
    const messageKey = FAILURE_MESSAGES[failure.failed];
    if (messageKey) {
      commands.notifications.add({
        kind: 'error',
        message: failure.message ?? t(messageKey),
        title: t('widgets.canvas.externalRecall.failed'),
      });
    }
  };

  const fromOutcome = (outcome: CanvasLayerRecallOutcome): Applied | Failure => {
    switch (outcome.status) {
      case 'applied':
        return {
          layerIds: outcome.layerIds,
          reason: outcome.bboxRefused ? 'bbox_refused' : null,
          removed: outcome.layersRemoved,
          replaced: outcome.restorePointId !== null,
        };
      case 'editing-locked':
        return { failed: 'editing_locked' };
      case 'layers-locked':
        return { failed: 'layers_locked' };
      case 'gone':
        return { failed: 'stale_document' };
      case 'refused':
        return { failed: 'error', message: t('widgets.canvas.externalRecall.failedRefused') };
      case 'unsaved':
        return { failed: 'error', message: t('widgets.canvas.externalRecall.failedUnsaved') };
    }
  };

  const selectBoard = (projectId: string, boardId: string): void => {
    const project = queries.getProject(projectId);
    commands.gallery.selectBoard(boardId, projectId);
    // While following, the selected board already is where new results go.
    if (project && getProjectWidgetValues(project, 'gallery').followSelectedBoard !== true) {
      commands.gallery.updateSettings({ autoAddBoardId: boardId }, projectId);
    }
  };

  /** A step after the canvas commit; its failure is logged, and the request still counts as applied. */
  const runPostCommitStep = (projectId: string, owner: AccountScope, step: string, run: () => void): boolean => {
    try {
      run();
      return true;
    } catch (error) {
      createLogger({ area: 'canvas-recall', namespace: 'canvas', projectId }, { owner }).warn({
        context: { step },
        error,
        message: 'A canvas recall step after the canvas commit failed.',
      });
      return false;
    }
  };

  const apply = async (
    event: CanvasRecallRequestedEvent,
    projectId: string,
    owner: AccountScope,
    onCommitted: (applied: Applied) => void
  ): Promise<Applied | Failure> => {
    const isCurrent = (): Failure | null => {
      if (disposed) {
        return { failed: 'error' };
      }
      if (!isAccountScopeCurrent(owner)) {
        return { failed: 'account_changed' };
      }
      return queries.isActiveProject(projectId) ? null : { failed: 'stale_document' };
    };
    if (!queries.getProject(projectId)) {
      return { failed: 'no_active_project' };
    }
    if (event.project_id !== null && event.project_id !== projectId) {
      return { failed: 'project_mismatch' };
    }
    const fence = isCurrent();
    if (fence) {
      return fence;
    }

    if (event.layout_edit) {
      // Choosing the preset already in use reapplies its saved arrangement; an external request must not revert it.
      if (queries.getProject(projectId)?.layout.presetId !== 'edit') {
        await commands.layout.activatePreset('edit');
      }
      const afterLayout = isCurrent();
      if (afterLayout) {
        return afterLayout;
      }
      await waitForCanvasEngine(projectId, engineWaitMs);
      const afterMount = isCurrent();
      if (afterMount) {
        return afterMount;
      }
    }

    const request = toLayerRequest(event);
    const changesCanvas =
      request.mode === 'replace' ||
      request.bbox !== null ||
      request.raster.length +
        request.regionalGuidance.length +
        request.inpaintMasks.length +
        request.removeLayerIds.length >
        0;
    const result: Applied | Failure = changesCanvas
      ? fromOutcome(
          await commitCanvasLayerRecall({
            applyCanvasMutation: (id, mutation) => commands.canvas.apply(id, mutation),
            cancelQueueItem: (id, queueItemId) => commands.queue.cancel(id, queueItemId, null),
            getProject: queries.getProject,
            // A request answered at disposal must not change the canvas afterwards.
            isActiveProject: (id) => !disposed && queries.isActiveProject(id),
            labels: {
              bbox: t('widgets.canvas.externalRecall.bboxStep'),
              layers: t('widgets.canvas.externalRecall.layersStep'),
              restorePoint: t('widgets.canvas.externalRecall.beforeReplace'),
            },
            onCommitted: ({ layerIds, layersRemoved, restorePointId }) =>
              onCommitted({ layerIds, reason: null, removed: layersRemoved, replaced: restorePointId !== null }),
            projectId,
            request,
          })
        )
      : { layerIds: [], reason: null, removed: 0, replaced: false };
    if ('failed' in result) {
      return result;
    }
    onCommitted(result);

    const boardId = event.board_id;
    const steps = [
      boardId === null || runPostCommitStep(projectId, owner, 'board', () => selectBoard(projectId, boardId)),
      !event.fit_viewport ||
        runPostCommitStep(projectId, owner, 'fit-viewport', () => {
          const engine = getCanvasEngine(projectId);
          const viewportSize = engine?.viewport.getViewport().getViewportSize();
          // A canvas not laid out yet fits itself when first shown; fitting it at zero size would spend that fit.
          if (engine && viewportSize && viewportSize.width > 0 && viewportSize.height > 0) {
            engine.viewport.fitToView();
          }
        }),
      !changesCanvas ||
        runPostCommitStep(projectId, owner, 'reveal', () =>
          bringRecallWidgetToFront({ commands, owner, projectId, queries, reveal, typeId: 'canvas' })
        ),
    ];
    return steps.includes(false) && result.reason === null ? { ...result, reason: 'post_commit_error' } : result;
  };

  const enqueue = ({ payload, projectId }: PendingRecallEvent): void => {
    // Without an id there is nothing to answer, and nothing the backend still waits on.
    if (!isRecord(payload) || typeof payload.request_id !== 'string') {
      return;
    }
    const requestId = payload.request_id;
    let answered = false;
    const answer = (outcome: Applied | Failure): void => {
      if (answered) {
        return;
      }
      answered = true;
      hub.emit(
        CANVAS_RECALL_RESULT_EVENT,
        'failed' in outcome
          ? ({ reason: outcome.failed, request_id: requestId, status: 'failed' } satisfies CanvasRecallResult)
          : ({
              layer_ids: outcome.layerIds,
              layers_added: outcome.layerIds.length,
              layers_removed: outcome.removed,
              reason: outcome.reason,
              request_id: requestId,
              status: 'applied',
            } satisfies CanvasRecallResult)
      );
    };

    if (!isCanvasRecallRequestedEvent(payload)) {
      const failure: Failure = { failed: 'invalid_payload' };
      answer(failure);
      notifyFailure(failure);
      return;
    }
    const sessionUserId = getSessionUserId();
    if (sessionUserId !== null && payload.user_id !== sessionUserId) {
      answer({ failed: 'account_changed' });
      return;
    }

    const owner = captureAccountScope();
    // Once the canvas took the request it stays applied, whatever happens after.
    let committed: Applied | null = null;
    const abandon = (): void => answer(committed ?? { failed: 'error' });
    unanswered.add(abandon);
    chain = chain
      .then(() =>
        apply(payload, projectId, owner, (applied) => {
          committed = applied;
        })
      )
      .catch((error: unknown): Applied | Failure => {
        if (!committed) {
          return { failed: 'error' };
        }
        createLogger({ area: 'canvas-recall', namespace: 'canvas', projectId }, { owner }).warn({
          error,
          message: 'A canvas recall failed after its canvas commit.',
        });
        return { ...committed, reason: committed.reason ?? 'post_commit_error' };
      })
      .then((outcome) => {
        unanswered.delete(abandon);
        answer(outcome);
        if (disposed || !isAccountScopeCurrent(owner)) {
          return;
        }
        if ('failed' in outcome) {
          notifyFailure(outcome);
          return;
        }
        const added = outcome.layerIds.length;
        const changes = [
          added > 0 ? t('widgets.canvas.externalRecall.appliedLayers', { count: added }) : null,
          outcome.removed > 0 ? t('widgets.canvas.externalRecall.removedLayers', { count: outcome.removed }) : null,
        ].filter((part): part is string => part !== null);
        if (outcome.reason === 'bbox_refused') {
          // Notifications have no warning kind; the title tells it apart from a full success.
          commands.notifications.add({
            kind: 'info',
            message: [...changes, t('widgets.canvas.externalRecall.bboxRefused')].join(' '),
            title: t('widgets.canvas.externalRecall.bboxRefusedTitle'),
          });
          return;
        }
        commands.notifications.add({
          kind: 'success',
          message:
            changes.length > 0
              ? [...changes, outcome.replaced ? t('widgets.canvas.externalRecall.replacedMessage') : null]
                  .filter(Boolean)
                  .join(' ')
              : t('widgets.canvas.externalRecall.appliedNoLayers'),
          title: t('widgets.canvas.externalRecall.applied'),
        });
      })
      // A failed notification must not break the chain: later requests still need their answer.
      .catch(() => undefined);
  };

  for (const pending of replay) {
    enqueue(pending);
  }

  const detach = hub.on(CANVAS_RECALL_REQUESTED_EVENT, (payload: unknown) => {
    enqueue({ payload, projectId: queries.getSnapshot().activeProject.id });
  });

  return {
    dispose: () => {
      if (disposed) {
        return;
      }
      disposed = true;
      detach();
      for (const abandon of unanswered) {
        abandon();
      }
      unanswered.clear();
    },
  };
};
