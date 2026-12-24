import type { AccountScope } from '@platform/state/accountLifecycle';
import type { SocketHub } from '@platform/transport/socketHub';
import type {
  CanvasLayerRecallOutcome,
  CanvasLayerRecallRequest,
  CanvasRecallControlDetectionDeps,
  CanvasRecallControlLayerInput,
  CanvasRecallControlRefusal,
} from '@workbench/canvas-operations/api';
import type { LiveCanvasEngines } from '@workbench/projects/projectAssets';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { getGalleryAutoAddBoardId } from '@features/gallery/contracts';
import { canAddToCachedGalleryBoard, ensureGalleryBoardDestination } from '@features/gallery/queries';
import { createLogger } from '@platform/logging/logger';
import { queryClient } from '@platform/query/client';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import {
  commitCanvasLayerRecall,
  getCanvasEngine,
  loadCanvasRecallControlLayers,
  waitForCanvasEngine,
} from '@workbench/canvas-operations/api';
import { createNotify } from '@workbench/useNotify';
import {
  createRestorePointPorts,
  offerRestorePointUndo,
  readEditedSince,
} from '@workbench/widgets/canvas/canvasRestorePoints';
import { getProjectWidgetValues, getResolvedProjectWidgetValues } from '@workbench/widgetState';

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
  /** `#rrggbb`; null or absent takes the next mask color. */
  fill_color?: string | null;
}

interface CanvasRecallEventControlLayer extends CanvasRecallEventRasterLayer {
  model_key: string;
  /** Null takes the default of the kind the model resolves to. */
  weight: number | null;
  begin_step_percent: number | null;
  end_step_percent: number | null;
  /** `{ type, ...settings }`; null uses the image as the control map. */
  filter: Record<string, unknown> | null;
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
  /** Absent means none. */
  control_layers?: CanvasRecallEventControlLayer[];
  /** Layers an append removes in the same undo step; absent means none. */
  remove_layer_ids?: string[];
  /** Changes an append makes to layers already on the canvas, in the same undo step; absent means none. */
  update_layers?: CanvasRecallEventLayerUpdate[];
}

/** Null fields stay as they are; an empty prompt clears it. */
interface CanvasRecallEventLayerUpdate {
  id: string;
  is_hidden: boolean | null;
  is_enabled: boolean | null;
  positive_prompt: string | null;
  negative_prompt: string | null;
  fill_color: string | null;
}

export type CanvasRecallFailureReason =
  | 'project_mismatch'
  | 'no_active_project'
  | 'editing_locked'
  | 'account_changed'
  | 'invalid_payload'
  | 'stale_document'
  | 'layers_locked'
  | 'layer_type_mismatch'
  | 'editor_busy'
  | 'canvas_unavailable'
  | CanvasRecallControlRefusal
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
      /** The requested updates whose layer was on the canvas and now holds the requested values. */
      layers_updated: number;
      /** The requested updates' ids that were not on the canvas, in request order. */
      layers_missing: string[];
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

const isFillColor = (value: unknown): value is string | null | undefined =>
  value === undefined || value === null || (typeof value === 'string' && /^#[0-9a-f]{6}$/i.test(value));

const isRegionalGuidance = (value: unknown): value is CanvasRecallEventRegionalGuidance =>
  isRecord(value) &&
  isNullableString(value.positive_prompt) &&
  isNullableString(value.negative_prompt) &&
  isFillColor(value.fill_color) &&
  isPlacement(value);

const isListOf = <T>(value: unknown, isItem: (item: unknown) => item is T): value is T[] =>
  Array.isArray(value) && value.every(isItem);

const isNullableFinite = (value: unknown): value is number | null => value === null || isFiniteNumber(value);

const isControlLayer = (value: unknown): value is CanvasRecallEventControlLayer =>
  isRecord(value) &&
  typeof value.model_key === 'string' &&
  value.model_key.length > 0 &&
  isNullableFinite(value.weight) &&
  isNullableFinite(value.begin_step_percent) &&
  isNullableFinite(value.end_step_percent) &&
  (value.filter === null ||
    (isRecord(value.filter) && typeof value.filter.type === 'string' && value.filter.type.length > 0)) &&
  isRasterLayer(value);

const isLayerId = (value: unknown): value is string => typeof value === 'string' && value.length > 0;

const isNullableBoolean = (value: unknown): value is boolean | null => value === null || typeof value === 'boolean';

const isLayerUpdate = (value: unknown): value is CanvasRecallEventLayerUpdate =>
  isRecord(value) &&
  isLayerId(value.id) &&
  isNullableBoolean(value.is_hidden) &&
  isNullableBoolean(value.is_enabled) &&
  isNullableString(value.positive_prompt) &&
  isNullableString(value.negative_prompt) &&
  isFillColor(value.fill_color) &&
  value.fill_color !== undefined;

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
  (payload.control_layers === undefined || isListOf(payload.control_layers, isControlLayer)) &&
  (payload.remove_layer_ids === undefined || isListOf(payload.remove_layer_ids, isLayerId)) &&
  (payload.update_layers === undefined || isListOf(payload.update_layers, isLayerUpdate));

const placementOf = (entry: CanvasRecallEventPlacement) => ({
  image: { height: entry.height, imageName: entry.image_name, width: entry.width },
  name: entry.name,
  x: entry.x,
  y: entry.y,
});

const toControlInputs = (event: CanvasRecallRequestedEvent): CanvasRecallControlLayerInput[] =>
  (event.control_layers ?? []).map((entry) => ({
    ...placementOf(entry),
    beginStepPercent: entry.begin_step_percent,
    endStepPercent: entry.end_step_percent,
    filter: entry.filter,
    modelKey: entry.model_key,
    scaleX: entry.scale_x,
    scaleY: entry.scale_y,
    weight: entry.weight,
  }));

const toLayerRequest = (
  event: CanvasRecallRequestedEvent,
  control: CanvasLayerRecallRequest['control']
): CanvasLayerRecallRequest => ({
  bbox: event.bbox,
  control,
  inpaintMasks: event.inpaint_masks.map(placementOf),
  mode: event.mode,
  raster: event.raster_layers.map((entry) => ({ ...placementOf(entry), scaleX: entry.scale_x, scaleY: entry.scale_y })),
  regionalGuidance: event.regional_guidance.map((entry) => ({
    ...placementOf(entry),
    fillColor: entry.fill_color?.toLowerCase() ?? null,
    negativePrompt: entry.negative_prompt,
    positivePrompt: entry.positive_prompt,
  })),
  removeLayerIds: event.mode === 'append' ? (event.remove_layer_ids ?? []) : [],
  updateLayers: (event.update_layers ?? []).map((update) => ({
    fillColor: update.fill_color?.toLowerCase() ?? null,
    id: update.id,
    isEnabled: update.is_enabled,
    isHidden: update.is_hidden,
    negativePrompt: update.negative_prompt,
    positivePrompt: update.positive_prompt,
  })),
});

const FAILURE_MESSAGES: Partial<Record<CanvasRecallFailureReason, string>> = {
  canvas_unavailable: 'widgets.canvas.externalRecall.failedCanvasUnavailable',
  control_model_unsuitable: 'widgets.canvas.externalRecall.failedControlModel',
  editing_locked: 'widgets.canvas.externalRecall.failedEditingLocked',
  editor_busy: 'widgets.canvas.externalRecall.failedBusy',
  error: 'widgets.canvas.externalRecall.failedError',
  filter_failed: 'widgets.canvas.externalRecall.failedFilterRun',
  invalid_control_settings: 'widgets.canvas.externalRecall.failedControlSettings',
  invalid_filter: 'widgets.canvas.externalRecall.failedFilter',
  invalid_payload: 'widgets.canvas.externalRecall.failedInvalid',
  layer_type_mismatch: 'widgets.canvas.externalRecall.failedLayerTypeMismatch',
  layers_locked: 'widgets.canvas.externalRecall.failedLayersLocked',
  project_mismatch: 'widgets.canvas.externalRecall.failedProjectMismatch',
  stale_document: 'widgets.canvas.externalRecall.failedStale',
};

/** How long a request that opens the Edit layout waits for its Canvas to mount; an append refuses without it. */
const DEFAULT_ENGINE_WAIT_MS = 2000;

type Failure = { failed: CanvasRecallFailureReason; message?: string };
type Applied = {
  layerIds: string[];
  removed: number;
  updated: number;
  missing: string[];
  reason: CanvasRecallAppliedReason | null;
  /** A replace's restore point and the canvas as the replace left it; null when nothing was replaced. */
  restoreUndo: { isEditedSince: () => boolean; pointId: string } | null;
};

/**
 * Apply `canvas_recall_requested` events to their arrival-time project through the canvas's own commits, strictly in
 * arrival order, and answer each with exactly one `canvas_recall_result`: a request is never deferred or replayed
 * later, since the backend waits for this tab's answer. Buffered replay events run first.
 */
export const createCanvasRecallRequestRuntime = ({
  commands,
  controlDetection,
  engineWaitMs = DEFAULT_ENGINE_WAIT_MS,
  getSessionUserId = () => null,
  hub,
  liveEngines,
  maxOutstanding,
  queries,
  replay = [],
  reveal,
  t,
}: {
  commands: Pick<WorkbenchCommands, 'canvas' | 'gallery' | 'layout' | 'notifications' | 'queue' | 'widgets'>;
  /** How requested control filters run and their maps are adopted; the backend's utility graphs by default. */
  controlDetection?: CanvasRecallControlDetectionDeps;
  engineWaitMs?: number;
  /** The signed-in user in multi-user mode, or `null` to accept every event. */
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'emit' | 'on'>;
  /** This Workbench: only its own engine for the project takes the request, with its undo history. */
  liveEngines: LiveCanvasEngines;
  /** Accepted requests not answered yet, replay included; any more fail at once with `editor_busy`. */
  maxOutstanding: number;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot' | 'isActiveProject'>;
  replay?: readonly PendingRecallEvent[];
  reveal: RecallRevealContext;
  t: TFunction;
}): RecallRuntime => {
  let disposed = false;
  /** Aborts control filters still running at disposal, whose requests were already answered. */
  const disposal = new AbortController();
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

  /** Fences the canvas right after a replace, so its Undo refuses once anything edited it since. */
  const fenceRestorePoint = (projectId: string, pointId: string | null): Applied['restoreUndo'] =>
    pointId === null ? null : { isEditedSince: readEditedSince(queries.getProject, projectId), pointId };

  const fromOutcome = (projectId: string, outcome: CanvasLayerRecallOutcome): Applied | Failure => {
    switch (outcome.status) {
      case 'applied':
        return {
          layerIds: outcome.layerIds,
          missing: outcome.layersMissing,
          reason: outcome.bboxRefused ? 'bbox_refused' : null,
          removed: outcome.layersRemoved,
          updated: outcome.layersUpdated,
          restoreUndo: fenceRestorePoint(projectId, outcome.restorePointId),
        };
      case 'editing-locked':
        return { failed: 'editing_locked' };
      case 'layers-locked':
        return { failed: 'layers_locked' };
      case 'layer-type-mismatch':
        return { failed: 'layer_type_mismatch' };
      case 'canvas-unavailable':
        return { failed: 'canvas_unavailable' };
      case 'gone':
        return { failed: 'stale_document' };
      case 'refused':
        return { failed: 'error', message: t('widgets.canvas.externalRecall.failedRefused') };
      case 'unsaved':
        return { failed: 'error', message: t('widgets.canvas.externalRecall.failedUnsaved') };
    }
  };

  const selectBoard = async (projectId: string, boardId: string, owner: AccountScope): Promise<void> => {
    const project = queries.getProject(projectId);
    commands.gallery.selectBoard(boardId, projectId);
    // While following, the selected board already is where new results go.
    if (project && getProjectWidgetValues(project, 'gallery').followSelectedBoard !== true) {
      commands.gallery.updateSettings({ autoAddBoardId: boardId }, projectId);
    }
    if (boardId === 'none') {
      return;
    }
    // The server knows the board, but runs take their board from listings that may predate it: unlisted means inbox.
    const isDestination = await ensureGalleryBoardDestination(boardId, queryClient, owner);
    const current = queries.getProject(projectId);
    const destination =
      current &&
      getGalleryAutoAddBoardId(
        getResolvedProjectWidgetValues(current, 'gallery', queries.getSnapshot().scopedDefaults),
        (id) => canAddToCachedGalleryBoard(id, queryClient)
      );
    if (!isDestination || destination !== boardId) {
      throw new Error('New results would not go to the recalled board.');
    }
  };

  /** A step after the canvas commit; its failure is logged, and the request still counts as applied. */
  const runPostCommitStep = async (
    projectId: string,
    owner: AccountScope,
    step: string,
    run: () => void | Promise<void>
  ): Promise<boolean> => {
    try {
      await run();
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

    // Control layers resolve and filter first: a refusal leaves the layout as well as the canvas untouched.
    const controlInputs = toControlInputs(event);
    let control: CanvasLayerRecallRequest['control'] = [];
    if (controlInputs.length > 0) {
      const { prepareCanvasRecallControlLayers } = await loadCanvasRecallControlLayers();
      const prepared = await prepareCanvasRecallControlLayers({
        deps: controlDetection,
        entries: controlInputs,
        getProject: () => queries.getProject(projectId),
        owner,
        signal: AbortSignal.any([owner.signal, disposal.signal]),
        typeLabel: (type) => t(`widgets.layers.control.types.${type}`),
      }).catch((error: unknown) => {
        // An abort is the account or this runtime ending, which the fence names.
        const fenced = isCurrent();
        if (fenced) {
          return fenced;
        }
        throw error;
      });
      if ('failed' in prepared) {
        return prepared;
      }
      // Filters take a while: the request still has to be for this account and its active project.
      const afterPrepare = isCurrent();
      if (afterPrepare) {
        return afterPrepare;
      }
      if (prepared.status === 'refused') {
        return { failed: prepared.reason };
      }
      control = prepared.layers;
    }

    if (event.layout_edit) {
      // A dropped activation (another preset chosen, or the project switched meanwhile) must not authorize the edit.
      const layoutDropped = (): Failure => ({
        failed: 'stale_document',
        message: t('widgets.canvas.externalRecall.failedLayoutChanged'),
      });
      // Choosing the preset already in use reapplies its saved arrangement; an external request must not revert it.
      if (queries.getProject(projectId)?.layout.presetId !== 'edit') {
        const activated = await commands.layout.activatePreset('edit');
        const afterLayout = isCurrent() ?? (activated === 'edit' ? null : layoutDropped());
        if (afterLayout) {
          return afterLayout;
        }
      }
      await waitForCanvasEngine(projectId, engineWaitMs, liveEngines);
      const afterMount =
        isCurrent() ?? (queries.getProject(projectId)?.layout.presetId === 'edit' ? null : layoutDropped());
      if (afterMount) {
        return afterMount;
      }
    }

    const request = toLayerRequest(event, control);
    const changesCanvas =
      request.mode === 'replace' ||
      request.bbox !== null ||
      request.raster.length +
        request.regionalGuidance.length +
        request.inpaintMasks.length +
        request.control.length +
        request.removeLayerIds.length +
        request.updateLayers.length >
        0;
    const result: Applied | Failure = changesCanvas
      ? fromOutcome(
          projectId,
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
            onCommitted: ({ layerIds, layersMissing, layersRemoved, layersUpdated, restorePointId }) =>
              onCommitted({
                layerIds,
                missing: layersMissing,
                reason: null,
                removed: layersRemoved,
                restoreUndo: fenceRestorePoint(projectId, restorePointId),
                updated: layersUpdated,
              }),
            owner: liveEngines,
            projectId,
            request,
          })
        )
      : { layerIds: [], missing: [], reason: null, removed: 0, restoreUndo: null, updated: 0 };
    if ('failed' in result) {
      return result;
    }
    onCommitted(result);

    // Filtered maps become canvas assets only now: a request refused before its commit leaves them collectible.
    const adopted =
      request.control.length === 0 ||
      (await runPostCommitStep(projectId, owner, 'control-maps', async () =>
        (await loadCanvasRecallControlLayers()).adoptCanvasRecallControlMaps({
          deps: controlDetection,
          document: queries.getProject(projectId)?.canvas.document ?? null,
          layers: request.control,
          owner,
        })
      ));
    const boardId = event.board_id;
    const steps = [
      adopted,
      boardId === null ||
        (await runPostCommitStep(projectId, owner, 'board', () => selectBoard(projectId, boardId, owner))),
      !event.fit_viewport ||
        (await runPostCommitStep(projectId, owner, 'fit-viewport', () => {
          const engine = getCanvasEngine(projectId, liveEngines);
          const viewportSize = engine?.viewport.getViewport().getViewportSize();
          // A canvas not laid out yet fits itself when first shown; fitting it at zero size would spend that fit.
          if (engine && viewportSize && viewportSize.width > 0 && viewportSize.height > 0) {
            engine.viewport.fitToView();
          }
        })),
      !changesCanvas ||
        (await runPostCommitStep(projectId, owner, 'reveal', () =>
          bringRecallWidgetToFront({ commands, owner, projectId, queries, reveal, typeId: 'canvas' })
        )),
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
              layers_missing: outcome.missing,
              layers_removed: outcome.removed,
              layers_updated: outcome.updated,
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
    // A server timeout frees the backend's reservation but not the work queued here, so the editor bounds its own.
    if (unanswered.size >= maxOutstanding) {
      const failure: Failure = { failed: 'editor_busy' };
      answer(failure);
      notifyFailure(failure);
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
          outcome.updated > 0 ? t('widgets.canvas.externalRecall.updatedLayers', { count: outcome.updated }) : null,
        ].filter((part): part is string => part !== null);
        const bboxRefused = outcome.reason === 'bbox_refused';
        const message = [
          ...(changes.length > 0 || outcome.restoreUndo || bboxRefused
            ? changes
            : [t('widgets.canvas.externalRecall.appliedNoLayers')]),
          outcome.restoreUndo ? t('widgets.canvas.externalRecall.replacedMessage') : null,
          bboxRefused ? t('widgets.canvas.externalRecall.bboxRefused') : null,
        ]
          .filter(Boolean)
          .join(' ');
        // Notifications have no warning kind; the title tells a refused bbox apart from a full success.
        const title = bboxRefused
          ? t('widgets.canvas.externalRecall.bboxRefusedTitle')
          : t('widgets.canvas.externalRecall.applied');
        if (outcome.restoreUndo) {
          // Like Clear: the replaced canvas comes back from its restore point while nothing edited it since.
          offerRestorePointUndo({
            isEditedSince: outcome.restoreUndo.isEditedSince,
            message,
            notify: createNotify(commands),
            pointId: outcome.restoreUndo.pointId,
            pointName: t('widgets.canvas.externalRecall.beforeReplace'),
            ports: createRestorePointPorts({
              applyCanvasMutation: (id, mutation) => commands.canvas.apply(id, mutation),
              getProject: queries.getProject,
              owner: liveEngines,
              projectId,
              withoutCanvas: true,
            }),
            projectId,
            t,
            title,
          });
          return;
        }
        commands.notifications.add({ kind: bboxRefused ? 'info' : 'success', message, title });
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
      disposal.abort();
      detach();
      for (const abandon of unanswered) {
        abandon();
      }
      unanswered.clear();
    },
  };
};
