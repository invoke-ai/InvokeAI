import type { ModelConfig } from '@features/models';
import type { AccountScope } from '@platform/state/accountLifecycle';
import type { SocketHub } from '@platform/transport/socketHub';
import type { InvocationSkipReason } from '@workbench/activeInvocationSubmission';
import type { WidgetRegion } from '@workbench/layoutContracts';
import type { WorkbenchQueueItem } from '@workbench/queueHistoryContracts';
import type { RegisteredWidget, WidgetTypeId } from '@workbench/widgetContracts';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { ensureModelsLoaded, getModelsSnapshot } from '@features/models';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { submitActiveInvocation } from '@workbench/activeInvocationSubmission';
import { openWidgetPlacement, revealPlacedWidget } from '@workbench/widgetPlacementCommands';
import { describeCanvasInvocationFailure } from '@workbench/widgets/canvas/invoke/canvasInvocationFailure';

export interface RecallRuntime {
  dispose(): void;
}

/** A raw socket payload with the project that was active when it arrived. */
export interface PendingRecallEvent {
  payload: unknown;
  projectId: string;
  /** `performance.now()` when the event arrived, for `INVOKE_DEADLINE_MS`; immune to wall-clock changes. */
  receivedAt: number;
}

/**
 * Why a tab did not queue a generation a recall asked for (`invoke_failed`); the backend words each for the caller.
 * Reported before submission, or by `reportInvokeEnqueue` once a queue item exists.
 */
export type InvokeFailureReason =
  | InvocationSkipReason
  | 'account_changed'
  | 'cancelled'
  | 'enqueue_failed'
  | 'expired'
  | 'failed'
  | 'no_tab'
  | 'not_applied'
  | 'not_submitted'
  | 'project_changed';

/** A requested setting the tab could not apply as asked: why it refused (`not_applied`), or what it adjusted. */
export interface InvokeSkip {
  field: string;
  reason: string;
}

/** Context `apply` gets for each event. */
export interface RecallApplyContext {
  /** Tells the backend this event's requested generation was not queued; only the event's first report is sent. */
  failInvoke: (reason: InvokeFailureReason, skipped?: readonly InvokeSkip[]) => void;
  models: ModelConfig[];
  owner: AccountScope;
  projectId: string;
  receivedAt: number;
  /**
   * Tells the backend the queue item ids its requested generation was queued as and what was adjusted on the way. The
   * backend checks the queue, and reads the settings used from the queued graphs.
   */
  reportQueued: (itemIds: readonly number[], adjusted: readonly InvokeSkip[]) => void;
}

/**
 * How long after receiving a requested generation the tab may still queue it; past it, it reports `expired`. Under the
 * backend's 30 s wait, so a request it stopped waiting for does not start later (`TAB_DEADLINE_S` in its MCP tools).
 */
export const INVOKE_DEADLINE_MS = 25_000;

/** The `invoke_id` of a recall event that asks for a generation, if it does. */
const invokeIdOf = (payload: unknown): string | null => {
  const invokeId = (payload as { invoke_id?: unknown } | null)?.invoke_id;
  return typeof invokeId === 'string' && invokeId ? invokeId : null;
};

const toErrorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/**
 * Apply one kind of external recall event to its arrival-time project, strictly in arrival order so a later event
 * observes an earlier one's changes (an append after a replace). Buffered replay events run first. Each event waits for
 * the model catalog and is dropped when it belongs to another user or outlives the account it arrived under.
 */
export const createRecallEventRuntime = <Event extends { user_id: string }>({
  apply,
  area,
  commands,
  eventName,
  getSessionUserId = () => null,
  hub,
  isEvent,
  queries,
  replay = [],
}: {
  apply: (event: Event, context: RecallApplyContext) => Promise<unknown>;
  /** The notification area failures are reported under. */
  area: string;
  commands: Pick<WorkbenchCommands, 'notifications'>;
  eventName: string;
  /**
   * The signed-in user in multi-user mode, or `null` to accept every event. Admin sockets also receive other users'
   * image recall events, which must not rewrite the admin's own panels.
   */
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'emit' | 'on'>;
  isEvent: (payload: unknown) => payload is Event;
  queries: Pick<WorkbenchQueries, 'getSnapshot'>;
  replay?: readonly PendingRecallEvent[];
}): RecallRuntime => {
  let disposed = false;
  let chain: Promise<void> = Promise.resolve();

  const enqueue = ({ payload, projectId, receivedAt }: PendingRecallEvent) => {
    if (disposed || !isEvent(payload)) {
      return;
    }

    const sessionUserId = getSessionUserId();
    if (sessionUserId !== null && payload.user_id !== sessionUserId) {
      return;
    }

    const owner = captureAccountScope();
    const invokeId = invokeIdOf(payload);
    let invokeReported = false;
    const reportInvoke = (event: 'invoke_failed' | 'invoke_queued', payload: Record<string, unknown>) => {
      if (invokeId && !invokeReported) {
        invokeReported = true;
        hub.emit(event, { invoke_id: invokeId, ...payload });
      }
    };
    const failInvoke = (reason: InvokeFailureReason, skipped: readonly InvokeSkip[] = []) =>
      reportInvoke('invoke_failed', { reason, skipped });
    const reportQueued = (itemIds: readonly number[], adjusted: readonly InvokeSkip[]) =>
      reportInvoke('invoke_queued', { adjusted, item_ids: itemIds });
    const reportError = (error: unknown) => {
      failInvoke('failed');
      if (!disposed && isAccountScopeCurrent(owner)) {
        commands.notifications.reportError({
          area,
          message: toErrorMessage(error),
          namespace: 'generation',
          projectId,
        });
      }
    };

    chain = chain
      .then(async () => {
        const isGone = () => {
          if (disposed || !isAccountScopeCurrent(owner)) {
            failInvoke(disposed ? 'no_tab' : 'account_changed');
            return true;
          }
          return false;
        };
        if (isGone()) {
          return;
        }

        // The models store never rejects; a failed catalog fetch is recorded as its error status, which would otherwise
        // read as "no model selected".
        await ensureModelsLoaded();
        if (isGone()) {
          return;
        }

        const snapshot = getModelsSnapshot();
        if (snapshot.status === 'error') {
          reportError(snapshot.error ?? 'Failed to load models.');
          return;
        }

        await apply(payload, { failInvoke, models: snapshot.models, owner, projectId, receivedAt, reportQueued });
      })
      // One failing event must not wedge the chain for every later one.
      .catch(reportError);
  };

  for (const pending of replay) {
    enqueue(pending);
  }

  const detach = hub.on(eventName, (payload: unknown) => {
    enqueue({ payload, projectId: queries.getSnapshot().activeProject.id, receivedAt: performance.now() });
  });

  return {
    dispose: () => {
      if (disposed) {
        return;
      }
      disposed = true;
      detach();
    },
  };
};

export interface RecallRevealContext {
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  /** Whether the user is typing in a text field; a reveal must not switch tabs out from under them. */
  isEditingText: () => boolean;
}

/**
 * Bring the widget a recall just changed to the front of its project so the caller sees the result: reveal it where
 * the layout has it (see `revealPlacedWidget`), else open it. A floating window stays floating. Nothing moves while the
 * user types or once the project is off screen; the notification reports the change either way.
 */
export const bringRecallWidgetToFront = ({
  commands,
  owner,
  projectId,
  queries,
  reveal,
  typeId,
}: {
  commands: Pick<WorkbenchCommands, 'widgets'>;
  owner: AccountScope;
  projectId: string;
  queries: Pick<WorkbenchQueries, 'getSnapshot'>;
  reveal: RecallRevealContext;
  typeId: WidgetTypeId;
}): void => {
  const project = queries.getSnapshot().activeProject;

  if (!isAccountScopeCurrent(owner) || project.id !== projectId || reveal.isEditingText()) {
    return;
  }

  if (revealPlacedWidget({ project, typeId, widgets: commands.widgets })) {
    return;
  }

  openWidgetPlacement({
    getWidgetsForRegion: reveal.getWidgetsForRegion,
    options: { preferredRegions: ['left'] },
    projectId,
    typeId,
    widgets: commands.widgets,
  });
};

/**
 * Queue a generation from `sourceId` for a recall that asked for one (`invoke_id`), as Invoke does, under `invokeId` as
 * the local queue item id. Results go to the Gallery's auto-add board unless `destination` names a board (`'none'`:
 * Uncategorized) or `'canvas'` (staged for the user to accept; the backend sends it for images only). Every way it ends
 * without a queue item is reported to the backend; `reportInvokeEnqueue` reports what becomes of the item.
 */
export const submitRecallInvocation = async ({
  adjusted,
  commands,
  context: { failInvoke, models, owner, projectId, receivedAt, reportQueued },
  destination,
  invokeId,
  queries,
  sourceId,
  t,
}: {
  /** What the tab applied differently from the request. */
  adjusted: readonly InvokeSkip[];
  commands: Pick<WorkbenchCommands, 'generation' | 'notifications'>;
  context: RecallApplyContext;
  /** `'canvas'`, a board id, or `'none'`; the backend checked the caller may add to the board. */
  destination?: string;
  invokeId: string;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot'>;
  sourceId: 'generate' | 'video';
  t: TFunction;
}): Promise<void> => {
  if (!isAccountScopeCurrent(owner)) {
    failInvoke('account_changed');
    return;
  }
  // Invoke runs the active project; the parameters went to the project that was active when the recall arrived.
  if (queries.getSnapshot().activeProject.id !== projectId) {
    failInvoke('project_changed');
    throw new Error(t('widgets.gallery.itemActions.recall.invokeProjectChanged'));
  }
  // The caller stops waiting soon after; a generation it was told nothing about must not start.
  if (performance.now() - receivedAt > INVOKE_DEADLINE_MS) {
    failInvoke('expired');
    return;
  }

  await submitActiveInvocation({
    commands,
    formatCanvasInvocationFailure: (failure) => describeCanvasInvocationFailure(t, failure),
    formatUpscaleMetadataFailure: (name) => t('widgets.gallery.itemActions.upscale.metadataFailed', { name }),
    // Only on request: Canvas stages the results as intermediates the caller cannot read.
    destinationOverride: destination === 'canvas' ? 'canvas' : 'gallery',
    ...(destination && destination !== 'canvas' ? { galleryBoardId: destination } : {}),
    getModels: () => models,
    onSkipped: failInvoke,
    queries,
    queueItemId: invokeId,
    sourceId,
  });
  const readItem = () => queries.getProject(projectId)?.queue.items.find((item) => item.id === invokeId);
  // Ended without a queue item: a stale account, a failed prompt expansion or generator, a refused route.
  if (!readItem()) {
    failInvoke('not_submitted');
    return;
  }
  // Not awaited: an enqueue that retries must not hold up the recalls after this one.
  void reportInvokeEnqueue(readItem, {
    failInvoke,
    reportQueued: (itemIds) => reportQueued(itemIds, adjusted),
  });
};

/** How long the backend waits for a tab's report; after that it reads the queue itself, so a report is no use. */
export const INVOKE_REPORT_WINDOW_MS = 30_000;
const INVOKE_POLL_MS = 250;

/**
 * Report how a requested generation's enqueue ends: the item ids the backend accepted it as, or why it failed first.
 * Watches only this one item, and only for as long as the backend waits for the report.
 */
export const reportInvokeEnqueue = async (
  readItem: () => WorkbenchQueueItem | undefined,
  {
    failInvoke,
    reportQueued,
  }: Pick<RecallApplyContext, 'failInvoke'> & { reportQueued: (itemIds: readonly number[]) => void }
): Promise<void> => {
  const deadline = performance.now() + INVOKE_REPORT_WINDOW_MS;
  while (performance.now() < deadline) {
    const item = readItem();
    if (!item) {
      failInvoke('not_submitted');
      return;
    }
    if (item.backendItemIds?.length) {
      reportQueued(item.backendItemIds);
      return;
    }
    if (item.status === 'cancelled') {
      failInvoke('cancelled');
      return;
    }
    if (item.status === 'failed') {
      failInvoke('enqueue_failed', item.error ? [{ field: 'queue', reason: item.error }] : []);
      return;
    }
    await new Promise<void>((resolve) => {
      setTimeout(resolve, INVOKE_POLL_MS);
    });
  }
};
