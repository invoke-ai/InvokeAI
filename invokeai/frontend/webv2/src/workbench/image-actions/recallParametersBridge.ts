import type { SocketHub } from '@platform/transport/socketHub';
import type { LiveCanvasEngines } from '@workbench/projects/projectAssets';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { captureGalleryNavigation } from '@features/gallery/contracts';
import { createLogger } from '@platform/logging/logger';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { getProjectWidgetValues } from '@workbench/widgetState';

import type { CanvasRecallResult, createCanvasRecallRequestRuntime } from './canvasRecallRequestRuntime';
import type { PendingRecallEvent, RecallRevealContext, RecallRuntime } from './recallEventRuntime';
import type { createRecallParametersRuntime } from './recallParametersRuntime';
import type { ExternalGenerationRevealContext, revealExternalGeneration } from './revealExternalGeneration';
import type { createVideoRecallRuntime } from './videoRecallRuntime';

/*
 * Image-action socket bridges kept in the editor boot graph: each loads the runtime it attaches on demand.
 */

/**
 * Lazy-load a recall runtime on its first event; buffer events in arrival order with their original project. Report
 * load failures and retry on the next event. In the editor boot graph, so it imports the runtimes by type only.
 */
const attachLazyRecallRuntime = <Module>({
  area,
  bound,
  commands,
  create,
  eventName,
  hub,
  load,
  onDropped,
  queries,
}: {
  area: string;
  /** At most `max` events wait for the load; each one past that goes to `reject` instead, never to the runtime. */
  bound?: { max: number; reject: (event: PendingRecallEvent) => void };
  commands: Pick<WorkbenchCommands, 'notifications'>;
  create: (module: Module, replay: PendingRecallEvent[]) => RecallRuntime;
  eventName: string;
  hub: Pick<SocketHub, 'on'>;
  load: () => Promise<Module>;
  /** Buffered events that will never reach a runtime: the load failed or the bridge was disposed first. */
  onDropped?: (dropped: PendingRecallEvent[]) => void;
  queries: Pick<WorkbenchQueries, 'getSnapshot'>;
}): RecallRuntime => {
  let disposed = false;
  let loading: Promise<void> | null = null;
  let runtime: RecallRuntime | null = null;
  const pending: PendingRecallEvent[] = [];

  let detachBuffer: (() => void) | null = hub.on(eventName, (payload: unknown) => {
    const event = { payload, projectId: queries.getSnapshot().activeProject.id };
    if (bound && pending.length >= bound.max) {
      bound.reject(event);
      return;
    }
    pending.push(event);
    loading ??= load()
      .then((module) => {
        if (disposed) {
          return;
        }

        // Hand-over and subscription share one tick: no event slips between the buffered ones and the runtime's own.
        detachBuffer?.();
        detachBuffer = null;
        runtime = create(module, pending.splice(0));
      })
      .catch((error: unknown) => {
        loading = null;
        const dropped = pending.splice(0);
        onDropped?.(dropped);

        if (!disposed) {
          commands.notifications.reportError({
            area,
            message: error instanceof Error ? error.message : String(error),
            namespace: 'generation',
            projectId: queries.getSnapshot().activeProject.id,
          });
        }
      });
  });

  return {
    dispose: () => {
      if (disposed) {
        return;
      }
      disposed = true;
      const dropped = pending.splice(0);
      onDropped?.(dropped);
      detachBuffer?.();
      detachBuffer = null;
      runtime?.dispose();
      runtime = null;
    },
  };
};

interface RecallParametersRuntimeModule {
  createRecallParametersRuntime: typeof createRecallParametersRuntime;
}

/** `recall_parameters_updated` → the Generate panel. */
export const attachRecallParametersRuntime = ({
  commands,
  getSessionUserId,
  hub,
  liveEngines,
  load = () => import('./recallParametersRuntime'),
  queries,
  reveal,
  t,
}: {
  commands: Pick<WorkbenchCommands, 'generation' | 'notifications' | 'widgets' | 'canvas'>;
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'on'>;
  /** The Workbench whose canvas engine a canvas recall goes through. */
  liveEngines: LiveCanvasEngines;
  load?: () => Promise<RecallParametersRuntimeModule>;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot'>;
  reveal: RecallRevealContext;
  t: TFunction;
}): RecallRuntime =>
  attachLazyRecallRuntime({
    area: 'recall-parameters',
    commands,
    create: (module, replay) =>
      module.createRecallParametersRuntime({
        commands,
        getSessionUserId,
        hub,
        liveEngines,
        queries,
        replay,
        reveal,
        t,
      }),
    eventName: 'recall_parameters_updated',
    hub,
    load,
    queries,
  });

interface VideoRecallRuntimeModule {
  createVideoRecallRuntime: typeof createVideoRecallRuntime;
}

/** `video_recall_requested` → the Video panel. */
export const attachVideoRecallRuntime = ({
  commands,
  getSessionUserId,
  hub,
  load = () => import('./videoRecallRuntime'),
  queries,
  reveal,
  t,
}: {
  commands: Pick<WorkbenchCommands, 'notifications' | 'widgets'>;
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'on'>;
  load?: () => Promise<VideoRecallRuntimeModule>;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot'>;
  reveal: RecallRevealContext;
  t: TFunction;
}): RecallRuntime =>
  attachLazyRecallRuntime({
    area: 'video-recall',
    commands,
    create: (module, replay) =>
      module.createVideoRecallRuntime({ commands, getSessionUserId, hub, queries, replay, reveal, t }),
    eventName: 'video_recall_requested',
    hub,
    load,
    queries,
  });

interface CanvasRecallRequestRuntimeModule {
  createCanvasRecallRequestRuntime: typeof createCanvasRecallRequestRuntime;
}

/**
 * Canvas recalls one editor holds unanswered, buffered or applying. Matches the backend's per-user reservation cap:
 * a server timeout frees a reservation while the work stays queued here, so this bounds what the editor retains.
 */
const MAX_OUTSTANDING_CANVAS_RECALLS = 8;

/** Answers requests the runtime never received; none of them reached the canvas. */
const answerUnapplied = (
  hub: Pick<SocketHub, 'emit'>,
  events: readonly PendingRecallEvent[],
  reason: 'editor_busy' | 'error'
): void => {
  for (const { payload } of events) {
    const requestId = (payload as { request_id?: unknown } | null)?.request_id;
    if (typeof requestId === 'string') {
      hub.emit('canvas_recall_result', {
        reason,
        request_id: requestId,
        status: 'failed',
      } satisfies CanvasRecallResult);
    }
  }
};

/**
 * `canvas_recall_requested` → the Canvas, and this tab's registration as an editor those requests can target. The
 * backend waits on the targeted tab's answer, so a request buffered while the runtime loads still gets one when the
 * load fails or the editor closes first; closing answers every pending request before unregistering.
 */
export const attachCanvasRecallRequestRuntime = ({
  commands,
  editor,
  getSessionUserId,
  hub,
  liveEngines,
  load = () => import('./canvasRecallRequestRuntime'),
  queries,
  reveal,
  t,
}: {
  commands: Pick<WorkbenchCommands, 'canvas' | 'gallery' | 'layout' | 'notifications' | 'queue' | 'widgets'>;
  editor: EditorEnvironment;
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'emit' | 'on' | 'onConnectionChange'>;
  liveEngines: LiveCanvasEngines;
  load?: () => Promise<CanvasRecallRequestRuntimeModule>;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot' | 'isActiveProject'>;
  reveal: RecallRevealContext;
  t: TFunction;
}): RecallRuntime => {
  const runtime = attachLazyRecallRuntime({
    area: 'canvas-recall',
    bound: {
      max: MAX_OUTSTANDING_CANVAS_RECALLS,
      reject: (event) => {
        answerUnapplied(hub, [event], 'editor_busy');
        commands.notifications.add({
          kind: 'error',
          message: t('widgets.canvas.externalRecall.failedBusy'),
          title: t('widgets.canvas.externalRecall.failed'),
        });
      },
    },
    commands,
    create: (module, replay) =>
      module.createCanvasRecallRequestRuntime({
        commands,
        getSessionUserId,
        hub,
        liveEngines,
        maxOutstanding: MAX_OUTSTANDING_CANVAS_RECALLS,
        queries,
        replay,
        reveal,
        t,
      }),
    eventName: 'canvas_recall_requested',
    hub,
    load,
    onDropped: (dropped) => answerUnapplied(hub, dropped, 'error'),
    queries,
  });
  const unregister = registerEditor(hub, editor);
  return {
    dispose: () => {
      runtime.dispose();
      unregister();
    },
  };
};

interface EditorEnvironment {
  document: Pick<Document, 'addEventListener' | 'hasFocus' | 'removeEventListener' | 'visibilityState'>;
  now?: () => number;
  window: Pick<Window, 'addEventListener' | 'removeEventListener'>;
}

/** Optional request fields this tab applies; the backend refuses, rather than sends, a request using one it lacks. */
const CANVAS_RECALL_FEATURES = ['control_layers', 'update_layers'];

/**
 * Registers this tab as an editor the backend can target with canvas recall requests: on every (re)connect and
 * whenever the tab gains or loses focus, so the backend can pick the one the user last worked in. A tab counts as
 * focused while its document is visible and has focus; `last_focused_at` is when it last became focused during this
 * registration, kept across reconnects. The backend forgets the tab when its socket disconnects; the socket outlives
 * the editor, so disposing unregisters explicitly.
 */
const registerEditor = (
  hub: Pick<SocketHub, 'emit' | 'onConnectionChange'>,
  { document, now = Date.now, window }: EditorEnvironment
): (() => void) => {
  let connected = false;
  let focused = false;
  let lastFocusedAt: number | null = null;
  const register = (): void => {
    const nextFocused = document.visibilityState === 'visible' && document.hasFocus();
    if (nextFocused && !focused) {
      lastFocusedAt = now();
    }
    focused = nextFocused;
    if (connected) {
      hub.emit('register_editor', { features: CANVAS_RECALL_FEATURES, focused, last_focused_at: lastFocusedAt });
    }
  };
  const detachConnection = hub.onConnectionChange((status) => {
    connected = status === 'connected';
    register();
  });
  window.addEventListener('focus', register);
  window.addEventListener('blur', register);
  document.addEventListener('visibilitychange', register);
  return () => {
    detachConnection();
    window.removeEventListener('focus', register);
    window.removeEventListener('blur', register);
    document.removeEventListener('visibilitychange', register);
    if (connected) {
      connected = false;
      hub.emit('unregister_editor');
    }
  };
};

interface ExternalGenerationRevealModule {
  revealExternalGeneration: typeof revealExternalGeneration;
}

export interface ExternalGenerationRevealer {
  dispose(): void;
  /** Reveal a backend queue item another client completed with the reveal destination. */
  request(queueItemId: number): void;
}

/**
 * Another client's completed reveal request → the Gallery. Capture the arrival state the reveal is fenced by
 * (account, project, Gallery navigation) before the reveal chunk loads, and let only the newest request reveal: each
 * arrival aborts the one before it. A request a hidden tab deferred waits, alone, until the tab is shown.
 */
export const attachExternalGenerationReveal = ({
  context,
  load = () => import('./revealExternalGeneration'),
}: {
  context: ExternalGenerationRevealContext;
  load?: () => Promise<ExternalGenerationRevealModule>;
}): ExternalGenerationRevealer => {
  type Request = Parameters<typeof revealExternalGeneration>[1];
  let disposed = false;
  let latest: AbortController | null = null;
  let deferred: { controller: AbortController; request: Request; sequence: number } | null = null;

  const run = (controller: AbortController, request: Request, sequence?: number): void => {
    void load()
      .then(({ revealExternalGeneration }) => revealExternalGeneration(context, request, sequence))
      .then((outcome) => {
        if (outcome.kind === 'hidden' && latest === controller && !disposed) {
          deferred = { controller, request, sequence: outcome.sequence };
          // The tab may have been shown again while this run was settling.
          resume();
        }
      })
      .catch((error: unknown) => {
        // Superseded and disposed reveals fail with their abort; nothing on screen asked for either.
        if (!controller.signal.aborted) {
          createLogger(
            { area: 'external-generation-reveal', namespace: 'gallery', projectId: request.projectId },
            { owner: request.accountScope }
          ).warn({
            context: { queueItemId: request.queueItemId },
            error,
            message: 'Could not reveal an external generation.',
          });
        }
      });
  };

  const resume = (): void => {
    if (!deferred || !context.isVisible()) {
      return;
    }

    const { controller, request, sequence } = deferred;

    deferred = null;
    run(controller, request, sequence);
  };

  const detachVisibility = context.onVisibilityChange(resume);

  return {
    dispose: () => {
      disposed = true;
      detachVisibility();
      deferred = null;
      latest?.abort();
      latest = null;
    },
    request: (queueItemId) => {
      if (disposed) {
        return;
      }

      latest?.abort();
      deferred = null;
      const controller = new AbortController();
      const project = context.queries.getSnapshot().activeProject;

      latest = controller;
      run(controller, {
        accountScope: captureAccountScope(),
        navigation: captureGalleryNavigation(getProjectWidgetValues(project, 'gallery')),
        projectId: project.id,
        queueItemId,
        signal: controller.signal,
      });
    },
  };
};
