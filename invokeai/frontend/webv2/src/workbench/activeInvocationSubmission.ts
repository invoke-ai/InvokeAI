import type { ModelConfig } from '@features/models';
import type { AccountScope } from '@platform/state/accountLifecycle';

import { flushGenerateDrafts } from '@features/generation/react';
import { isNamedAutoBoard } from '@features/workflow/utility';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';

import type { InvocationSourceId, ResultDestination } from './invocationContracts';
import type { SubmitResolvedInvocationDeps } from './invocationSubmit';
import type { PrepareCanvasInvocationArgs } from './widgets/canvas/invoke/prepareCanvasInvocation';
import type { WorkbenchQueries } from './workbenchStore';

import { createDeferredResource } from './deferredResource';
import { isInvocationRouteValid, resolveInvocationRoute } from './invocation';
import { beginInvocationPreparation, endInvocationPreparation, getCachedAutoBoardId } from './invocationPreparation';
import { submitResolvedInvocation } from './invocationSubmit';

export interface ActiveInvocationSubmissionArgs {
  commands: SubmitResolvedInvocationDeps['commands'];
  destinationOverride?: ResultDestination;
  formatCanvasInvocationFailure: PrepareCanvasInvocationArgs['formatCanvasInvocationFailure'];
  formatUpscaleMetadataFailure: SubmitResolvedInvocationDeps['formatUpscaleMetadataFailure'];
  /**
   * Gallery results go to this board (`'none'`: Uncategorized) rather than the Gallery's auto-add board. Generate,
   * Upscale and Video sources only: the Canvas source and workflows ignore it.
   */
  galleryBoardId?: string;
  getModels: () => readonly ModelConfig[] | undefined;
  /** Invoke Front: the backend runs this batch ahead of the user's other pending work. */
  prepend?: boolean;
  queries: Pick<WorkbenchQueries, 'getSnapshot'>;
  /** Submit under this local queue item id (see `SubmitResolvedInvocationDeps.queueItemId`). */
  queueItemId?: string;
  /**
   * Runs this source's route, its source fixed, as a graph preview of that source does, rather than the active route.
   * Video uses Gallery; other sources keep the active route's destination.
   */
  sourceId?: InvocationSourceId;
  /** Hears that the submission has started: it is valid and holds the project's preparation lease. */
  onStarted?: () => void;
  /** Hears why nothing was submitted: the route cannot run, the backend is offline, or another submission is preparing. */
  onSkipped?: (reason: InvocationSkipReason) => void;
}

export type InvocationSkipReason = 'busy' | 'disconnected' | 'invalid';

export interface ActiveInvocationSubmissionRuntime {
  assertCurrent: (owner: AccountScope) => void;
  capture: () => AccountScope;
  flushDrafts: () => void;
  isCurrent: (owner: AccountScope) => boolean;
  loadPrepareCanvasInvocation: () => Promise<{
    prepareCanvasInvocation: SubmitResolvedInvocationDeps['prepareCanvasInvocation'];
  }>;
  submit: (args: SubmitResolvedInvocationDeps) => Promise<void> | void;
}

type CanvasInvocationModule = {
  prepareCanvasInvocation: SubmitResolvedInvocationDeps['prepareCanvasInvocation'];
};

const canvasInvocationModule = createDeferredResource<CanvasInvocationModule>(
  () => import('./widgets/canvas/invoke/prepareCanvasInvocation')
);

const loadCanvasInvocationModule = (): Promise<CanvasInvocationModule> =>
  canvasInvocationModule.getStatus() === 'failed' ? canvasInvocationModule.retry() : canvasInvocationModule.load();

/** Warms the canvas-only invocation chunk without adding it to the eager workbench bundle. */
export const preloadCanvasInvocation = (): void => canvasInvocationModule.preload();

const runtime: ActiveInvocationSubmissionRuntime = {
  assertCurrent: assertAccountScopeCurrent,
  capture: captureAccountScope,
  flushDrafts: flushGenerateDrafts,
  isCurrent: isAccountScopeCurrent,
  loadPrepareCanvasInvocation: loadCanvasInvocationModule,
  submit: submitResolvedInvocation,
};

export const submitActiveInvocation = async (
  {
    commands,
    destinationOverride,
    formatCanvasInvocationFailure,
    formatUpscaleMetadataFailure,
    galleryBoardId,
    getModels,
    prepend,
    queries,
    queueItemId,
    sourceId,
    onStarted,
    onSkipped,
  }: ActiveInvocationSubmissionArgs,
  activeRuntime: ActiveInvocationSubmissionRuntime = runtime
): Promise<void> => {
  const owner = activeRuntime.capture();
  activeRuntime.flushDrafts();
  const snapshot = queries.getSnapshot();
  const active = snapshot.activeProject.invocation;
  const invocation = {
    ...active,
    ...(destinationOverride ? { destination: destinationOverride } : {}),
    ...(sourceId ? { sourceId, sourceLocked: true } : {}),
    ...(sourceId === 'video' ? { destination: 'gallery' as const } : {}),
  };
  const models = getModels();
  const route = resolveInvocationRoute(
    snapshot.activeProject,
    { hasAutoBoard: isNamedAutoBoard(getCachedAutoBoardId(snapshot)) },
    sourceId ? 'dialog' : 'global',
    invocation,
    models
  );

  if (!isInvocationRouteValid(route)) {
    onSkipped?.('invalid');
    return;
  }
  if (snapshot.backendConnection.status !== 'connected') {
    onSkipped?.('disconnected');
    return;
  }

  const isCanvasSubmission = route.sourceId === 'canvas';
  // Every route may await (Canvas chunk, prompt expansion, workflow generators) on settings captured above.
  const preparationLease = beginInvocationPreparation(snapshot.activeProject.id);

  if (!preparationLease) {
    onSkipped?.('busy');
    return;
  }

  onStarted?.();

  try {
    const prepareCanvasInvocation = isCanvasSubmission
      ? (await activeRuntime.loadPrepareCanvasInvocation()).prepareCanvasInvocation
      : () => Promise.resolve();

    activeRuntime.assertCurrent(owner);
    await activeRuntime.submit({
      commands,
      formatCanvasInvocationFailure,
      formatUpscaleMetadataFailure,
      ...(galleryBoardId ? { galleryBoardId } : {}),
      models,
      owner,
      prepareCanvasInvocation,
      ...(prepend ? { prepend } : {}),
      project: snapshot.activeProject,
      ...(queueItemId ? { queueItemId } : {}),
      route,
      scopedDefaults: snapshot.scopedDefaults,
    });
  } catch (error) {
    if (!activeRuntime.isCurrent(owner)) {
      return;
    }

    throw error;
  } finally {
    endInvocationPreparation(preparationLease);
  }
};
