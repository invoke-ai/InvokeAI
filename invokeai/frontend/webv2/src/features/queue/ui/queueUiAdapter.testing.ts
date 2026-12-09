import { createMenuPartLoader } from '@platform/ui/Menu';

import type { QueueLocalRun, QueueUiAdapter, QueueWidgetRuntime } from './QueueUiContext';

const noLoadingModel = { getLabel: (): string | null => null, subscribe: () => () => undefined };

/** A single-user adapter that can manage everything, connected, with nothing queued locally. */
export const createTestQueueUiAdapter = (overrides: Partial<QueueUiAdapter> = {}): QueueUiAdapter => ({
  activeProjectId: null,
  activeProjectName: null,
  batchRecall: createMenuPartLoader(() => Promise.resolve(() => null)),
  canManageInvocationCache: false,
  canManageModelCache: false,
  canManageItem: () => true,
  canManageProcessor: true,
  cancelLocalRun: () => undefined,
  cancelLocalRuns: () => undefined,
  currentUserId: null,
  isConnected: true,
  isProjectOpen: () => true,
  loadingModel: noLoadingModel,
  localRuns: [],
  notify: { error: () => undefined, info: () => undefined, success: () => undefined, undoable: () => undefined },
  findResultInGallery: () => undefined,
  openQueue: () => undefined,
  openResult: () => undefined,
  openWorkflow: () => undefined,
  queueJobsScope: 'mine',
  recallBatch: () => undefined,
  setQueueJobsScope: () => undefined,
  viewer: 'single',
  ...overrides,
});

/** A run this tab queued long ago in `project-1` and is still submitting, with no failure yet. */
export const createTestLocalRun = (overrides: Partial<QueueLocalRun> = {}): QueueLocalRun => ({
  id: 'run-1',
  label: 'A castle at dusk',
  projectId: 'project-1',
  retry: null,
  submittedAt: 0,
  ...overrides,
});

/** A widget runtime that keeps its state in memory and takes command registrations without running them. */
export const createTestQueueWidgetRuntime = (initial: Record<string, unknown> = {}): QueueWidgetRuntime => {
  let values: Readonly<Record<string, unknown>> = initial;

  return {
    commands: { register: () => () => undefined },
    state: {
      getSnapshot: () => values,
      patch: (patch) => {
        values = { ...values, ...patch };
      },
    },
  };
};
