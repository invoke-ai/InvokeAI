import type { QueueBatchSettings } from '@features/queue/core/batchDetails';
import type { QueueSubmissionRetry } from '@features/queue/core/historyTypes';
import type { QueueJobsScope, QueueResultRef } from '@features/queue/core/lane';
import type { QueueItemReadModel, QueueNodeFieldValue } from '@features/queue/core/types';
import type { MenuPartLoader } from '@platform/ui/Menu';

import { createContext, useContext, useSyncExternalStore, type ComponentType, type ReactNode } from 'react';

/** The widget runtime's parts the Queue uses; Queue cannot import Workbench. */
export interface QueueWidgetRuntime {
  commands: {
    register(command: { handler: () => unknown; id: string; title: string }): () => void;
  };
  state: {
    getSnapshot(): Readonly<Record<string, unknown>>;
    patch(values: Record<string, unknown>): void;
  };
}

export interface QueueUiNotificationPort {
  error(title: string, description?: string): void;
  info(title: string, description?: string): void;
  success(title: string, description?: string): void;
  /** Reports an action that already happened, with Undo; a newer notice with the same `supersedes` closes this one. */
  undoable(title: string, notice: { message?: string; onUndo: () => void; supersedes?: string }): void;
}

export const QUEUE_RECALL_KINDS = ['all', 'remix', 'prompts', 'seed', 'dimensions', 'clipSkip'] as const;
export type QueueRecallKind = (typeof QUEUE_RECALL_KINDS)[number];

export interface QueueBatchRecallTarget {
  fieldValues: QueueNodeFieldValue[] | null;
  origin: string | null;
  workflowName: string | null;
}

export interface QueueRecallOption {
  available: boolean;
  /** False when the kind never applies to this run (Size for a video); it is then not offered. */
  listed: boolean;
  reason: string | null;
}

export interface QueueBatchSubmission {
  negativePrompt: string | null;
  positivePrompt: string | null;
  settings: QueueBatchSettings;
}

export interface QueueBatchRecallState {
  isPending: boolean;
  options: Record<QueueRecallKind, QueueRecallOption>;
  submission: QueueBatchSubmission | null;
  formatScheduler(scheduler: string): string;
}

export type QueueBatchRecallScope = ComponentType<{
  children: (state: QueueBatchRecallState) => ReactNode;
  target: QueueBatchRecallTarget;
}>;

/** Queue cannot import Workbench. */
export interface QueueUiAdapter {
  batchRecall: MenuPartLoader<QueueBatchRecallScope>;
  activeProjectId: string | null;
  activeProjectName: string | null;
  /** Members read the invocation cache's status too; enabling, disabling and clearing it are admin-only. */
  canManageInvocationCache: boolean;
  /** Members read the model cache's totals; per-device lines, models held and unloading are admin-only. */
  canManageModelCache: boolean;
  canManageProcessor: boolean;
  canManageItem(item: QueueItemReadModel): boolean;
  isConnected: boolean;
  /** Whether `projectId` is open in this tab; a Canvas rerun is staged only into a project open here. */
  isProjectOpen(projectId: string): boolean;
  /** The backend has no row for these, so only this tab can show or cancel them; keep the array stable. */
  localRuns: readonly QueueLocalRun[];
  cancelLocalRun(projectId: string, runId: string): void;
  /** The signed-in user; null in single-user mode. */
  currentUserId: string | null;
  /** Cancels those runs in one project or (null) every open project. */
  cancelLocalRuns(projectId: string | null): void;
  notify: QueueUiNotificationPort;
  openQueue(): void;
  openResult(ref: QueueResultRef): void;
  findResultInGallery(ref: QueueResultRef): void;
  openWorkflow(workflow: Record<string, unknown>, name: string): void;
  queueJobsScope: QueueJobsScope;
  setQueueJobsScope(scope: QueueJobsScope): void;
  recallBatch(target: QueueBatchRecallTarget, kind: QueueRecallKind): void;
  /** A store, so only components that read it re-render as loads come and go. */
  loadingModel: QueueLoadingModelPort;
  /** An administrator's cancel-all and clear reach every user's items; a member's only their own. */
  viewer: QueueViewer;
}

export type QueueViewer = 'admin' | 'member' | 'single';

export interface QueueLocalRun {
  id: string;
  projectId: string;
  /** What it makes, in the user's words (workflow name or prompt); empty when it carries neither. */
  label: string;
  /** Epoch ms it was queued; 0 when unknown, which reads as long ago. */
  submittedAt: number;
  /** Why its latest enqueue failed while it is retried; null before any failure. */
  retry: Pick<QueueSubmissionRetry, 'failureCount' | 'message' | 'reason'> | null;
}

export interface QueueLoadingModelPort {
  getLabel(): string | null;
  subscribe(listener: () => void): () => void;
}

const QueueUiContext = createContext<QueueUiAdapter | null>(null);

export const QueueUiProvider = ({ adapter, children }: { adapter: QueueUiAdapter; children: ReactNode }) => (
  <QueueUiContext.Provider value={adapter}>{children}</QueueUiContext.Provider>
);

export const useLoadingModelLabel = (): string | null => {
  const { loadingModel } = useQueueUi();

  return useSyncExternalStore(loadingModel.subscribe, loadingModel.getLabel, loadingModel.getLabel);
};

export const useQueueUi = (): QueueUiAdapter => {
  const adapter = useContext(QueueUiContext);

  if (!adapter) {
    throw new Error('Queue UI requires an App-composed QueueUiProvider.');
  }

  return adapter;
};
