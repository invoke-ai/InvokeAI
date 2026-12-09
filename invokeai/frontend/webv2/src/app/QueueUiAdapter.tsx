import type { QueueItem } from '@features/queue/contracts';
import type { WorkbenchSnapshot } from '@workbench/workbenchStore';

import { useAuthSession, useCapabilities } from '@features/identity';
import { getModelLoads, subscribeModelLoads } from '@features/models';
import { getQueueItemSnapshotLabel } from '@features/queue/contracts';
import { getQueueItemAccess, QueueUiProvider, type QueueLocalRun, type QueueUiAdapter } from '@features/queue/react';
import { requestWorkflowDocumentLoad } from '@features/workflow/react';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { areArraysEqual, shallowEqual } from '@platform/state/selectors';
import { createMenuPartLoader } from '@platform/ui/Menu';
import { useQueryClient } from '@tanstack/react-query';
import { isUnsubmittedQueueItem } from '@workbench/canvasStagingView';
import { useFindGalleryItem } from '@workbench/image-actions/useFindGalleryItem';
import { patchWorkbenchPreferences, useWorkbenchPreferences } from '@workbench/settings/store';
import { useNotify } from '@workbench/useNotify';
import { useOpenWorkbenchWidget } from '@workbench/useOpenWorkbenchWidget';
import {
  useActiveProjectSelector,
  useWorkbenchCommands,
  useWorkbenchQueries,
  useWorkbenchSelector,
} from '@workbench/WorkbenchContext';
import { useMemo, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

const batchRecall = createMenuPartLoader(() =>
  import('@workbench/queue-integration/QueueBatchRecallScope').then((module) => module.QueueBatchRecallScope)
);

const toQueueLocalRun = (projectId: string, item: QueueItem): QueueLocalRun => {
  const retry = item.submissionRetry;
  // Read defensively, as the snapshot readers are: a run restored from an older journal may lack parts of it.
  const submittedAt = Date.parse((item.snapshot as Partial<QueueItem['snapshot']> | undefined)?.submittedAt ?? '');

  return {
    id: item.id,
    label: getQueueItemSnapshotLabel(item),
    projectId,
    retry: retry ? { failureCount: retry.failureCount, message: retry.message, reason: retry.reason } : null,
    submittedAt: Number.isFinite(submittedAt) ? submittedAt : 0,
  };
};

const selectLocalRuns = (snapshot: WorkbenchSnapshot): QueueLocalRun[] =>
  snapshot.projects.flatMap((project) =>
    project.queue.items.filter(isUnsubmittedQueueItem).map((item) => toQueueLocalRun(project.id, item))
  );

/** Runs map to fresh objects on every Workbench change; equal fields keep the previous list and its consumers still. */
const areLocalRunsEqual = (left: QueueLocalRun[], right: QueueLocalRun[]): boolean =>
  left.length === right.length &&
  left.every((run, index) => {
    const { retry, ...fields } = run;
    const { retry: otherRetry, ...otherFields } = right[index]!;

    return shallowEqual(fields, otherFields) && shallowEqual(retry, otherRetry);
  });

/** Read by the queue's running row and status alone, so model loads re-render them rather than every queue consumer. */
const loadingModel = {
  getLabel: (): string | null => getModelLoads()[0]?.label ?? null,
  subscribe: subscribeModelLoads,
};

export const QueueUiAdapterProvider = ({ children }: { children: ReactNode }) => {
  const { t } = useTranslation();
  const notify = useNotify();
  const commands = useWorkbenchCommands();
  const { queue } = commands;
  const queries = useWorkbenchQueries();
  const queryClient = useQueryClient();
  const activeProjectId = useActiveProjectSelector((project) => project.id);
  const activeProjectName = useActiveProjectSelector((project) => project.name);
  const { canManageAppConfig, canManageModels, canViewEveryonesQueue } = useCapabilities();
  const session = useAuthSession();
  const { queueJobsScope } = useWorkbenchPreferences();
  const openWorkbenchWidget = useOpenWorkbenchWidget();
  const findGalleryItem = useFindGalleryItem();
  const isConnected = useWorkbenchSelector((snapshot) => snapshot.backendConnection.status === 'connected');
  const openProjectIds = useWorkbenchSelector(
    (snapshot) => snapshot.projects.map((project) => project.id),
    areArraysEqual
  );
  const localRuns = useWorkbenchSelector(selectLocalRuns, areLocalRunsEqual);
  const adapter = useMemo<QueueUiAdapter>(() => {
    const viewer = {
      currentUserId: session.user?.user_id ?? null,
      isAdmin: session.user?.is_admin === true,
      multiuserEnabled: session.multiuserEnabled,
    };

    return {
      activeProjectId,
      activeProjectName,
      batchRecall,
      canManageInvocationCache: canManageAppConfig,
      canManageModelCache: canManageModels,
      canManageProcessor: canManageModels,
      canManageItem: (item) => getQueueItemAccess(item, viewer).canManage,
      cancelLocalRun: (projectId, runId) => queue.cancel(projectId, runId),
      cancelLocalRuns: (projectId) => queue.cancelUnsubmitted(projectId ?? undefined),
      currentUserId: viewer.currentUserId,
      isConnected,
      isProjectOpen: (projectId) => openProjectIds.includes(projectId),
      loadingModel,
      localRuns,
      notify,
      findResultInGallery: (ref) => findGalleryItem(ref, { revealPreview: false }),
      openQueue: () => openWorkbenchWidget('queue'),
      openResult: (ref) => findGalleryItem(ref),
      openWorkflow: (workflow, name) => {
        if (!openWorkbenchWidget('workflow', { preferredRegions: ['center'], requireCenterView: true }).ok) {
          notify.error(t('widgets.gallery.itemActions.loadWorkflow.editorUnavailable'));
          return;
        }

        requestWorkflowDocumentLoad(workflow, t('widgets.queue.lane.workflowLoaded', { name }));
      },
      // A stored Everyone from a session that could see it reads as Mine.
      queueJobsScope: queueJobsScope === 'everyone' && !canViewEveryonesQueue ? 'mine' : queueJobsScope,
      recallBatch: (target, kind) => {
        // Taken at the press: the recall's module may still be loading when the account or project changes.
        const owner = captureAccountScope();
        const projectId = queries.getSnapshot().activeProject.id;

        import('@workbench/queue-integration/recallQueueItem')
          .then(({ recallQueueItem }) =>
            recallQueueItem({
              context: { commands, notify, openWidget: openWorkbenchWidget, queries, t },
              item: target,
              kind,
              owner,
              projectId,
              queryClient,
            })
          )
          .catch((error: unknown) => {
            if (isAccountScopeCurrent(owner)) {
              notify.error(t('widgets.queue.lane.recall.failed'), error instanceof Error ? error.message : undefined);
            }
          });
      },
      setQueueJobsScope: (scope) => void patchWorkbenchPreferences({ queueJobsScope: scope }),
      viewer: !viewer.multiuserEnabled ? 'single' : viewer.isAdmin ? 'admin' : 'member',
    };
  }, [
    activeProjectId,
    activeProjectName,
    canManageAppConfig,
    canManageModels,
    canViewEveryonesQueue,
    commands,
    findGalleryItem,
    isConnected,
    localRuns,
    notify,
    openProjectIds,
    openWorkbenchWidget,
    queries,
    queryClient,
    queue,
    queueJobsScope,
    session,
    t,
  ]);

  return <QueueUiProvider adapter={adapter}>{children}</QueueUiProvider>;
};
