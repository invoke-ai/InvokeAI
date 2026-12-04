import type { QueueItemReadModel } from '@features/queue/contracts';
import type { Project } from '@workbench/projectContracts';

import { Icon } from '@chakra-ui/react';
import { parseQueueItemOrigin, parseQueueItemOriginProjectId } from '@features/queue/contracts';
import { useQueueItemDetail } from '@features/queue/react';
import { revealWorkflowNode } from '@features/workflow/react';
import { Button } from '@platform/ui/Button';
import { getActiveProjectGraph } from '@workbench/projectWorkflows';
import { useOpenWorkbenchWidget } from '@workbench/useOpenWorkbenchWidget';
import { useActiveProjectSelector, useWorkbenchQueries } from '@workbench/WorkbenchContext';
import { ScanSearchIcon } from 'lucide-react';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

const ownsFailedWorkflowItem = (project: Project, item: QueueItemReadModel): boolean => {
  if (parseQueueItemOriginProjectId(item.origin) !== project.id) {
    return false;
  }
  const localId = parseQueueItemOrigin(item.origin);
  const run = project.queue.items.find((candidate) => candidate.id === localId);
  const submission = run?.snapshot.backendSubmission;
  return Boolean(
    submission?.kind === 'workflow' &&
    submission.projectWorkflowId === project.workflows.activeWorkflowId &&
    (run?.backendItemIds?.includes(item.id) || run?.retriedBackendItemIds?.includes(item.id))
  );
};

export const LocateFailedNodeButton = ({ item }: { item: QueueItemReadModel }) => {
  const { t } = useTranslation();
  const openWidget = useOpenWorkbenchWidget();
  const queries = useWorkbenchQueries();
  const eligible = useActiveProjectSelector((project) => ownsFailedWorkflowItem(project, item));
  const { detail } = useQueueItemDetail(item.id, eligible);
  const nodeId = detail?.id === item.id && detail.sessionId === item.sessionId ? detail.failedSourceNodeId : null;
  const canLocate = useActiveProjectSelector((project) =>
    Boolean(nodeId && getActiveProjectGraph(project).nodes.some((node) => node.id === nodeId))
  );

  const locate = useCallback(() => {
    const project = queries.getSnapshot().activeProject;
    if (
      !nodeId ||
      !ownsFailedWorkflowItem(project, item) ||
      !getActiveProjectGraph(project).nodes.some((node) => node.id === nodeId)
    ) {
      return;
    }
    if (openWidget('workflow', { preferredRegions: ['center'], requireCenterView: true }).ok) {
      revealWorkflowNode(nodeId, { projectId: project.id, workflowId: project.workflows.activeWorkflowId });
    }
  }, [item, nodeId, openWidget, queries]);

  if (!eligible || !nodeId || !canLocate) {
    return null;
  }

  return (
    <Button onClick={locate}>
      <Icon as={ScanSearchIcon} boxSize="3" />
      {t('widgets.queue.locateFailedNode')}
    </Button>
  );
};
