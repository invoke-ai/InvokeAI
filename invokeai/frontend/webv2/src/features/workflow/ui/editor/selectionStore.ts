import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';

import {
  clearWorkflowFitViewRequest,
  workflowFitViewRequestStore,
  type WorkflowFitViewScope,
} from './flowInstanceStore';

/**
 * Share session selection outside the flow; editor events publish IDs while external requests ask the editor to select
 * and focus.
 */

export interface WorkflowSelectionSnapshot {
  hoveredNodeId: string | null;
  selectedNodeIds: string[];
  /** A pending outside request: the editor selects + zooms to these, then clears. */
  selectionRequest: { nodeIds: string[]; scope?: WorkflowFitViewScope; token: number } | null;
}

const INITIAL_WORKFLOW_SELECTION_SNAPSHOT: WorkflowSelectionSnapshot = {
  hoveredNodeId: null,
  selectedNodeIds: [],
  selectionRequest: null,
};

export const workflowSelectionStore = createExternalStore<WorkflowSelectionSnapshot>(
  INITIAL_WORKFLOW_SELECTION_SNAPSHOT
);

registerAccountOwnedResource({
  clear: () => workflowSelectionStore.setSnapshot(INITIAL_WORKFLOW_SELECTION_SNAPSHOT),
  name: 'workflow-selection',
});

const areSameIds = (a: string[], b: string[]): boolean => a.length === b.length && a.every((id, i) => id === b[i]);

export const reportNodeSelection = (selectedNodeIds: string[]): void => {
  if (!areSameIds(workflowSelectionStore.getSnapshot().selectedNodeIds, selectedNodeIds)) {
    workflowSelectionStore.patchSnapshot({ selectedNodeIds });
  }
};

export const reportNodeHover = (hoveredNodeId: string | null): void => {
  if (workflowSelectionStore.getSnapshot().hoveredNodeId !== hoveredNodeId) {
    workflowSelectionStore.patchSnapshot({ hoveredNodeId });
  }
};

const setNodeSelectionRequest = (nodeIds: string[], scope?: WorkflowFitViewScope): void => {
  const previousToken = workflowSelectionStore.getSnapshot().selectionRequest?.token ?? 0;

  workflowSelectionStore.patchSnapshot({ selectionRequest: { nodeIds, scope, token: previousToken + 1 } });
};

export const requestNodeSelection = (nodeIds: string[]): void => setNodeSelectionRequest(nodeIds);

/**
 * Selects one node and zooms the editor to it: at once in a mounted editor, else when the next one mounts. Callers show
 * the Workflow editor first; a scoped reveal goes to the center editor that the caller opened.
 */
export const revealWorkflowNode = (nodeId: string, scope?: WorkflowFitViewScope): void => {
  const previousFit = workflowFitViewRequestStore.getSnapshot().request;
  if (scope && previousFit?.scope.projectId === scope.projectId && previousFit.scope.workflowId === scope.workflowId) {
    clearWorkflowFitViewRequest();
  }
  setNodeSelectionRequest([nodeId], scope);
};

export const clearNodeSelectionRequest = (): void => {
  workflowSelectionStore.patchSnapshot({ selectionRequest: null });
};
