import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';

import type { WorkflowFitViewScope } from './flowInstanceStore';

/**
 * Share session selection outside the flow; editor events publish IDs while external requests ask the editor to select
 * and focus.
 */

export interface WorkflowSelectionSnapshot {
  hoveredNodeId: string | null;
  selectedNodeIds: string[];
  selectionRequest: { nodeId: string; scope: WorkflowFitViewScope; token: number } | null;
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

// The caller opens the center editor first. The target may still be waiting to mount there.
export const revealWorkflowNode = (nodeId: string, scope: WorkflowFitViewScope): void => {
  const previousToken = workflowSelectionStore.getSnapshot().selectionRequest?.token ?? 0;
  workflowSelectionStore.patchSnapshot({ selectionRequest: { nodeId, scope, token: previousToken + 1 } });
};

export const clearNodeSelectionRequest = (): void => {
  workflowSelectionStore.patchSnapshot({ selectionRequest: null });
};
