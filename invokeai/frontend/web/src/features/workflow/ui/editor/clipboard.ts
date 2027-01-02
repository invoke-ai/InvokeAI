import type { ProjectGraphState, WorkflowNode, XYPosition } from '@features/workflow/contracts';

import {
  cloneWorkflowGraphElements,
  getWorkflowGraphSelection,
  type WorkflowGraphElements,
  type WorkflowGraphSelection,
} from '@features/workflow/utility';
import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';

/** Where a pasted group lands: its top-left node position, or the middle of its node positions, at `point`. */
export interface WorkflowPastePlacement {
  align: 'center' | 'top-left';
  point: XYPosition;
}

const EMPTY_SNAPSHOT: WorkflowGraphSelection = { edges: [], incomingEdges: [], nodes: [] };

const clipboardStore = createExternalStore<WorkflowGraphSelection>(EMPTY_SNAPSHOT);

const PASTE_OFFSET = { x: 32, y: 32 };

export const clearWorkflowClipboard = (): void => {
  clipboardStore.setSnapshot(EMPTY_SNAPSHOT);
};

registerAccountOwnedResource({
  clear: clearWorkflowClipboard,
  name: 'workflow-clipboard',
});

export const copyNodesToClipboard = (document: ProjectGraphState, nodeIds: string[]): number | null => {
  const selectedIds = new Set(nodeIds);
  const selection = getWorkflowGraphSelection(document, selectedIds);
  if (!selection) {
    return null;
  }
  if (selection.nodes.length > 0) {
    clipboardStore.setSnapshot(structuredClone(selection));
  }

  return selection.nodes.filter(({ id }) => selectedIds.has(id)).length;
};

export const hasClipboardNodes = (): boolean => clipboardStore.getSnapshot().nodes.length > 0;

export const useHasClipboardNodes = (): boolean => clipboardStore.useSelector((snapshot) => snapshot.nodes.length > 0);

const getPlacementOffset = (nodes: WorkflowNode[], placement: WorkflowPastePlacement | undefined): XYPosition => {
  if (!placement || !nodes.length) {
    return PASTE_OFFSET;
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const { position } of nodes) {
    minX = Math.min(minX, position.x);
    minY = Math.min(minY, position.y);
    maxX = Math.max(maxX, position.x);
    maxY = Math.max(maxY, position.y);
  }

  const anchor = placement.align === 'center' ? { x: (minX + maxX) / 2, y: (minY + maxY) / 2 } : { x: minX, y: minY };

  return { x: placement.point.x - anchor.x, y: placement.point.y - anchor.y };
};

/**
 * Assign fresh IDs and place the group (a fixed offset from the original without a placement). With connections, edges
 * that fed the copied nodes from outside feed the pasted copies from the same sources.
 */
export const buildPasteElements = (
  options: { placement?: WorkflowPastePlacement; withConnections?: boolean } = {}
): WorkflowGraphElements => {
  const selection = clipboardStore.getSnapshot();
  const offset = getPlacementOffset(selection.nodes, options.placement);
  return cloneWorkflowGraphElements(selection, offset, options.withConnections);
};

/** Clone-in-place for the given nodes (and their internal edges) without touching the clipboard. */
export const buildDuplicateElements = (
  document: ProjectGraphState,
  nodeIds: string[]
): WorkflowGraphElements | null => {
  const selection = getWorkflowGraphSelection(document, new Set(nodeIds), 'duplicate');
  return selection && cloneWorkflowGraphElements(selection, PASTE_OFFSET);
};
