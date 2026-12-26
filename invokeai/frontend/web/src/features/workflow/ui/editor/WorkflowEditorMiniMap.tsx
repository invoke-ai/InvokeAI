import type { Node } from '@xyflow/react';

import {
  FLOW_MINIMAP_ERROR_CLASS,
  FLOW_MINIMAP_RUNNING_CLASS,
  FlowMiniMap,
} from '@features/workflow/ui/graph-preview/FlowMiniMap';
import { useWorkflowUi } from '@features/workflow/ui/WorkflowUiContext';
import { useCallback, useMemo, useSyncExternalStore } from 'react';

import type { InvocationFlowNode as InvocationFlowNodeType } from './flowAdapters';

import { isInvocationFlowNodeInvalid } from './InvocationFlowNode';

type MinimapRunState = 'failed' | 'running';
type WorkflowNodeExecutionPort = ReturnType<typeof useWorkflowUi>['nodeExecution'];
type WorkflowProjectPort = ReturnType<typeof useWorkflowUi>['project'];

const toMinimapRunState = (status: string | undefined): MinimapRunState | null =>
  status === 'running' || status === 'failed' ? status : null;

/**
 * The running and failed nodes of this editor, as one map that changes only when a node enters or leaves one of those
 * states: a progress tick checks its own node, and a project edit checks only whether the run still belongs here.
 */
const areSameRunStates = (a: ReadonlyMap<string, MinimapRunState>, b: ReadonlyMap<string, MinimapRunState>) =>
  a.size === b.size && [...a].every(([nodeId, state]) => b.get(nodeId) === state);

const createMinimapRunStatesSource = (
  nodeExecution: WorkflowNodeExecutionPort,
  project: WorkflowProjectPort,
  nodeIds: readonly string[]
) => {
  let isOwnRun = false;
  let states: Map<string, MinimapRunState> = new Map();

  const readIsOwnRun = () => {
    const origin = nodeExecution.getOrigin();
    const snapshot = project.getSnapshot();

    return Boolean(origin && origin.projectId === snapshot.id && origin.workflowId === snapshot.activeWorkflowId);
  };
  // Keeps the current map when nothing changed, so a full read never renders the minimap by itself.
  const readAll = (): boolean => {
    isOwnRun = readIsOwnRun();
    const next = new Map<string, MinimapRunState>();

    if (isOwnRun) {
      for (const nodeId of nodeIds) {
        const state = toMinimapRunState(nodeExecution.get(nodeId)?.status);

        if (state) {
          next.set(nodeId, state);
        }
      }
    }

    if (areSameRunStates(states, next)) {
      return false;
    }

    states = next;
    return true;
  };

  readAll();

  const subscribe = (listener: () => void) => {
    const onNodeChange = (nodeId: string) => {
      const state = isOwnRun ? toMinimapRunState(nodeExecution.get(nodeId)?.status) : null;

      if ((states.get(nodeId) ?? null) === state) {
        return;
      }

      states = new Map(states);

      if (state) {
        states.set(nodeId, state);
      } else {
        states.delete(nodeId);
      }

      listener();
    };
    const onOwnerChange = () => {
      if (readAll()) {
        listener();
      }
    };
    const unsubscribers = [
      ...nodeIds.map((nodeId) => nodeExecution.subscribe(nodeId, () => onNodeChange(nodeId))),
      nodeExecution.subscribeOrigin(onOwnerChange),
      project.subscribe(() => {
        if (readIsOwnRun() !== isOwnRun) {
          onOwnerChange();
        }
      }),
    ];

    // Catches changes between the first read and this subscription.
    onOwnerChange();

    return () => unsubscribers.forEach((unsubscribe) => unsubscribe());
  };

  return { getSnapshot: () => states, subscribe };
};

const useMinimapRunStates = (nodeIds: readonly string[]): ReadonlyMap<string, MinimapRunState> => {
  const { nodeExecution, project } = useWorkflowUi();
  const source = useMemo(
    () => createMinimapRunStatesSource(nodeExecution, project, nodeIds),
    [nodeExecution, nodeIds, project]
  );

  return useSyncExternalStore(source.subscribe, source.getSnapshot, source.getSnapshot);
};

/**
 * The editor's minimap: invalid and failed nodes in the error tone, the running node in the accent tone. `nodeIds` are
 * the document's invocation nodes, which the editor derives only when the node set changes, not on every drag frame.
 */
export const WorkflowEditorMiniMap = ({ nodeIds }: { nodeIds: readonly string[] }) => {
  const runStates = useMinimapRunStates(nodeIds);
  const nodeClassName = useCallback(
    (node: Node) => {
      if (node.type !== 'invocation') {
        return '';
      }

      const runState = runStates.get(node.id);

      return runState === 'running'
        ? FLOW_MINIMAP_RUNNING_CLASS
        : runState === 'failed' || isInvocationFlowNodeInvalid((node as InvocationFlowNodeType).data)
          ? FLOW_MINIMAP_ERROR_CLASS
          : '';
    },
    [runStates]
  );

  return <FlowMiniMap nodeClassName={nodeClassName} />;
};
