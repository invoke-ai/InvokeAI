import type { InvocationTemplates } from '@features/workflow/contracts';
import type { InternalNode, Rect, Transform } from '@xyflow/react';

import { getInvocationTemplatesSnapshot, subscribeInvocationTemplates } from '@features/workflow/react';
import { withWorkflowGroupBounds } from '@features/workflow/utility';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useStoreApi } from '@xyflow/react';
import { useEffectEvent, useRef } from 'react';

import type { WorkflowFlowEdge, WorkflowFlowNode } from './flowAdapters';

import { fitWorkflowBounds } from './fitWorkflowBounds';
import {
  clearWorkflowFitViewRequest,
  workflowFitViewRequestStore,
  WORKFLOW_FIT_PADDING,
  type WorkflowFitViewTarget,
  type WorkflowFlowInstance,
} from './flowInstanceStore';
import { UNMEASURED_WORKFLOW_NODE_SIZE } from './performanceConstants';
import { clearNodeSelectionRequest, workflowSelectionStore } from './selectionStore';

/** A node whose template exists renders as a placeholder card until its rebuilt data carries that template. */
const isAwaitingTemplate = (internal: InternalNode<WorkflowFlowNode>, templates: InvocationTemplates): boolean => {
  const { userNode } = internal.internals;

  return (
    userNode.type === 'invocation' &&
    userNode.data.template === null &&
    templates[userNode.data.documentNode.data.type] !== undefined
  );
};

/**
 * The bounds of exactly the target nodes once the flow shows them at their positions with their templates, measured
 * unless the graph is large; null while the flow still shows another document, an older position, a placeholder card,
 * or unmeasured nodes.
 */
const getWorkflowFitBounds = (
  nodeLookup: ReadonlyMap<string, InternalNode<WorkflowFlowNode>>,
  targets: readonly WorkflowFitViewTarget[],
  { allowUnmeasured, templates }: { allowUnmeasured: boolean; templates: InvocationTemplates }
): Rect | null => {
  if (targets.length === 0 || nodeLookup.size !== targets.length) {
    return null;
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const target of targets) {
    const internal = nodeLookup.get(target.id);
    const position = internal?.internals.positionAbsolute;

    if (
      !internal ||
      position?.x !== target.position.x ||
      position.y !== target.position.y ||
      isAwaitingTemplate(internal, templates)
    ) {
      return null;
    }

    const isMeasured = Boolean(internal.measured.width && internal.measured.height);

    if (!isMeasured && !allowUnmeasured) {
      return null;
    }

    const width = isMeasured ? internal.measured.width! : UNMEASURED_WORKFLOW_NODE_SIZE.width;
    const height = isMeasured ? internal.measured.height! : UNMEASURED_WORKFLOW_NODE_SIZE.height;

    minX = Math.min(minX, position.x);
    minY = Math.min(minY, position.y);
    maxX = Math.max(maxX, position.x + width);
    maxY = Math.max(maxY, position.y + height);
  }

  return { height: maxY - minY, width: maxX - minX, x: minX, y: minY };
};

interface WorkflowSelectionRequestRuntimeProps {
  /** The document's nodes when this editor opened without a remembered viewport; fitted once they are shown. */
  fitOnMount: readonly WorkflowFitViewTarget[] | null;
  flowInstance: WorkflowFlowInstance;
  frames?: readonly Rect[];
  isLargeGraph: boolean;
  projectId: string;
  reduceMotion: boolean;
  selectNodes: (nodeIds: string[]) => void;
  workflowId: string;
}

/** Applies outside selection and fit-view requests while a workflow flow instance is mounted. */
export const WorkflowSelectionRequestRuntime = ({
  fitOnMount,
  flowInstance,
  frames,
  isLargeGraph,
  projectId,
  reduceMotion,
  selectNodes,
  workflowId,
}: WorkflowSelectionRequestRuntimeProps) => {
  const store = useStoreApi<WorkflowFlowNode, WorkflowFlowEdge>();
  const pendingMountFit = useRef(fitOnMount);
  // The viewport the editor opened at; a move away from it before the mount fit lands is the user's, and wins.
  const mountTransform = useRef<Transform | null>(null);
  const settleFrame = useRef<number | null>(null);
  const applyRequestedSelection = useEffectEvent(() => {
    const selectionRequest = workflowSelectionStore.getSnapshot().selectionRequest;

    if (!selectionRequest) {
      return;
    }

    selectNodes(selectionRequest.nodeIds);
    void flowInstance.fitView({
      duration: reduceMotion ? 0 : 300,
      maxZoom: 1.25,
      nodes: selectionRequest.nodeIds.map((id) => ({ id })),
      padding: WORKFLOW_FIT_PADDING,
    });
    clearNodeSelectionRequest();
  });
  const getBounds = (targets: readonly WorkflowFitViewTarget[], groups?: readonly Rect[]): Rect | null => {
    if (!targets.length) {
      return withWorkflowGroupBounds(null, groups);
    }
    const templatesSnapshot = getInvocationTemplatesSnapshot();

    // Nodes rendered before templates load are placeholder cards that grow once their template arrives.
    if (templatesSnapshot.status === 'idle' || templatesSnapshot.status === 'loading') {
      return null;
    }

    const bounds = getWorkflowFitBounds(store.getState().nodeLookup, targets, {
      allowUnmeasured: isLargeGraph,
      templates: templatesSnapshot.templates,
    });
    return bounds && withWorkflowGroupBounds(bounds, groups);
  };
  const getRequestTargets = () => {
    const request = workflowFitViewRequestStore.getSnapshot().request;

    return request && request.scope.projectId === projectId && request.scope.workflowId === workflowId ? request : null;
  };
  // Each target is released before fitting: a zero-duration fit updates the flow store synchronously, which re-enters
  // here.
  const fitReadyTargets = useEffectEvent(() => {
    settleFrame.current = null;

    const mountTargets = pendingMountFit.current;
    const mountBounds = mountTargets ? getBounds(mountTargets, frames) : null;

    if (mountBounds) {
      pendingMountFit.current = null;
      void fitWorkflowBounds(flowInstance, mountBounds, store.getState(), 0);
    }

    const request = getRequestTargets();
    const requestBounds = request ? getBounds(request.nodes, request.visualGroups) : null;

    if (requestBounds) {
      clearWorkflowFitViewRequest();
      void fitWorkflowBounds(flowInstance, requestBounds, store.getState(), reduceMotion ? 0 : 300);
    }
  });
  // Targets are the document's nodes; the flow shows them only after React commits the rebuilt model (and, for a large
  // graph, its full mount). Rebuilt nodes keep their previous measured size until the resize observer runs, so a ready
  // target is fitted two frames later, from bounds read again then. Returns whether a fit is still pending.
  const applyRequestedFit = useEffectEvent((): boolean => {
    const { transform } = store.getState();

    if (pendingMountFit.current?.length === 0 && !frames?.length) {
      pendingMountFit.current = null;
    }

    if (pendingMountFit.current) {
      mountTransform.current ??= transform;

      if (mountTransform.current.some((value, index) => value !== transform[index])) {
        pendingMountFit.current = null;
      }
    }

    const request = getRequestTargets();

    if (request?.nodes.length === 0 && !request.visualGroups?.length) {
      clearWorkflowFitViewRequest();
    }

    const isReady =
      (pendingMountFit.current !== null && getBounds(pendingMountFit.current, frames) !== null) ||
      (request !== null && getBounds(request.nodes, request.visualGroups) !== null);

    if (isReady && settleFrame.current === null) {
      settleFrame.current = requestAnimationFrame(() => {
        settleFrame.current = requestAnimationFrame(fitReadyTargets);
      });
    }

    return pendingMountFit.current !== null || (request !== null && request.nodes.length > 0);
  });

  /* eslint-disable react-hooks/rules-of-hooks -- useMountEffect is the repository's explicit useEffect wrapper */
  useMountEffect(() => {
    // The flow store ticks on every node mount, measure, and drag frame; it is watched only while a fit waits on it.
    let unsubscribeFlow: (() => void) | null = null;
    const onFitInputChange = () => {
      const isPending = applyRequestedFit();

      if (isPending && !unsubscribeFlow) {
        unsubscribeFlow = store.subscribe(onFitInputChange);
      } else if (!isPending && unsubscribeFlow) {
        unsubscribeFlow();
        unsubscribeFlow = null;
      }
    };
    const pendingRequestTimer = window.setTimeout(() => {
      applyRequestedSelection();
      onFitInputChange();
    }, 0);
    const unsubscribeSelection = workflowSelectionStore.subscribe(applyRequestedSelection);
    const unsubscribeFitRequests = workflowFitViewRequestStore.subscribe(onFitInputChange);
    const unsubscribeTemplates = subscribeInvocationTemplates(onFitInputChange);

    if (pendingMountFit.current !== null || getRequestTargets() !== null) {
      unsubscribeFlow = store.subscribe(onFitInputChange);
    }

    return () => {
      window.clearTimeout(pendingRequestTimer);

      if (settleFrame.current !== null) {
        cancelAnimationFrame(settleFrame.current);
      }

      unsubscribeSelection();
      unsubscribeFitRequests();
      unsubscribeTemplates();
      unsubscribeFlow?.();
    };
  });
  /* eslint-enable react-hooks/rules-of-hooks */

  return null;
};
