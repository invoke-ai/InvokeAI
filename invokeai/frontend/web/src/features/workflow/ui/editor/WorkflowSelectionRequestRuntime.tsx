import type { InvocationTemplates } from '@features/workflow/contracts';
import type { WorkflowRegion } from '@features/workflow/ui/contracts';
import type { InternalNode, Rect, Transform } from '@xyflow/react';

import { getInvocationTemplatesSnapshot, subscribeInvocationTemplates } from '@features/workflow/react';
import { withWorkflowGroupBounds } from '@features/workflow/utility';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useStoreApi } from '@xyflow/react';
import { useEffectEvent, useRef, type RefObject } from 'react';

import type { WorkflowFlowEdge, WorkflowFlowNode } from './flowAdapters';

import { fitWorkflowBounds } from './fitWorkflowBounds';
import {
  clearWorkflowFitViewRequest,
  workflowFitViewRequestStore,
  type WorkflowFitViewTarget,
  type WorkflowFlowInstance,
} from './flowInstanceStore';
import { UNMEASURED_WORKFLOW_NODE_SIZE } from './performanceConstants';
import { clearNodeSelectionRequest, workflowSelectionStore, type WorkflowSelectionSnapshot } from './selectionStore';

const getSettledTemplates = (): InvocationTemplates | null => {
  const { status, templates } = getInvocationTemplatesSnapshot();
  return status === 'idle' || status === 'loading' ? null : templates;
};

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

// Rebuilt cards retain their old measurements until the resize observer runs. Read their bounds again two frames later.
const useScheduleFit = () => {
  const frame = useRef<number | null>(null);
  useMountEffect(() => () => {
    if (frame.current !== null) {
      cancelAnimationFrame(frame.current);
      frame.current = null;
    }
  });
  return (fit: () => void) => {
    if (frame.current === null) {
      frame.current = requestAnimationFrame(() => {
        frame.current = requestAnimationFrame(() => {
          frame.current = null;
          fit();
        });
      });
    }
  };
};

interface WorkflowSelectionRequestRuntimeProps {
  documentNodes: readonly { id: string }[];
  region: WorkflowRegion;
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
  documentNodes,
  region,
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
  const revealRequest = workflowSelectionStore.useSelector(({ selectionRequest }) =>
    region === 'center' ? selectionRequest : null
  );
  const getBounds = (targets: readonly WorkflowFitViewTarget[], groups?: readonly Rect[]): Rect | null => {
    if (!targets.length) {
      return withWorkflowGroupBounds(null, groups);
    }
    const templates = getSettledTemplates();
    if (!templates) {
      return null;
    }

    const bounds = getWorkflowFitBounds(store.getState().nodeLookup, targets, {
      allowUnmeasured: isLargeGraph,
      templates,
    });
    return bounds && withWorkflowGroupBounds(bounds, groups);
  };
  const getRequestTargets = () => {
    const request = workflowFitViewRequestStore.getSnapshot().request;

    return request && request.scope.projectId === projectId && request.scope.workflowId === workflowId ? request : null;
  };
  // Each target is released before fitting: a zero-duration fit updates the flow store synchronously, which re-enters
  // here.
  const scheduleFit = useScheduleFit();
  const fitReadyTargets = useEffectEvent(() => {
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

    if (isReady) {
      scheduleFit(fitReadyTargets);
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
    const pendingRequestTimer = window.setTimeout(onFitInputChange, 0);
    const unsubscribeFitRequests = workflowFitViewRequestStore.subscribe(onFitInputChange);
    const unsubscribeTemplates = subscribeInvocationTemplates(onFitInputChange);

    if (pendingMountFit.current !== null || getRequestTargets() !== null) {
      unsubscribeFlow = store.subscribe(onFitInputChange);
    }

    return () => {
      window.clearTimeout(pendingRequestTimer);

      unsubscribeFitRequests();
      unsubscribeTemplates();
      unsubscribeFlow?.();
    };
  });
  /* eslint-enable react-hooks/rules-of-hooks */

  if (!revealRequest) {
    return null;
  }

  const { nodeId, scope } = revealRequest;
  const hasTarget =
    scope.projectId === projectId &&
    scope.workflowId === workflowId &&
    documentNodes.some((node) => node.id === nodeId);
  // Recheck on deletion even if the flow never mounted the requested node.
  return (
    <PendingNodeReveal
      key={`${revealRequest.token}:${hasTarget}`}
      flowInstance={flowInstance}
      isLargeGraph={isLargeGraph}
      nodeId={hasTarget ? nodeId : null}
      pendingMountFit={pendingMountFit}
      reduceMotion={reduceMotion}
      revealRequest={revealRequest}
      selectNodes={selectNodes}
    />
  );
};

type PendingNodeRevealProps = Pick<
  WorkflowSelectionRequestRuntimeProps,
  'flowInstance' | 'isLargeGraph' | 'reduceMotion' | 'selectNodes'
> & {
  nodeId: string | null;
  pendingMountFit: RefObject<WorkflowSelectionRequestRuntimeProps['fitOnMount']>;
  revealRequest: NonNullable<WorkflowSelectionSnapshot['selectionRequest']>;
};

const PendingNodeReveal = ({
  flowInstance,
  isLargeGraph,
  nodeId,
  pendingMountFit,
  reduceMotion,
  revealRequest,
  selectNodes,
}: PendingNodeRevealProps) => {
  const store = useStoreApi<WorkflowFlowNode, WorkflowFlowEdge>();
  const scheduleFit = useScheduleFit();
  const getReadyTarget = () => {
    if (!nodeId || workflowSelectionStore.getSnapshot().selectionRequest !== revealRequest) {
      return;
    }
    const templates = getSettledTemplates();
    const target = store.getState().nodeLookup.get(nodeId);
    if (
      !templates ||
      !target ||
      isAwaitingTemplate(target, templates) ||
      (!isLargeGraph && (!target.measured.width || !target.measured.height))
    ) {
      return;
    }

    return target;
  };
  const reveal = useEffectEvent(() => {
    const target = getReadyTarget();
    if (!target) {
      return;
    }
    const flow = store.getState();
    clearNodeSelectionRequest();
    selectNodes([target.id]);
    const { x, y } = target.internals.positionAbsolute;
    void fitWorkflowBounds(
      flowInstance,
      {
        height: target.measured.height || UNMEASURED_WORKFLOW_NODE_SIZE.height,
        width: target.measured.width || UNMEASURED_WORKFLOW_NODE_SIZE.width,
        x,
        y,
      },
      { ...flow, maxZoom: Math.min(flow.maxZoom, 1.25) },
      reduceMotion ? 0 : 300
    );
  });

  const scheduleReveal = useEffectEvent(() => {
    if (getReadyTarget()) {
      scheduleFit(reveal);
    }
  });

  /* eslint-disable react-hooks/rules-of-hooks -- useMountEffect is the repository's explicit useEffect wrapper */
  useMountEffect(() => {
    if (workflowSelectionStore.getSnapshot().selectionRequest !== revealRequest) {
      return;
    }
    // A different document or a deleted target invalidates the jump, even if the user returns later.
    if (!nodeId) {
      clearNodeSelectionRequest();
      return;
    }

    pendingMountFit.current = null;
    const fit = workflowFitViewRequestStore.getSnapshot().request;
    if (
      fit &&
      fit.scope.projectId === revealRequest.scope.projectId &&
      fit.scope.workflowId === revealRequest.scope.workflowId
    ) {
      clearWorkflowFitViewRequest();
    }

    scheduleReveal();
    const unsubscribeFlow = store.subscribe(scheduleReveal);
    const unsubscribeTemplates = subscribeInvocationTemplates(scheduleReveal);
    return () => {
      unsubscribeFlow();
      unsubscribeTemplates();
    };
  });
  /* eslint-enable react-hooks/rules-of-hooks */
  return null;
};
