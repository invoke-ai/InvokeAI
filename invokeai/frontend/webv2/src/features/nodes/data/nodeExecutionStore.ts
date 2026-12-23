import type {
  NodeInvocationCompleteEvent,
  NodeInvocationErrorEvent,
  NodeInvocationStartedEvent,
} from '@features/nodes/core/executionContracts';

import { getFirstOutputImageName } from '@platform/core/outputImages';
import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore, createKeyedTransientStore } from '@platform/state/externalStore';

/** Transient execution state outside the workbench reducer; per-source-node subscriptions isolate frequent renders. */

export type NodeExecutionStatus = 'running' | 'completed' | 'failed';

/** How the queue item that was running these nodes ended. */
export type NodeExecutionOutcome = 'completed' | 'failed' | 'canceled';

export interface NodeExecutionState {
  status: NodeExecutionStatus;
  /** 0..1, or null while indeterminate. Only meaningful while running. */
  progress: number | null;
  progressMessage: string | null;
  /** The node's most recent image output, when it produced one. */
  outputImageName: string | null;
  previousOutputImageName?: string;
  /** The node's most recent invocation result in the current run (a loop body runs many times). */
  latestOutput: unknown;
  error: string | null;
}

/** The project workflow whose run the store reflects; editors showing another copy ignore the node states. */
export interface NodeExecutionOrigin {
  projectId: string;
  workflowId: string;
}

const stateByNodeId = createKeyedTransientStore<string, NodeExecutionState>();
const originStore = createExternalStore<{ origin: NodeExecutionOrigin | null }>({ origin: null });

// Run state resets between queue items. Retain only the latest pair of distinct saved images per source node.
const savedImages = new Map<string, { current: string; previous?: string; timestamp: number }>();
const MAX_IMAGE_PAIRS = 64;

export const nodeExecutionStore = {
  clearAll(): void {
    stateByNodeId.clear();
    if (originStore.getSnapshot().origin !== null) {
      originStore.setSnapshot({ origin: null });
    }
  },
  getOrigin(): NodeExecutionOrigin | null {
    return originStore.getSnapshot().origin;
  },
  setOrigin(origin: NodeExecutionOrigin | null): void {
    const current = originStore.getSnapshot().origin;
    if (current?.projectId !== origin?.projectId || current?.workflowId !== origin?.workflowId) {
      originStore.setSnapshot({ origin });
    }
  },
  subscribeOrigin(listener: () => void): () => void {
    return originStore.subscribe(listener);
  },
  get(nodeId: string): NodeExecutionState | null {
    return stateByNodeId.get(nodeId) ?? null;
  },
  subscribe(nodeId: string, listener: () => void): () => void {
    return stateByNodeId.subscribeKey(nodeId, listener);
  },
  completed(event: NodeInvocationCompleteEvent): void {
    const imageName = getFirstOutputImageName(event.result);
    const { origin } = originStore.getSnapshot();
    let previousOutputImageName: string | undefined;
    if (origin && imageName && event.invocation?.is_intermediate === false && event.timestamp !== undefined) {
      const key = JSON.stringify([origin.projectId, origin.workflowId, event.invocation_source_id]);
      const pair = savedImages.get(key);
      // A replayed completion must not replace either the displayed output or its comparison target.
      if (pair && event.timestamp < pair.timestamp) {
        return;
      }

      previousOutputImageName = pair?.current === imageName ? pair.previous : pair?.current;
      savedImages.delete(key);
      savedImages.set(key, { current: imageName, previous: previousOutputImageName, timestamp: event.timestamp });
      if (savedImages.size > MAX_IMAGE_PAIRS) {
        const oldest = savedImages.keys().next();
        if (!oldest.done) {
          savedImages.delete(oldest.value);
        }
      }
    }

    stateByNodeId.set(event.invocation_source_id, {
      error: null,
      outputImageName: imageName ?? null,
      previousOutputImageName,
      latestOutput: event.result,
      progress: null,
      progressMessage: null,
      status: 'completed',
    });
  },
  failed(event: NodeInvocationErrorEvent): void {
    const previous = stateByNodeId.get(event.invocation_source_id);

    stateByNodeId.set(event.invocation_source_id, {
      error: event.error_message,
      outputImageName: previous?.outputImageName ?? null,
      latestOutput: previous?.latestOutput ?? null,
      progress: null,
      progressMessage: null,
      status: 'failed',
    });
  },
  progress(nodeId: string, percentage: number | null, message: string): void {
    const previous = stateByNodeId.get(nodeId);

    stateByNodeId.set(nodeId, {
      error: null,
      outputImageName: previous?.outputImageName ?? null,
      latestOutput: previous?.latestOutput ?? null,
      progress: percentage,
      progressMessage: message,
      status: 'running',
    });
  },
  /**
   * The queue item running these nodes reached a terminal state: a node still marked running finished with it, or never
   * will (its failure/cancel event was lost or never sent).
   */
  settleRunning(nodeIds: Iterable<string>, outcome: NodeExecutionOutcome, error?: string): void {
    for (const nodeId of nodeIds) {
      const state = stateByNodeId.get(nodeId);

      if (state?.status !== 'running') {
        continue;
      }

      if (outcome === 'completed') {
        stateByNodeId.set(nodeId, { ...state, progress: null, progressMessage: null, status: 'completed' });
      } else if (outcome === 'failed') {
        stateByNodeId.set(nodeId, {
          ...state,
          error: error ?? state.error,
          progress: null,
          progressMessage: null,
          status: 'failed',
        });
      } else {
        stateByNodeId.delete(nodeId);
      }
    }
  },
  started(event: NodeInvocationStartedEvent): void {
    const previous = stateByNodeId.get(event.invocation_source_id);

    stateByNodeId.set(event.invocation_source_id, {
      error: null,
      outputImageName: previous?.outputImageName ?? null,
      latestOutput: previous?.latestOutput ?? null,
      progress: null,
      progressMessage: null,
      status: 'running',
    });
  },
};

export interface NodeExecutionSink {
  clearAll(): void;
  completed(event: NodeInvocationCompleteEvent): void;
  failed(event: NodeInvocationErrorEvent): void;
  get(nodeId: string): NodeExecutionState | null;
  getOrigin(): NodeExecutionOrigin | null;
  setOrigin(origin: NodeExecutionOrigin | null): void;
  subscribeOrigin(listener: () => void): () => void;
  progress(nodeId: string, percentage: number | null, message: string): void;
  settleRunning(nodeIds: Iterable<string>, outcome: NodeExecutionOutcome, error?: string): void;
  started(event: NodeInvocationStartedEvent): void;
  subscribe(nodeId: string, listener: () => void): () => void;
}

registerAccountOwnedResource({
  clear: () => {
    nodeExecutionStore.clearAll();
    savedImages.clear();
  },
  name: 'node-execution',
});

export const useNodeExecutionState = (nodeId: string): NodeExecutionState | null =>
  stateByNodeId.useValue(nodeId) ?? null;
