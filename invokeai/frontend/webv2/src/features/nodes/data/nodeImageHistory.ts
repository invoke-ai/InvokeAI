import type { NodeInvocationCompleteEvent } from '@features/nodes/core/executionContracts';

import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';

interface HistoryEntry {
  imageName: string;
  timestamp: number;
  itemId: number;
  invocationId: string;
  /** Image-producing executions observed for this node in this run; null once the run's counter was evicted. */
  sequence: number | null;
}

interface NodeHistory {
  entries: readonly HistoryEntry[];
  visible: readonly HistoryEntry[];
  counts: Map<number, number | null>;
  evictedThroughItem: number;
}

const MAX_NODES = 64;
const MAX_VISIBLE = 8;
const MAX_EVENTS = 64;
const MAX_RUNS = 16;
const EMPTY: readonly HistoryEntry[] = [];
const store = createExternalStoreCore(new Map<string, NodeHistory>());
const keyFor = (projectId: string, workflowId: string, nodeId: string) =>
  JSON.stringify([projectId, workflowId, nodeId]);

export const nodeImageHistory = {
  subscribe: store.subscribe,
  get(projectId: string, workflowId: string, nodeId: string): readonly HistoryEntry[] {
    return store.getSnapshot().get(keyFor(projectId, workflowId, nodeId))?.visible ?? EMPTY;
  },
};

export const recordNodeImage = (
  origin: { projectId: string; workflowId: string } | null,
  event: NodeInvocationCompleteEvent,
  imageName: string | undefined
): void => {
  const { invocation, item_id: itemId, timestamp } = event;
  if (
    !origin ||
    !imageName ||
    itemId === undefined ||
    timestamp === undefined ||
    !invocation?.id ||
    invocation.is_intermediate !== false
  ) {
    return;
  }

  const key = keyFor(origin.projectId, origin.workflowId, event.invocation_source_id);
  const current = store.getSnapshot();
  const history = current.get(key);
  const entries = history?.entries ?? EMPTY;
  if (entries.some((entry) => entry.itemId === itemId && entry.invocationId === invocation.id)) {
    return;
  }

  // Backend timestamps have one-second resolution. A stable tie-break means replay cannot push an evicted ID back in.
  const insertion = entries.findIndex(
    (entry) =>
      timestamp > entry.timestamp ||
      (timestamp === entry.timestamp &&
        (itemId > entry.itemId || (itemId === entry.itemId && invocation.id > entry.invocationId)))
  );
  if (insertion === -1 && entries.length === MAX_EVENTS) {
    return;
  }

  let evictedThroughItem = history?.evictedThroughItem ?? -1;
  const counts = new Map(history?.counts);
  const prior = counts.has(itemId) ? counts.get(itemId) : itemId > evictedThroughItem ? 0 : null;
  const sequence = typeof prior === 'number' ? prior + 1 : null;
  counts.delete(itemId);
  if (counts.size === MAX_RUNS) {
    const oldest = counts.keys().next();
    if (!oldest.done) {
      evictedThroughItem = Math.max(evictedThroughItem, oldest.value);
      counts.delete(oldest.value);
    }
  }
  counts.set(itemId, sequence);

  const entry = { imageName, invocationId: invocation.id, itemId, timestamp, sequence };
  const updated = [...entries];
  updated.splice(insertion === -1 ? entries.length : insertion, 0, entry);
  updated.length = Math.min(updated.length, MAX_EVENTS);
  // Prefer the most recently observed completion when thumbnails have identical timestamps.
  const visible = [entry, ...(history?.visible ?? EMPTY)]
    .sort((a, b) => b.timestamp - a.timestamp)
    .slice(0, MAX_VISIBLE);
  const next = new Map(current);
  next.delete(key);
  if (next.size >= MAX_NODES) {
    const oldest = next.keys().next();
    if (!oldest.done) {
      next.delete(oldest.value);
    }
  }
  next.set(key, { entries: updated, visible, counts, evictedThroughItem });
  store.setSnapshot(next);
};

registerAccountOwnedResource({
  name: 'node-output-history',
  clear: () => store.setSnapshot(new Map()),
});
