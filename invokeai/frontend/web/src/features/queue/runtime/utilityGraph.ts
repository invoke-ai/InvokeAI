/** Isolated utility graphs with unique origins; subscribe before enqueue, and abort or timeout best-effort cancels. */

import type { QueueBackendGraph } from '@features/queue/core/types';
import type {
  InvocationCompleteEvent,
  QueueItemsCanceledEvent,
  QueueItemStatusChangedEvent,
} from '@features/queue/data/events';
import type { SocketHub } from '@platform/transport/socketHub';

import { buildUtilityQueueItemOrigin } from '@features/queue/data/events';
import { cancelQueueItems, getQueueItem } from '@features/queue/data/serverApi';
import { enqueueUtility } from '@features/queue/data/submissionApi';
import { createUuid } from '@platform/browser/randomUuid';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { ApiError, getApiErrorMessage } from '@platform/transport/http';

/** No universal deadline: model downloads, queue waits and calibration can legitimately take hours. */
export const DEFAULT_UTILITY_QUEUE_TIMEOUT_MS = 0;

export const DEFAULT_UTILITY_RECONCILE_RETRY_POLICY = { delayMs: 100, maxAttempts: 3 } as const;

export class UtilityQueueError extends Error {
  readonly reason:
    | 'failed'
    | 'canceled'
    | 'timeout'
    | 'aborted'
    | 'removed'
    | 'no-output'
    | 'enqueue'
    | 'reconcile'
    | 'setup';

  constructor(reason: UtilityQueueError['reason'], message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'UtilityQueueError';
    this.reason = reason;
  }
}

export type UtilityEnqueue = (request: {
  graph: QueueBackendGraph;
  origin: string;
  idempotencyKey: string;
  prepend?: boolean;
}) => Promise<{ itemIds: number[]; enqueued: number; acknowledge?: () => void }>;

export type UtilityCancel = (itemIds: number[]) => Promise<void>;

type UtilityImageOutput = { height: number; imageName: string; width: number };

const inspectUtilityEnqueueResult = (result: unknown) => {
  const response = result as { itemIds?: unknown; enqueued?: unknown } | null;
  const rawItemIds = Array.isArray(response?.itemIds) ? response.itemIds : [];
  const itemIds = [
    ...new Set(
      rawItemIds.filter(
        (id): id is number => typeof id === 'number' && Number.isFinite(id) && Number.isInteger(id) && id > 0
      )
    ),
  ];
  const enqueued = response?.enqueued;
  const valid =
    Number.isInteger(enqueued) &&
    (enqueued as number) > 0 &&
    itemIds.length === rawItemIds.length &&
    itemIds.length === enqueued;
  return { itemIds, result: valid ? { enqueued: enqueued as number, itemIds } : null };
};

export type UtilityCompletedOutputReconciler = (
  itemIds: number[],
  outputNodeId?: string,
  signal?: AbortSignal,
  resultNodeIds?: readonly string[]
) => Promise<(UtilityImageOutput & { results?: Record<string, unknown> }) | null>;

export interface UtilityReconcileRetryPolicy {
  delayMs: number;
  maxAttempts: number;
}

export type UtilityReconcileRetryScheduler = (callback: () => void, delayMs: number) => () => void;

export type UtilityReconcileErrorClassifier = (cause: unknown) => 'retry' | 'fail';

export const classifyUtilityReconcileError: UtilityReconcileErrorClassifier = (cause) => {
  if (cause instanceof TypeError || (cause instanceof DOMException && cause.name === 'TimeoutError')) {
    return 'retry';
  }
  if (cause instanceof ApiError) {
    return cause.status === 408 || cause.status === 429 || (cause.status >= 500 && cause.status <= 599)
      ? 'retry'
      : 'fail';
  }
  return 'fail';
};

const scheduleUtilityReconcileRetry: UtilityReconcileRetryScheduler = (callback, delayMs) => {
  const timer = setTimeout(callback, delayMs);
  return () => clearTimeout(timer);
};

export type UtilityGraphExecutionStatus = 'pending' | 'in_progress';

export interface RunUtilityGraphOptions {
  /** Observed state for this utility only; never inferred before enqueue acceptance. */
  onStatus?: (status: UtilityGraphExecutionStatus) => void;
  prepend?: boolean;
  graph: QueueBackendGraph;
  /** Defaults to the first image-bearing completion for our origin. */
  outputNodeId?: string;
  /** Nodes whose raw results are returned too; the run resolves only with all of them. */
  resultNodeIds?: readonly string[];
  /** Raw listeners survive socket recreation; clears, bulk cancels or deletes and reconnects re-read the item. */
  hub: UtilityHub;
  enqueue?: UtilityEnqueue;
  cancel?: UtilityCancel;
  readItemStatus?: UtilityItemStatusReader;
  /** `0` disables. */
  timeoutMs?: number;
  /** Cancels the await and best-effort cancels accepted backend items. */
  signal?: AbortSignal;
  createId?: () => string;
  reconcileCompletedOutput?: UtilityCompletedOutputReconciler;
  reconcileRetryPolicy?: UtilityReconcileRetryPolicy;
  scheduleReconcileRetry?: UtilityReconcileRetryScheduler;
  classifyReconcileError?: UtilityReconcileErrorClassifier;
}

export interface UtilityGraphResult {
  height: number;
  imageName: string;
  origin: string;
  width: number;
  /** Present when `resultNodeIds` was given: each node's raw result by node id. */
  results?: Readonly<Record<string, unknown>>;
}

const extractImageOutput = (result: InvocationCompleteEvent['result'] | undefined): UtilityImageOutput | null => {
  const output = result as { height?: unknown; image?: { image_name?: unknown }; width?: unknown } | undefined;
  if (
    typeof output?.image?.image_name !== 'string' ||
    typeof output.width !== 'number' ||
    !Number.isFinite(output.width) ||
    !Number.isInteger(output.width) ||
    output.width <= 0 ||
    typeof output.height !== 'number' ||
    !Number.isFinite(output.height) ||
    !Number.isInteger(output.height) ||
    output.height <= 0
  ) {
    return null;
  }
  return { height: output.height, imageName: output.image.image_name, width: output.width };
};

export const reconcileUtilityCompletedOutput: UtilityCompletedOutputReconciler = async (
  itemIds,
  outputNodeId,
  signal,
  resultNodeIds = []
) => {
  const owner = captureAccountScope();
  let image: UtilityImageOutput | null = null;
  const nodeResults: Record<string, unknown> = {};
  const complete = () => {
    if (!image || resultNodeIds.some((nodeId) => !(nodeId in nodeResults))) {
      return null;
    }
    return resultNodeIds.length > 0 ? { ...image, results: nodeResults } : image;
  };
  for (const itemId of itemIds) {
    if (!isAccountScopeCurrent(owner)) {
      throw new Error('Utility account scope expired.');
    }
    const item = await getQueueItem(
      itemId,
      AbortSignal.any([owner.signal, AbortSignal.timeout(10_000), ...(signal ? [signal] : [])])
    );
    if (!isAccountScopeCurrent(owner)) {
      throw new Error('Utility account scope expired.');
    }
    if (
      !item ||
      typeof item !== 'object' ||
      item.item_id !== itemId ||
      !item.session ||
      typeof item.session !== 'object' ||
      !item.session.results ||
      typeof item.session.results !== 'object' ||
      Array.isArray(item.session.results) ||
      (item.session.prepared_source_mapping !== undefined &&
        (typeof item.session.prepared_source_mapping !== 'object' ||
          item.session.prepared_source_mapping === null ||
          Array.isArray(item.session.prepared_source_mapping)))
    ) {
      throw new Error(`Queue item ${itemId} returned malformed reconciliation data.`);
    }
    const results = item.session?.results ?? {};
    const preparedSourceMapping = item.session?.prepared_source_mapping ?? {};
    for (const [preparedNodeId, result] of Object.entries(results)) {
      const nodeId = preparedSourceMapping[preparedNodeId] ?? preparedNodeId;
      if (resultNodeIds.includes(nodeId)) {
        nodeResults[nodeId] = result;
      }
      if (image || (outputNodeId && nodeId !== outputNodeId)) {
        continue;
      }
      image = extractImageOutput(result as InvocationCompleteEvent['result']);
      if (!image && outputNodeId) {
        throw new Error(`Queue item ${itemId} returned malformed output for node ${outputNodeId}.`);
      }
    }
    const output = complete();
    if (output) {
      return output;
    }
  }
  return null;
};

/** Overlapping reads coalesce; an open item re-arms the timer. */
export const DEFAULT_UTILITY_RECONCILE_INTERVAL_MS = 15_000;

/** `null` for completion, the error for failure or cancellation, `undefined` while open. */
const toTerminalUtilityOutcome = (
  status: QueueItemStatusChangedEvent['status'],
  errorMessage: unknown,
  errorType: unknown
): UtilityQueueError | null | undefined => {
  if (status === 'completed') {
    return null;
  }
  if (status === 'failed') {
    const message = typeof errorMessage === 'string' ? errorMessage.trim() : '';
    const type = typeof errorType === 'string' ? errorType.trim() : '';
    return new UtilityQueueError('failed', message || type || 'The utility graph failed.');
  }
  if (status === 'canceled') {
    return new UtilityQueueError('canceled', 'The utility graph was canceled.');
  }
  return undefined;
};

/** Reads one accepted item's status when a socket event may have been missed; rejects with a 404 once it is gone. */
export type UtilityItemStatusReader = (
  itemId: number,
  signal?: AbortSignal
) => Promise<{ status: QueueItemStatusChangedEvent['status']; errorMessage?: unknown; errorType?: unknown }>;

const readUtilityItemStatus: UtilityItemStatusReader = async (itemId, signal) => {
  const owner = captureAccountScope();
  const requestSignal = AbortSignal.any([owner.signal, AbortSignal.timeout(10_000), ...(signal ? [signal] : [])]);
  const item = await getQueueItem(itemId, requestSignal);
  if (
    !item ||
    typeof item !== 'object' ||
    item.item_id !== itemId ||
    !['pending', 'in_progress', 'waiting', 'completed', 'failed', 'canceled'].includes(item.status)
  ) {
    throw new UtilityQueueError('reconcile', `Queue item ${itemId} returned malformed status data.`);
  }
  return { errorMessage: item.error_message, errorType: item.error_type, status: item.status };
};

/** The socket hub a utility watch needs; a reconnect is only observable when it can report connection changes. */
type UtilityHub = Pick<SocketHub, 'on'> & Partial<Pick<SocketHub, 'onConnectionChange'>>;

interface UtilityItemWatch {
  /** Records the accepted item ids and runs any read requested before they were known. */
  accept: (itemIds: number[]) => void;
  detach: () => void;
  read: () => Promise<void>;
}

/** `queue_items_canceled` carries only the owner's ids, so clears, bulk cancels or deletes and reconnects re-read. */
const watchUtilityItems = ({
  hub,
  onOutcome,
  onStatus,
  origin,
  readItemStatus,
}: {
  hub: UtilityHub;
  onOutcome: (error: UtilityQueueError | null) => void;
  onStatus?: (status: UtilityGraphExecutionStatus) => void;
  origin: string;
  readItemStatus: UtilityItemStatusReader;
}): UtilityItemWatch => {
  let detached = false;
  let itemIds: number[] = [];
  let readRequestedBeforeAccept = false;
  let pendingRead: Promise<void> | undefined;
  let readAgain = false;
  const reads = new AbortController();
  const readFailures = new Map<number, { count: number; firstAt: number }>();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const detachers: Array<() => void> = [];

  const detach = (): void => {
    detached = true;
    reads.abort();
    readFailures.clear();
    clearTimeout(timer);
    for (const detachListener of detachers.splice(0)) {
      try {
        detachListener();
      } catch {
        // Settlement must not depend on the listeners detaching cleanly.
      }
    }
  };

  const readItems = async (): Promise<void> => {
    for (const itemId of itemIds) {
      if (detached) {
        return;
      }
      try {
        const item = await readItemStatus(itemId, reads.signal);
        readFailures.delete(itemId);
        if (!detached && (item.status === 'pending' || item.status === 'in_progress')) {
          onStatus?.(item.status);
        }
        const outcome = detached ? undefined : toTerminalUtilityOutcome(item.status, item.errorMessage, item.errorType);
        if (outcome !== undefined) {
          onOutcome(outcome);
          return;
        }
      } catch (cause) {
        if (!detached && cause instanceof UtilityQueueError) {
          onOutcome(cause);
          return;
        }
        if (!detached && cause instanceof ApiError && cause.status === 404) {
          // A queue clear or bulk delete removes a pending item without a terminal event.
          onOutcome(new UtilityQueueError('removed', 'The utility graph item was removed from the queue.', cause));
          return;
        }
        if (!detached) {
          const previous = readFailures.get(itemId);
          const failures = { count: (previous?.count ?? 0) + 1, firstAt: previous?.firstAt ?? Date.now() };
          readFailures.set(itemId, failures);
          // Event bursts cannot exhaust the health budget before two polling intervals have elapsed.
          if (failures.count >= 3 && Date.now() - failures.firstAt >= 2 * DEFAULT_UTILITY_RECONCILE_INTERVAL_MS) {
            onOutcome(
              new UtilityQueueError(
                'reconcile',
                'Utility status could not be read repeatedly. Backend work may still be running.',
                cause
              )
            );
            return;
          }
        }
      }
    }
  };

  const read = (): Promise<void> => {
    readAgain = true;
    if (!pendingRead) {
      pendingRead = (async () => {
        try {
          do {
            readAgain = false;
            await readItems();
            if (detached) {
              return;
            }
          } while (readAgain);
        } finally {
          pendingRead = undefined;
        }
      })();
    }
    return pendingRead;
  };
  const armTimer = (): void => {
    if (detached) {
      return;
    }
    timer = setTimeout(() => {
      void read().then(armTimer);
    }, DEFAULT_UTILITY_RECONCILE_INTERVAL_MS);
  };

  const requestRead = (): void => {
    if (itemIds.length === 0) {
      // The event raced the enqueue; read the item once its id is known.
      readRequestedBeforeAccept = true;
      return;
    }
    void read();
  };

  try {
    detachers.push(
      hub.on('queue_item_status_changed', (event: QueueItemStatusChangedEvent) => {
        if (event.origin !== origin) {
          return;
        }
        if (!detached && (event.status === 'pending' || event.status === 'in_progress')) {
          onStatus?.(event.status);
        }
        const outcome = toTerminalUtilityOutcome(event.status, event.error_message, event.error_type);
        if (outcome !== undefined) {
          onOutcome(outcome);
        }
      })
    );
    detachers.push(hub.on('queue_cleared', requestRead));
    detachers.push(
      hub.on('queue_items_canceled', (event: QueueItemsCanceledEvent) => {
        if (itemIds.length === 0 || event.canceled_item_ids.some((itemId) => itemIds.includes(itemId))) {
          requestRead();
        }
      })
    );
    if (hub.onConnectionChange) {
      let wasDisconnected = false;
      detachers.push(
        hub.onConnectionChange((status) => {
          if (status === 'disconnected') {
            wasDisconnected = true;
          } else if (status === 'connected' && wasDisconnected) {
            wasDisconnected = false;
            requestRead();
          }
        })
      );
    }
  } catch (cause) {
    detach();
    throw cause;
  }

  return {
    accept: (acceptedItemIds) => {
      itemIds = acceptedItemIds;
      armTimer();
      if (readRequestedBeforeAccept) {
        readRequestedBeforeAccept = false;
        void read();
      }
    },
    detach,
    read,
  };
};

export interface SubmitUtilityGraphOptions {
  /** The graph to enqueue; its outputs stay wherever the graph sends them (a board, intermediates). */
  graph: QueueBackendGraph;
  hub: UtilityHub;
  prepend?: boolean;
  enqueue?: UtilityEnqueue;
  cancel?: UtilityCancel;
  readItemStatus?: UtilityItemStatusReader;
  createId?: () => string;
  /** Ends the watch with an `aborted` settlement; the backend item is never canceled. */
  signal?: AbortSignal;
}

export interface UtilityGraphSubmission {
  itemIds: number[];
  origin: string;
  settled: Promise<void>;
}

/** Results land where the graph sends them; resolves on acceptance, and `settled` tracks the item. */
export const submitUtilityGraph = async (options: SubmitUtilityGraphOptions): Promise<UtilityGraphSubmission> => {
  const { graph, hub, prepend, signal } = options;
  const owner = captureAccountScope();
  const enqueue = options.enqueue ?? enqueueUtility;
  const cancel = options.cancel ?? cancelQueueItems;
  const readItemStatus = options.readItemStatus ?? readUtilityItemStatus;
  let origin: string;
  try {
    origin = buildUtilityQueueItemOrigin((options.createId ?? createUuid)());
  } catch (cause) {
    const detail = cause instanceof Error ? cause.message : String(cause);
    throw new UtilityQueueError('setup', `Failed to initialize utility graph submission: ${detail}`, cause);
  }

  let settleResolve!: () => void;
  let settleReject!: (error: UtilityQueueError) => void;
  const settled = new Promise<void>((resolve, reject) => {
    settleResolve = resolve;
    settleReject = reject;
  });
  // The watch can settle before the caller holds `settled`; callers still see the rejection.
  settled.catch(() => {});
  let isSettled = false;
  const detachers: Array<() => void> = [];

  const finish = (error: UtilityQueueError | null): void => {
    if (isSettled) {
      return;
    }
    isSettled = true;
    for (const detach of detachers) {
      try {
        detach();
      } catch {
        // Settlement must not depend on the listeners detaching cleanly.
      }
    }
    detachers.length = 0;
    if (error) {
      settleReject(error);
    } else {
      settleResolve();
    }
  };

  const onAbort = (): void => finish(new UtilityQueueError('aborted', 'The utility graph watch was aborted.'));

  const fail = (error: UtilityQueueError): never => {
    finish(error);
    throw error;
  };

  // Attach before enqueue so a very fast completion is not missed.
  let watch!: UtilityItemWatch;
  try {
    owner.signal.addEventListener('abort', onAbort);
    detachers.push(() => owner.signal.removeEventListener('abort', onAbort));
    watch = watchUtilityItems({ hub, onOutcome: finish, origin, readItemStatus });
    detachers.push(watch.detach);
    if (signal) {
      if (signal.aborted) {
        fail(new UtilityQueueError('aborted', 'The utility graph watch was aborted.'));
      }
      signal.addEventListener('abort', onAbort);
      detachers.push(() => signal.removeEventListener('abort', onAbort));
    }
  } catch (cause) {
    if (cause instanceof UtilityQueueError) {
      throw cause;
    }
    const detail = cause instanceof Error ? cause.message : String(cause);
    fail(new UtilityQueueError('setup', `Failed to attach utility graph listeners: ${detail}`, cause));
  }

  let result: Awaited<ReturnType<UtilityEnqueue>>;
  try {
    result = await enqueue({ graph, origin, prepend, idempotencyKey: origin });
  } catch (cause) {
    fail(new UtilityQueueError('enqueue', getApiErrorMessage(cause, 'Failed to enqueue utility graph.'), cause));
  }

  const inspected = inspectUtilityEnqueueResult(result!);
  if (!inspected.result) {
    if (inspected.itemIds.length > 0) {
      // Whatever the backend did accept must not run unwatched; cancellation is best-effort.
      void Promise.resolve()
        .then(() => (isAccountScopeCurrent(owner) ? cancel(inspected.itemIds) : undefined))
        .catch(() => {});
      result!.acknowledge?.();
    }
    fail(new UtilityQueueError('enqueue', 'The backend returned an inconsistent utility enqueue response.'));
  }
  const { itemIds } = inspected.result!;
  watch.accept(itemIds);
  result!.acknowledge?.();

  return { itemIds, origin, settled };
};

export const runUtilityGraph = (options: RunUtilityGraphOptions): Promise<UtilityGraphResult> => {
  const { graph, hub, outputNodeId, prepend, resultNodeIds, signal } = options;
  const owner = captureAccountScope();
  const enqueue = options.enqueue ?? enqueueUtility;
  const cancel = options.cancel ?? cancelQueueItems;
  const readItemStatus = options.readItemStatus ?? readUtilityItemStatus;
  const timeoutMs = options.timeoutMs ?? DEFAULT_UTILITY_QUEUE_TIMEOUT_MS;
  const reconcileCompletedOutput = options.reconcileCompletedOutput ?? reconcileUtilityCompletedOutput;
  const reconcileRetryPolicy = options.reconcileRetryPolicy ?? DEFAULT_UTILITY_RECONCILE_RETRY_POLICY;
  const scheduleReconcileRetry = options.scheduleReconcileRetry ?? scheduleUtilityReconcileRetry;
  const classifyReconcileError = options.classifyReconcileError ?? classifyUtilityReconcileError;
  const reconcileMaxAttempts = Number.isFinite(reconcileRetryPolicy.maxAttempts)
    ? Math.max(1, Math.floor(reconcileRetryPolicy.maxAttempts))
    : DEFAULT_UTILITY_RECONCILE_RETRY_POLICY.maxAttempts;
  const reconcileDelayMs = Number.isFinite(reconcileRetryPolicy.delayMs)
    ? Math.max(0, reconcileRetryPolicy.delayMs)
    : DEFAULT_UTILITY_RECONCILE_RETRY_POLICY.delayMs;
  let origin: string;
  try {
    const utilityId = (options.createId ?? createUuid)();
    origin = buildUtilityQueueItemOrigin(utilityId);
  } catch (cause) {
    const detail = cause instanceof Error ? cause.message : String(cause);
    return Promise.reject(new UtilityQueueError('setup', `Failed to initialize utility graph run: ${detail}`, cause));
  }

  return new Promise<UtilityGraphResult>((resolve, reject) => {
    let settled = false;
    const outputReads = new AbortController();
    const outputSignal = AbortSignal.any([owner.signal, outputReads.signal]);
    let capturedOutput: { height: number; imageName: string; width: number } | null = null;
    const capturedResults: Record<string, unknown> = {};
    /** The captured image with every requested result, or null while any of them is still missing. */
    const completeCapture = (): Omit<UtilityGraphResult, 'origin'> | null => {
      if (!capturedOutput || resultNodeIds?.some((nodeId) => !(nodeId in capturedResults))) {
        return null;
      }
      return resultNodeIds ? { ...capturedOutput, results: capturedResults } : capturedOutput;
    };
    let cancellationRequested = false;
    let cancellationStarted = false;
    let enqueueResult: { itemIds: number[]; enqueued: number } | null = null;
    let completionReceived = false;
    let reconciliationAttempts = 0;
    let reconciliationInFlight = false;
    let cancelReconciliationRetry: (() => void) | null = null;
    const detachers: Array<() => void> = [];
    let watch: UtilityItemWatch | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let executionStatus: UtilityGraphExecutionStatus | null = null;
    const publishStatus = (status: UtilityGraphExecutionStatus): void => {
      if (settled || completionReceived || status === executionStatus || executionStatus === 'in_progress') {
        return;
      }
      executionStatus = status;
      try {
        options.onStatus?.(status);
      } catch {
        // A progress observer must not interrupt queue settlement or cancellation.
      }
    };
    const cancelAcceptedItems = (): void => {
      if (
        !isAccountScopeCurrent(owner) ||
        !cancellationRequested ||
        cancellationStarted ||
        enqueueResult === null ||
        enqueueResult.enqueued === 0 ||
        enqueueResult.itemIds.length === 0
      ) {
        return;
      }

      cancellationStarted = true;
      const itemIds = [...enqueueResult.itemIds];
      void Promise.resolve()
        .then(() => (isAccountScopeCurrent(owner) ? cancel(itemIds) : undefined))
        .catch(() => {
          // Cancellation is best-effort and must never mask the original settle reason.
        });
    };

    const requestBackendCancellation = (): void => {
      cancellationRequested = true;
      cancelAcceptedItems();
    };

    const cleanup = (): void => {
      outputReads.abort();
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      const cancelRetry = cancelReconciliationRetry;
      cancelReconciliationRetry = null;
      if (cancelRetry) {
        try {
          cancelRetry();
        } catch {
          // Cleanup is best-effort and must not interrupt settlement.
        }
      }
      for (const detach of detachers) {
        try {
          detach();
        } catch {
          // Continue detaching the remaining listeners.
        }
      }
      detachers.length = 0;
      if (signal) {
        try {
          signal.removeEventListener('abort', onAbort);
        } catch {
          // Cleanup must not interrupt settlement.
        }
      }
    };

    const settleResolve = (output: Omit<UtilityGraphResult, 'origin'>): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      resolve({ ...output, origin });
    };

    const settleReject = (error: UtilityQueueError): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      reject(error);
    };

    const reconcileCompletion = (): void => {
      if (
        settled ||
        !completionReceived ||
        reconciliationInFlight ||
        cancelReconciliationRetry !== null ||
        enqueueResult === null
      ) {
        return;
      }
      const captured = completeCapture();
      if (captured) {
        settleResolve(captured);
        return;
      }
      reconciliationAttempts += 1;
      reconciliationInFlight = true;
      const reconciliationItemIds = [...enqueueResult.itemIds];
      const scheduleNextReconciliation = (): void => {
        try {
          const cancelRetry = scheduleReconcileRetry(() => {
            cancelReconciliationRetry = null;
            reconcileCompletion();
          }, reconcileDelayMs);
          cancelReconciliationRetry = typeof cancelRetry === 'function' ? cancelRetry : null;
        } catch (cause) {
          const detail = cause instanceof Error ? cause.message : String(cause);
          settleReject(
            new UtilityQueueError(
              'reconcile',
              `Failed to schedule utility graph output reconciliation: ${detail}`,
              cause
            )
          );
        }
      };
      void Promise.resolve()
        .then(() => {
          if (settled) {
            return null;
          }
          return reconcileCompletedOutput(reconciliationItemIds, outputNodeId, outputSignal, resultNodeIds);
        })
        .then((output) => {
          reconciliationInFlight = false;
          if (settled) {
            return;
          }
          const complete = completeCapture();
          if (complete) {
            settleResolve(complete);
          } else if (output) {
            settleResolve(output);
          } else if (reconciliationAttempts >= reconcileMaxAttempts) {
            settleReject(new UtilityQueueError('no-output', 'The utility graph produced no output image.'));
          } else {
            scheduleNextReconciliation();
          }
        })
        .catch((cause: unknown) => {
          reconciliationInFlight = false;
          const complete = completeCapture();
          if (settled || complete) {
            if (complete) {
              settleResolve(complete);
            }
            return;
          }
          let classification: ReturnType<UtilityReconcileErrorClassifier>;
          try {
            classification = classifyReconcileError(cause);
          } catch (classifierCause) {
            const detail = classifierCause instanceof Error ? classifierCause.message : String(classifierCause);
            settleReject(
              new UtilityQueueError(
                'reconcile',
                `Failed to classify utility reconciliation error: ${detail}`,
                classifierCause
              )
            );
            return;
          }
          if (classification === 'fail' || reconciliationAttempts >= reconcileMaxAttempts) {
            const detail = cause instanceof Error ? cause.message : String(cause);
            settleReject(
              new UtilityQueueError(
                'reconcile',
                `Failed to reconcile utility graph output after ${reconciliationAttempts} attempts: ${detail}`,
                cause
              )
            );
            return;
          }
          scheduleNextReconciliation();
        });
    };

    function onAbort(): void {
      if (settled) {
        return;
      }
      requestBackendCancellation();
      settleReject(new UtilityQueueError('aborted', 'The utility graph was aborted.'));
    }

    try {
      detachers.push(
        hub.on('invocation_complete', (event: InvocationCompleteEvent) => {
          if (event.origin !== origin) {
            return;
          }
          const isRequested = resultNodeIds?.includes(event.invocation_source_id) === true;
          if (isRequested) {
            capturedResults[event.invocation_source_id] = event.result;
          }
          const isOutput = !outputNodeId || event.invocation_source_id === outputNodeId;
          const output = isOutput ? extractImageOutput(event.result) : null;
          if (output) {
            capturedOutput = output;
          }
          const complete = output || isRequested ? completeCapture() : null;
          if (complete && completionReceived) {
            settleResolve(complete);
          }
        })
      );

      owner.signal.addEventListener('abort', onAbort);
      detachers.push(() => owner.signal.removeEventListener('abort', onAbort));
      watch = watchUtilityItems({
        hub,
        onOutcome: (error) => {
          if (error) {
            settleReject(error);
            return;
          }
          completionReceived = true;
          reconcileCompletion();
        },
        onStatus: options.onStatus ? publishStatus : undefined,
        origin,
        readItemStatus,
      });
      detachers.push(watch.detach);
    } catch (cause) {
      const detail = cause instanceof Error ? cause.message : String(cause);
      settleReject(new UtilityQueueError('setup', `Failed to attach utility graph listeners: ${detail}`, cause));
      return;
    }

    try {
      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener('abort', onAbort);
      }
    } catch (cause) {
      const detail = cause instanceof Error ? cause.message : String(cause);
      settleReject(new UtilityQueueError('setup', `Failed to attach utility graph abort listener: ${detail}`, cause));
      return;
    }

    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        if (settled) {
          return;
        }
        void watch?.read().then(() => {
          if (settled || completionReceived) {
            return;
          }
          requestBackendCancellation();
          settleReject(new UtilityQueueError('timeout', `The utility graph timed out after ${timeoutMs}ms.`));
        });
      }, timeoutMs);
    }

    // Enqueue last; `settled` guards against a late enqueue result.
    void Promise.resolve()
      .then(() => {
        if (!isAccountScopeCurrent(owner)) {
          throw new UtilityQueueError('aborted', 'The utility graph account scope expired.');
        }
        return enqueue({ graph, origin, idempotencyKey: origin, ...(prepend === true ? { prepend: true } : {}) });
      })
      .then((result) => {
        const inspected = inspectUtilityEnqueueResult(result);
        const validResult = inspected.result;
        if (!validResult) {
          const knownItemIds = inspected.itemIds;
          enqueueResult = { enqueued: knownItemIds.length, itemIds: knownItemIds };
          requestBackendCancellation();
          if (knownItemIds.length > 0) {
            result.acknowledge?.();
          }
          settleReject(
            new UtilityQueueError('enqueue', 'The backend returned an inconsistent utility enqueue response.')
          );
          return;
        }
        enqueueResult = validResult;
        watch?.accept(validResult.itemIds);
        cancelAcceptedItems();
        result.acknowledge?.();
        if (!settled) {
          reconcileCompletion();
          if (options.onStatus && !completionReceived) {
            void watch?.read();
          }
        }
      })
      .catch((error: unknown) => {
        settleReject(
          new UtilityQueueError('enqueue', getApiErrorMessage(error, 'Failed to enqueue utility graph.'), error)
        );
      });
  });
};
