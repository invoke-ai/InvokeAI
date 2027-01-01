import type {
  InvocationProgressEvent,
  InvocationStartedEvent,
  QueueClearedEvent,
  QueueItemsCanceledEvent,
  QueueItemStatusChangedEvent,
} from '@features/queue/data/events';
import type { SocketHub } from '@platform/transport/socketHub';
import type { toaster as appToaster } from '@platform/ui/toaster';

import { getServerRemoteWorkersEnabled } from '@features/identity';
import {
  isRemoteModelTransferMessage,
  REMOTE_MODEL_TRANSFER_PREFIX,
} from '@features/queue/data/remoteModelTransferMessage';
import {
  AUTOMATIC_REMOTE_WORKER_NODE_ID,
  AUTOMATIC_REMOTE_WORKER_NODE_TYPE,
} from '@features/queue/data/remoteWorkersGraphContract';
import { getQueueItem } from '@features/queue/data/serverApi';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { ApiError, withRequestDeadline } from '@platform/transport/http';
import i18next from 'i18next';

type Phase =
  | 'preparing'
  | 'waiting'
  | 'retrying'
  | 'downloading'
  | 'installing'
  | 'verifying'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type RemoteModelTransferToastPort = Pick<typeof appToaster, 'create' | 'dismiss' | 'update'>;

export interface RemoteModelTransferProgress {
  backendItemId: number;
  transferAttemptId: string;
  claimSequence: number;
  attemptSequence: number;
  remoteIndex: number;
  modelHash: string;
  name: string;
  directory: boolean;
  phase: Phase;
  bytes: number;
  totalBytes: number;
  error?: string;
}

const MAX_TERMINAL_IDS = 256;
const MAX_RECONCILIATIONS = 1024;
const MAX_CONCURRENT_READS = 8;
const MAX_BUFFERED_RESULTS = 1024;
const RECONCILIATION_TIMEOUT_MS = 5000;
const RECONCILIATION_RETRY_DELAYS_MS = [500, 1000, 2000] as const;

const PHASES = new Set<Phase>([
  'preparing',
  'waiting',
  'retrying',
  'downloading',
  'installing',
  'verifying',
  'completed',
  'failed',
  'cancelled',
]);

/** Model-transfer events are emitted by the primary for the queue item's owner. */
export const parseRemoteModelTransferProgress = (message: string): RemoteModelTransferProgress | null => {
  if (!isRemoteModelTransferMessage(message)) {
    return null;
  }
  let data: unknown;
  try {
    data = JSON.parse(message.slice(REMOTE_MODEL_TRANSFER_PREFIX.length));
  } catch {
    return null;
  }
  if (data === null || typeof data !== 'object' || Array.isArray(data)) {
    return null;
  }
  const value = data as Record<string, unknown>;
  if (
    !Number.isSafeInteger(value.backend_item_id) ||
    (value.backend_item_id as number) < 1 ||
    typeof value.transfer_attempt_id !== 'string' ||
    !/^[a-f0-9]{32}$/.test(value.transfer_attempt_id) ||
    !Number.isSafeInteger(value.claim_sequence) ||
    (value.claim_sequence as number) < 0 ||
    !Number.isSafeInteger(value.attempt_sequence) ||
    (value.attempt_sequence as number) < 1 ||
    !Number.isSafeInteger(value.remote_index) ||
    (value.remote_index as number) < 1 ||
    (value.remote_index as number) > 64 ||
    typeof value.model_hash !== 'string' ||
    value.model_hash.length === 0 ||
    value.model_hash.length > 256 ||
    typeof value.name !== 'string' ||
    value.name.length === 0 ||
    value.name.length > 256 ||
    typeof value.directory !== 'boolean' ||
    typeof value.phase !== 'string' ||
    !PHASES.has(value.phase as Phase) ||
    !Number.isSafeInteger(value.bytes) ||
    (value.bytes as number) < 0 ||
    !Number.isSafeInteger(value.total_bytes) ||
    (value.total_bytes as number) < 0 ||
    (value.error !== undefined && (typeof value.error !== 'string' || value.error.length > 2048))
  ) {
    return null;
  }
  return {
    backendItemId: value.backend_item_id as number,
    transferAttemptId: value.transfer_attempt_id,
    claimSequence: value.claim_sequence as number,
    attemptSequence: value.attempt_sequence as number,
    remoteIndex: value.remote_index as number,
    modelHash: value.model_hash as string,
    name: value.name as string,
    directory: value.directory as boolean,
    phase: value.phase as Phase,
    bytes: value.bytes as number,
    totalBytes: value.total_bytes as number,
    ...(typeof value.error === 'string' ? { error: value.error } : {}),
  };
};

const readableBytes = (bytes: number): string => {
  if (bytes >= 1024 ** 3) {
    return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  }
  return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
};

const descriptionFor = (value: RemoteModelTransferProgress): string => {
  switch (value.phase) {
    case 'preparing':
      return value.directory
        ? i18next.t('widgets.remoteWorkers.modelTransfer.preparingDirectory')
        : i18next.t('widgets.remoteWorkers.modelTransfer.preparingFile');
    case 'waiting':
      return i18next.t('widgets.remoteWorkers.modelTransfer.waiting');
    case 'retrying':
      return i18next.t('widgets.remoteWorkers.modelTransfer.retrying');
    case 'downloading':
      return value.totalBytes > 0
        ? i18next.t('widgets.remoteWorkers.modelTransfer.downloading', {
            percent: Math.min(100, Math.floor((value.bytes / value.totalBytes) * 100)),
            bytes: readableBytes(value.bytes),
            total: readableBytes(value.totalBytes),
          })
        : i18next.t('widgets.remoteWorkers.modelTransfer.downloadingUnknown', {
            bytes: readableBytes(value.bytes),
          });
    case 'installing':
      return i18next.t('widgets.remoteWorkers.modelTransfer.installing');
    case 'verifying':
      return i18next.t('widgets.remoteWorkers.modelTransfer.verifying');
    case 'completed':
      return i18next.t('widgets.remoteWorkers.modelTransfer.completed');
    case 'failed':
      return value.error
        ? i18next.t('widgets.remoteWorkers.modelTransfer.failedWithDetail', { error: value.error.slice(0, 240) })
        : i18next.t('widgets.remoteWorkers.modelTransfer.failed');
    case 'cancelled':
      return i18next.t('widgets.remoteWorkers.modelTransfer.cancelled');
  }
};

const attemptId = (value: RemoteModelTransferProgress): string =>
  `irw-model-transfer:${value.backendItemId}:${value.remoteIndex}:${value.modelHash}:${value.transferAttemptId}`;

const compareAttempts = (a: RemoteModelTransferProgress, b: RemoteModelTransferProgress): number =>
  a.claimSequence - b.claimSequence || a.attemptSequence - b.attemptSequence;

const isResult = (value: RemoteModelTransferProgress): boolean =>
  value.phase === 'completed' || value.phase === 'failed' || value.phase === 'cancelled';

type QueueVersion = { sequence: number; status: QueueItemStatusChangedEvent['status'] };

const obsoleteProgress = (value: RemoteModelTransferProgress, version: QueueVersion | undefined): boolean => {
  if (!version || isResult(value) || version.sequence < value.claimSequence) {
    return false;
  }
  if (version.status === 'in_progress') {
    return version.sequence > value.claimSequence;
  }
  // A retry belongs to the immediately following pending/waiting version, not a later claim.
  return !(
    value.phase === 'retrying' &&
    (version.status === 'waiting' || version.status === 'pending') &&
    version.sequence === value.claimSequence + 1
  );
};

/** Transfer attempts for one claimed queue item execute serially, but their events may arrive out of order. */
export const createRemoteModelTransferToasts = (toaster: RemoteModelTransferToastPort) => {
  type Transfer = {
    value: RemoteModelTransferProgress;
    queueId: string;
    toastId?: string;
    blocked?: boolean;
    retryMayFollow?: boolean;
    disconnected?: boolean;
  };
  type Settlement = {
    phase: 'completed' | 'failed' | 'cancelled';
    provisional?: RemoteModelTransferProgress;
    provisionalVisible?: boolean;
  };
  const active = new Map<number, Transfer>();
  const recent = new Map<number, Transfer>();
  const closedItems = new Map<number, Settlement>();
  const executionStarts = new Map<number, number>();
  const queueVersions = new Map<number, QueueVersion>();
  const terminal = new Map<string, string>();
  const retired = new Set<string>();
  let evictedThrough = 0;
  let reconcileUnseen = false;
  const invalidatedQueues = new Set<string>();

  const rememberItem = <T>(items: Map<number, T>, itemId: number, entry: T): void => {
    items.delete(itemId);
    items.set(itemId, entry);
    if (items.size > MAX_TERMINAL_IDS) {
      const oldest = items.keys().next().value!;
      items.delete(oldest);
      evictedThrough = Math.max(evictedThrough, oldest);
    }
  };

  const rememberResult = (id: string, resultId: string): void => {
    terminal.set(id, resultId);
    if (terminal.size > MAX_TERMINAL_IDS) {
      terminal.delete(terminal.keys().next().value!);
    }
  };

  const retireRetry = (value: RemoteModelTransferProgress): void => {
    if (value.phase !== 'retrying') {
      return;
    }
    retired.add(attemptId(value));
    if (retired.size > MAX_TERMINAL_IDS) {
      retired.delete(retired.values().next().value!);
    }
  };

  const titleFor = (value: RemoteModelTransferProgress): string =>
    i18next.t('widgets.remoteWorkers.modelTransfer.notificationTitle', {
      slot: value.remoteIndex,
      name: value.name,
    });

  const resultOptions = (value: RemoteModelTransferProgress) => ({
    title: titleFor(value),
    description: descriptionFor(value),
    type:
      value.phase === 'completed'
        ? ('success' as const)
        : value.phase === 'failed'
          ? ('error' as const)
          : ('info' as const),
    duration: 6000,
  });

  const finish = (value: RemoteModelTransferProgress, settlement?: Settlement, suffix = 'result'): void => {
    const id = attemptId(value);
    const resultId = `${id}:${suffix}`;
    toaster.create({
      id: resultId,
      ...resultOptions(value),
      ...(settlement
        ? {
            onStatusChange: ({ status }: { status: string }) => {
              settlement.provisionalVisible = status === 'visible';
            },
          }
        : {}),
    });
    rememberResult(id, resultId);
  };

  const hide = (itemId: number, entry: Transfer, blocked: boolean): void => {
    if (entry.toastId !== undefined) {
      toaster.dismiss(entry.toastId);
    }
    active.delete(itemId);
    rememberItem(recent, itemId, { value: entry.value, queueId: entry.queueId, blocked, disconnected: !blocked });
  };

  const needsReconciliation = (value: RemoteModelTransferProgress, queueId: string): boolean => {
    const itemId = value.backendItemId;
    const previous = recent.get(itemId);
    if (!isResult(value) && (executionStarted(value) || (previous && compareAttempts(value, previous.value) < 0))) {
      return false;
    }
    return (
      !closedItems.has(itemId) &&
      !active.has(itemId) &&
      (previous?.disconnected === true ||
        itemId <= evictedThrough ||
        ((reconcileUnseen || invalidatedQueues.has(queueId)) && !previous))
    );
  };

  const executionStarted = (value: RemoteModelTransferProgress, observedSequence?: number): boolean => {
    const sequence = executionStarts.get(value.backendItemId);
    return (
      (sequence !== undefined && value.claimSequence <= sequence) ||
      (observedSequence !== undefined && value.claimSequence <= observedSequence)
    );
  };

  const receive = (
    value: RemoteModelTransferProgress,
    queueId = 'default',
    executionUncertain = false,
    verifiedRetry = false
  ): void => {
    const itemId = value.backendItemId;
    const id = attemptId(value);
    const settlement = closedItems.get(itemId);
    const current = active.get(itemId) ?? recent.get(itemId);
    const order = current ? compareAttempts(value, current.value) : 1;
    if (settlement?.phase === 'cancelled' || (current && order === 0 && id !== attemptId(current.value))) {
      return;
    }

    // A queue failure can arrive before the final transfer event. Refine its provisional result, not a second error.
    if (
      isResult(value) &&
      settlement?.provisional &&
      compareAttempts(value, settlement.provisional) >= 0 &&
      !retired.has(id) &&
      (value.phase === 'failed' || value.phase === 'completed')
    ) {
      const provisionalId = attemptId(settlement.provisional);
      if (terminal.has(id) && id !== provisionalId) {
        return;
      }
      const resultId = `${provisionalId}:result`;
      if (value.phase === 'failed') {
        if (settlement.provisionalVisible) {
          toaster.update(resultId, resultOptions(value));
          rememberResult(id, resultId);
        } else {
          // The provisional notification expired or was dismissed; deliver the actual error once.
          finish(value, undefined, 'detail-result');
        }
      } else {
        toaster.dismiss(resultId);
        terminal.delete(provisionalId);
        finish(value);
      }
      delete settlement.provisional;
      return;
    }

    if (terminal.has(id) || retired.has(id)) {
      return;
    }
    if (isResult(value)) {
      // An older model may have completed before the next model began. Its result is valid,
      // but must not dismiss the newer attempt's loading toast.
      if (current && order === 0 && current.value.phase === 'retrying') {
        return;
      }
      if (order >= 0) {
        if (current) {
          if (order > 0) {
            retireRetry(current.value);
          }
          hide(itemId, current, true);
        }
        // A reconciled result confirms settlement of this transfer, not preparation of the next model.
        rememberItem(recent, itemId, {
          value,
          queueId,
          blocked: true,
          disconnected: executionUncertain || current?.disconnected,
        });
      }
      finish(value);
      return;
    }

    if (
      settlement ||
      executionStarted(value) ||
      obsoleteProgress(value, queueVersions.get(itemId)) ||
      order < 0 ||
      (order === 0 &&
        current?.blocked &&
        !(verifiedRetry && current.retryMayFollow && current.queueId === queueId && value.phase === 'retrying'))
    ) {
      return;
    }
    if (
      order === 0 &&
      current?.value.phase === 'retrying' &&
      (value.phase !== 'retrying' || current.toastId !== undefined)
    ) {
      return;
    }

    let toastId = current?.toastId;
    if (current && order > 0) {
      retireRetry(current.value);
      if (current.value.modelHash !== value.modelHash && toastId !== undefined) {
        toaster.dismiss(toastId);
        toastId = undefined;
      }
    }
    const options = {
      title: titleFor(value),
      description: descriptionFor(value),
      type: 'loading' as const,
      duration: Infinity,
    };
    if (toastId !== undefined) {
      toaster.update(toastId, options);
    } else {
      toastId = id;
      toaster.create({ id: toastId, ...options });
    }
    recent.delete(itemId);
    active.set(itemId, { value, queueId, toastId });
  };

  const closeItem = (itemId: number, phase: Settlement['phase']): void => {
    const previous = closedItems.get(itemId);
    if (previous && (previous.phase === phase || previous.phase === 'cancelled')) {
      return;
    }
    const settlement: Settlement = { phase };
    const current = active.get(itemId) ?? recent.get(itemId);
    if (current) {
      hide(itemId, current, true);
      if (current.toastId !== undefined && phase === 'cancelled') {
        finish({ ...current.value, phase, error: undefined });
      } else if (current.toastId !== undefined && phase === 'failed' && current.value.phase === 'retrying') {
        settlement.provisional = current.value;
        settlement.provisionalVisible = true;
        finish({ ...current.value, phase, error: undefined }, settlement);
      }
    }
    rememberItem(closedItems, itemId, settlement);
  };

  const invocationStarted = (itemId: number, sequence?: number, remoteDispatch = false): void => {
    const current = active.get(itemId) ?? recent.get(itemId);
    // Ordinary first native claims cannot follow a remote preparation. Later claims may be native fallback.
    if (sequence !== undefined && (current || remoteDispatch || sequence > 1)) {
      const previous = executionStarts.get(itemId);
      if (previous === undefined || sequence > previous) {
        // Evicting execution evidence must also mark the item's history as uncertain.
        rememberItem(executionStarts, itemId, sequence);
      }
    }
    if (
      current &&
      (!current.blocked || current.retryMayFollow) &&
      (sequence === undefined || current.value.claimSequence <= sequence)
    ) {
      retireRetry(current.value);
      hide(itemId, current, true);
    }
  };

  const observeQueueVersion = (itemId: number, version: QueueVersion, reconciling: boolean): Transfer | undefined => {
    const previous = queueVersions.get(itemId);
    const current = active.get(itemId) ?? recent.get(itemId);
    if (previous && previous.sequence >= version.sequence) {
      return;
    }
    // Ordinary first native claims do not displace useful remote lifecycle history.
    if (
      !previous &&
      !current &&
      !reconciling &&
      (version.sequence === 0 || (version.sequence === 1 && version.status === 'in_progress'))
    ) {
      return;
    }
    rememberItem(queueVersions, itemId, version);
    if (current && !current.blocked && obsoleteProgress(current.value, version)) {
      // Preparation may legitimately become a retry wait at the next version.
      // Keep that possibility uncertain, rather than retiring the entire attempt.
      hide(itemId, current, false);
    } else if (
      !reconciling &&
      current?.disconnected &&
      !current.blocked &&
      current.value.phase === 'retrying' &&
      (version.status === 'waiting' || version.status === 'pending') &&
      version.sequence === current.value.claimSequence + 1
    ) {
      // The matching queue boundary may arrive after preparation became uncertain.
      // Reconcile the retained attempt without requiring another progress event.
      return current;
    }
  };

  const invalidateQueue = (queueId: string): void => {
    if (invalidatedQueues.size < MAX_TERMINAL_IDS) {
      invalidatedQueues.add(queueId);
    } else {
      reconcileUnseen = true;
      invalidatedQueues.clear();
    }
    for (const entry of recent.values()) {
      if (entry.queueId === queueId) {
        entry.disconnected = true;
      }
    }
  };

  const tracked = (queueId?: string): Transfer[] =>
    [...active.values()].filter((entry) => queueId === undefined || entry.queueId === queueId);

  const dismissActive = (connectionLost = false): void => {
    reconcileUnseen ||= connectionLost;
    for (const [itemId, entry] of active) {
      hide(itemId, entry, false);
    }
    if (connectionLost) {
      for (const entry of recent.values()) {
        entry.disconnected = true;
      }
    }
  };

  const suspendProgress = (value: RemoteModelTransferProgress, queueId: string): void => {
    const itemId = value.backendItemId;
    const activeEntry = active.get(itemId);
    const entry = activeEntry ?? recent.get(itemId);
    const order = entry ? compareAttempts(value, entry.value) : 1;
    if (order < 0) {
      return;
    }
    if (activeEntry) {
      hide(itemId, activeEntry, false);
    }
    if (entry && order === 0) {
      // Retain a retry for the exact unsettled attempt, without rolling its phase back on delayed progress.
      const advancesToRetry =
        !entry.blocked &&
        !isResult(entry.value) &&
        entry.value.phase !== 'retrying' &&
        value.phase === 'retrying' &&
        entry.queueId === queueId &&
        attemptId(entry.value) === attemptId(value);
      rememberItem(recent, itemId, {
        ...entry,
        value: advancesToRetry ? value : entry.value,
        toastId: undefined,
        disconnected: true,
      });
    } else {
      // Keep uncertainty even when no loading toast was created for this attempt.
      rememberItem(recent, itemId, { value, queueId, blocked: isResult(value), disconnected: true });
    }
  };

  const invalidateProgress = (value: RemoteModelTransferProgress, queueId: string, retryMayFollow = false): void => {
    const itemId = value.backendItemId;
    const entry = active.get(itemId) ?? recent.get(itemId);
    if (!entry || compareAttempts(entry.value, value) <= 0) {
      if (entry) {
        if (compareAttempts(entry.value, value) === 0) {
          // A matching waiting snapshot cannot soften an earlier hard fence.
          retryMayFollow &&=
            entry.queueId === queueId &&
            attemptId(entry.value) === attemptId(value) &&
            (!entry.blocked || entry.retryMayFollow === true);
        }
        retireRetry(entry.value);
        hide(itemId, entry, true);
      }
      retireRetry(value);
      // Only a verified retry of this same attempt may follow a rejected preparation.
      rememberItem(recent, itemId, { value, queueId, blocked: true, retryMayFollow, disconnected: true });
    }
  };

  const dispose = (): void => {
    dismissActive();
    for (const resultId of new Set(terminal.values())) {
      toaster.dismiss(resultId);
    }
    terminal.clear();
    retired.clear();
    recent.clear();
    closedItems.clear();
    executionStarts.clear();
    queueVersions.clear();
    invalidatedQueues.clear();
  };

  return {
    receive,
    needsReconciliation,
    closeItem,
    invocationStarted,
    executionStarted,
    executionStartSequence: (itemId: number) => executionStarts.get(itemId),
    observeQueueVersion,
    queueVersion: (itemId: number) => queueVersions.get(itemId),
    tracked,
    invalidateQueue,
    suspendProgress,
    invalidateProgress,
    dismissActive,
    dispose,
  };
};

/** One account-scoped listener on the existing authenticated socket, independent of queue runs. */
export const subscribeRemoteModelTransferToasts = (
  socket: Pick<SocketHub, 'on' | 'onConnectionChange'>,
  toaster: RemoteModelTransferToastPort
): (() => void) => {
  const owner = captureAccountScope();
  const accountId = owner.accountId;
  if (!accountId || getServerRemoteWorkersEnabled() === false) {
    return () => undefined;
  }

  const sink = createRemoteModelTransferToasts(toaster);
  let disposed = false;
  const isActive = (): boolean => !disposed && isAccountScopeCurrent(owner);
  const owns = (userId: string | undefined): boolean => accountId === 'single-user' || userId === accountId;
  type PendingRead = {
    controller?: AbortController;
    queueId: string;
    progress?: RemoteModelTransferProgress;
    observedVersion?: QueueVersion;
    // Execution evidence must outlive a bounded history entry while this read is pending.
    executionStartSequence?: number;
    results: Map<string, RemoteModelTransferProgress>;
    // A dropped result still establishes an ordering boundary for progress.
    overflowedResult?: RemoteModelTransferProgress;
    failures: number;
    readyAt: number;
  };
  const pending = new Map<number, PendingRead>();
  let connected = true;
  let hasConnected = false;
  let retryTimer: ReturnType<typeof setTimeout> | undefined;
  let recoveryNoticeId: string | undefined;
  let nextRecoveryNoticeAt = -Infinity;
  const warnRecovery = (): void => {
    const now = Date.now();
    if (now < nextRecoveryNoticeAt) {
      return;
    }
    nextRecoveryNoticeAt = now + 6000;
    if (recoveryNoticeId !== undefined) {
      toaster.dismiss(recoveryNoticeId);
    }
    recoveryNoticeId = toaster.create({
      title: i18next.t('widgets.remoteWorkers.modelTransfer.reconciliationUnavailable'),
      type: 'error',
      duration: 6000,
    });
  };
  const cancelPending = (discard: boolean): void => {
    clearTimeout(retryTimer);
    retryTimer = undefined;
    for (const request of pending.values()) {
      const controller = request.controller;
      delete request.controller;
      controller?.abort();
    }
    if (discard) {
      pending.clear();
    }
  };
  const buffer = (request: PendingRead, value: RemoteModelTransferProgress): void => {
    if (isResult(value)) {
      const id = attemptId(value);
      if (!request.results.has(id)) {
        const totalResults = [...pending.values()].reduce((count, entry) => count + entry.results.size, 0);
        if (request.results.size < MAX_TERMINAL_IDS && totalResults < MAX_BUFFERED_RESULTS) {
          request.results.set(id, value);
        } else {
          if (!request.overflowedResult || compareAttempts(value, request.overflowedResult) > 0) {
            // Keep only the most recent dropped settlement, without its error detail.
            request.overflowedResult = { ...value, error: undefined };
          }
          warnRecovery();
        }
      }
      return;
    }
    if (
      sink.executionStarted(value, request.executionStartSequence) ||
      obsoleteProgress(value, request.observedVersion)
    ) {
      return;
    }
    if (request.overflowedResult && compareAttempts(value, request.overflowedResult) <= 0) {
      return;
    }
    const previous = request.progress;
    if (
      !previous ||
      compareAttempts(value, previous) > 0 ||
      (compareAttempts(value, previous) === 0 && previous.phase !== 'retrying')
    ) {
      request.progress = value;
    }
  };
  const publishResults = (request: PendingRead): void => {
    for (const result of [...request.results.values()].sort(compareAttempts)) {
      sink.receive(result, request.queueId, true);
    }
    if (request.overflowedResult) {
      sink.invalidateProgress(request.overflowedResult, request.queueId);
    }
  };
  const pump = (): void => {
    clearTimeout(retryTimer);
    retryTimer = undefined;
    if (!connected || !isActive()) {
      return;
    }
    let running = [...pending.values()].filter((request) => request.controller !== undefined).length;
    let nextReady = Infinity;
    for (const [itemId, request] of pending) {
      if (running >= MAX_CONCURRENT_READS) {
        break;
      }
      if (request.controller || request.readyAt === Infinity) {
        continue;
      }
      if (request.readyAt > Date.now()) {
        nextReady = Math.min(nextReady, request.readyAt);
        continue;
      }
      running += 1;
      const controller = new AbortController();
      request.controller = controller;
      const current = (): boolean =>
        isActive() && connected && pending.get(itemId) === request && request.controller === controller;
      const retry = (): void => {
        const delay = RECONCILIATION_RETRY_DELAYS_MS[request.failures++];
        request.readyAt = delay === undefined ? Infinity : Date.now() + delay;
        if (delay === undefined) {
          // Retain buffered work for the next relevant event/invalidation, not an unbounded retry loop.
          if (request.progress) {
            sink.suspendProgress(request.progress, request.queueId);
          }
          if (request.overflowedResult) {
            sink.suspendProgress(request.overflowedResult, request.queueId);
          }
          warnRecovery();
        }
      };
      void withRequestDeadline(
        (signal) => getQueueItem(itemId, signal, request.queueId),
        RECONCILIATION_TIMEOUT_MS,
        controller.signal
      )
        .then((item) => {
          if (!current()) {
            return;
          }
          if (item.item_id !== itemId || !owns(item.user_id)) {
            pending.delete(itemId);
            sink.closeItem(itemId, 'cancelled');
            return;
          }
          const observed = request.observedVersion;
          if (observed && (typeof item.status_sequence !== 'number' || item.status_sequence < observed.sequence)) {
            retry();
            return;
          }
          if (item.status === 'canceled') {
            pending.delete(itemId);
            sink.closeItem(itemId, 'cancelled');
            return;
          }
          const latest =
            request.progress &&
            (!request.overflowedResult || compareAttempts(request.progress, request.overflowedResult) > 0)
              ? request.progress
              : undefined;
          const sequence = item.status_sequence;
          const retryWait =
            latest?.phase === 'retrying' &&
            (item.status === 'waiting' || item.status === 'pending') &&
            sequence === latest.claimSequence + 1;
          const newerClaim =
            latest &&
            typeof sequence === 'number' &&
            sequence < latest.claimSequence &&
            (item.status === 'in_progress' || item.status === 'waiting' || item.status === 'pending');
          if (newerClaim) {
            // A newer progress event raced the read. Verify the newer claim rather than trust an older snapshot.
            retry();
            return;
          }
          pending.delete(itemId);
          if (item.status === 'completed' || item.status === 'failed') {
            sink.closeItem(itemId, item.status);
            publishResults(request);
            return;
          }
          publishResults(request);
          if (
            latest &&
            !sink.executionStarted(latest, request.executionStartSequence) &&
            !obsoleteProgress(latest, observed) &&
            !request.results.has(attemptId(latest))
          ) {
            if (retryWait) {
              sink.receive(latest, request.queueId, false, true);
            } else if (item.status === 'in_progress' && sequence === latest.claimSequence) {
              if (item.remote_model_transfer_attempt_id === latest.transferAttemptId) {
                // The owner-scoped snapshot confirms the exact live logical transfer, not just the claim.
                sink.receive(latest, request.queueId);
              } else {
                // Without live attempt evidence the claim could already be executing.
                sink.suspendProgress(latest, request.queueId);
              }
            } else {
              sink.invalidateProgress(
                latest,
                request.queueId,
                // The item is waiting at the version a retry of this claim would leave behind.
                latest.phase === 'preparing' &&
                  (item.status === 'waiting' || item.status === 'pending') &&
                  sequence === latest.claimSequence + 1
              );
            }
          }
        })
        .catch((error: unknown) => {
          if (!current()) {
            return;
          }
          if (error instanceof ApiError && [401, 403, 404, 410].includes(error.status)) {
            pending.delete(itemId);
            sink.closeItem(itemId, 'cancelled');
          } else {
            retry();
          }
        })
        .finally(() => {
          if (request.controller === controller) {
            delete request.controller;
            pump();
          }
        });
    }
    if (running < MAX_CONCURRENT_READS && nextReady !== Infinity) {
      retryTimer = setTimeout(pump, Math.max(0, nextReady - Date.now()));
    }
  };
  const restartRead = (request: PendingRead): void => {
    const controller = request.controller;
    delete request.controller;
    controller?.abort();
    request.failures = 0;
    request.readyAt = 0;
  };
  const reconcile = (value: RemoteModelTransferProgress, queueId: string, force = false, start = true): void => {
    const itemId = value.backendItemId;
    const existing = pending.get(itemId);
    if (
      !isResult(value) &&
      (sink.executionStarted(value, existing?.executionStartSequence) ||
        obsoleteProgress(value, sink.queueVersion(itemId)))
    ) {
      return;
    }
    if (existing) {
      if (existing.queueId === queueId) {
        buffer(existing, value);
        if (force || existing.readyAt === Infinity) {
          restartRead(existing);
        }
      }
    } else if (force || sink.needsReconciliation(value, queueId)) {
      if (pending.size >= MAX_RECONCILIATIONS) {
        sink.suspendProgress(value, queueId);
        warnRecovery();
        return;
      }
      const request: PendingRead = {
        queueId,
        results: new Map(),
        failures: 0,
        readyAt: 0,
        observedVersion: sink.queueVersion(itemId),
        executionStartSequence: sink.executionStartSequence(itemId),
      };
      pending.set(itemId, request);
      buffer(request, value);
    } else {
      sink.receive(value, queueId);
      return;
    }
    if (start) {
      pump();
    }
  };
  const closeItem = (itemId: number, phase: 'completed' | 'failed' | 'cancelled', start = true): void => {
    const request = pending.get(itemId);
    pending.delete(itemId);
    request?.controller?.abort();
    sink.closeItem(itemId, phase);
    if (request && phase !== 'cancelled') {
      publishResults(request);
    }
    if (start) {
      pump();
    }
  };
  const detachers = [
    socket.on('invocation_progress', (payload) => {
      if (!isActive()) {
        return;
      }
      const event = payload as unknown as Partial<InvocationProgressEvent> | null;
      if (typeof event?.message !== 'string' || !owns(event.user_id)) {
        return;
      }
      const transfer = parseRemoteModelTransferProgress(event.message);
      if (transfer && (event.item_id === undefined || event.item_id === transfer.backendItemId)) {
        reconcile(transfer, event.queue_id ?? 'default');
      }
    }),
    socket.on('queue_item_status_changed', (payload) => {
      const event = payload as unknown as QueueItemStatusChangedEvent | null;
      if (isActive() && event && owns(event.user_id) && Number.isSafeInteger(event.item_id)) {
        if (event.status === 'completed' || event.status === 'failed' || event.status === 'canceled') {
          closeItem(event.item_id, event.status === 'canceled' ? 'cancelled' : event.status);
          return;
        }
        if (event.status !== 'pending' && event.status !== 'waiting' && event.status !== 'in_progress') {
          return;
        }
        const sequence = event.status_sequence;
        if (typeof sequence !== 'number' || !Number.isSafeInteger(sequence) || sequence < 0) {
          return;
        }
        const itemId = event.item_id;
        const request = pending.get(itemId);
        if (request && request.queueId !== event.queue_id) {
          return;
        }
        const version = { sequence, status: event.status };
        const previous = request?.observedVersion ?? sink.queueVersion(itemId);
        if (previous && previous.sequence >= sequence) {
          return;
        }
        const retry = sink.observeQueueVersion(itemId, version, request !== undefined);
        if (retry && retry.queueId === event.queue_id) {
          reconcile(retry.value, retry.queueId, true);
        }
        if (request) {
          request.observedVersion = version;
          if (request.progress && obsoleteProgress(request.progress, version)) {
            delete request.progress;
            if (!request.results.size && !request.overflowedResult) {
              pending.delete(itemId);
              request.controller?.abort();
              pump();
            }
          } else if (
            request.readyAt === Infinity &&
            request.progress?.phase === 'retrying' &&
            sequence === request.progress.claimSequence + 1
          ) {
            // The matching retry boundary is new evidence. Its version has already been recorded,
            // so duplicate events cannot continually replenish the exhausted read budget.
            restartRead(request);
            pump();
          }
        }
      }
    }),
    socket.on('queue_items_canceled', (payload) => {
      if (!isActive()) {
        return;
      }
      const event = payload as unknown as QueueItemsCanceledEvent | null;
      const ids =
        accountId === 'single-user' ? event?.canceled_item_ids : event?.canceled_item_ids_by_user?.[accountId];
      if (Array.isArray(ids)) {
        for (const itemId of ids) {
          if (Number.isSafeInteger(itemId)) {
            closeItem(itemId, 'cancelled', false);
          }
        }
        pump();
      }
    }),
    socket.on('queue_cleared', (payload) => {
      const event = payload as unknown as QueueClearedEvent | null;
      if (isActive() && event && (event.user_id === null || owns(event.user_id))) {
        // The exact-ID event is authoritative. A queue-wide invalidation only requests a read,
        // never retires subsequent surviving work based on arrival order.
        sink.invalidateQueue(event.queue_id);
        for (const request of pending.values()) {
          if (request.queueId === event.queue_id) {
            restartRead(request);
          }
        }
        for (const entry of sink.tracked(event.queue_id)) {
          reconcile(entry.value, entry.queueId, true, false);
        }
        pump();
      }
    }),
    socket.on('invocation_started', (payload) => {
      const event = payload as unknown as InvocationStartedEvent | null;
      if (isActive() && event && owns(event.user_id) && Number.isSafeInteger(event.item_id)) {
        const sequence = event.status_sequence;
        const boundary =
          typeof sequence === 'number' && Number.isSafeInteger(sequence) && sequence >= 0 ? sequence : undefined;
        const request = pending.get(event.item_id);
        if (request && boundary !== undefined) {
          request.executionStartSequence = Math.max(request.executionStartSequence ?? boundary, boundary);
          if (request.progress && sink.executionStarted(request.progress, request.executionStartSequence)) {
            delete request.progress;
            if (!request.results.size && !request.overflowedResult) {
              pending.delete(event.item_id);
              request.controller?.abort();
            }
          }
        }
        sink.invocationStarted(
          event.item_id,
          boundary,
          event.invocation_source_id === AUTOMATIC_REMOTE_WORKER_NODE_ID ||
            event.invocation?.type === AUTOMATIC_REMOTE_WORKER_NODE_TYPE
        );
        pump();
      }
    }),
  ];
  const detachConnection = socket.onConnectionChange((status) => {
    if (!isActive()) {
      return;
    }
    connected = status === 'connected';
    if (connected) {
      hasConnected = true;
      for (const request of pending.values()) {
        request.failures = 0;
        request.readyAt = 0;
      }
      // Allow the connection and account scope to settle before starting recovery reads.
      queueMicrotask(pump);
    } else {
      cancelPending(false);
      if (hasConnected) {
        for (const entry of sink.tracked()) {
          if (entry.value.phase === 'retrying') {
            reconcile(entry.value, entry.queueId, true);
          }
        }
      }
      sink.dismissActive(hasConnected);
    }
  });
  const dispose = (): void => {
    if (disposed) {
      return;
    }
    disposed = true;
    owner.signal.removeEventListener('abort', dispose);
    for (const detach of detachers) {
      detach();
    }
    detachConnection();
    cancelPending(true);
    if (recoveryNoticeId !== undefined) {
      toaster.dismiss(recoveryNoticeId);
    }
    sink.dispose();
  };
  owner.signal.addEventListener('abort', dispose, { once: true });
  return dispose;
};
