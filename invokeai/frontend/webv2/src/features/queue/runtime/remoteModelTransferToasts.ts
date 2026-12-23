import type { InvocationProgressEvent } from '@features/queue/data/events';
import type { SocketHub } from '@platform/transport/socketHub';
import type { toaster as appToaster } from '@platform/ui/toaster';

import { getServerRemoteWorkersEnabled } from '@features/identity';
import {
  isRemoteModelTransferMessage,
  REMOTE_MODEL_TRANSFER_PREFIX,
} from '@features/queue/data/remoteModelTransferMessage';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import i18next from 'i18next';

type Phase =
  | 'preparing'
  | 'waiting'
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

const PHASES = new Set<Phase>([
  'preparing',
  'waiting',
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

/** One updating toast per model transfer attempt. */
export const createRemoteModelTransferToasts = (toaster: RemoteModelTransferToastPort) => {
  const active = new Set<string>();
  const terminal = new Set<string>();

  const receive = (value: RemoteModelTransferProgress): void => {
    const id = `irw-model-transfer:${value.backendItemId}:${value.remoteIndex}:${value.modelHash}:${value.transferAttemptId}`;
    if (terminal.has(id)) {
      return;
    }

    const isTerminal = value.phase === 'completed' || value.phase === 'failed' || value.phase === 'cancelled';
    const title = i18next.t('widgets.remoteWorkers.modelTransfer.notificationTitle', {
      slot: value.remoteIndex,
      name: value.name,
    });
    const description = descriptionFor(value);
    const type =
      value.phase === 'completed'
        ? 'success'
        : value.phase === 'failed'
          ? 'error'
          : value.phase === 'cancelled'
            ? 'info'
            : 'loading';
    const duration = isTerminal ? 6000 : Infinity;

    if (isTerminal) {
      if (active.delete(id)) {
        toaster.dismiss(id);
      }
      toaster.create({ id: `${id}:result`, title, description, type, duration });
      terminal.add(id);
      while (terminal.size > MAX_TERMINAL_IDS) {
        const oldest = terminal.values().next().value;
        if (oldest === undefined) {
          break;
        }
        terminal.delete(oldest);
      }
    } else {
      if (active.has(id)) {
        toaster.update(id, { title, description, type, duration });
      } else {
        toaster.create({ id, title, description, type, duration });
      }
      active.add(id);
    }
  };

  const dismissActive = (): void => {
    for (const id of active) {
      toaster.dismiss(id);
    }
    active.clear();
  };

  const dispose = (): void => {
    dismissActive();
    for (const id of terminal) {
      toaster.dismiss(`${id}:result`);
    }
    terminal.clear();
  };

  return { receive, dismissActive, dispose };
};

/** One account-scoped listener on the existing authenticated socket, independent of queue runs. */
export const subscribeRemoteModelTransferToasts = (
  socket: Pick<SocketHub, 'on' | 'onConnectionChange'>,
  toaster: RemoteModelTransferToastPort
): (() => void) => {
  const owner = captureAccountScope();
  if (!owner.accountId || getServerRemoteWorkersEnabled() === false) {
    return () => undefined;
  }

  const sink = createRemoteModelTransferToasts(toaster);
  let disposed = false;
  const detach = socket.on('invocation_progress', (payload) => {
    if (disposed || !isAccountScopeCurrent(owner)) {
      return;
    }
    const event = payload as unknown as Partial<InvocationProgressEvent> | null;
    if (
      typeof event?.message !== 'string' ||
      (owner.accountId !== 'single-user' && event.user_id !== owner.accountId)
    ) {
      return;
    }
    const transfer = parseRemoteModelTransferProgress(event.message);
    if (transfer) {
      sink.receive(transfer);
    }
  });
  // A disconnected socket may miss the terminal event for an active transfer.
  const detachConnection = socket.onConnectionChange((status) => {
    if (!disposed && isAccountScopeCurrent(owner) && status !== 'connected') {
      sink.dismissActive();
    }
  });
  const dispose = (): void => {
    if (disposed) {
      return;
    }
    disposed = true;
    owner.signal.removeEventListener('abort', dispose);
    detach();
    detachConnection();
    sink.dispose();
  };
  owner.signal.addEventListener('abort', dispose, { once: true });
  return dispose;
};
