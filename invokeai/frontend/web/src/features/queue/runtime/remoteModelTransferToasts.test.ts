import type { ConnectionListener } from '@platform/transport/socketHub';

import { setServerRemoteWorkersEnabled } from '@features/identity/data/api';
import { createQueueRealtimeRuntime } from '@features/queue/data/realtimeRuntime';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import i18next from 'i18next';
import { beforeAll, describe, expect, it, vi } from 'vitest';

vi.mock('@platform/ui/toaster', () => ({
  toaster: { create: vi.fn(), update: vi.fn(), dismiss: vi.fn() },
}));

import { isRemoteModelTransferMessage } from '@features/queue/data/remoteModelTransferMessage';
import { toaster } from '@platform/ui/toaster';

import {
  createRemoteModelTransferToasts,
  parseRemoteModelTransferProgress,
  subscribeRemoteModelTransferToasts,
} from './remoteModelTransferToasts';

const envelope = (overrides: Record<string, unknown> = {}) =>
  `[[IRW_MODEL_TRANSFER]]${JSON.stringify({
    backend_item_id: 10,
    transfer_attempt_id: 'a'.repeat(32),
    remote_index: 2,
    model_hash: 'hash',
    name: 'Example',
    directory: true,
    phase: 'downloading',
    bytes: 40,
    total_bytes: 100,
    ...overrides,
  })}`;

beforeAll(async () => {
  const translation = {
    widgets: {
      remoteWorkers: {
        modelTransfer: {
          notificationTitle: 'Remote {{slot}} · {{name}}',
          preparingDirectory: 'Preparing model directory and file checksums…',
          preparingFile: 'Preparing single-file model transfer…',
          waiting: 'Waiting for the remote model installer…',
          downloading: 'Transferring {{percent}}% · {{bytes}} / {{total}}',
          downloadingUnknown: 'Transferred {{bytes}}',
          installing: 'Installing and registering model on remote worker…',
          verifying: 'Verifying installed model hash…',
          completed: 'Model transferred, installed and verified.',
          failedWithDetail: 'Model transfer failed: {{error}}',
          failed: 'Model transfer failed.',
          cancelled: 'Model transfer cancelled for this queue item.',
        },
      },
    },
  };
  await i18next.init({
    lng: 'en',
    fallbackLng: 'en',
    resources: { en: { translation } },
    interpolation: { escapeValue: false },
  });
});

describe('remote model transfer notifications', () => {
  it('validates the dedicated progress envelope', () => {
    expect(isRemoteModelTransferMessage('regular progress')).toBe(false);
    expect(isRemoteModelTransferMessage('[[IRW_MODEL_TRANSFER]]{')).toBe(true);
    expect(parseRemoteModelTransferProgress('regular progress')).toBeNull();
    expect(parseRemoteModelTransferProgress('[[IRW_MODEL_TRANSFER]]{')).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ remote_index: -1 }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ bytes: -1 }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ phase: 'unexpected' }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ transfer_attempt_id: undefined }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ transfer_attempt_id: 'invalid' }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope())?.transferAttemptId).toBe('a'.repeat(32));
    expect(parseRemoteModelTransferProgress(envelope())?.phase).toBe('downloading');
  });

  it('formats transfer notifications using the translation resources', () => {
    vi.clearAllMocks();
    const sink = createRemoteModelTransferToasts(toaster);
    const progress = parseRemoteModelTransferProgress(envelope({ bytes: 1024 ** 2, total_bytes: 2 * 1024 ** 2 }));
    if (!progress) {
      throw new Error('Expected a valid transfer fixture');
    }
    sink.receive(progress);
    expect(toaster.create).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'Remote 2 · Example', description: 'Transferring 50% · 1.0 MiB / 2.0 MiB' })
    );
    sink.receive({ ...progress, totalBytes: 0 });
    expect(toaster.update).toHaveBeenLastCalledWith(
      expect.any(String),
      expect.objectContaining({ description: 'Transferred 1.0 MiB' })
    );
    sink.receive({ ...progress, phase: 'failed', error: 'example failure' });
    expect(toaster.create).toHaveBeenLastCalledWith(
      expect.objectContaining({
        id: expect.stringMatching(/:result$/),
        description: 'Model transfer failed: example failure',
        type: 'error',
        duration: 6000,
      })
    );
    sink.dispose();
  });

  it('bounds remembered terminal transfer ids while keeping active state separate', () => {
    vi.clearAllMocks();
    const sink = createRemoteModelTransferToasts(toaster);

    const transfer = (index: number) => ({
      backendItemId: 1000 + index,
      transferAttemptId: String(index).padStart(32, '0'),
      remoteIndex: 1,
      modelHash: `hash-${index}`,
      name: `Model ${index}`,
      directory: true,
      totalBytes: 1,
    });

    for (let index = 0; index < 257; index += 1) {
      sink.receive({ ...transfer(index), phase: 'completed', bytes: 1 });
    }

    expect(toaster.create).toHaveBeenCalledTimes(257);

    sink.receive({ ...transfer(0), phase: 'downloading', bytes: 0 });
    expect(toaster.create).toHaveBeenCalledTimes(258);

    sink.receive({ ...transfer(256), phase: 'downloading', bytes: 0 });
    expect(toaster.create).toHaveBeenCalledTimes(258);
  });

  it.each(['failed', 'cancelled', 'completed'] as const)(
    'accepts another attempt for the same model after %s without resurrecting the old attempt',
    (phase) => {
      vi.clearAllMocks();
      const sink = createRemoteModelTransferToasts(toaster);
      const first = parseRemoteModelTransferProgress(envelope());
      if (!first) {
        throw new Error('Expected a valid transfer fixture');
      }
      const second = { ...first, transferAttemptId: 'b'.repeat(32) };
      sink.receive(first);
      sink.receive({ ...first, phase });
      sink.receive(second);
      sink.receive(first);
      sink.receive({ ...first, phase });
      sink.receive({ ...second, phase: 'completed' });
      const firstId = `irw-model-transfer:${first.backendItemId}:${first.remoteIndex}:${first.modelHash}:${first.transferAttemptId}`;
      const secondId = `irw-model-transfer:${second.backendItemId}:${second.remoteIndex}:${second.modelHash}:${second.transferAttemptId}`;
      const resultType = phase === 'failed' ? 'error' : phase === 'cancelled' ? 'info' : 'success';

      expect(toaster.create).toHaveBeenCalledTimes(4);
      expect(toaster.update).not.toHaveBeenCalled();
      expect(toaster.dismiss).toHaveBeenNthCalledWith(1, firstId);
      expect(toaster.dismiss).toHaveBeenNthCalledWith(2, secondId);
      expect(toaster.create).toHaveBeenNthCalledWith(
        2,
        expect.objectContaining({ id: `${firstId}:result`, type: resultType, duration: 6000 })
      );
      expect(toaster.create).toHaveBeenLastCalledWith(
        expect.objectContaining({ id: `${secondId}:result`, type: 'success', duration: 6000 })
      );
      sink.dispose();
    }
  );

  it('updates one loading toast, settles it and does not resurrect it', () => {
    vi.clearAllMocks();
    const sink = createRemoteModelTransferToasts(toaster);
    const progress = parseRemoteModelTransferProgress(envelope());
    const completed = parseRemoteModelTransferProgress(envelope({ phase: 'completed', bytes: 100 }));
    expect(progress).not.toBeNull();
    expect(completed).not.toBeNull();
    if (!progress || !completed) {
      return;
    }
    sink.receive(progress);
    sink.receive({ ...progress, bytes: 60 });
    sink.receive(completed);
    sink.receive(progress);
    const id = `irw-model-transfer:${progress.backendItemId}:${progress.remoteIndex}:${progress.modelHash}:${progress.transferAttemptId}`;

    expect(toaster.create).toHaveBeenCalledTimes(2);
    expect(toaster.update).toHaveBeenCalledTimes(1);
    expect(toaster.update).toHaveBeenCalledWith(id, expect.objectContaining({ type: 'loading' }));
    expect(toaster.dismiss).toHaveBeenCalledExactlyOnceWith(id);
    expect(toaster.create).toHaveBeenLastCalledWith(
      expect.objectContaining({ id: `${id}:result`, type: 'success', duration: 6000 })
    );
    expect(vi.mocked(toaster.dismiss).mock.invocationCallOrder[0]).toBeLessThan(
      vi.mocked(toaster.create).mock.invocationCallOrder[1]!
    );
    sink.dispose();
    expect(toaster.dismiss).toHaveBeenCalledTimes(2);
    expect(toaster.dismiss).toHaveBeenLastCalledWith(`${id}:result`);
  });
});

describe('remote model transfer realtime progress isolation', () => {
  it('preserves native generation progress for valid and malformed transfer messages', () => {
    accountLifecycle.activate('user-1');
    const on = vi.fn((_event: string, _handler: (payload: never) => void) => vi.fn());
    const progress = { clear: vi.fn(), clearAll: vi.fn(), set: vi.fn() };
    const runtime = createQueueRealtimeRuntime({
      applyStatusChange: vi.fn(),
      backend: { on, onConnectionChange: vi.fn(() => vi.fn()) },
      invalidate: vi.fn(),
      progress,
      refreshModelCache: vi.fn(),
    });
    try {
      runtime.start();
      const handler = on.mock.calls.find(([event]) => event === 'invocation_progress')?.[1];
      expect(handler).toBeTypeOf('function');
      handler?.({ item_id: 10, message: 'Generating', percentage: 0.4 } as never);
      expect(progress.set).toHaveBeenCalledTimes(1);
      expect(progress.set).toHaveBeenCalledWith(
        10,
        expect.objectContaining({ message: 'Generating', percentage: 0.4 })
      );
      handler?.({ item_id: 10, message: envelope(), percentage: null } as never);
      handler?.({ item_id: 10, message: '[[IRW_MODEL_TRANSFER]]{', percentage: null } as never);
      expect(progress.set).toHaveBeenCalledTimes(1);
      handler?.({ item_id: 10, message: 'Generating', percentage: 0.6 } as never);
      expect(progress.set).toHaveBeenCalledTimes(2);
    } finally {
      runtime.dispose();
      accountLifecycle.invalidate();
    }
  });
});

describe('remote model transfer socket subscription', () => {
  it('does not subscribe to the socket on a server with Remote Workers disabled', () => {
    setServerRemoteWorkersEnabled(false);
    accountLifecycle.activate('single-user');
    const socket = { on: vi.fn(() => vi.fn()), onConnectionChange: vi.fn(() => vi.fn()) };
    try {
      const dispose = subscribeRemoteModelTransferToasts(socket, toaster);
      expect(socket.on).not.toHaveBeenCalled();
      expect(socket.onConnectionChange).not.toHaveBeenCalled();
      dispose();
    } finally {
      accountLifecycle.invalidate();
      setServerRemoteWorkersEnabled(undefined);
    }
  });

  it('dismisses interrupted loading toasts and accepts subsequent transfer progress', () => {
    vi.clearAllMocks();
    accountLifecycle.activate('user-1');
    let handler: ((payload: never) => void) | undefined;
    let connectionChange: ConnectionListener | undefined;
    const detachConnection = vi.fn();
    const socket = {
      on: vi.fn((_event: string, listener: (payload: never) => void) => {
        handler = listener;
        return vi.fn();
      }),
      onConnectionChange: vi.fn((listener: ConnectionListener) => {
        connectionChange = listener;
        listener('connected');
        return detachConnection;
      }),
    };
    const dispose = subscribeRemoteModelTransferToasts(socket, toaster);
    const emit = (message: string) => handler?.({ message, user_id: 'user-1' } as never);
    try {
      emit(envelope());
      expect(toaster.create).toHaveBeenCalledTimes(1);

      connectionChange?.('disconnected');
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      connectionChange?.('disconnected');
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);

      connectionChange?.('connected');
      emit(envelope({ bytes: 60 }));
      expect(toaster.create).toHaveBeenCalledTimes(2);
      emit(envelope({ phase: 'completed', bytes: 100 }));
      expect(toaster.create).toHaveBeenLastCalledWith(
        expect.objectContaining({
          id: expect.stringMatching(/:result$/),
          type: 'success',
          duration: 6000,
        })
      );
      expect(toaster.update).not.toHaveBeenCalled();
      expect(toaster.dismiss).toHaveBeenCalledTimes(2);

      connectionChange?.('disconnected');
      expect(toaster.dismiss).toHaveBeenCalledTimes(2);
      emit(envelope());
      expect(toaster.create).toHaveBeenCalledTimes(3);
    } finally {
      dispose();
      accountLifecycle.invalidate();
    }
    expect(detachConnection).toHaveBeenCalledTimes(1);
  });

  it.each(['user-1', 'single-user'])('scopes events and disposes the listener on account change (%s)', (accountId) => {
    vi.clearAllMocks();
    accountLifecycle.activate(accountId);
    let handler: ((payload: never) => void) | undefined;
    const detach = vi.fn();
    const socket = {
      on: vi.fn((_event: string, listener: (payload: never) => void) => {
        handler = listener;
        return detach;
      }),
      onConnectionChange: vi.fn(() => vi.fn()),
    };
    const dispose = subscribeRemoteModelTransferToasts(socket, toaster);
    const emit = (message: string, userId: string) => handler?.({ message, user_id: userId } as never);
    try {
      expect(socket.on).toHaveBeenCalledWith('invocation_progress', expect.any(Function));
      emit('ordinary generation progress', accountId);
      emit('[[IRW_MODEL_TRANSFER]]{', accountId);
      if (accountId !== 'single-user') {
        emit(envelope(), 'user-2');
      }
      expect(toaster.create).not.toHaveBeenCalled();

      emit(envelope(), accountId === 'single-user' ? 'backend-user' : accountId);
      expect(toaster.create).toHaveBeenCalledTimes(1);
      accountLifecycle.activate(accountId);
      expect(detach).toHaveBeenCalledTimes(1);
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      emit(envelope({ backend_item_id: 11 }), accountId);
      expect(toaster.create).toHaveBeenCalledTimes(1);
    } finally {
      dispose();
      accountLifecycle.invalidate();
    }
    expect(detach).toHaveBeenCalledTimes(1);
  });
});
