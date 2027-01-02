import type * as ServerApi from '@features/queue/data/serverApi';
import type { QueueServerItemDTO } from '@features/queue/data/serverTypes';
import type { ConnectionListener } from '@platform/transport/socketHub';

import { setServerRemoteWorkersEnabled } from '@features/identity/data/api';
import { createQueueRealtimeRuntime } from '@features/queue/data/realtimeRuntime';
import { getQueueItem } from '@features/queue/data/serverApi';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import i18next from 'i18next';
import { beforeAll, describe, expect, it, vi } from 'vitest';

vi.mock('@features/queue/data/serverApi', async (importOriginal) => ({
  ...(await importOriginal<typeof ServerApi>()),
  getQueueItem: vi.fn(),
}));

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
    claim_sequence: 1,
    attempt_sequence: 1,
    remote_index: 2,
    model_hash: 'hash',
    name: 'Example',
    directory: true,
    phase: 'downloading',
    bytes: 40,
    total_bytes: 100,
    ...overrides,
  })}`;

// The deadline wrapper, request settlement and queued recovery all complete through promise continuations.
const flushReconciliation = async (): Promise<void> => {
  for (let index = 0; index < 12; index++) {
    await Promise.resolve();
  }
};

const queueItem = (
  itemId: number,
  status: QueueServerItemDTO['status'] = 'in_progress',
  sequence = 1
): QueueServerItemDTO => ({
  item_id: itemId,
  user_id: 'user-1',
  session_id: 'session',
  batch_id: 'batch',
  created_at: '',
  updated_at: '',
  status,
  status_sequence: sequence,
});

beforeAll(async () => {
  const translation = {
    widgets: {
      remoteWorkers: {
        modelTransfer: {
          notificationTitle: 'Remote {{slot}} · {{name}}',
          preparingDirectory: 'Preparing model directory and file checksums…',
          preparingFile: 'Preparing single-file model transfer…',
          waiting: 'Waiting for the remote model installer…',
          retrying: 'Waiting to retry the model transfer…',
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
    expect(parseRemoteModelTransferProgress(envelope({ claim_sequence: undefined }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ claim_sequence: -1 }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ attempt_sequence: 0 }))).toBeNull();
    expect(parseRemoteModelTransferProgress(envelope({ attempt_sequence: Number.MAX_SAFE_INTEGER + 1 }))).toBeNull();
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
      claimSequence: 1,
      attemptSequence: 1,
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
      const second = { ...first, transferAttemptId: 'b'.repeat(32), attemptSequence: 2 };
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

  it.each(['completed', 'failed'] as const)('keeps one loading toast across capacity retries until %s', (phase) => {
    vi.clearAllMocks();
    const sink = createRemoteModelTransferToasts(toaster);
    const receive = (attempt: string, transferPhase: string) => {
      const progress = parseRemoteModelTransferProgress(
        envelope({
          transfer_attempt_id: attempt.repeat(32),
          attempt_sequence: attempt.charCodeAt(0) - 96,
          phase: transferPhase,
        })
      );
      expect(progress).not.toBeNull();
      if (!progress) {
        throw new Error('Expected a valid transfer fixture');
      }
      sink.receive(progress);
    };
    try {
      for (const attempt of ['a', 'b', 'c']) {
        receive(attempt, 'preparing');
        receive(attempt, 'retrying');
        expect(toaster.create).toHaveBeenCalledTimes(1);
        expect(toaster.dismiss).not.toHaveBeenCalled();
        expect(toaster.update).toHaveBeenLastCalledWith(
          expect.any(String),
          expect.objectContaining({ type: 'loading', description: 'Waiting to retry the model transfer…' })
        );
      }
      receive('d', 'preparing');
      receive('d', phase);
      expect(toaster.create).toHaveBeenCalledTimes(2);
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      expect(toaster.create).toHaveBeenLastCalledWith(
        expect.objectContaining({
          id: expect.stringMatching(/:result$/),
          type: phase === 'completed' ? 'success' : 'error',
          duration: 6000,
        })
      );
      receive('a', 'retrying');
      receive('b', 'preparing');
      receive('d', phase);
      expect(toaster.create).toHaveBeenCalledTimes(2);
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);
    } finally {
      sink.dispose();
    }
  });

  it.each([false, true])('retires a waiting attempt on handoff (same model: %s)', (sameModel) => {
    vi.clearAllMocks();
    const sink = createRemoteModelTransferToasts(toaster);
    const first = parseRemoteModelTransferProgress(envelope({ phase: 'retrying' }));
    const next = parseRemoteModelTransferProgress(
      envelope({
        remote_index: 3,
        model_hash: sameModel ? 'hash' : 'other',
        transfer_attempt_id: 'b'.repeat(32),
        attempt_sequence: 2,
        phase: 'preparing',
      })
    );
    if (!first || !next) {
      throw new Error('Expected valid transfer fixtures');
    }
    sink.receive(first);
    sink.receive(next);
    sink.receive(first);
    expect(toaster.create).toHaveBeenCalledTimes(sameModel ? 1 : 2);
    expect(toaster.dismiss).toHaveBeenCalledTimes(sameModel ? 0 : 1);
    if (sameModel) {
      expect(toaster.update).toHaveBeenLastCalledWith(
        expect.any(String),
        expect.objectContaining({ title: 'Remote 3 · Example' })
      );
    }
    sink.receive({ ...next, phase: 'completed' });
    expect(toaster.dismiss).toHaveBeenCalledTimes(sameModel ? 1 : 2);
    sink.dispose();
  });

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
  it.each([undefined, false, true])(
    'preserves native generation progress for valid and malformed transfer messages (enabled: %s)',
    (enabled) => {
      setServerRemoteWorkersEnabled(enabled);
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
        setServerRemoteWorkersEnabled(undefined);
      }
    }
  );
});

describe('remote model transfer socket subscription', () => {
  it.each(['single-user', 'user-1'])(
    'does not subscribe to the socket on a server with Remote Workers disabled (%s)',
    (accountId) => {
      vi.clearAllMocks();
      setServerRemoteWorkersEnabled(false);
      accountLifecycle.activate(accountId);
      const socket = { on: vi.fn(() => vi.fn()), onConnectionChange: vi.fn(() => vi.fn()) };
      try {
        const dispose = subscribeRemoteModelTransferToasts(socket, toaster);
        expect(socket.on).not.toHaveBeenCalled();
        expect(socket.onConnectionChange).not.toHaveBeenCalled();
        dispose();
        expect(getQueueItem).not.toHaveBeenCalled();
        expect(toaster.create).not.toHaveBeenCalled();
        expect(toaster.update).not.toHaveBeenCalled();
        expect(toaster.dismiss).not.toHaveBeenCalled();
      } finally {
        accountLifecycle.invalidate();
        setServerRemoteWorkersEnabled(undefined);
      }
    }
  );

  it('dismisses interrupted loading toasts and preserves subsequent terminal results', async () => {
    vi.clearAllMocks();
    accountLifecycle.activate('user-1');
    let handler: ((payload: never) => void) | undefined;
    let connectionChange: ConnectionListener | undefined;
    const detachConnection = vi.fn();
    const socket = {
      on: vi.fn((event: string, listener: (payload: never) => void) => {
        if (event === 'invocation_progress') {
          handler = listener;
        }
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
      vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10));
      emit(envelope({ bytes: 60 }));
      await flushReconciliation();
      // A matching claim is not proof that preparation continued during the outage.
      expect(toaster.create).toHaveBeenCalledTimes(1);
      vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10));
      emit(envelope({ phase: 'completed', bytes: 100 }));
      await flushReconciliation();
      expect(toaster.create).toHaveBeenLastCalledWith(
        expect.objectContaining({
          id: expect.stringMatching(/:result$/),
          type: 'success',
          duration: 6000,
        })
      );
      expect(toaster.update).not.toHaveBeenCalled();
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);

      connectionChange?.('disconnected');
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      emit(envelope());
      expect(toaster.create).toHaveBeenCalledTimes(2);
    } finally {
      dispose();
      accountLifecycle.invalidate();
    }
    expect(detachConnection).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['queue_item_status_changed', { item_id: 10, status: 'failed', user_id: 'user-1' }, 'error'],
    ['queue_item_status_changed', { item_id: 10, status: 'canceled', user_id: 'user-1' }, 'info'],
    ['queue_item_status_changed', { item_id: 10, status: 'completed', user_id: 'user-1' }, null],
    [
      'queue_items_canceled',
      { canceled_item_ids: [10, 11], canceled_item_ids_by_user: { 'user-1': [10], 'user-2': [11] } },
      'info',
    ],
    ['invocation_started', { item_id: 10, user_id: 'user-1', status_sequence: 1 }, null],
  ] as const)('cleans up a retry wait on %s (%j)', (eventName, payload, resultType) => {
    vi.clearAllMocks();
    accountLifecycle.activate('user-1');
    const handlers = new Map<string, (payload: never) => void>();
    const socket = {
      on: vi.fn((event: string, handler: (payload: never) => void) => {
        handlers.set(event, handler);
        return () => handlers.delete(event);
      }),
      onConnectionChange: vi.fn(() => vi.fn()),
    };
    const dispose = subscribeRemoteModelTransferToasts(socket, toaster);
    const emit = (event: string, data: unknown) => handlers.get(event)?.(data as never);
    const waiting = (itemId: number, queueId: string, attempt = 'a') => ({
      message: envelope({
        backend_item_id: itemId,
        phase: 'retrying',
        transfer_attempt_id: attempt.repeat(32),
        attempt_sequence: attempt.charCodeAt(0) - 96,
        claim_sequence: attempt === 'a' ? 1 : 3,
      }),
      user_id: 'user-1',
      queue_id: queueId,
    });
    try {
      emit('invocation_progress', waiting(10, 'default'));
      emit('invocation_progress', waiting(11, 'other'));
      // Other accounts and queues must not remove this user's wait.
      emit('queue_item_status_changed', { item_id: 10, status: 'failed', user_id: 'user-2' });
      emit('queue_cleared', { queue_id: 'default', user_id: 'user-2' });
      emit('queue_cleared', { queue_id: 'unrelated', user_id: null });
      emit('queue_item_status_changed', { item_id: 10, status: 'waiting', user_id: 'user-1' });
      expect(toaster.dismiss).not.toHaveBeenCalled();
      emit(eventName, payload);
      expect(toaster.dismiss).toHaveBeenCalledExactlyOnceWith(expect.stringContaining(':10:'));
      expect(toaster.create).toHaveBeenCalledTimes(resultType === null ? 2 : 3);
      if (resultType !== null) {
        expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: resultType, duration: 6000 }));
      }
      emit('invocation_progress', waiting(10, 'default'));
      emit(eventName, payload);
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      const expectedCreates = resultType === null ? 2 : 3;
      expect(toaster.create).toHaveBeenCalledTimes(expectedCreates);
      // Invocation start fences its own claim, not a genuinely newer claim.
      emit('invocation_progress', waiting(10, 'default', 'b'));
      expect(toaster.create).toHaveBeenCalledTimes(expectedCreates + (eventName === 'invocation_started' ? 1 : 0));
    } finally {
      dispose();
      accountLifecycle.invalidate();
    }
    expect(handlers.size).toBe(0);
  });

  describe('delayed transfer lifecycle events', () => {
    const withSubscription = async (
      exercise: (
        emit: (event: string, data: unknown) => void,
        connection: (status: Parameters<ConnectionListener>[0]) => void
      ) => void | Promise<void>
    ): Promise<void> => {
      vi.clearAllMocks();
      vi.mocked(getQueueItem).mockReset();
      accountLifecycle.activate('user-1');
      const handlers = new Map<string, (payload: never) => void>();
      let connectionChange: ConnectionListener | undefined;
      const socket = {
        on: vi.fn((event: string, handler: (payload: never) => void) => {
          handlers.set(event, handler);
          return () => handlers.delete(event);
        }),
        onConnectionChange: vi.fn((listener: ConnectionListener) => {
          connectionChange = listener;
          listener('connected');
          return vi.fn();
        }),
      };
      const dispose = subscribeRemoteModelTransferToasts(socket, toaster);
      try {
        await exercise(
          (event, data) => handlers.get(event)?.(data as never),
          (status) => connectionChange?.(status)
        );
      } finally {
        dispose();
        accountLifecycle.invalidate();
      }
    };
    const transfer = (itemId: number, phase: string, attempt = 'a', error?: string, claimSequence = 1) => ({
      item_id: itemId,
      queue_id: 'default',
      user_id: 'user-1',
      message: envelope({
        backend_item_id: itemId,
        phase,
        transfer_attempt_id: attempt.repeat(32),
        attempt_sequence: attempt.charCodeAt(0) - 96,
        claim_sequence: claimSequence,
        error,
      }),
    });
    const cleared = { queue_id: 'default', user_id: 'user-1' };
    const deleted = (ids: number[]) => ({
      queue_id: 'default',
      canceled_item_ids: ids,
      canceled_item_ids_by_user: { 'user-1': ids },
    });
    const status = (itemId: number, value: string) => ({
      item_id: itemId,
      queue_id: 'default',
      user_id: 'user-1',
      status: value,
    });

    it.each([false, true])(
      'does not resurrect deleted work after clear (preparation observed: %s)',
      async (observed) => {
        await withSubscription((emit) => {
          if (observed) {
            emit('invocation_progress', transfer(10, 'preparing'));
          }
          emit('queue_cleared', cleared);
          emit('queue_items_canceled', deleted([10]));
          const creates = vi.mocked(toaster.create).mock.calls.length;
          emit('invocation_progress', transfer(10, 'retrying'));
          expect(toaster.create).toHaveBeenCalledTimes(creates);
          expect(toaster.dismiss).toHaveBeenCalledTimes(observed ? 1 : 0);
          expect(toaster.update).not.toHaveBeenCalled();
        });
      }
    );

    it('preserves subsequent valid work when an earlier clear arrives late or is duplicated', async () => {
      await withSubscription(async (emit) => {
        vi.mocked(getQueueItem).mockResolvedValue(queueItem(11, 'waiting', 2));
        emit('invocation_progress', transfer(11, 'retrying'));
        emit('queue_cleared', cleared);
        emit('queue_items_canceled', deleted([10]));
        emit('queue_cleared', cleared);
        emit('queue_items_canceled', deleted([10]));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(1);
        expect(toaster.dismiss).not.toHaveBeenCalled();
      });
    });

    it('keeps one loading toast when the earlier attempt retries after the next begins', async () => {
      await withSubscription((emit) => {
        emit('invocation_progress', transfer(10, 'preparing'));
        emit('invocation_progress', transfer(10, 'preparing', 'b'));
        emit('invocation_progress', transfer(10, 'retrying'));
        emit('invocation_progress', transfer(10, 'completed', 'b'));
        expect(toaster.create).toHaveBeenCalledTimes(2);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
        expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: 'success', duration: 6000 }));
      });
    });

    it('preserves a delayed successful transfer result after invocation start', async () => {
      await withSubscription((emit) => {
        emit('invocation_progress', transfer(10, 'verifying'));
        emit('invocation_started', { ...status(10, 'in_progress'), status_sequence: 1 });
        emit('invocation_progress', transfer(10, 'completed'));
        emit('invocation_progress', transfer(10, 'completed'));
        expect(toaster.create).toHaveBeenCalledTimes(2);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
        expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: 'success', duration: 6000 }));
      });
    });

    it('preserves detailed transfer failure when queue settlement arrives first', async () => {
      await withSubscription((emit) => {
        emit('invocation_progress', transfer(10, 'preparing'));
        emit('queue_item_status_changed', status(10, 'failed'));
        emit('invocation_progress', transfer(10, 'failed', 'a', 'Insufficient free disk space'));
        const results = vi
          .mocked(toaster.create)
          .mock.calls.map(([options]) => options)
          .filter(({ type }) => type === 'error');
        const updates = vi
          .mocked(toaster.update)
          .mock.calls.flatMap(([, options]) => (typeof options === 'function' ? [] : [options]))
          .filter(({ type }) => type === 'error');
        expect(results).toHaveLength(1);
        expect(updates.at(-1)?.description ?? results[0]?.description).toBe(
          'Model transfer failed: Insufficient free disk space'
        );
      });
    });

    it('does not evict a transfer cancellation fence through unrelated native invocation starts', async () => {
      await withSubscription((emit) => {
        emit('queue_item_status_changed', status(10, 'canceled'));
        for (let itemId = 100; itemId < 356; itemId++) {
          emit('invocation_started', { ...status(itemId, 'in_progress'), status_sequence: 1 });
        }
        emit('invocation_progress', transfer(10, 'retrying'));
        expect(toaster.create).not.toHaveBeenCalled();
      });
    });

    it('uses the persisted claim version even when an attempt sequence restarts', async () => {
      await withSubscription((emit) => {
        emit('invocation_progress', transfer(10, 'preparing', 'f', undefined, 1));
        emit('invocation_progress', transfer(10, 'preparing', 'a', undefined, 3));
        emit('invocation_progress', transfer(10, 'retrying', 'f', undefined, 1));
        emit('invocation_progress', transfer(10, 'completed', 'a', undefined, 3));
        expect(toaster.create).toHaveBeenCalledTimes(2);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      });
    });

    it('preserves an earlier model result without dismissing a newer model transfer', async () => {
      await withSubscription((emit) => {
        emit('invocation_progress', transfer(10, 'verifying'));
        emit('invocation_progress', {
          ...transfer(10, 'preparing', 'b'),
          message: envelope({
            model_hash: 'second',
            transfer_attempt_id: 'b'.repeat(32),
            attempt_sequence: 2,
            phase: 'preparing',
          }),
        });
        emit('invocation_progress', transfer(10, 'completed'));
        expect(toaster.create).toHaveBeenCalledTimes(3);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
        expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: 'success' }));
      });
    });

    it('does not fence a newer claim on an earlier invocation start without a tracked transfer', async () => {
      await withSubscription((emit) => {
        emit('invocation_started', { ...status(10, 'in_progress'), status_sequence: 1 });
        emit('invocation_progress', transfer(10, 'preparing', 'a', undefined, 3));
        emit('invocation_progress', transfer(10, 'completed', 'a', undefined, 3));
        expect(toaster.create).toHaveBeenCalledTimes(2);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      });
    });

    it('refines a provisional queue failure with the later permanent transfer error', async () => {
      await withSubscription((emit) => {
        emit('invocation_progress', transfer(10, 'retrying'));
        emit('queue_item_status_changed', status(10, 'failed'));
        emit('invocation_progress', transfer(10, 'failed', 'b', 'Insufficient free disk space'));
        emit('invocation_progress', transfer(10, 'failed', 'b', 'Insufficient free disk space'));
        expect(toaster.create).toHaveBeenCalledTimes(2);
        expect(toaster.update).toHaveBeenCalledTimes(1);
        expect(toaster.update).toHaveBeenLastCalledWith(
          expect.stringMatching(/:result$/),
          expect.objectContaining({
            type: 'error',
            description: 'Model transfer failed: Insufficient free disk space',
            duration: 6000,
          })
        );
      });
    });

    it('reconciles an evicted deletion fence without rejecting a surviving older item', async () => {
      await withSubscription(async (emit) => {
        const ids = [10, ...Array.from({ length: 258 }, (_, index) => index + 12)];
        emit('queue_items_canceled', deleted(ids));
        vi.mocked(getQueueItem).mockRejectedValueOnce(new ApiError('Deleted', 404));
        emit('invocation_progress', transfer(10, 'retrying'));
        await flushReconciliation();
        await flushReconciliation();
        expect(toaster.create).not.toHaveBeenCalled();
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(11, 'waiting', 2));
        emit('invocation_progress', transfer(11, 'retrying'));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(1);
      });
    });

    it('reconciles the actual queue scope and rejects another owner on an administrator read', async () => {
      await withSubscription(async (emit, connection) => {
        emit('invocation_progress', { ...transfer(10, 'retrying'), queue_id: 'other' });
        connection('disconnected');
        connection('connected');
        vi.mocked(getQueueItem).mockResolvedValueOnce({ ...queueItem(10, 'waiting', 2), user_id: 'user-2' });
        emit('invocation_progress', { ...transfer(10, 'retrying'), queue_id: 'other' });
        await flushReconciliation();
        expect(getQueueItem).toHaveBeenCalledWith(10, expect.any(AbortSignal), 'other');
        expect(toaster.create).toHaveBeenCalledTimes(1);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      });
    });

    it('does not restore a notification when cancellation wins during reconciliation', async () => {
      await withSubscription(async (emit, connection) => {
        emit('invocation_progress', transfer(10, 'retrying'));
        connection('disconnected');
        connection('connected');
        let resolve: ((item: QueueServerItemDTO) => void) | undefined;
        vi.mocked(getQueueItem).mockReturnValueOnce(
          new Promise((done) => {
            resolve = done;
          })
        );
        emit('invocation_progress', transfer(10, 'retrying'));
        emit('queue_item_status_changed', status(10, 'canceled'));
        resolve?.(queueItem(10, 'waiting', 2));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(1);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      });
    });

    it('does not recreate a canceled transfer after a terminal event was missed on disconnect', async () => {
      await withSubscription(async (emit, connection) => {
        emit('invocation_progress', transfer(10, 'retrying'));
        connection('disconnected');
        connection('connected');
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'canceled', 2));
        emit('invocation_progress', transfer(10, 'retrying'));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(1);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      });
    });

    it('checks unseen progress after a lost connection instead of reviving deleted work', async () => {
      await withSubscription(async (emit, connection) => {
        connection('disconnected');
        connection('connected');
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'canceled', 2));
        emit('invocation_progress', transfer(10, 'retrying'));
        await flushReconciliation();
        expect(toaster.create).not.toHaveBeenCalled();
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(11, 'waiting', 2));
        emit('invocation_progress', transfer(11, 'retrying'));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(1);
      });
    });

    it('aborts an in-flight reconciliation on account change', async () => {
      await withSubscription(async (emit, connection) => {
        emit('invocation_progress', transfer(10, 'retrying'));
        connection('disconnected');
        connection('connected');
        let resolve: ((item: QueueServerItemDTO) => void) | undefined;
        vi.mocked(getQueueItem).mockReturnValueOnce(
          new Promise((done) => {
            resolve = done;
          })
        );
        emit('invocation_progress', transfer(10, 'retrying'));
        const signal = vi.mocked(getQueueItem).mock.calls.at(-1)?.[1];
        accountLifecycle.activate('user-2');
        expect(signal?.aborted).toBe(true);
        resolve?.(queueItem(10, 'waiting', 2));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(1);
      });
    });

    it('preserves distinct terminal results while a reconnect read is pending', async () => {
      await withSubscription(async (emit, connection) => {
        emit('invocation_progress', transfer(10, 'verifying'));
        connection('disconnected');
        connection('connected');
        let resolve: ((item: QueueServerItemDTO) => void) | undefined;
        vi.mocked(getQueueItem).mockReturnValueOnce(
          new Promise((done) => {
            resolve = done;
          })
        );
        emit('invocation_progress', transfer(10, 'completed'));
        emit('invocation_progress', transfer(10, 'preparing', 'b'));
        emit('invocation_progress', transfer(10, 'completed', 'b'));
        resolve?.(queueItem(10));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(3);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
        expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: 'success' }));
      });
    });

    describe('reconciliation recovery', () => {
      it('rejects unseen old retry progress after execution starts but preserves delayed success', async () => {
        await withSubscription(async (emit) => {
          // An alternate worker already has the model; no transfer from the earlier claim was observed.
          emit('queue_item_status_changed', { ...status(10, 'in_progress'), status_sequence: 3 });
          emit('invocation_started', { ...status(10, 'in_progress'), status_sequence: 3 });
          emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, 1));
          await flushReconciliation();
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();
          emit('invocation_progress', transfer(10, 'completed', 'b', undefined, 3));
          await flushReconciliation();
          await flushReconciliation();
          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(
            expect.objectContaining({ type: 'success', duration: 6000 })
          );
        });
      });

      it.each(['canceled', 'waiting'] as const)(
        'reconciles a newer model after reconnect with retained completed history (%s)',
        async (persistedStatus) => {
          await withSubscription(async (emit, connection) => {
            emit('invocation_progress', transfer(10, 'completed'));
            connection('disconnected');
            connection('connected');
            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, persistedStatus, 2));
            emit('invocation_progress', transfer(10, 'retrying', 'b'));
            await flushReconciliation();
            await flushReconciliation();
            expect(getQueueItem).toHaveBeenCalledWith(10, expect.any(AbortSignal), 'default');
            const loading = vi.mocked(toaster.create).mock.calls.filter(([options]) => options.type === 'loading');
            expect(loading).toHaveLength(persistedStatus === 'waiting' ? 1 : 0);
          });
        }
      );

      it('recovers a transient reconciliation failure without another progress event', async () => {
        vi.useFakeTimers();
        try {
          await withSubscription(async (emit, connection) => {
            connection('disconnected');
            connection('connected');
            vi.mocked(getQueueItem)
              .mockRejectedValueOnce(new ApiError('Temporarily unavailable', 503))
              .mockResolvedValueOnce(queueItem(10, 'waiting', 2));
            emit('invocation_progress', transfer(10, 'retrying'));
            await vi.advanceTimersByTimeAsync(60_000);
            expect(getQueueItem).toHaveBeenCalledTimes(2);
            expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
          });
        } finally {
          vi.useRealTimers();
        }
      });

      it('times out a stalled reconciliation and recovers the buffered retry wait', async () => {
        vi.useFakeTimers();
        try {
          await withSubscription(async (emit, connection) => {
            connection('disconnected');
            connection('connected');
            vi.mocked(getQueueItem)
              .mockReturnValueOnce(new Promise<QueueServerItemDTO>(() => {}))
              .mockResolvedValueOnce(queueItem(10, 'waiting', 2));
            emit('invocation_progress', transfer(10, 'retrying'));
            await vi.advanceTimersByTimeAsync(60_000);
            const firstSignal = vi.mocked(getQueueItem).mock.calls[0]?.[1];
            expect(firstSignal?.aborted).toBe(true);
            expect(getQueueItem).toHaveBeenCalledTimes(2);
            expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
          });
        } finally {
          vi.useRealTimers();
        }
      });

      it('recovers work deferred by reconciliation capacity when reads become available', async () => {
        vi.useFakeTimers();
        try {
          await withSubscription(async (emit, connection) => {
            connection('disconnected');
            connection('connected');
            let release: () => void = () => undefined;
            const gate = new Promise<void>((resolve) => {
              release = resolve;
            });
            vi.mocked(getQueueItem).mockImplementation(async (itemId) => {
              await gate;
              return queueItem(itemId, 'waiting', 2);
            });
            try {
              for (let itemId = 1; itemId <= 257; itemId++) {
                emit('invocation_progress', transfer(itemId, 'retrying'));
              }
              expect(getQueueItem).toHaveBeenCalledTimes(8);
              release();
              await vi.advanceTimersByTimeAsync(60_000);
              expect(toaster.create).toHaveBeenCalledWith(
                expect.objectContaining({ id: expect.stringContaining(':257:'), type: 'loading' })
              );
            } finally {
              release();
              vi.mocked(getQueueItem).mockReset();
            }
          });
        } finally {
          vi.useRealTimers();
        }
      });

      it('reconciles existing retry waits when the committed deletion notification is missed', async () => {
        vi.useFakeTimers();
        try {
          await withSubscription(async (emit) => {
            emit('invocation_progress', transfer(10, 'retrying'));
            emit('invocation_progress', transfer(11, 'retrying'));
            vi.mocked(getQueueItem).mockImplementation((itemId) => {
              if (itemId === 10) {
                return Promise.reject(new ApiError('Deleted', 404));
              }
              return Promise.resolve(queueItem(itemId, 'waiting', 2));
            });
            try {
              // The queue-wide clear signal was delivered, but the exact-ID companion was lost.
              emit('queue_cleared', cleared);
              await vi.advanceTimersByTimeAsync(60_000);
              expect(toaster.dismiss).toHaveBeenCalledExactlyOnceWith(expect.stringContaining(':10:'));
            } finally {
              vi.mocked(getQueueItem).mockReset();
            }
          });
        } finally {
          vi.useRealTimers();
        }
      });

      it('restores a still-waiting transfer after reconnect without requiring another progress event', async () => {
        vi.useFakeTimers();
        try {
          await withSubscription(async (emit, connection) => {
            emit('invocation_progress', transfer(10, 'retrying'));
            connection('disconnected');
            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'waiting', 2));
            connection('connected');
            await vi.advanceTimersByTimeAsync(60_000);
            expect(getQueueItem).toHaveBeenCalledWith(10, expect.any(AbortSignal), 'default');
            expect(toaster.create).toHaveBeenCalledTimes(2);
            expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: 'loading' }));
          });
        } finally {
          vi.useRealTimers();
        }
      });

      it('delivers the detailed permanent failure after the provisional result expires', async () => {
        vi.useFakeTimers();
        try {
          await withSubscription(async (emit) => {
            emit('invocation_progress', transfer(10, 'retrying'));
            emit('queue_item_status_changed', status(10, 'failed'));
            const provisional = vi.mocked(toaster.create).mock.calls.at(-1)?.[0];
            expect(provisional).toMatchObject({ type: 'error', duration: 6000 });
            await vi.advanceTimersByTimeAsync(7000);
            // The real toaster reports unmount after expiry or manual dismissal.
            provisional?.onStatusChange?.({ status: 'unmounted' });
            emit('invocation_progress', transfer(10, 'failed', 'b', 'Insufficient free disk space'));
            emit('invocation_progress', transfer(10, 'failed', 'b', 'Insufficient free disk space'));
            expect(toaster.create).toHaveBeenCalledTimes(3);
            expect(toaster.create).toHaveBeenLastCalledWith(
              expect.objectContaining({
                type: 'error',
                description: 'Model transfer failed: Insufficient free disk space',
                duration: 6000,
              })
            );
          });
        } finally {
          vi.useRealTimers();
        }
      });
    });

    describe('finite recovery boundaries', () => {
      it.each([1, 3])('reconciles an evicted execution fence for obsolete claim %s', async (claimSequence) => {
        await withSubscription(async (emit) => {
          emit('invocation_started', { ...status(10, 'in_progress'), status_sequence: 3 });
          for (let itemId = 100; itemId < 356; itemId++) {
            emit('invocation_started', {
              ...status(itemId, 'in_progress'),
              status_sequence: 3,
              invocation_source_id: '__irw_remote_worker_dispatch__',
            });
          }
          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
          emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, claimSequence));
          await flushReconciliation();
          expect(getQueueItem).toHaveBeenCalledWith(10, expect.any(AbortSignal), 'default');
          expect(toaster.create).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'loading' }));

          // A confirmed subsequent retry wait is not obsolete just because an older execution fence was evicted.
          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'waiting', 6));
          emit('invocation_progress', transfer(10, 'retrying', 'b', undefined, 5));
          await flushReconciliation();
          expect(toaster.create).toHaveBeenCalledWith(expect.objectContaining({ type: 'loading' }));
        });
      });

      it('does not treat a matching in-progress claim after a missed execution start as proof of preparation', async () => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');
          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
          emit('invocation_progress', transfer(10, 'verifying', 'a', undefined, 3));
          await flushReconciliation();
          expect(getQueueItem).toHaveBeenCalledWith(10, expect.any(AbortSignal), 'default');
          expect(toaster.create).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'loading' }));
          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
          emit('invocation_progress', transfer(10, 'completed', 'a', undefined, 3));
          await flushReconciliation();
          expect(toaster.create).toHaveBeenCalledWith(expect.objectContaining({ type: 'success' }));
        });
      });

      it.each([
        ['buffered', 'waiting'],
        ['buffered', 'completed'],
        ['subsequent', 'waiting'],
        ['subsequent', 'completed'],
      ] as const)(
        'preserves preparation uncertainty after an earlier model result (%s, %s)',
        async (arrival, outcome) => {
          await withSubscription(async (emit, connection) => {
            connection('disconnected');
            connection('connected');
            let resolve: ((item: QueueServerItemDTO) => void) | undefined;
            vi.mocked(getQueueItem).mockReturnValueOnce(
              new Promise((done) => {
                resolve = done;
              })
            );
            const completed = transfer(10, 'completed', 'a', undefined, 3);
            const progress = transfer(10, 'verifying', 'b', undefined, 3);
            emit('invocation_progress', completed);
            if (arrival === 'buffered') {
              emit('invocation_progress', progress);
            }
            resolve?.(queueItem(10, 'in_progress', 3));
            await flushReconciliation();
            expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'success' }));

            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
            emit('invocation_progress', progress);
            await flushReconciliation();
            expect(toaster.create).toHaveBeenCalledTimes(1);
            expect(getQueueItem).toHaveBeenCalledTimes(2);

            // Another copy of the older result must not erase the newer attempt's uncertainty.
            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
            emit('invocation_progress', completed);
            emit('invocation_progress', progress);
            await flushReconciliation();
            expect(toaster.create).toHaveBeenCalledTimes(1);

            vi.mocked(getQueueItem).mockResolvedValueOnce(
              queueItem(10, outcome === 'waiting' ? 'waiting' : 'in_progress', outcome === 'waiting' ? 4 : 3)
            );
            emit(
              'invocation_progress',
              transfer(10, outcome === 'waiting' ? 'retrying' : 'completed', 'b', undefined, 3)
            );
            await flushReconciliation();
            expect(toaster.create).toHaveBeenCalledTimes(2);
            expect(toaster.create).toHaveBeenLastCalledWith(
              expect.objectContaining({ type: outcome === 'waiting' ? 'loading' : 'success' })
            );
          });
        }
      );

      it('restores a retry wait from its matching queue status without another progress event', async () => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');

          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));

          const retry = transfer(10, 'retrying', 'a', undefined, 3);
          emit('invocation_progress', retry);
          await flushReconciliation();

          // The snapshot cannot yet confirm the retry boundary.
          expect(toaster.create).not.toHaveBeenCalled();

          vi.mocked(getQueueItem).mockResolvedValue(queueItem(10, 'waiting', 4));

          const waiting = { ...status(10, 'waiting'), status_sequence: 4 };
          emit('queue_item_status_changed', waiting);
          await flushReconciliation();

          // The matching queue version must restore the retained retry.
          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));

          // Duplicate status events must not duplicate notifications.
          emit('queue_item_status_changed', waiting);
          await flushReconciliation();
          expect(toaster.create).toHaveBeenCalledTimes(1);

          // A newer claim invalidates the previous retry notice.
          emit('queue_item_status_changed', {
            ...status(10, 'in_progress'),
            status_sequence: 5,
          });
          expect(toaster.dismiss).toHaveBeenCalledTimes(1);

          // Delayed status delivery must not resurrect the old attempt.
          emit('queue_item_status_changed', waiting);
          await flushReconciliation();
          expect(toaster.create).toHaveBeenCalledTimes(1);
        });
      });

      it.each(['waiting', 'pending'] as const)(
        'retains an uncertain retry after preparation until the matching %s version',
        async (queueStatus) => {
          await withSubscription(async (emit, connection) => {
            connection('disconnected');
            connection('connected');

            const preparation = transfer(10, 'preparing', 'a', undefined, 3);
            const retry = transfer(10, 'retrying', 'a', undefined, 3);

            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
            emit('invocation_progress', preparation);
            await flushReconciliation();
            expect(toaster.create).not.toHaveBeenCalled();

            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
            emit('invocation_progress', retry);
            await flushReconciliation();
            expect(toaster.create).not.toHaveBeenCalled();
            expect(getQueueItem).toHaveBeenCalledTimes(2);

            // Delayed preparation must not erase the retry boundary.
            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
            emit('invocation_progress', preparation);
            await flushReconciliation();
            expect(toaster.create).not.toHaveBeenCalled();

            vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, queueStatus, 4));
            emit('queue_item_status_changed', {
              ...status(10, queueStatus),
              status_sequence: 4,
            });
            await flushReconciliation();

            expect(toaster.create).toHaveBeenCalledExactlyOnceWith(
              expect.objectContaining({ type: 'loading', description: 'Waiting to retry the model transfer…' })
            );
          });
        }
      );

      it.each([
        ['waiting', true],
        ['pending', true],
        ['waiting', false],
        ['pending', false],
      ] as const)(
        'restarts exhausted retry reconciliation at %s once (API recovered: %s)',
        async (queueStatus, recovered) => {
          vi.useFakeTimers();
          try {
            await withSubscription(async (emit, connection) => {
              connection('disconnected');
              connection('connected');
              vi.mocked(getQueueItem).mockRejectedValue(new ApiError('Temporarily unavailable', 503));
              emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, 3));
              await vi.advanceTimersByTimeAsync(60_000);
              expect(getQueueItem).toHaveBeenCalledTimes(4);
              const loading = () =>
                vi.mocked(toaster.create).mock.calls.filter(([options]) => options.type === 'loading');
              expect(loading()).toHaveLength(0);
              expect(toaster.create).toHaveBeenCalledWith(expect.objectContaining({ type: 'error' }));

              const matching = { ...status(10, queueStatus), status_sequence: 4 };
              if (recovered) {
                vi.mocked(getQueueItem).mockResolvedValue(queueItem(10, queueStatus, 4));
              }
              emit('queue_item_status_changed', { ...matching, queue_id: 'other' });
              emit('queue_item_status_changed', { ...matching, user_id: 'user-2' });
              await vi.advanceTimersByTimeAsync(60_000);
              expect(getQueueItem).toHaveBeenCalledTimes(4);
              expect(loading()).toHaveLength(0);

              emit('queue_item_status_changed', matching);
              emit('queue_item_status_changed', matching);
              await vi.advanceTimersByTimeAsync(60_000);
              expect(getQueueItem).toHaveBeenCalledTimes(recovered ? 5 : 8);
              expect(loading()).toHaveLength(recovered ? 1 : 0);
              if (recovered) {
                expect(loading()[0]?.[0]).toMatchObject({ description: 'Waiting to retry the model transfer…' });
              }

              // The same version cannot replenish a finite read budget indefinitely.
              emit('queue_item_status_changed', matching);
              await vi.advanceTimersByTimeAsync(60_000);
              expect(getQueueItem).toHaveBeenCalledTimes(recovered ? 5 : 8);
              expect(loading()).toHaveLength(recovered ? 1 : 0);
            });
          } finally {
            vi.useRealTimers();
          }
        }
      );

      it.each([
        'cancellation',
        'newer claim',
        'account change',
        'persisted cancellation',
        'persisted newer claim',
        'different owner',
      ] as const)('does not restore an automatically reconciled retry after %s', async (outcome) => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');

          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));

          emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, 3));
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();

          let resolve: ((item: QueueServerItemDTO) => void) | undefined;

          vi.mocked(getQueueItem).mockReturnValueOnce(
            new Promise((done) => {
              resolve = done;
            })
          );

          emit('queue_item_status_changed', {
            ...status(10, 'waiting'),
            status_sequence: 4,
          });

          expect(getQueueItem).toHaveBeenCalledTimes(2);
          expect(resolve).toBeDefined();

          let snapshot = queueItem(10, 'waiting', 4);

          switch (outcome) {
            case 'cancellation':
              emit('queue_item_status_changed', {
                ...status(10, 'canceled'),
                status_sequence: 5,
              });
              break;
            case 'newer claim':
              emit('queue_item_status_changed', {
                ...status(10, 'in_progress'),
                status_sequence: 5,
              });
              break;
            case 'account change':
              accountLifecycle.invalidate();
              break;
            case 'persisted cancellation':
              snapshot = queueItem(10, 'canceled', 5);
              break;
            case 'persisted newer claim':
              snapshot = queueItem(10, 'in_progress', 5);
              break;
            case 'different owner':
              snapshot = { ...snapshot, user_id: 'user-2' };
              break;
          }

          resolve?.(snapshot);
          await flushReconciliation();

          expect(toaster.create).not.toHaveBeenCalled();
        });
      });

      it('restores an uncertain retry at its matching pending version', async () => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');

          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));

          emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, 3));
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();

          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'pending', 4));

          emit('queue_item_status_changed', {
            ...status(10, 'pending'),
            status_sequence: 4,
          });

          await flushReconciliation();

          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
        });
      });

      it('restores a retry wait when a previously uncertain claim is authoritatively waiting', async () => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');
          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'in_progress', 3));
          const retry = transfer(10, 'retrying', 'a', undefined, 3);
          emit('invocation_progress', retry);
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();
          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'waiting', 4));
          emit('invocation_progress', retry);
          await flushReconciliation();
          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
        });
      });

      it.each([
        ['per-item', 'in_progress'],
        ['global', 'in_progress'],
        ['per-item', 'waiting'],
        ['global', 'waiting'],
      ] as const)(
        'does not restore completed progress after %s result-buffer overflow (%s)',
        async (limit, persistedStatus) => {
          vi.useFakeTimers();
          try {
            await withSubscription(async (emit, connection) => {
              connection('disconnected');
              connection('connected');
              let release: () => void = () => undefined;
              const gate = new Promise<void>((resolve) => {
                release = resolve;
              });
              vi.mocked(getQueueItem).mockImplementation(async (itemId) => {
                await gate;
                return queueItem(itemId, persistedStatus, persistedStatus === 'waiting' ? 4 : 3);
              });
              const event = (itemId: number, attemptSequence: number, phase: string) => ({
                ...transfer(itemId, phase),
                message: envelope({
                  backend_item_id: itemId,
                  transfer_attempt_id: attemptSequence.toString(16).padStart(32, '0'),
                  attempt_sequence: attemptSequence,
                  claim_sequence: 3,
                  phase,
                }),
              });
              try {
                const itemCount = limit === 'global' ? 4 : 1;
                for (let itemId = 1; itemId <= itemCount; itemId++) {
                  for (let sequence = 1; sequence <= 256; sequence++) {
                    emit('invocation_progress', event(itemId, sequence, 'completed'));
                  }
                }
                const itemId = limit === 'global' ? 5 : 1;
                const sequence = limit === 'global' ? 1 : 257;
                const progress = event(itemId, sequence, persistedStatus === 'waiting' ? 'retrying' : 'verifying');
                emit('invocation_progress', progress);
                emit('invocation_progress', event(itemId, sequence, 'completed'));
                emit('invocation_progress', progress);
                release();
                await vi.advanceTimersByTimeAsync(100);
                expect(toaster.create).toHaveBeenCalledWith(expect.objectContaining({ type: 'error' }));
                const loadingCount = () =>
                  vi.mocked(toaster.create).mock.calls.filter(([options]) => options.type === 'loading').length;
                expect(loadingCount()).toBe(0);
                // The dropped terminal detail must still prevent delayed progress from resurrecting that attempt.
                emit('invocation_progress', progress);
                await vi.advanceTimersByTimeAsync(100);
                expect(loadingCount()).toBe(0);
                vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(itemId, 'waiting', 4));
                emit('invocation_progress', event(itemId, sequence + 1, 'retrying'));
                await vi.advanceTimersByTimeAsync(100);
                expect(loadingCount()).toBe(1);
              } finally {
                release();
                vi.mocked(getQueueItem).mockReset();
              }
            });
          } finally {
            vi.useRealTimers();
          }
        }
      );

      it('can warn about a distinct recovery failure after the earlier warning expires', async () => {
        vi.useFakeTimers();
        try {
          await withSubscription(async (emit, connection) => {
            connection('disconnected');
            connection('connected');
            vi.mocked(getQueueItem).mockImplementation(() => new Promise<QueueServerItemDTO>(() => {}));
            for (let itemId = 1; itemId <= 1025; itemId++) {
              emit('invocation_progress', transfer(itemId, 'retrying'));
            }
            expect(getQueueItem).toHaveBeenCalledTimes(8);
            expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'error' }));
            emit('invocation_progress', transfer(1026, 'retrying'));
            expect(toaster.create).toHaveBeenCalledTimes(1);
            await vi.advanceTimersByTimeAsync(7000);
            emit('invocation_progress', transfer(1027, 'retrying'));
            expect(toaster.create).toHaveBeenCalledTimes(2);
            expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: 'error' }));
          });
        } finally {
          vi.useRealTimers();
        }
      });

      it('does not silently clear an overflow warning when reconnect cannot recover discarded events', async () => {
        await withSubscription((emit, connection) => {
          connection('disconnected');
          vi.mocked(toaster.create).mockReturnValueOnce('overflow-warning');
          for (let itemId = 1; itemId <= 1025; itemId++) {
            emit('invocation_progress', transfer(itemId, 'retrying'));
          }
          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'error' }));
          connection('connected');
          // Reconnect alone is not proof that the information discarded at the limit was recovered.
          const dismissed = vi.mocked(toaster.dismiss).mock.calls.some(([id]) => id === 'overflow-warning');
          expect(!dismissed || vi.mocked(toaster.create).mock.calls.length > 1).toBe(true);
        });
      });
    });

    it('preserves an unseen remote execution fence across unrelated first native claims', async () => {
      await withSubscription((emit) => {
        emit('invocation_started', {
          ...status(10, 'in_progress'),
          status_sequence: 1,
          invocation_source_id: '__irw_remote_worker_dispatch__',
        });
        for (let itemId = 100; itemId < 356; itemId++) {
          emit('invocation_started', { ...status(itemId, 'in_progress'), status_sequence: 1 });
        }
        emit('invocation_progress', transfer(10, 'retrying'));
        expect(toaster.create).not.toHaveBeenCalled();
        emit('invocation_progress', transfer(10, 'completed', 'b'));
        expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'success' }));
      });
    });

    it('keeps buffered newer progress when a delayed older invocation starts during a read', async () => {
      await withSubscription(async (emit, connection) => {
        connection('disconnected');
        connection('connected');
        let resolve: ((item: QueueServerItemDTO) => void) | undefined;
        vi.mocked(getQueueItem).mockReturnValueOnce(
          new Promise((done) => {
            resolve = done;
          })
        );
        emit('invocation_progress', transfer(10, 'retrying', 'b', undefined, 3));
        emit('invocation_started', { ...status(10, 'in_progress'), status_sequence: 1 });
        resolve?.(queueItem(10, 'waiting', 4));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
      });
    });

    it('does not revive deleted work from a read started before a clear invalidation', async () => {
      await withSubscription(async (emit, connection) => {
        connection('disconnected');
        connection('connected');
        let resolve: ((item: QueueServerItemDTO) => void) | undefined;
        vi.mocked(getQueueItem)
          .mockReturnValueOnce(
            new Promise((done) => {
              resolve = done;
            })
          )
          .mockRejectedValueOnce(new ApiError('Deleted', 404));
        emit('invocation_progress', transfer(10, 'retrying'));
        const signal = vi.mocked(getQueueItem).mock.calls[0]?.[1];
        emit('queue_cleared', cleared);
        expect(signal?.aborted).toBe(true);
        resolve?.(queueItem(10, 'waiting', 2));
        await flushReconciliation();
        expect(toaster.create).not.toHaveBeenCalled();
      });
    });

    it('checks first-observed progress after a clear whose exact-ID event was missed', async () => {
      await withSubscription(async (emit) => {
        emit('queue_cleared', cleared);
        vi.mocked(getQueueItem).mockRejectedValueOnce(new ApiError('Deleted', 404));
        emit('invocation_progress', transfer(10, 'retrying'));
        await flushReconciliation();
        expect(toaster.create).not.toHaveBeenCalled();
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(11, 'waiting', 2));
        emit('invocation_progress', transfer(11, 'retrying'));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledExactlyOnceWith(
          expect.objectContaining({ id: expect.stringContaining(':11:'), type: 'loading' })
        );
      });
    });

    it.each(['reconnect', 'clear'] as const)(
      'restores live progress for consecutive fresh transfers after %s',
      async (invalidation) => {
        await withSubscription(async (emit, connection) => {
          if (invalidation === 'reconnect') {
            connection('disconnected');
            connection('connected');
          } else {
            emit('queue_cleared', cleared);
          }

          vi.mocked(getQueueItem).mockImplementation((itemId) =>
            Promise.resolve({
              ...queueItem(itemId),
              remote_model_transfer_attempt_id: 'a'.repeat(32),
            })
          );

          for (const itemId of [20, 21]) {
            emit('queue_item_status_changed', {
              ...status(itemId, 'in_progress'),
              status_sequence: 1,
            });

            emit('invocation_progress', transfer(itemId, 'preparing'));
            await flushReconciliation();

            emit('invocation_progress', transfer(itemId, 'downloading'));
            await flushReconciliation();

            emit('invocation_progress', transfer(itemId, 'installing'));
            await flushReconciliation();

            emit('invocation_progress', transfer(itemId, 'completed'));
            await flushReconciliation();
          }

          const created = vi.mocked(toaster.create).mock.calls.map(([options]) => options);
          expect.soft(created.filter(({ type }) => type === 'loading')).toHaveLength(2);
          expect.soft(created.filter(({ type }) => type === 'success')).toHaveLength(2);
          expect.soft(toaster.update).toHaveBeenCalledTimes(4);
          expect.soft(getQueueItem).toHaveBeenCalledTimes(2);
        });
      }
    );

    it.each(['reconnect', 'clear'] as const)(
      'does not trust a delayed claim or another active attempt after %s',
      async (invalidation) => {
        await withSubscription(async (emit, connection) => {
          if (invalidation === 'reconnect') {
            connection('disconnected');
            connection('connected');
          } else {
            emit('queue_cleared', cleared);
          }
          emit('queue_item_status_changed', { ...status(20, 'in_progress'), status_sequence: 1 });
          vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(20));
          emit('invocation_progress', transfer(20, 'preparing'));
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();

          vi.mocked(getQueueItem).mockResolvedValueOnce({
            ...queueItem(20),
            remote_model_transfer_attempt_id: 'b'.repeat(32),
          });
          emit('invocation_progress', transfer(20, 'downloading'));
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();

          vi.mocked(getQueueItem).mockResolvedValueOnce({
            ...queueItem(20),
            remote_model_transfer_attempt_id: 'b'.repeat(32),
          });
          emit('invocation_progress', transfer(20, 'preparing', 'b'));
          await flushReconciliation();
          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
          emit('queue_items_canceled', deleted([20]));
          emit('invocation_progress', transfer(20, 'downloading', 'b'));
          expect(toaster.dismiss).toHaveBeenCalledTimes(1);
          expect(toaster.update).not.toHaveBeenCalled();
        });
      }
    );

    it.each(['preparing', 'retrying'] as const)(
      'rejects a matching old transfer response after a newer queue claim (%s)',
      async (phase) => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');
          let resolve: ((item: QueueServerItemDTO) => void) | undefined;
          vi.mocked(getQueueItem)
            .mockReturnValueOnce(
              new Promise((done) => {
                resolve = done;
              })
            )
            .mockResolvedValue(queueItem(10, 'in_progress', 3));
          emit('invocation_progress', transfer(10, 'preparing'));
          expect(resolve).toBeDefined();
          if (phase === 'retrying') {
            emit('invocation_progress', transfer(10, 'retrying'));
          }
          emit('queue_item_status_changed', { ...status(10, 'waiting'), status_sequence: 2 });
          emit('queue_item_status_changed', { ...status(10, 'in_progress'), status_sequence: 3 });
          resolve?.({ ...queueItem(10), remote_model_transfer_attempt_id: 'a'.repeat(32) });
          await flushReconciliation();
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();
        });
      }
    );

    it.each([
      ['reconnect', 'before the first read completes'],
      ['reconnect', 'after the first read completes'],
      ['clear', 'before the first read completes'],
      ['clear', 'after the first read completes'],
    ] as const)('shows one retry notification after %s when the retry arrives %s', async (invalidation, order) => {
      await withSubscription(async (emit, connection) => {
        if (invalidation === 'reconnect') {
          connection('disconnected');
          connection('connected');
        } else {
          emit('queue_cleared', cleared);
        }
        vi.mocked(getQueueItem).mockResolvedValue(queueItem(10, 'waiting', 3));

        emit('invocation_progress', transfer(10, 'preparing', 'a', undefined, 2));
        if (order === 'after the first read completes') {
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();
        }
        emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, 2));
        await flushReconciliation();
        // Delayed copies must not add a second notification.
        emit('invocation_progress', transfer(10, 'preparing', 'a', undefined, 2));
        emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, 2));
        await flushReconciliation();

        expect(toaster.create).toHaveBeenCalledExactlyOnceWith(
          expect.objectContaining({ type: 'loading', description: 'Waiting to retry the model transfer…' })
        );
        expect(toaster.dismiss).not.toHaveBeenCalled();
      });
    });

    it.each(['cancellation', 'a newer claim', 'a newer claim reported by the read'] as const)(
      'keeps a rejected preparation silent after %s',
      async (guard) => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');
          vi.mocked(getQueueItem).mockResolvedValue(queueItem(10, 'waiting', 3));
          emit('invocation_progress', transfer(10, 'preparing', 'a', undefined, 2));
          await flushReconciliation();

          if (guard === 'cancellation') {
            emit('queue_items_canceled', deleted([10]));
          } else if (guard === 'a newer claim') {
            emit('queue_item_status_changed', { ...status(10, 'in_progress'), status_sequence: 4 });
          } else {
            vi.mocked(getQueueItem).mockResolvedValue(queueItem(10, 'waiting', 5));
          }
          emit('invocation_progress', transfer(10, 'retrying', 'a', undefined, 2));
          await flushReconciliation();

          expect(toaster.create).not.toHaveBeenCalled();
        });
      }
    );

    it('keeps a confirmed retry wait but retires it on a newer claim', async () => {
      await withSubscription(async (emit, connection) => {
        connection('disconnected');
        connection('connected');
        emit('queue_item_status_changed', { ...status(10, 'waiting'), status_sequence: 2 });
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10, 'waiting', 2));
        emit('invocation_progress', transfer(10, 'retrying'));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
        emit('queue_item_status_changed', { ...status(10, 'in_progress'), status_sequence: 3 });
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
        emit('invocation_progress', transfer(10, 'retrying'));
        expect(toaster.create).toHaveBeenCalledTimes(1);
        vi.mocked(getQueueItem).mockResolvedValueOnce({
          ...queueItem(10, 'in_progress', 3),
          remote_model_transfer_attempt_id: 'b'.repeat(32),
        });
        emit('invocation_progress', transfer(10, 'preparing', 'b', undefined, 3));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(2);
        emit('queue_item_status_changed', { ...status(10, 'waiting'), status_sequence: 2 });
        emit('invocation_progress', transfer(10, 'downloading', 'b', undefined, 3));
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
        expect(toaster.update).toHaveBeenCalledTimes(1);
      });
    });

    it('retains the observed waiting version across history eviction while a read is pending', async () => {
      vi.useFakeTimers();
      try {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');
          let resolve: ((item: QueueServerItemDTO) => void) | undefined;
          vi.mocked(getQueueItem)
            .mockReturnValueOnce(
              new Promise((done) => {
                resolve = done;
              })
            )
            .mockResolvedValueOnce(queueItem(10, 'waiting', 2));
          emit('invocation_progress', transfer(10, 'retrying'));
          emit('queue_item_status_changed', { ...status(10, 'waiting'), status_sequence: 2 });
          for (let id = 100; id < 400; id++) {
            emit('queue_item_status_changed', { ...status(id, 'in_progress'), status_sequence: 3 });
          }
          emit('queue_item_status_changed', { ...status(10, 'in_progress'), status_sequence: 1 });
          resolve?.({ ...queueItem(10), remote_model_transfer_attempt_id: 'a'.repeat(32) });
          await flushReconciliation();
          expect(toaster.create).not.toHaveBeenCalled();
          await vi.advanceTimersByTimeAsync(500);
          await flushReconciliation();
          expect(getQueueItem).toHaveBeenCalledTimes(2);
          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'loading' }));
        });
      } finally {
        vi.useRealTimers();
      }
    });

    it('retains delayed results while rejecting obsolete buffered progress', async () => {
      await withSubscription(async (emit, connection) => {
        connection('disconnected');
        connection('connected');
        let resolve: ((item: QueueServerItemDTO) => void) | undefined;
        vi.mocked(getQueueItem).mockReturnValueOnce(
          new Promise((done) => {
            resolve = done;
          })
        );
        emit('invocation_progress', transfer(10, 'preparing', 'b'));
        emit('invocation_progress', transfer(10, 'completed', 'a'));
        emit('queue_item_status_changed', { ...status(10, 'in_progress'), status_sequence: 3 });
        resolve?.(queueItem(10, 'in_progress', 3));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'success' }));
      });
    });

    it.each([false, true])(
      'retains execution-start evidence across eviction while a result keeps reconciliation pending (delayed start: %s)',
      async (delayedStart) => {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');
          let resolve: ((item: QueueServerItemDTO) => void) | undefined;
          vi.mocked(getQueueItem)
            .mockReturnValueOnce(
              new Promise((done) => {
                resolve = done;
              })
            )
            .mockResolvedValueOnce({
              ...queueItem(10, 'in_progress', 5),
              remote_model_transfer_attempt_id: 'c'.repeat(32),
            });
          emit('invocation_progress', transfer(10, 'completed', 'a', undefined, 3));
          emit('invocation_progress', transfer(10, 'preparing', 'b', undefined, 3));
          expect(resolve).toBeDefined();
          expect(getQueueItem).toHaveBeenCalledTimes(1);
          emit('invocation_started', { ...status(10, 'in_progress'), status_sequence: 3 });
          for (let id = 100; id < 400; id++) {
            emit('invocation_started', { ...status(id, 'in_progress'), status_sequence: 3 });
          }
          if (delayedStart) {
            emit('invocation_started', { ...status(10, 'in_progress'), status_sequence: 1 });
          }
          emit('invocation_progress', transfer(10, 'downloading', 'b', undefined, 3));
          resolve?.({
            ...queueItem(10, 'in_progress', 3),
            remote_model_transfer_attempt_id: 'b'.repeat(32),
          });
          await flushReconciliation();
          expect(getQueueItem).toHaveBeenCalledTimes(1);
          expect(toaster.create).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'success' }));

          // The execution fence belongs to claim 3, not a genuinely newer claim.
          emit('invocation_progress', transfer(10, 'preparing', 'c', undefined, 5));
          await flushReconciliation();
          expect(getQueueItem).toHaveBeenCalledTimes(2);
          expect(toaster.create).toHaveBeenCalledTimes(2);
          expect(toaster.create).toHaveBeenLastCalledWith(
            expect.objectContaining({ type: 'loading', id: expect.stringContaining('c'.repeat(32)) })
          );
        });
      }
    );

    it('cancellation removes deferred retry work before the retry timer fires', async () => {
      vi.useFakeTimers();
      try {
        await withSubscription(async (emit, connection) => {
          connection('disconnected');
          connection('connected');
          vi.mocked(getQueueItem).mockRejectedValueOnce(new ApiError('Unavailable', 503));
          emit('invocation_progress', transfer(10, 'retrying'));
          await flushReconciliation();
          emit('queue_items_canceled', deleted([10]));
          await vi.advanceTimersByTimeAsync(60_000);
          expect(getQueueItem).toHaveBeenCalledTimes(1);
          expect(toaster.create).not.toHaveBeenCalled();
        });
      } finally {
        vi.useRealTimers();
      }
    });

    it('does not restore a superseded retry wait after reconnect', async () => {
      await withSubscription(async (emit, connection) => {
        emit('invocation_progress', transfer(10, 'retrying'));
        connection('disconnected');
        connection('connected');
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10));
        emit('invocation_progress', transfer(10, 'preparing', 'b'));
        await flushReconciliation();
        // The newer attempt's preparation is uncertain, but its terminal result remains valid.
        vi.mocked(getQueueItem).mockResolvedValueOnce(queueItem(10));
        emit('invocation_progress', transfer(10, 'retrying'));
        emit('invocation_progress', transfer(10, 'completed', 'b'));
        await flushReconciliation();
        expect(toaster.create).toHaveBeenCalledTimes(2);
        expect(toaster.dismiss).toHaveBeenCalledTimes(1);
        expect(toaster.create).toHaveBeenLastCalledWith(expect.objectContaining({ type: 'success', duration: 6000 }));
      });
    });
  });

  it.each(['user-1', 'single-user'])('scopes events and disposes the listener on account change (%s)', (accountId) => {
    vi.clearAllMocks();
    accountLifecycle.activate(accountId);
    let handler: ((payload: never) => void) | undefined;
    const detach = vi.fn();
    const socket = {
      on: vi.fn((event: string, listener: (payload: never) => void) => {
        if (event === 'invocation_progress') {
          handler = listener;
        }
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
      expect(detach).toHaveBeenCalledTimes(socket.on.mock.calls.length);
      expect(toaster.dismiss).toHaveBeenCalledTimes(1);
      emit(envelope({ backend_item_id: 11 }), accountId);
      expect(toaster.create).toHaveBeenCalledTimes(1);
    } finally {
      dispose();
      accountLifecycle.invalidate();
    }
    expect(detach).toHaveBeenCalledTimes(socket.on.mock.calls.length);
  });
});
