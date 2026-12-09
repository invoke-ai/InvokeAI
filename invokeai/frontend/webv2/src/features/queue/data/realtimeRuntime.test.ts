import { accountLifecycle } from '@platform/state/accountLifecycle';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { createQueueRealtimeRuntime } from './realtimeRuntime';

describe('queue realtime runtime', () => {
  const handlers = new Map<string, (payload: never) => void>();
  const detachers: Array<ReturnType<typeof vi.fn>> = [];
  const backend = {
    on: vi.fn((event: string, handler: (payload: never) => void) => {
      handlers.set(event, handler);
      const detach = vi.fn(() => handlers.delete(event));
      detachers.push(detach);
      return detach;
    }),
    onConnectionChange: vi.fn((handler: (status: 'connected') => void) => {
      handler('connected');
      const detach = vi.fn();
      detachers.push(detach);
      return detach;
    }),
  };
  const refresher = { refresh: vi.fn(() => Promise.resolve()), refreshAll: vi.fn(() => Promise.resolve()) };
  const progress = { clear: vi.fn(), clearAll: vi.fn(), set: vi.fn() };
  const refreshModelCache = vi.fn();
  const create = () => createQueueRealtimeRuntime({ backend, progress, refreshModelCache, refresher });

  beforeEach(() => {
    accountLifecycle.activate('user-a');
    handlers.clear();
    detachers.length = 0;
    vi.clearAllMocks();
    refresher.refresh.mockImplementation(() => Promise.resolve());
  });

  it('attaches once, reads everything once on start and on reconnect, and detaches on dispose', () => {
    const runtime = create();

    runtime.start();
    runtime.start();

    expect(backend.onConnectionChange).toHaveBeenCalledTimes(1);
    expect(refresher.refreshAll).toHaveBeenCalledTimes(2);
    progress.clearAll.mockClear();
    runtime.dispose();
    expect(detachers.every((detach) => detach.mock.calls.length === 1)).toBe(true);
    expect(progress.clearAll).toHaveBeenCalledOnce();
  });

  it.each([
    [
      'queue_item_status_changed',
      { batch_id: 'b', batch_status: { in_progress: 0, pending: 2, waiting: 0 }, item_id: 1, status: 'canceled' },
      { batchId: 'b', batchOpen: true, itemId: 1, kind: 'item', status: 'canceled' },
    ],
    [
      'queue_item_status_changed',
      { batch_id: 'b', batch_status: { in_progress: 0, pending: 0, waiting: 0 }, item_id: 1, status: 'completed' },
      { batchId: 'b', batchOpen: false, itemId: 1, kind: 'item', status: 'completed' },
    ],
    ['batch_enqueued', {}, { kind: 'enqueued' }],
    ['queue_cleared', {}, { kind: 'bulk' }],
    ['queue_items_retried', {}, { kind: 'bulk' }],
    ['queue_items_canceled', {}, { kind: 'bulk' }],
    ['batch_order_changed', {}, { kind: 'order' }],
    ['queue_processor_status_changed', {}, { kind: 'processor' }],
  ])('refreshes what %s can have changed', (event, payload, expected) => {
    const runtime = create();

    runtime.start();
    handlers.get(event)?.(payload as never);

    expect(refresher.refresh).toHaveBeenCalledExactlyOnceWith(expected);
    runtime.dispose();
  });

  it('updates transient progress, GPU included, without refreshing a read', () => {
    const runtime = create();

    runtime.start();
    handlers.get('invocation_progress')?.({
      device: 'cuda:1',
      image: { dataURL: 'data:image/png;base64,preview', height: 32, width: 64 },
      item_id: 42,
      message: 'Denoising',
      percentage: 0.5,
      step: 14,
      total_steps: 30,
    } as never);

    expect(progress.set).toHaveBeenCalledWith(42, {
      device: 'cuda:1',
      image: { dataUrl: 'data:image/png;base64,preview', height: 32, width: 64 },
      message: 'Denoising',
      percentage: 0.5,
      step: 14,
      totalSteps: 30,
    });
    expect(refresher.refresh).not.toHaveBeenCalled();
    runtime.dispose();
  });

  it('keeps a completed preview until its refresh lands and clears a failed one at once', async () => {
    let landRead!: () => void;
    refresher.refresh.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          landRead = resolve;
        })
    );
    const runtime = create();

    runtime.start();
    handlers.get('queue_item_status_changed')?.({ batch_id: 'b', item_id: 42, status: 'completed' } as never);
    const landCompleted = landRead;
    handlers.get('queue_item_status_changed')?.({ batch_id: 'b', item_id: 43, status: 'failed' } as never);

    expect(progress.clear).toHaveBeenCalledExactlyOnceWith(43);

    landCompleted();
    await vi.waitFor(() => expect(progress.clear).toHaveBeenCalledWith(42));
    runtime.dispose();
  });

  it('ignores socket callbacks after its account scope expires', () => {
    const runtime = create();

    runtime.start();
    progress.set.mockClear();
    accountLifecycle.invalidate();

    handlers.get('invocation_progress')?.({ item_id: 42, message: 'Old account', percentage: 0.5 } as never);
    handlers.get('batch_enqueued')?.({} as never);

    expect(progress.set).not.toHaveBeenCalled();
    expect(refresher.refresh).not.toHaveBeenCalled();
    runtime.dispose();
  });
});
