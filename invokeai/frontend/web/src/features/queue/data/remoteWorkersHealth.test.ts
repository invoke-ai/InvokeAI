import type * as HttpModule from '@platform/transport/http';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const transport = vi.hoisted(() => ({ apiFetchJson: vi.fn() }));
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<typeof HttpModule>()),
  ...transport,
}));

import {
  invalidateRemoteWorkerHealth,
  refreshRemoteWorkerHealth,
  remoteWorkersHealthStore,
  watchRemoteWorkerHealth,
} from './remoteWorkersHealth';
import {
  DEFAULT_REMOTE_WORKERS_SETTINGS,
  getRemoteWorkerUrls,
  getRemoteWorkersSettings,
  isRemoteWorkerEnabled,
  loadRemoteWorkersSettings,
  saveRemoteWorkerAddresses,
  setRemoteWorkerEnabled,
  setRemoteWorkersSettings,
} from './remoteWorkersStore';

const worker1 = 'http://192.168.1.101:9090';
const worker2 = 'http://192.168.1.102:9090';

describe('Remote worker health', () => {
  beforeEach(async () => {
    vi.useFakeTimers();
    transport.apiFetchJson.mockReset();
    transport.apiFetchJson.mockResolvedValue({
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      workerUrls: `${worker1}\n${worker2}`,
    });
    accountLifecycle.activate('worker-health-test-user');
    await loadRemoteWorkersSettings();
    transport.apiFetchJson.mockClear();
  });

  afterEach(() => {
    accountLifecycle.invalidate();
    vi.useRealTimers();
  });

  it('does not ping any worker while distributed rendering is disabled', async () => {
    setRemoteWorkersSettings({ enabled: false });

    await refreshRemoteWorkerHealth([worker1, worker2]);

    expect(transport.apiFetchJson).not.toHaveBeenCalled();
    expect(remoteWorkersHealthStore.getSnapshot().byUrl).toEqual({});
  });

  it('keeps overloaded probes checking and prioritizes them on the next poll', async () => {
    const busy = Object.assign(new Error('probe busy'), { status: 429 });
    transport.apiFetchJson.mockResolvedValueOnce({ status: 'online' }).mockRejectedValueOnce(busy);
    await refreshRemoteWorkerHealth([worker1, worker2]);
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('online');
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker2]?.status).toBe('checking');

    await vi.advanceTimersByTimeAsync(15_001);
    transport.apiFetchJson.mockClear().mockResolvedValue({ status: 'online' });
    await refreshRemoteWorkerHealth([worker1, worker2]);
    expect(String(transport.apiFetchJson.mock.calls[0]?.[0])).toContain(encodeURIComponent(worker2));
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker2]?.status).toBe('online');
  });

  it('does not replace a previous availability result with offline on overload', async () => {
    transport.apiFetchJson.mockResolvedValue({ status: 'online' });
    await refreshRemoteWorkerHealth([worker1]);
    const prior = remoteWorkersHealthStore.getSnapshot().byUrl[worker1];
    await vi.advanceTimersByTimeAsync(15_001);
    transport.apiFetchJson.mockRejectedValue(Object.assign(new Error('probe busy'), { status: 429 }));
    await refreshRemoteWorkerHealth([worker1]);
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]).toEqual(prior);
  });

  it('distinguishes administrator policy rejection from an offline worker and recovers after approval', async () => {
    transport.apiFetchJson.mockRejectedValueOnce(
      new ApiError(JSON.stringify({ detail: { code: 'remote_worker_not_authorized', message: 'Not authorized' } }), 422)
    );
    await refreshRemoteWorkerHealth([worker1]);
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('not_authorized');

    await vi.advanceTimersByTimeAsync(15_001);
    transport.apiFetchJson.mockResolvedValueOnce({ status: 'online' });
    await refreshRemoteWorkerHealth([worker1]);
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('online');
  });

  it('does not ping a worker disabled with its power toggle', async () => {
    setRemoteWorkerEnabled(worker1, false);
    transport.apiFetchJson.mockResolvedValue({ status: 'online' });

    await refreshRemoteWorkerHealth([worker1, worker2]);

    expect(transport.apiFetchJson).toHaveBeenCalledTimes(1);
    expect(String(transport.apiFetchJson.mock.calls[0]?.[0])).toContain(encodeURIComponent(worker2));
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]).toBeUndefined();
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker2]?.status).toBe('online');
  });

  it('ignores an in-flight result if the worker is disabled before it completes', async () => {
    let finish!: (value: { status: string }) => void;
    transport.apiFetchJson.mockImplementation(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        })
    );

    const pending = refreshRemoteWorkerHealth([worker1]);
    await vi.waitFor(() => expect(transport.apiFetchJson).toHaveBeenCalledTimes(1));
    setRemoteWorkerEnabled(worker1, false);
    finish({ status: 'online' });
    await pending;

    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).not.toBe('online');
  });

  it('reports an offline worker online after recovery', async () => {
    transport.apiFetchJson.mockResolvedValueOnce({ status: 'offline' }).mockResolvedValueOnce({ status: 'online' });

    await refreshRemoteWorkerHealth([worker1]);
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('offline');

    remoteWorkersHealthStore.setSnapshot({ byUrl: { [worker1]: { status: 'offline', checkedAt: 0 } } });
    await refreshRemoteWorkerHealth([worker1]);

    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('online');
  });

  it('stores the disabled choice per URL and retains it across the global toggle', () => {
    setRemoteWorkerEnabled(worker1, false);

    expect(getRemoteWorkersSettings().disabledWorkerUrls).toEqual([worker1]);
    expect(getRemoteWorkerUrls(`${worker2}\n${worker1}`).filter(isRemoteWorkerEnabled)).toEqual([worker2]);

    setRemoteWorkersSettings({ enabled: false });
    setRemoteWorkersSettings({ enabled: true });

    expect(isRemoteWorkerEnabled(worker1)).toBe(false);
    setRemoteWorkerEnabled(worker1, true);
    expect(getRemoteWorkersSettings().disabledWorkerUrls).toEqual([]);
  });

  it('forces a fresh worker probe after credential health is invalidated', async () => {
    remoteWorkersHealthStore.setSnapshot({
      byUrl: { [worker1]: { status: 'login_required', checkedAt: Date.now() } },
    });
    transport.apiFetchJson.mockResolvedValue({ status: 'online' });

    await refreshRemoteWorkerHealth([worker1]);
    expect(transport.apiFetchJson).not.toHaveBeenCalled();

    invalidateRemoteWorkerHealth(worker1);
    await refreshRemoteWorkerHealth([worker1]);

    expect(transport.apiFetchJson).toHaveBeenCalledTimes(1);
    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('online');
  });

  it('does not mark a worker online when its saved login is rejected', async () => {
    transport.apiFetchJson.mockResolvedValue({ status: 'login_required' });

    await refreshRemoteWorkerHealth([worker1]);

    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('login_required');
  });

  it('polls only while watched and enabled, including after a worker is re-enabled', async () => {
    transport.apiFetchJson.mockResolvedValue({ status: 'online' });
    const statusRequests = () =>
      transport.apiFetchJson.mock.calls.filter(([path]) => String(path).startsWith('/api/v1/remote_workers/status?'));
    const release = watchRemoteWorkerHealth();
    try {
      await vi.advanceTimersByTimeAsync(0);
      expect(statusRequests()).toHaveLength(2);
      setRemoteWorkerEnabled(worker1, false);
      expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]).toBeUndefined();
      await vi.advanceTimersByTimeAsync(15_000);
      expect(statusRequests()).toHaveLength(3);
      setRemoteWorkersSettings({ enabled: false });
      await vi.advanceTimersByTimeAsync(15_000);
      expect(statusRequests()).toHaveLength(3);
      expect(remoteWorkersHealthStore.getSnapshot().byUrl).toEqual({});
      setRemoteWorkerEnabled(worker1, true);
      setRemoteWorkersSettings({ enabled: true });
      await vi.advanceTimersByTimeAsync(0);
      expect(statusRequests()).toHaveLength(5);
    } finally {
      release();
    }
    await vi.advanceTimersByTimeAsync(30_000);
    expect(statusRequests()).toHaveLength(5);
  });

  it('discards a removed worker probe even if the URL is added again', async () => {
    let finish!: (value: { status: string }) => void;
    transport.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        return Promise.resolve(JSON.parse(String(init.body)));
      }
      if (!finish) {
        return new Promise((resolve) => {
          finish = resolve;
        });
      }
      return Promise.resolve({ status: 'offline' });
    });
    await saveRemoteWorkerAddresses(worker1);
    const release = watchRemoteWorkerHealth();
    try {
      await saveRemoteWorkerAddresses('');
      expect(remoteWorkersHealthStore.getSnapshot().byUrl).toEqual({});
      await saveRemoteWorkerAddresses(worker1);
      await vi.advanceTimersByTimeAsync(0);
      expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('offline');
      finish({ status: 'online' });
      await vi.advanceTimersByTimeAsync(0);
      expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]?.status).toBe('offline');
    } finally {
      release();
    }
  });

  it('discards results from a previous account', async () => {
    let finish!: (value: { status: string }) => void;
    transport.apiFetchJson.mockImplementation((path: string) => {
      if (path === '/api/v1/remote_workers/settings') {
        return Promise.resolve({
          ...DEFAULT_REMOTE_WORKERS_SETTINGS,
          disabledWorkerUrls: [],
          workerNames: {},
        });
      }
      return new Promise((resolve) => {
        finish = resolve;
      });
    });

    const pending = refreshRemoteWorkerHealth([worker1]);
    accountLifecycle.activate('another-user');
    finish({ status: 'online' });
    await pending;

    expect(remoteWorkersHealthStore.getSnapshot().byUrl[worker1]).toBeUndefined();
  });
});
