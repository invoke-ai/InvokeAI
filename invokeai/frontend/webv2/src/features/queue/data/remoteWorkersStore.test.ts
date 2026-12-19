import type * as HttpModule from '@platform/transport/http';

import { accountLifecycle, captureAccountScope } from '@platform/state/accountLifecycle';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  apiFetchJson: vi.fn(),
}));

vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<typeof HttpModule>()),
  apiFetchJson: mocks.apiFetchJson,
}));

import { ApiError } from '@platform/transport/http';

import {
  DEFAULT_REMOTE_WORKERS_SETTINGS,
  ensureRemoteWorkersSettings,
  getRemoteWorkerUrls,
  getRemoteWorkersSettings,
  loadRemoteWorkersSettings,
  remoteWorkersAvailabilityStore,
  setRemoteWorkerName,
  setRemoteWorkersSettings,
} from './remoteWorkersStore';

const adminDisabled = () =>
  new ApiError(JSON.stringify({ detail: { code: 'remote_workers_disabled', message: 'Disabled' } }), 403);

let resetCounter = 0;

const activateSingleUser = (): void => {
  accountLifecycle.activate(`remote-worker-store-reset-${++resetCounter}`);
  accountLifecycle.activate('single-user');
};

describe('remote worker server settings', () => {
  beforeEach(async () => {
    mocks.apiFetchJson.mockReset();
    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        return Promise.resolve(JSON.parse(String(init.body)));
      }
      return Promise.resolve({ ...DEFAULT_REMOTE_WORKERS_SETTINGS, disabledWorkerUrls: [], workerNames: {} });
    });
    activateSingleUser();
    await loadRemoteWorkersSettings();
  });

  afterEach(() => {
    accountLifecycle.invalidate();
    vi.useRealTimers();
  });

  it('loads settings from the authenticated primary server', async () => {
    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        return Promise.resolve(JSON.parse(String(init.body)));
      }
      return Promise.resolve({
        ...DEFAULT_REMOTE_WORKERS_SETTINGS,
        enabled: true,
        dispatchMode: 'remote_only',
        workerUrls: 'https://example.test/invoke',
      });
    });

    await loadRemoteWorkersSettings();

    expect(getRemoteWorkersSettings().dispatchMode).toBe('remote_only');
    expect(getRemoteWorkersSettings().workerUrls).toBe('https://example.test/invoke');
  });

  it('does not fetch settings again when the current account baseline is loaded', () => {
    mocks.apiFetchJson.mockClear();
    expect(ensureRemoteWorkersSettings(captureAccountScope())).toBe(true);
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
  });

  it('waits for a shared initial read before exposing saved Remote Only settings for submission', async () => {
    let resolveRead!: (value: unknown) => void;
    const read = new Promise((resolve) => {
      resolveRead = resolve;
    });
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValue(read);
    accountLifecycle.activate('slow-settings');
    const owner = captureAccountScope();
    const first = ensureRemoteWorkersSettings(owner);
    const second = ensureRemoteWorkersSettings(owner);
    const settled = vi.fn();
    void Promise.resolve(first).then(settled);

    await Promise.resolve();
    expect(settled).not.toHaveBeenCalled();
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    resolveRead({
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      dispatchMode: 'remote_only',
      workerUrls: 'http://worker:9090',
    });
    expect(await first).toBe(true);
    expect(await second).toBe(true);
    expect(getRemoteWorkersSettings()).toMatchObject({ enabled: true, dispatchMode: 'remote_only' });
  });

  it('rejects an unavailable baseline and allows the next invocation to retry loading it', async () => {
    mocks.apiFetchJson.mockRejectedValue(new Error('settings unavailable'));
    accountLifecycle.activate('failed-settings');
    const owner = captureAccountScope();
    expect(await ensureRemoteWorkersSettings(owner)).toBe(false);
    expect(getRemoteWorkersSettings().enabled).toBe(false);

    mocks.apiFetchJson.mockResolvedValue({
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      dispatchMode: 'remote_only',
    });
    expect(await ensureRemoteWorkersSettings(owner)).toBe(true);
    expect(getRemoteWorkersSettings()).toMatchObject({ enabled: true, dispatchMode: 'remote_only' });
  });

  it('does not authorize an invocation from an expired account lifetime', async () => {
    let resolveRead!: (value: unknown) => void;
    const read = new Promise((resolve) => {
      resolveRead = resolve;
    });
    mocks.apiFetchJson.mockReturnValueOnce(read).mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);
    accountLifecycle.activate('old-settings-owner');
    const oldOwner = captureAccountScope();
    const oldPreparation = ensureRemoteWorkersSettings(oldOwner);

    accountLifecycle.activate('new-settings-owner');
    const newOwner = captureAccountScope();
    expect(await ensureRemoteWorkersSettings(newOwner)).toBe(true);
    resolveRead({ ...DEFAULT_REMOTE_WORKERS_SETTINGS, enabled: true, dispatchMode: 'remote_only' });
    expect(await oldPreparation).toBe(false);
    expect(await ensureRemoteWorkersSettings(oldOwner)).toBe(false);
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
  });

  it('accepts explicit administrator disablement as local-only readiness without saving defaults', async () => {
    vi.useFakeTimers();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockRejectedValue(adminDisabled());
    accountLifecycle.activate('admin-disabled');
    const owner = captureAccountScope();
    setRemoteWorkersSettings({ enabled: true, dispatchMode: 'remote_only' });
    expect(await ensureRemoteWorkersSettings(owner)).toBe(true);
    expect(remoteWorkersAvailabilityStore.getSnapshot().status).toBe('disabled');
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    expect(ensureRemoteWorkersSettings(owner)).toBe(true);
    expect(getRemoteWorkersSettings().enabled).toBe(false);
    expect(mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT')).toHaveLength(0);
  });

  it('does not turn an unrelated forbidden response into local-only readiness', async () => {
    mocks.apiFetchJson.mockRejectedValue(new ApiError(JSON.stringify({ detail: 'Forbidden' }), 403));
    accountLifecycle.activate('other-forbidden');
    expect(await ensureRemoteWorkersSettings(captureAccountScope())).toBe(false);
    expect(remoteWorkersAvailabilityStore.getSnapshot().status).toBe('unknown');
  });

  it('restores saved settings after the administrator enables the feature again', async () => {
    mocks.apiFetchJson.mockRejectedValue(adminDisabled());
    accountLifecycle.activate('reenabled');
    await loadRemoteWorkersSettings();
    expect(remoteWorkersAvailabilityStore.getSnapshot().status).toBe('disabled');
    const saved = { ...DEFAULT_REMOTE_WORKERS_SETTINGS, enabled: true, dispatchMode: 'remote_only' };
    mocks.apiFetchJson.mockResolvedValue(saved);
    await loadRemoteWorkersSettings();
    expect(remoteWorkersAvailabilityStore.getSnapshot().status).toBe('enabled');
    expect(getRemoteWorkersSettings()).toEqual(saved);
  });

  it('cancels queued settings writes after the administrator refuses a save', async () => {
    vi.useFakeTimers();
    let rejectSave!: (error: Error) => void;
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValue(
      new Promise((_, reject) => {
        rejectSave = reject;
      })
    );
    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ workerUrls: 'http://worker:9090' });
    rejectSave(adminDisabled());
    await vi.advanceTimersByTimeAsync(250);
    expect(remoteWorkersAvailabilityStore.getSnapshot().status).toBe('disabled');
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it('ignores administrator denial from a previous account lifetime', async () => {
    let rejectRead!: (error: Error) => void;
    mocks.apiFetchJson
      .mockReturnValueOnce(
        new Promise((_, reject) => {
          rejectRead = reject;
        })
      )
      .mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);
    accountLifecycle.activate('denied-old-owner');
    const old = ensureRemoteWorkersSettings(captureAccountScope());
    accountLifecycle.activate('allowed-new-owner');
    await loadRemoteWorkersSettings();
    rejectRead(adminDisabled());
    expect(await old).toBe(false);
    expect(remoteWorkersAvailabilityStore.getSnapshot().status).toBe('enabled');
  });

  it('keeps administrator transfer permission separate from saved preferences and writes', async () => {
    vi.useFakeTimers();
    const saved = { ...DEFAULT_REMOTE_WORKERS_SETTINGS, enabled: true, autoTransferMissingModels: true };
    mocks.apiFetchJson.mockResolvedValue({ ...saved, adminAutoTransferEnabled: false });
    await loadRemoteWorkersSettings();
    expect(remoteWorkersAvailabilityStore.getSnapshot()).toEqual({ status: 'enabled', autoTransferEnabled: false });
    expect(getRemoteWorkersSettings()).toEqual(saved);
    setRemoteWorkersSettings({ keepRemoteCopies: true });
    await vi.advanceTimersByTimeAsync(250);
    const writes = mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT');
    expect(writes).toHaveLength(1);
    expect(JSON.parse(String(writes[0]?.[1]?.body))).toEqual({ ...saved, keepRemoteCopies: true });
    mocks.apiFetchJson.mockResolvedValue({ ...saved, keepRemoteCopies: true, adminAutoTransferEnabled: true });
    await loadRemoteWorkersSettings();
    expect(remoteWorkersAvailabilityStore.getSnapshot().autoTransferEnabled).toBe(true);
    expect(getRemoteWorkersSettings().autoTransferMissingModels).toBe(true);
  });

  it('fails closed for absent transfer permission and clears it on account change or master disablement', async () => {
    mocks.apiFetchJson.mockResolvedValue({ ...DEFAULT_REMOTE_WORKERS_SETTINGS, adminAutoTransferEnabled: true });
    await loadRemoteWorkersSettings();
    expect(remoteWorkersAvailabilityStore.getSnapshot().autoTransferEnabled).toBe(true);
    mocks.apiFetchJson.mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);
    accountLifecycle.activate('transfer-permission-unknown');
    expect(remoteWorkersAvailabilityStore.getSnapshot()).toEqual({ status: 'unknown', autoTransferEnabled: false });
    await loadRemoteWorkersSettings();
    expect(remoteWorkersAvailabilityStore.getSnapshot()).toEqual({ status: 'enabled', autoTransferEnabled: false });
    mocks.apiFetchJson.mockRejectedValue(adminDisabled());
    await loadRemoteWorkersSettings();
    expect(remoteWorkersAvailabilityStore.getSnapshot()).toEqual({ status: 'disabled', autoTransferEnabled: false });
  });

  it('does not establish a settings baseline without an active account', async () => {
    accountLifecycle.invalidate();
    mocks.apiFetchJson.mockClear();
    expect(await ensureRemoteWorkersSettings(captureAccountScope())).toBe(false);
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
  });

  it('does not save defaults after a failed initial read and merges pending edits after recovery', async () => {
    vi.useFakeTimers();
    mocks.apiFetchJson.mockRejectedValue(new Error('settings unavailable'));
    accountLifecycle.activate('settings-unavailable');
    await loadRemoteWorkersSettings();

    setRemoteWorkersSettings({ keepRemoteCopies: true });
    await loadRemoteWorkersSettings();
    await vi.advanceTimersByTimeAsync(250);

    expect(mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT')).toHaveLength(0);

    const saved = {
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      workerUrls: 'http://worker:9090',
      workerNames: { 'http://worker:9090': 'Server' },
    };
    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) =>
      Promise.resolve(init?.method === 'PUT' ? JSON.parse(String(init.body)) : saved)
    );
    await loadRemoteWorkersSettings();
    await vi.advanceTimersByTimeAsync(250);

    expect(getRemoteWorkersSettings()).toEqual({ ...saved, keepRemoteCopies: true });
    expect(mocks.apiFetchJson).toHaveBeenLastCalledWith(
      '/api/v1/remote_workers/settings',
      expect.objectContaining({ method: 'PUT', body: JSON.stringify({ ...saved, keepRemoteCopies: true }) })
    );
  });

  it('serializes settings writes and coalesces changes while a write is active', async () => {
    vi.useFakeTimers();
    let resolveFirst!: (value: unknown) => void;
    const first = new Promise((resolve) => {
      resolveFirst = resolve;
    });
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson
      .mockReturnValueOnce(first)
      .mockImplementation((_path: string, init?: RequestInit) => Promise.resolve(JSON.parse(String(init?.body))));

    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ workerUrls: 'http://worker:9090' });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ keepRemoteCopies: true });
    await vi.advanceTimersByTimeAsync(250);

    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    resolveFirst({});
    await vi.advanceTimersByTimeAsync(0);

    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
    expect(mocks.apiFetchJson).toHaveBeenLastCalledWith(
      '/api/v1/remote_workers/settings',
      expect.objectContaining({ method: 'PUT', body: JSON.stringify(getRemoteWorkersSettings()) })
    );
  });

  it('does not flush queued writes from an expired account lifetime', async () => {
    vi.useFakeTimers();
    let resolveFirst!: (value: unknown) => void;
    const first = new Promise((resolve) => {
      resolveFirst = resolve;
    });
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValueOnce(first).mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);

    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ workerUrls: 'http://old-worker:9090' });
    await vi.advanceTimersByTimeAsync(250);

    accountLifecycle.activate('new-account');
    await loadRemoteWorkersSettings();
    resolveFirst({});
    await vi.advanceTimersByTimeAsync(0);

    expect(mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT')).toHaveLength(1);
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
  });

  it('does not depend on browser localStorage and strips embedded URL credentials', () => {
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      get: () => {
        throw new Error('remote worker settings must not read browser storage');
      },
    });

    setRemoteWorkersSettings({
      workerUrls: 'http://alice:secret@192.168.1.101:9090\nhttp://192.168.1.102:9090',
    });

    expect(getRemoteWorkersSettings().workerUrls).toBe('http://192.168.1.101:9090\nhttp://192.168.1.102:9090');
    expect(getRemoteWorkerUrls(getRemoteWorkersSettings().workerUrls)).toEqual([
      'http://192.168.1.101:9090',
      'http://192.168.1.102:9090',
    ]);

    Reflect.deleteProperty(globalThis, 'localStorage');
  });

  it('stores a user-defined worker name by normalized URL', () => {
    const url = 'http://192.168.1.101:9090';

    setRemoteWorkerName(url, 'RTX5080');

    expect(getRemoteWorkersSettings().workerNames[url]).toBe('RTX5080');

    setRemoteWorkerName(url, '   ');
    expect(getRemoteWorkersSettings().workerNames[url]).toBeUndefined();
  });
});
