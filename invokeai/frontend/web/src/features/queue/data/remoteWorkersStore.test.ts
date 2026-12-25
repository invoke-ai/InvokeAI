import type * as HttpModule from '@platform/transport/http';

import { setServerRemoteWorkersEnabled } from '@features/identity/data/api';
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

import { applyRemoteWorkersToGraph, captureRemoteWorkersSettings } from './remoteWorkersGraph';
import {
  DEFAULT_REMOTE_WORKERS_SETTINGS,
  ensureRemoteWorkersSettings,
  getRemoteWorkerUrls,
  getRemoteWorkersSettings,
  loadRemoteWorkersSettings,
  remoteWorkersAvailabilityStore,
  remoteWorkersSettingsSaveErrorStore,
  saveRemoteWorkerAddresses,
  setRemoteWorkerEnabled,
  setRemoteWorkerName,
  setRemoteWorkersSettings,
} from './remoteWorkersStore';

const deferred = () => {
  let resolve!: (value: unknown) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<unknown>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
};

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
    setServerRemoteWorkersEnabled(undefined);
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
    const { promise: read, resolve: resolveRead } = deferred();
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
    const { promise: read, resolve: resolveRead } = deferred();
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

  it('does not contact the settings endpoint when native bootstrap disables the feature', async () => {
    vi.useFakeTimers();
    const { promise: read, resolve: resolveRead } = deferred();
    mocks.apiFetchJson.mockReturnValueOnce(read);
    accountLifecycle.activate('enabled-old-owner');
    const oldPreparation = ensureRemoteWorkersSettings(captureAccountScope());

    setServerRemoteWorkersEnabled(false);
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockRejectedValue(new Error('Remote Workers endpoint unavailable'));
    accountLifecycle.activate('disabled-new-owner');
    const owner = captureAccountScope();
    expect(ensureRemoteWorkersSettings(owner)).toBe(true);
    await loadRemoteWorkersSettings();
    setRemoteWorkersSettings({ enabled: true, dispatchMode: 'remote_only' });
    await expect(saveRemoteWorkerAddresses('http://worker:9090')).rejects.toThrow();
    resolveRead({ ...DEFAULT_REMOTE_WORKERS_SETTINGS, enabled: true, dispatchMode: 'remote_only' });
    expect(await oldPreparation).toBe(false);
    await vi.advanceTimersByTimeAsync(250);
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
    expect(remoteWorkersAvailabilityStore.getSnapshot()).toEqual({ status: 'disabled', autoTransferEnabled: false });
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);

    // A refreshed native bootstrap can re-enable normal discovery and saved settings.
    setServerRemoteWorkersEnabled(true);
    mocks.apiFetchJson.mockResolvedValue({
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      dispatchMode: 'remote_only',
    });
    accountLifecycle.activate('reenabled-owner');
    expect(await ensureRemoteWorkersSettings(captureAccountScope())).toBe(true);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    expect(getRemoteWorkersSettings()).toMatchObject({ enabled: true, dispatchMode: 'remote_only' });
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
    const { promise: save, reject: rejectSave } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValue(save);
    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ dispatchMode: 'remote_only' });
    rejectSave(adminDisabled());
    await vi.advanceTimersByTimeAsync(250);
    expect(remoteWorkersAvailabilityStore.getSnapshot().status).toBe('disabled');
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it('ignores administrator denial from a previous account lifetime', async () => {
    const { promise: read, reject: rejectRead } = deferred();
    mocks.apiFetchJson.mockReturnValueOnce(read).mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);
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

  it('persists local-only mode after the server discards a stale transfer host and rebases queued edits', async () => {
    vi.useFakeTimers();
    const saved = {
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      workerUrls: 'https://worker.test/A',
      modelTransferHost: '192.168.1.200',
    };
    mocks.apiFetchJson.mockResolvedValue({ ...saved, adminAutoTransferEnabled: true });
    await loadRemoteWorkersSettings();
    const { promise: first, resolve: resolveFirst } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson
      .mockReturnValueOnce(first)
      .mockImplementation((_path: string, init?: RequestInit) => Promise.resolve(JSON.parse(String(init?.body))));
    setRemoteWorkersSettings({ enabled: false });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ keepRemoteCopies: true });
    await vi.advanceTimersByTimeAsync(250);
    const acknowledged = { ...saved, enabled: false, modelTransferHost: '' };
    resolveFirst(acknowledged);
    await vi.advanceTimersByTimeAsync(0);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
    const persisted = { ...acknowledged, keepRemoteCopies: true };
    expect(JSON.parse(String(mocks.apiFetchJson.mock.calls[1]?.[1]?.body))).toEqual(persisted);
    expect(getRemoteWorkersSettings()).toEqual(persisted);

    mocks.apiFetchJson.mockResolvedValue({ ...persisted, adminAutoTransferEnabled: false });
    await loadRemoteWorkersSettings();
    expect(getRemoteWorkersSettings()).toEqual(persisted);
    const graph = { id: 'native', nodes: { prompt: { id: 'prompt', type: 'string' } }, edges: [] };
    expect(applyRemoteWorkersToGraph(graph, null, 'gallery', captureRemoteWorkersSettings())).toBe(graph);
  });

  it('persists local-only mode with both historical addresses revoked and prepares a local graph after reload', async () => {
    vi.useFakeTimers();
    let persisted = {
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      workerUrls: 'https://old-worker.test',
      modelTransferHost: '192.168.1.200',
    };
    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        const candidate = JSON.parse(String(init.body));
        if (candidate.enabled) {
          return Promise.reject(new ApiError(JSON.stringify({ detail: 'Destination revoked' }), 422));
        }
        persisted = candidate;
        return Promise.resolve(persisted);
      }
      return Promise.resolve({ ...persisted, adminAutoTransferEnabled: true });
    });
    await loadRemoteWorkersSettings();
    setRemoteWorkersSettings({ enabled: false });
    await vi.advanceTimersByTimeAsync(250);
    expect(persisted.enabled).toBe(false);
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(false);
    activateSingleUser();
    await loadRemoteWorkersSettings();
    expect(getRemoteWorkersSettings()).toEqual(persisted);
    expect(ensureRemoteWorkersSettings(captureAccountScope())).toBe(true);
    const graph = { id: 'native', nodes: { prompt: { id: 'prompt', type: 'string' } }, edges: [] };
    expect(applyRemoteWorkersToGraph(graph, null, 'gallery', captureRemoteWorkersSettings())).toBe(graph);
  });

  it('reports rejected preferences after rollback and clears the error on acknowledged retry or account change', async () => {
    vi.useFakeTimers();
    const saved = { ...DEFAULT_REMOTE_WORKERS_SETTINGS, enabled: true };
    mocks.apiFetchJson.mockResolvedValue(saved);
    await loadRemoteWorkersSettings();
    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) =>
      init?.method === 'PUT' ? Promise.reject(new Error('Settings rejected')) : Promise.resolve(saved)
    );
    setRemoteWorkersSettings({ enabled: false });
    await vi.advanceTimersByTimeAsync(250);
    expect(getRemoteWorkersSettings().enabled).toBe(true);
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(true);

    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) =>
      Promise.resolve(init?.method === 'PUT' ? JSON.parse(String(init.body)) : saved)
    );
    setRemoteWorkersSettings({ enabled: false });
    await vi.advanceTimersByTimeAsync(250);
    expect(getRemoteWorkersSettings().enabled).toBe(false);
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(false);

    mocks.apiFetchJson.mockRejectedValueOnce(new Error('Settings rejected'));
    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(true);
    accountLifecycle.activate('new-settings-owner');
    await loadRemoteWorkersSettings();
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(false);
  });

  it.each([false, true])(
    'requires reconciliation after a lost settings write response (committed=%s)',
    async (committed) => {
      vi.useFakeTimers();
      const saved = { ...DEFAULT_REMOTE_WORKERS_SETTINGS, workerUrls: 'https://worker.test/A' };
      mocks.apiFetchJson.mockResolvedValue(saved);
      await loadRemoteWorkersSettings();
      const owner = captureAccountScope();
      mocks.apiFetchJson.mockRejectedValue(new Error('Connection lost'));
      setRemoteWorkersSettings({ enabled: true, dispatchMode: 'remote_only' });
      await vi.advanceTimersByTimeAsync(250);
      expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(true);
      expect(getRemoteWorkersSettings()).toEqual(saved);
      expect(await ensureRemoteWorkersSettings(owner)).toBe(false);
      const graph = { id: 'native', nodes: { prompt: { id: 'prompt', type: 'string' } }, edges: [] };
      expect(applyRemoteWorkersToGraph(graph, null, 'gallery', captureRemoteWorkersSettings())).toBe(graph);

      // The failed response might have been lost after the primary committed the new preference.
      const persisted = committed ? { ...saved, enabled: true, dispatchMode: 'remote_only' as const } : saved;
      mocks.apiFetchJson.mockResolvedValue(persisted);
      expect(await ensureRemoteWorkersSettings(owner)).toBe(true);
      expect(getRemoteWorkersSettings()).toEqual(persisted);
      expect(ensureRemoteWorkersSettings(owner)).toBe(true);
    }
  );

  it('keeps readiness invalid after an older write fails until the queued replacement is acknowledged', async () => {
    vi.useFakeTimers();
    const { promise: first, reject: rejectFirst } = deferred();
    const { promise: second, resolve: resolveSecond } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValueOnce(first).mockReturnValueOnce(second);
    const owner = captureAccountScope();
    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ enabled: false });
    await vi.advanceTimersByTimeAsync(250);
    rejectFirst(new Error('Connection lost'));
    await vi.advanceTimersByTimeAsync(0);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
    expect(await ensureRemoteWorkersSettings(owner)).toBe(false);
    resolveSecond(DEFAULT_REMOTE_WORKERS_SETTINGS);
    await vi.advanceTimersByTimeAsync(0);
    expect(ensureRemoteWorkersSettings(owner)).toBe(true);
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(false);
  });

  it('persists edits made while a replacement write is recovering from an older failure', async () => {
    vi.useFakeTimers();
    const { promise: first, reject: rejectFirst } = deferred();
    const { promise: second, resolve: resolveSecond } = deferred();
    const { promise: third, resolve: resolveThird } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValueOnce(first).mockReturnValueOnce(second).mockReturnValueOnce(third);
    const owner = captureAccountScope();
    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ enabled: false });
    await vi.advanceTimersByTimeAsync(250);
    rejectFirst(new Error('Connection lost'));
    await vi.advanceTimersByTimeAsync(0);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
    expect(await ensureRemoteWorkersSettings(owner)).toBe(false);

    setRemoteWorkersSettings({ keepRemoteCopies: true });
    await vi.advanceTimersByTimeAsync(250);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
    resolveSecond(DEFAULT_REMOTE_WORKERS_SETTINGS);
    await vi.advanceTimersByTimeAsync(0);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(3);
    const persisted = { ...DEFAULT_REMOTE_WORKERS_SETTINGS, keepRemoteCopies: true };
    expect(JSON.parse(String(mocks.apiFetchJson.mock.calls[2]?.[1]?.body))).toEqual(persisted);
    expect(await ensureRemoteWorkersSettings(owner)).toBe(false);
    resolveThird(persisted);
    await vi.advanceTimersByTimeAsync(0);
    expect(ensureRemoteWorkersSettings(owner)).toBe(true);
    expect(getRemoteWorkersSettings()).toEqual(persisted);
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(false);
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
    const { promise: first, resolve: resolveFirst } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson
      .mockReturnValueOnce(first)
      .mockImplementation((_path: string, init?: RequestInit) => Promise.resolve(JSON.parse(String(init?.body))));

    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ dispatchMode: 'remote_only' });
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
    const { promise: first, resolve: resolveFirst } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValueOnce(first).mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);

    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    setRemoteWorkersSettings({ dispatchMode: 'remote_only' });
    await vi.advanceTimersByTimeAsync(250);

    accountLifecycle.activate('new-account');
    await loadRemoteWorkersSettings();
    resolveFirst({});
    await vi.advanceTimersByTimeAsync(0);

    expect(mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT')).toHaveLength(1);
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
  });

  it('does not depend on browser localStorage and rejects credential-bearing addresses', async () => {
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      get: () => {
        throw new Error('remote worker settings must not read browser storage');
      },
    });

    mocks.apiFetchJson.mockResolvedValue({
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      workerUrls: 'http://alice:secret@192.168.1.101:9090\nhttp://192.168.1.102:9090',
    });
    await loadRemoteWorkersSettings();
    await expect(saveRemoteWorkerAddresses('http://alice:secret@192.168.1.101:9090')).rejects.toThrow();

    expect(getRemoteWorkersSettings().workerUrls).toBe('http://192.168.1.102:9090');

    Reflect.deleteProperty(globalThis, 'localStorage');
  });

  it('uses canonical worker identity without collapsing case-sensitive base paths', async () => {
    const upper = 'https://worker.test/A';
    const lower = 'https://worker.test/a';
    expect(getRemoteWorkerUrls(`HTTPS://Worker.test:443/A/; ${upper}\n${lower},http://Worker.test:80`)).toEqual([
      upper,
      lower,
      'http://worker.test',
    ]);
    expect(
      getRemoteWorkerUrls('https:// https://worker.test/A/../B http://0x7f000001 http://worker.test/A?x=1')
    ).toEqual([]);
    await saveRemoteWorkerAddresses(`${upper}\n${lower}`);
    setRemoteWorkerName('https://WORKER.test:443/A/', 'Upper');
    setRemoteWorkerEnabled('https://worker.test:443/a/', false);
    expect(getRemoteWorkersSettings().workerNames).toEqual({ [upper]: 'Upper' });
    expect(getRemoteWorkersSettings().disabledWorkerUrls).toEqual([lower]);
    await saveRemoteWorkerAddresses(`${lower}\n${upper}`);
    expect(getRemoteWorkersSettings()).toMatchObject({
      workerUrls: `${lower}\n${upper}`,
      workerNames: { [upper]: 'Upper' },
      disabledWorkerUrls: [lower],
    });
  });

  it('retains independent case-sensitive worker preferences when reloading saved settings', async () => {
    const upper = 'https://worker.test/A';
    const lower = 'https://worker.test/a';
    const saved = {
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      workerUrls: `${upper}\n${lower}`,
      workerNames: { [upper]: 'Upper', [lower]: 'Lower' },
      disabledWorkerUrls: [upper],
    };
    mocks.apiFetchJson.mockResolvedValue(saved);
    await loadRemoteWorkersSettings();
    expect(getRemoteWorkersSettings()).toEqual(saved);

    vi.useFakeTimers();
    setRemoteWorkerEnabled(upper, true);
    setRemoteWorkerEnabled(lower, false);
    await vi.advanceTimersByTimeAsync(250);
    const write = mocks.apiFetchJson.mock.calls.find(([, init]) => init?.method === 'PUT');
    expect(write).toBeDefined();
    const persisted = JSON.parse(String(write?.[1]?.body));
    expect(persisted).toEqual({ ...saved, disabledWorkerUrls: [lower] });
    mocks.apiFetchJson.mockResolvedValue(persisted);
    activateSingleUser();
    await loadRemoteWorkersSettings();
    expect(getRemoteWorkersSettings()).toEqual({ ...saved, disabledWorkerUrls: [lower] });
  });

  it('does not apply preferences for an unconfigured path to a different worker', async () => {
    const upper = 'https://worker.test/A';
    const lower = 'https://worker.test/a';
    mocks.apiFetchJson.mockResolvedValue({
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      workerUrls: upper,
      workerNames: { [lower]: 'Other worker' },
      disabledWorkerUrls: [lower],
    });
    await loadRemoteWorkersSettings();
    expect(getRemoteWorkersSettings()).toMatchObject({
      workerUrls: upper,
      workerNames: {},
      disabledWorkerUrls: [],
    });
  });

  it('never publishes a rejected address edit or silently accepts a partial URL list', async () => {
    const original = { ...DEFAULT_REMOTE_WORKERS_SETTINGS, workerUrls: 'https://worker.test/A' };
    mocks.apiFetchJson.mockResolvedValue(original);
    await loadRemoteWorkersSettings();
    mocks.apiFetchJson.mockClear();
    await expect(saveRemoteWorkerAddresses('https://new-worker.test\nhttps://')).rejects.toThrow();
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
    const denied = new ApiError(JSON.stringify({ detail: 'Not authorized' }), 422);
    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) =>
      init?.method === 'PUT' ? Promise.reject(denied) : Promise.resolve(original)
    );
    await expect(saveRemoteWorkerAddresses('https://new-worker.test')).rejects.toBe(denied);
    expect(getRemoteWorkersSettings().workerUrls).toBe(original.workerUrls);
  });

  it.each([false, true])('reports address failure for included preferences=%s', async (includesPreferences) => {
    vi.useFakeTimers();
    const original = {
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      workerUrls: 'https://old-worker.test',
      modelTransferHost: '192.168.1.200',
    };
    mocks.apiFetchJson.mockResolvedValue(original);
    await loadRemoteWorkersSettings();
    const denied = new ApiError(JSON.stringify({ detail: 'Not authorized' }), 422);
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) =>
      init?.method === 'PUT' ? Promise.reject(denied) : Promise.resolve(original)
    );
    if (includesPreferences) {
      setRemoteWorkersSettings({ enabled: false });
    }
    const save = saveRemoteWorkerAddresses('https://new-worker.test', '192.168.1.201');
    await expect(save).rejects.toBe(denied);
    await vi.advanceTimersByTimeAsync(0);
    const writes = mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT');
    expect(writes).toHaveLength(1);
    expect(JSON.parse(String(writes[0]?.[1]?.body))).toEqual({
      ...original,
      enabled: !includesPreferences,
      workerUrls: 'https://new-worker.test',
      modelTransferHost: '192.168.1.201',
    });
    expect(getRemoteWorkersSettings()).toEqual(original);
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(includesPreferences);

    mocks.apiFetchJson.mockImplementation((_path: string, init?: RequestInit) =>
      Promise.resolve(init?.method === 'PUT' ? JSON.parse(String(init.body)) : original)
    );
    setRemoteWorkersSettings({ enabled: false });
    await vi.advanceTimersByTimeAsync(250);
    expect(getRemoteWorkersSettings()).toEqual({ ...original, enabled: false });
    expect(remoteWorkersSettingsSaveErrorStore.getSnapshot().failed).toBe(false);
  });

  it('commits both addresses with unsent preferences and rebases edits made during validation', async () => {
    vi.useFakeTimers();
    const original = {
      ...DEFAULT_REMOTE_WORKERS_SETTINGS,
      enabled: true,
      workerUrls: 'https://old-worker.test',
      modelTransferHost: '192.168.1.200',
    };
    mocks.apiFetchJson.mockResolvedValue({ ...original, adminAutoTransferEnabled: true });
    await loadRemoteWorkersSettings();
    const { promise: addresses, resolve: resolveAddresses } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson
      .mockReturnValueOnce(addresses)
      .mockImplementation((_path: string, init?: RequestInit) => Promise.resolve(JSON.parse(String(init?.body))));
    setRemoteWorkersSettings({ dispatchMode: 'remote_only' });
    const save = saveRemoteWorkerAddresses('https://worker.test:443/A/', '192.168.1.201');
    await vi.advanceTimersByTimeAsync(0);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    const repaired = {
      ...original,
      dispatchMode: 'remote_only',
      workerUrls: 'https://worker.test/A',
      modelTransferHost: '192.168.1.201',
    };
    expect(JSON.parse(String(mocks.apiFetchJson.mock.calls[0]?.[1]?.body))).toEqual(repaired);
    expect(getRemoteWorkersSettings()).toMatchObject({
      workerUrls: original.workerUrls,
      modelTransferHost: original.modelTransferHost,
    });
    setRemoteWorkersSettings({ keepRemoteCopies: true });
    await vi.advanceTimersByTimeAsync(250);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    resolveAddresses(repaired);
    await save;
    await vi.advanceTimersByTimeAsync(0);
    expect(getRemoteWorkersSettings()).toEqual({ ...repaired, keepRemoteCopies: true });
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
    expect(JSON.parse(String(mocks.apiFetchJson.mock.calls[1]?.[1]?.body))).toEqual(getRemoteWorkersSettings());
  });

  it('rejects a waiting address commit if an already in-flight preference save fails', async () => {
    vi.useFakeTimers();
    const { promise: preference, reject: rejectPreference } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValueOnce(preference).mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);
    setRemoteWorkersSettings({ enabled: true });
    await vi.advanceTimersByTimeAsync(250);
    const save = saveRemoteWorkerAddresses('https://worker.test/A', '192.168.1.201');
    const rejected = expect(save).rejects.toThrow();
    await Promise.resolve();
    rejectPreference(new Error('Settings rejected'));
    await rejected;
    expect(mocks.apiFetchJson.mock.calls.filter(([, init]) => init?.method === 'PUT')).toHaveLength(1);
    expect(getRemoteWorkersSettings().workerUrls).toBe('');
  });

  it('abandons address validation when the account changes and ignores a late success', async () => {
    const { promise: addresses, resolve: resolveAddresses } = deferred();
    mocks.apiFetchJson.mockClear();
    mocks.apiFetchJson.mockReturnValueOnce(addresses).mockResolvedValue(DEFAULT_REMOTE_WORKERS_SETTINGS);
    const save = saveRemoteWorkerAddresses('https://old-worker.test');
    const rejected = expect(save).rejects.toThrow();
    await Promise.resolve();
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    accountLifecycle.activate('new-address-owner');
    await loadRemoteWorkersSettings();
    await rejected;
    resolveAddresses({});
    await Promise.resolve();
    expect(getRemoteWorkersSettings()).toEqual(DEFAULT_REMOTE_WORKERS_SETTINGS);
  });

  it('stores a user-defined worker name by normalized URL', () => {
    const url = 'http://192.168.1.101:9090';

    setRemoteWorkerName(url, 'RTX5080');

    expect(getRemoteWorkersSettings().workerNames[url]).toBe('RTX5080');

    setRemoteWorkerName(url, '   ');
    expect(getRemoteWorkersSettings().workerNames[url]).toBeUndefined();
  });
});
