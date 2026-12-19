import {
  captureAccountScope,
  isAccountScopeCurrent,
  registerAccountOwnedResource,
  type AccountScope,
} from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';
import { apiFetchJson, getApiErrorCode } from '@platform/transport/http';

export type RemoteDispatchMode = 'distributed' | 'remote_only';

export interface RemoteWorkersSettings {
  enabled: boolean;
  dispatchMode: RemoteDispatchMode;
  workerUrls: string;
  /** Optional user-defined display names keyed by normalized worker URL. */
  workerNames: Record<string, string>;
  /** Excluded from new submissions by normalized URL, independent of worker order. */
  disabledWorkerUrls: string[];
  autoTransferMissingModels: boolean;
  keepRemoteCopies: boolean;
  modelTransferHost: string;
}

export const DEFAULT_REMOTE_WORKERS_SETTINGS: RemoteWorkersSettings = {
  enabled: false,
  dispatchMode: 'distributed',
  workerUrls: '',
  workerNames: {},
  disabledWorkerUrls: [],
  autoTransferMissingModels: true,
  keepRemoteCopies: false,
  modelTransferHost: '',
};

const makeDefaultSettings = (): RemoteWorkersSettings => ({
  ...DEFAULT_REMOTE_WORKERS_SETTINGS,
  workerNames: {},
  disabledWorkerUrls: [],
});

const stripEmbeddedUrlCredentials = (raw: string): string =>
  raw.replace(/[^;,\r\n\s]+/g, (candidate) => {
    let url: URL;
    try {
      url = new URL(candidate);
    } catch {
      return candidate;
    }
    if (!['http:', 'https:'].includes(url.protocol) || (!url.username && !url.password)) {
      return candidate;
    }
    const hadTrailingSlash = candidate.endsWith('/');
    url.username = '';
    url.password = '';
    const sanitized = url.toString();
    return !hadTrailingSlash && url.pathname === '/' && !url.search && !url.hash
      ? sanitized.replace(/\/$/, '')
      : sanitized;
  });

const normalizeSettings = (value: unknown): RemoteWorkersSettings => {
  if (typeof value !== 'object' || value === null) {
    return makeDefaultSettings();
  }
  const entry = value as Record<string, unknown>;
  return {
    enabled: entry.enabled === true,
    dispatchMode: entry.dispatchMode === 'remote_only' ? 'remote_only' : 'distributed',
    workerUrls: stripEmbeddedUrlCredentials(typeof entry.workerUrls === 'string' ? entry.workerUrls : ''),
    workerNames:
      typeof entry.workerNames === 'object' && entry.workerNames !== null
        ? Object.fromEntries(
            Object.entries(entry.workerNames as Record<string, unknown>)
              .filter((item): item is [string, string] => typeof item[1] === 'string')
              .map(([url, name]) => [url.toLowerCase(), name])
          )
        : {},
    disabledWorkerUrls: Array.isArray(entry.disabledWorkerUrls)
      ? entry.disabledWorkerUrls.filter((url): url is string => typeof url === 'string').map((url) => url.toLowerCase())
      : [],
    autoTransferMissingModels: entry.autoTransferMissingModels !== false,
    keepRemoteCopies: entry.keepRemoteCopies === true,
    modelTransferHost: typeof entry.modelTransferHost === 'string' ? entry.modelTransferHost : '',
  };
};

export const remoteWorkersStore = createExternalStore<RemoteWorkersSettings>(makeDefaultSettings());

// Server capability is not a user preference and must never be persisted in a settings PUT.
export const remoteWorkersAvailabilityStore = createExternalStore<{
  status: 'unknown' | 'enabled' | 'disabled';
  autoTransferEnabled: boolean;
}>({
  status: 'unknown',
  autoTransferEnabled: false,
});

type RemoteWorkersSettingsResponse = RemoteWorkersSettings & { adminAutoTransferEnabled: boolean };

const isAdminDisabled = (error: unknown): boolean =>
  error instanceof Error &&
  'status' in error &&
  error.status === 403 &&
  getApiErrorCode(error) === 'remote_workers_disabled';

let loadedEpoch: number | null = null;
let pendingBeforeLoad: Partial<RemoteWorkersSettings> = {};
type SettingsSave = { owner: AccountScope; revision: number; settings: RemoteWorkersSettings };
let pendingSave: SettingsSave | undefined;
let saveInFlight: SettingsSave | undefined;
let loadPromise: Promise<void> | undefined;
let saveTimer: ReturnType<typeof globalThis.setTimeout> | undefined;
let settingsRevision = 0;

const cancelPendingSave = (): void => {
  if (saveTimer !== undefined) {
    globalThis.clearTimeout(saveTimer);
  }
  saveTimer = undefined;
  pendingSave = undefined;
};

const acceptAdminDisabled = (owner: AccountScope): void => {
  if (!isAccountScopeCurrent(owner)) {
    return;
  }
  settingsRevision += 1;
  pendingBeforeLoad = {};
  cancelPendingSave();
  remoteWorkersAvailabilityStore.setSnapshot({ status: 'disabled', autoTransferEnabled: false });
  // This is an authoritative local-only baseline, not a transient read failure.
  loadedEpoch = owner.epoch;
  remoteWorkersStore.setSnapshot(makeDefaultSettings());
};

// Serialize full-object writes so an older request cannot finish after a newer one in this account lifetime.
const flushPendingSave = (): void => {
  if (saveInFlight || saveTimer !== undefined || !pendingSave) {
    return;
  }
  const pending = pendingSave;
  pendingSave = undefined;
  if (!isAccountScopeCurrent(pending.owner)) {
    return;
  }

  saveInFlight = pending;
  let failed = false;
  void apiFetchJson<RemoteWorkersSettings>('/api/v1/remote_workers/settings', {
    method: 'PUT',
    body: JSON.stringify(pending.settings),
    signal: pending.owner.signal,
  })
    .catch((error: unknown) => {
      failed = true;
      if (saveInFlight === pending && isAccountScopeCurrent(pending.owner) && isAdminDisabled(error)) {
        acceptAdminDisabled(pending.owner);
      }
    })
    .finally(() => {
      if (saveInFlight !== pending || !isAccountScopeCurrent(pending.owner)) {
        return;
      }
      saveInFlight = undefined;
      if (failed && settingsRevision === pending.revision) {
        void loadRemoteWorkersSettings();
      } else {
        flushPendingSave();
      }
    });
};

const scheduleSave = (settings: RemoteWorkersSettings): void => {
  const owner = captureAccountScope();
  if (!owner.accountId) {
    return;
  }

  settingsRevision += 1;
  pendingSave = { owner, revision: settingsRevision, settings };
  if (saveTimer !== undefined) {
    globalThis.clearTimeout(saveTimer);
  }
  saveTimer = globalThis.setTimeout(() => {
    saveTimer = undefined;
    flushPendingSave();
  }, 250);
};

export const loadRemoteWorkersSettings = (): Promise<void> => {
  const owner = captureAccountScope();
  if (!owner.accountId || pendingSave || saveInFlight) {
    return Promise.resolve();
  }
  if (loadPromise) {
    return loadPromise;
  }

  const loadRevision = settingsRevision;
  const request = apiFetchJson<RemoteWorkersSettingsResponse>('/api/v1/remote_workers/settings', {
    signal: owner.signal,
  })
    .then((saved) => {
      if (!isAccountScopeCurrent(owner) || loadRevision !== settingsRevision) {
        return;
      }
      const pending = pendingBeforeLoad;
      pendingBeforeLoad = {};
      loadedEpoch = owner.epoch;
      const next = { ...normalizeSettings(saved), ...pending };
      remoteWorkersStore.setSnapshot(next);
      remoteWorkersAvailabilityStore.setSnapshot({
        status: 'enabled',
        autoTransferEnabled: saved?.adminAutoTransferEnabled === true,
      });
      if (Object.keys(pending).length > 0) {
        scheduleSave(next);
      }
    })
    .catch((error: unknown) => {
      if (isAccountScopeCurrent(owner) && loadRevision === settingsRevision && isAdminDisabled(error)) {
        acceptAdminDisabled(owner);
      }
      // Other failures cannot establish a baseline for a full settings replacement.
    })
    .finally(() => {
      if (loadPromise === request) {
        loadPromise = undefined;
      }
    });
  loadPromise = request;
  return request;
};

/** Reuse the initial read; a settled request alone does not establish a settings baseline. */
export const ensureRemoteWorkersSettings = (owner: AccountScope): true | Promise<boolean> => {
  if (!owner.accountId || !isAccountScopeCurrent(owner)) {
    return Promise.resolve(false);
  }
  if (loadedEpoch === owner.epoch) {
    return true;
  }
  return loadRemoteWorkersSettings().then(() => isAccountScopeCurrent(owner) && loadedEpoch === owner.epoch);
};

const resetForAccountChange = (): void => {
  settingsRevision += 1;
  loadedEpoch = null;
  pendingBeforeLoad = {};
  cancelPendingSave();
  saveInFlight = undefined;
  loadPromise = undefined;
  remoteWorkersAvailabilityStore.setSnapshot({ status: 'unknown', autoTransferEnabled: false });
  remoteWorkersStore.setSnapshot(makeDefaultSettings());
  if (captureAccountScope().accountId) {
    void loadRemoteWorkersSettings();
  }
};

registerAccountOwnedResource({
  name: 'remote-workers-server-settings',
  clear: resetForAccountChange,
});

if (captureAccountScope().accountId) {
  void loadRemoteWorkersSettings();
}

export const getRemoteWorkersSettings = (): RemoteWorkersSettings =>
  captureAccountScope().accountId ? remoteWorkersStore.getSnapshot() : makeDefaultSettings();

export const setRemoteWorkersSettings = (patch: Partial<RemoteWorkersSettings>): void => {
  const owner = captureAccountScope();
  if (!owner.accountId || remoteWorkersAvailabilityStore.getSnapshot().status === 'disabled') {
    return;
  }
  const safePatch =
    patch.workerUrls === undefined ? patch : { ...patch, workerUrls: stripEmbeddedUrlCredentials(patch.workerUrls) };
  const next = { ...remoteWorkersStore.getSnapshot(), ...safePatch };
  remoteWorkersStore.setSnapshot(next);

  if (loadedEpoch !== owner.epoch) {
    pendingBeforeLoad = { ...pendingBeforeLoad, ...safePatch };
    void loadRemoteWorkersSettings();
    return;
  }
  scheduleSave(next);
};

/** Worker selection is per account and keyed by worker URL, not its position in the list. */
export const isRemoteWorkerEnabled = (url: string): boolean =>
  !getRemoteWorkersSettings().disabledWorkerUrls.includes(url.toLowerCase());

export const setRemoteWorkerEnabled = (url: string, enabled: boolean): void => {
  const key = url.toLowerCase();
  const disabled = getRemoteWorkersSettings().disabledWorkerUrls;
  if (disabled.includes(key) === !enabled) {
    return;
  }
  setRemoteWorkersSettings({
    disabledWorkerUrls: enabled ? disabled.filter((value) => value !== key) : [...disabled, key],
  });
};

export const setRemoteWorkerName = (url: string, name: string): void => {
  const key = url.toLowerCase();
  const names = { ...getRemoteWorkersSettings().workerNames };
  const trimmed = name.trim();
  if (trimmed) {
    names[key] = name;
  } else {
    delete names[key];
  }
  setRemoteWorkersSettings({ workerNames: names });
};

/** Parse worker URLs in configured order; whitespace, commas and semicolons separate entries. */
export const getRemoteWorkerUrls = (raw: string): string[] => {
  const seen = new Set<string>();
  const urls: string[] = [];
  for (const part of raw.split(/[;,\r\n\s]+/)) {
    const candidate = part.trim().replace(/\/+$/, '');
    if (!candidate) {
      continue;
    }
    let url: URL;
    try {
      url = new URL(candidate);
    } catch {
      continue;
    }
    if (!['http:', 'https:'].includes(url.protocol) || !url.hostname || url.username || url.password) {
      continue;
    }
    const key = candidate.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      urls.push(candidate);
    }
  }
  return urls;
};
