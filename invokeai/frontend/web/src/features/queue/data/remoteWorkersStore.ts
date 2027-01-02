import { getServerRemoteWorkersEnabled } from '@features/identity';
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

// Match the backend's base URL identity without allowing URL to silently repair unsafe input.
const canonicalWorkerUrl = (candidate: string): string | undefined => {
  const match = /^(https?):\/\/(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::[0-9]+)?((?:\/[a-z0-9._~-]+)*\/?)$/i.exec(
    candidate.trim()
  );
  if (!match || match[3]?.split('/').some((part) => part === '.' || part === '..')) {
    return undefined;
  }
  try {
    const url = new URL(candidate.trim());
    const host = match[2]?.toLowerCase();
    // WHATWG URLs accept alternate IPv4 forms that the primary rejects.
    if (
      !host ||
      (!host.startsWith('[') &&
        (url.hostname !== host ||
          host.length > 253 ||
          !host.split('.').every((label) => /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(label)))) ||
      url.port === '0'
    ) {
      return undefined;
    }
    return `${url.origin}${url.pathname.replace(/\/$/, '')}`;
  } catch {
    return undefined;
  }
};

const splitWorkerUrls = (raw: string): string[] => raw.split(/[;,\r\n\s]+/).filter(Boolean);

/** Parse worker URLs in configured order, preserving case-sensitive paths. */
export const getRemoteWorkerUrls = (raw: string): string[] => [
  ...new Set(
    splitWorkerUrls(raw)
      .map(canonicalWorkerUrl)
      .filter((url): url is string => url !== undefined)
  ),
];

const normalizeSettings = (value: unknown): RemoteWorkersSettings => {
  if (typeof value !== 'object' || value === null) {
    return makeDefaultSettings();
  }
  const entry = value as Record<string, unknown>;
  const urls = new Set(getRemoteWorkerUrls(typeof entry.workerUrls === 'string' ? entry.workerUrls : ''));
  const names: Record<string, string> = {};
  if (typeof entry.workerNames === 'object' && entry.workerNames !== null) {
    for (const [raw, name] of Object.entries(entry.workerNames as Record<string, unknown>)) {
      const key = canonicalWorkerUrl(raw);
      if (key && urls.has(key) && typeof name === 'string') {
        names[key] = name;
      }
    }
  }
  const disabled = Array.isArray(entry.disabledWorkerUrls)
    ? entry.disabledWorkerUrls.filter((url): url is string => typeof url === 'string').map(canonicalWorkerUrl)
    : [];
  return {
    enabled: entry.enabled === true,
    dispatchMode: entry.dispatchMode === 'remote_only' ? 'remote_only' : 'distributed',
    workerUrls: [...urls].join('\n'),
    workerNames: names,
    disabledWorkerUrls: [...new Set(disabled.filter((url): url is string => url !== undefined && urls.has(url)))],
    autoTransferMissingModels: entry.autoTransferMissingModels !== false,
    keepRemoteCopies: entry.keepRemoteCopies === true,
    modelTransferHost: typeof entry.modelTransferHost === 'string' ? entry.modelTransferHost : '',
  };
};

export const remoteWorkersStore = createExternalStore<RemoteWorkersSettings>(makeDefaultSettings());
export const remoteWorkersSettingsSaveErrorStore = createExternalStore({ failed: false });

type RemoteWorkerAddressErrorKey =
  | 'widgets.remoteWorkers.workers.invalidAddresses'
  | 'widgets.remoteWorkers.workers.addressSaveUnavailable'
  | 'widgets.remoteWorkers.workers.addressSaveCancelled'
  | 'widgets.remoteWorkers.workers.precedingSaveFailed';

export class RemoteWorkerAddressError extends Error {
  readonly translationKey: RemoteWorkerAddressErrorKey;

  constructor(translationKey: RemoteWorkerAddressErrorKey) {
    super(translationKey);
    this.translationKey = translationKey;
  }
}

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
// The last server-acknowledged settings are distinct from optimistic preference edits.
let confirmedSettings = makeDefaultSettings();
type SettingsPatch = Partial<Omit<RemoteWorkersSettings, 'workerUrls' | 'modelTransferHost'>> & {
  workerUrls?: never;
  modelTransferHost?: never;
};
let pendingBeforeLoad: SettingsPatch = {};
type AddressSave = {
  owner: AccountScope;
  workerUrls: string;
  modelTransferHost: string | undefined;
  resolve: () => void;
  reject: (error: unknown) => void;
};
type SettingsSave = {
  owner: AccountScope;
  revision: number;
  settings: RemoteWorkersSettings;
  address?: AddressSave;
};
let pendingAddress: AddressSave | undefined;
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
  pendingAddress?.reject(new RemoteWorkerAddressError('widgets.remoteWorkers.workers.addressSaveCancelled'));
  pendingAddress = undefined;
  saveInFlight?.address?.reject(new RemoteWorkerAddressError('widgets.remoteWorkers.workers.addressSaveCancelled'));
};

const acceptAdminDisabled = (owner: AccountScope): void => {
  if (!isAccountScopeCurrent(owner)) {
    return;
  }
  settingsRevision += 1;
  pendingBeforeLoad = {};
  cancelPendingSave();
  remoteWorkersSettingsSaveErrorStore.setSnapshot({ failed: false });
  remoteWorkersAvailabilityStore.setSnapshot({ status: 'disabled', autoTransferEnabled: false });
  // This is an authoritative local-only baseline, not a transient read failure.
  loadedEpoch = owner.epoch;
  confirmedSettings = makeDefaultSettings();
  remoteWorkersStore.setSnapshot(confirmedSettings);
};

const acceptBootstrapDisabled = (owner: AccountScope): boolean => {
  if (getServerRemoteWorkersEnabled() !== false) {
    return false;
  }
  if (loadedEpoch !== owner.epoch || remoteWorkersAvailabilityStore.getSnapshot().status !== 'disabled') {
    acceptAdminDisabled(owner);
  }
  return true;
};

// Addresses are committed only on acknowledgement. Other settings retain their existing debounced writes.
const withAddresses = (
  settings: RemoteWorkersSettings,
  workerUrls: string,
  modelTransferHost = settings.modelTransferHost
): RemoteWorkersSettings => {
  const urls = new Set(getRemoteWorkerUrls(workerUrls));
  return {
    ...settings,
    workerUrls,
    modelTransferHost,
    workerNames: Object.fromEntries(Object.entries(settings.workerNames).filter(([url]) => urls.has(url))),
    disabledWorkerUrls: settings.disabledWorkerUrls.filter((url) => urls.has(url)),
  };
};

// Serialize full-object writes so an older request cannot finish after a newer one in this account lifetime.
const flushPendingSave = (): void => {
  if (saveInFlight || saveTimer !== undefined) {
    return;
  }
  let pending = pendingSave;
  const includesPreferences = pending !== undefined;
  pendingSave = undefined;
  if (pendingAddress) {
    const address = pendingAddress;
    pendingAddress = undefined;
    // Validate both address fields and any unsent preferences in one replacement PUT.
    pending = {
      owner: address.owner,
      revision: ++settingsRevision,
      settings: withAddresses(
        pending?.settings ?? remoteWorkersStore.getSnapshot(),
        address.workerUrls,
        address.modelTransferHost
      ),
      address,
    };
  }
  if (!pending) {
    return;
  }
  if (!isAccountScopeCurrent(pending.owner)) {
    pending.address?.reject(new RemoteWorkerAddressError('widgets.remoteWorkers.workers.addressSaveCancelled'));
    return;
  }

  const saving = pending;
  saveInFlight = saving;
  let failed = false;
  void apiFetchJson<RemoteWorkersSettings>('/api/v1/remote_workers/settings', {
    method: 'PUT',
    body: JSON.stringify(saving.settings),
    signal: saving.owner.signal,
  })
    .then((saved) => {
      if (
        saveInFlight !== saving ||
        !isAccountScopeCurrent(saving.owner) ||
        remoteWorkersAvailabilityStore.getSnapshot().status === 'disabled'
      ) {
        return;
      }
      const host = saved?.modelTransferHost;
      confirmedSettings = {
        ...saving.settings,
        modelTransferHost: typeof host === 'string' ? host : saving.settings.modelTransferHost,
      };
      // If recovery is still in progress, wait for the newest queued preference write.
      if (!pendingSave) {
        loadedEpoch = saving.owner.epoch;
      }
      remoteWorkersSettingsSaveErrorStore.setSnapshot({ failed: false });
      let next = remoteWorkersStore.getSnapshot();
      // The server can discard an obsolete transfer host. Acknowledge that change without
      // overwriting a newer edit or allowing the next queued PUT to restore the old value.
      if (typeof host === 'string' && host !== saving.settings.modelTransferHost) {
        if (pendingSave?.settings.modelTransferHost === saving.settings.modelTransferHost) {
          pendingSave.settings = { ...pendingSave.settings, modelTransferHost: host };
        }
        if (next.modelTransferHost === saving.settings.modelTransferHost) {
          next = { ...next, modelTransferHost: host };
        }
      }
      if (saving.address) {
        const { workerUrls, modelTransferHost } = confirmedSettings;
        // Rebase edits made while validation was in flight, so their next PUT cannot restore old addresses.
        if (pendingSave) {
          pendingSave.settings = withAddresses(pendingSave.settings, workerUrls, modelTransferHost);
        }
        next = withAddresses(next, workerUrls, modelTransferHost);
      }
      if (next !== remoteWorkersStore.getSnapshot()) {
        remoteWorkersStore.setSnapshot(next);
      }
    })
    .catch((error: unknown) => {
      failed = true;
      saving.address?.reject(error);
      if (saveInFlight === saving && isAccountScopeCurrent(saving.owner)) {
        if (isAdminDisabled(error)) {
          acceptAdminDisabled(saving.owner);
        } else if (remoteWorkersAvailabilityStore.getSnapshot().status !== 'disabled') {
          // A failed response may have committed on the server. Do not let invocation preparation
          // treat the optimistic snapshot as a confirmed baseline while reconciliation is pending.
          loadedEpoch = null;
          if (includesPreferences) {
            remoteWorkersSettingsSaveErrorStore.setSnapshot({ failed: true });
          }
        }
      }
    })
    .finally(() => {
      if (saveInFlight !== saving || !isAccountScopeCurrent(saving.owner)) {
        return;
      }
      saveInFlight = undefined;
      if (!failed) {
        saving.address?.resolve();
      }
      if (failed && settingsRevision === saving.revision) {
        // An unsuccessful preference write cannot establish a baseline for the address commit.
        pendingAddress?.reject(new RemoteWorkerAddressError('widgets.remoteWorkers.workers.precedingSaveFailed'));
        pendingAddress = undefined;
        remoteWorkersStore.setSnapshot(confirmedSettings);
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
  if (!owner.accountId) {
    return Promise.resolve();
  }
  if (acceptBootstrapDisabled(owner)) {
    return Promise.resolve();
  }
  if (pendingSave || pendingAddress || saveInFlight) {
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
      confirmedSettings = normalizeSettings(saved);
      const next = { ...confirmedSettings, ...pending };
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
  if (acceptBootstrapDisabled(owner)) {
    return true;
  }
  if (loadedEpoch === owner.epoch) {
    return true;
  }
  return loadRemoteWorkersSettings().then(() => isAccountScopeCurrent(owner) && loadedEpoch === owner.epoch);
};

const resetForAccountChange = (): void => {
  settingsRevision += 1;
  loadedEpoch = null;
  confirmedSettings = makeDefaultSettings();
  pendingBeforeLoad = {};
  cancelPendingSave();
  saveInFlight = undefined;
  loadPromise = undefined;
  remoteWorkersSettingsSaveErrorStore.setSnapshot({ failed: false });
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

export const setRemoteWorkersSettings = (patch: SettingsPatch): void => {
  const owner = captureAccountScope();
  if (
    !owner.accountId ||
    getServerRemoteWorkersEnabled() === false ||
    remoteWorkersAvailabilityStore.getSnapshot().status === 'disabled'
  ) {
    return;
  }
  const next = { ...remoteWorkersStore.getSnapshot(), ...patch };
  remoteWorkersStore.setSnapshot(next);

  // A serialized replacement write already has a full settings snapshot. Keep edits
  // in that write pipeline during recovery instead of buffering them for a GET that cannot start.
  if (loadedEpoch !== owner.epoch && !saveInFlight && !pendingSave) {
    pendingBeforeLoad = { ...pendingBeforeLoad, ...patch };
    void loadRemoteWorkersSettings();
    return;
  }
  scheduleSave(next);
};

/** Validate and persist an address edit without exposing an unacknowledged draft to dispatch. */
export const saveRemoteWorkerAddresses = async (raw: string, modelTransferHost?: string): Promise<void> => {
  const owner = captureAccountScope();
  const urls = splitWorkerUrls(raw).map(canonicalWorkerUrl);
  if (urls.some((url) => url === undefined)) {
    throw new RemoteWorkerAddressError('widgets.remoteWorkers.workers.invalidAddresses');
  }
  if (
    !(await ensureRemoteWorkersSettings(owner)) ||
    !isAccountScopeCurrent(owner) ||
    remoteWorkersAvailabilityStore.getSnapshot().status !== 'enabled' ||
    pendingAddress ||
    saveInFlight?.address
  ) {
    throw new RemoteWorkerAddressError('widgets.remoteWorkers.workers.addressSaveUnavailable');
  }
  return new Promise<void>((resolve, reject) => {
    pendingAddress = { owner, workerUrls: [...new Set(urls)].join('\n'), modelTransferHost, resolve, reject };
    if (saveTimer !== undefined) {
      globalThis.clearTimeout(saveTimer);
      saveTimer = undefined;
    }
    flushPendingSave();
  });
};

/** Worker selection is per account and keyed by worker URL, not its position in the list. */
export const isRemoteWorkerEnabled = (url: string): boolean =>
  !getRemoteWorkersSettings().disabledWorkerUrls.includes(canonicalWorkerUrl(url) ?? url);

export const setRemoteWorkerEnabled = (url: string, enabled: boolean): void => {
  const key = canonicalWorkerUrl(url);
  if (!key) {
    return;
  }
  const disabled = getRemoteWorkersSettings().disabledWorkerUrls;
  if (disabled.includes(key) === !enabled) {
    return;
  }
  setRemoteWorkersSettings({
    disabledWorkerUrls: enabled ? disabled.filter((value) => value !== key) : [...disabled, key],
  });
};

export const setRemoteWorkerName = (url: string, name: string): void => {
  const key = canonicalWorkerUrl(url);
  if (!key) {
    return;
  }
  const names = { ...getRemoteWorkersSettings().workerNames };
  const trimmed = name.trim();
  if (trimmed) {
    names[key] = name;
  } else {
    delete names[key];
  }
  setRemoteWorkersSettings({ workerNames: names });
};
