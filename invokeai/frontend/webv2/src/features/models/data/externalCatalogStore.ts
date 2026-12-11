import {
  captureAccountScope,
  isAccountScopeCurrent,
  registerAccountOwnedResource,
  type AccountScope,
} from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';
import { createTrailingSingleFlight } from '@platform/state/singleFlight';
import { ApiError } from '@platform/transport/http';

import {
  checkExternalCatalog as checkCatalog,
  getExternalCatalogStatus,
  removeExternalCatalogFile as removeFile,
  restoreExternalCatalogFile as restoreFile,
  updateExternalCatalog as updateCatalog,
  type ExternalCatalogFile,
  type ExternalCatalogStatus,
  type ExternalCatalogUpdateResult,
} from './api';
import { refreshExternalProviders } from './externalProvidersStore';
import { refreshModels } from './modelsStore';
import { refreshStarters } from './startersStore';

/** The external models folder's files as the admin sees them; absent for users the route refuses. */

export interface ExternalCatalogSnapshot {
  /** null = not fetched, or the route refused (a non-admin). */
  files: ExternalCatalogFile[] | null;
  folderError: string | null;
  /** When the online catalog was last read successfully. */
  onlineCheckedAt: string | null;
  /** When the latest online check ran, successful or not. */
  onlineAttemptedAt: string | null;
  /** Why the latest online check failed. */
  onlineError: string | null;
}

const EMPTY_SNAPSHOT: ExternalCatalogSnapshot = {
  files: null,
  folderError: null,
  onlineAttemptedAt: null,
  onlineCheckedAt: null,
  onlineError: null,
};

const toSnapshot = (status: ExternalCatalogStatus): ExternalCatalogSnapshot => ({
  files: status.files,
  folderError: status.folder_error ?? null,
  onlineAttemptedAt: status.online_attempted_at ?? null,
  onlineCheckedAt: status.online_checked_at ?? null,
  onlineError: status.online_error ?? null,
});
const store = createExternalStore<ExternalCatalogSnapshot>(EMPTY_SNAPSHOT);
const refreshFlight = createTrailingSingleFlight();

registerAccountOwnedResource({
  clear: () => {
    refreshFlight.reset();
    store.setSnapshot(EMPTY_SNAPSHOT);
  },
  name: 'external-catalog',
});

/** Failures leave the notice out: it is a convenience beside the key cards, which report their own load errors. */
export const refreshExternalCatalog = (): Promise<void> =>
  refreshFlight.run(() => {
    const owner = captureAccountScope();

    return getExternalCatalogStatus(owner.signal)
      .then((status) => {
        if (isAccountScopeCurrent(owner)) {
          store.setSnapshot(toSnapshot(status));
        }
      })
      .catch(() => {});
  });

/**
 * Adopt a write's resulting status, then reload everything a catalog change can touch: provider cards (a new file can
 * add providers), model records (definitions, locks) and starters.
 */
const applyStatus = async (status: ExternalCatalogStatus, owner: AccountScope): Promise<void> => {
  if (!isAccountScopeCurrent(owner)) {
    return;
  }

  store.setSnapshot(toSnapshot(status));
  await Promise.allSettled([refreshExternalProviders(), refreshModels(owner), refreshStarters()]);
};

/**
 * Restore an official file. A file the online catalog added is no shipped file (the route answers 404), so it comes
 * back through the update route instead, overwriting the admin's edits as a restore does.
 */
export const restoreExternalCatalogFile = async (fileName: string): Promise<ExternalCatalogUpdateResult[]> => {
  const owner = captureAccountScope();

  try {
    await applyStatus(await restoreFile(fileName, owner.signal), owner);
    return [];
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 404) {
      throw error;
    }
  }

  return updateExternalCatalogFiles([fileName], [fileName]);
};

/** Reads the online index and shows the result; nothing in the folder changes. */
export const checkExternalCatalogOnline = async (): Promise<void> => {
  const owner = captureAccountScope();
  const status = await checkCatalog(owner.signal);

  if (isAccountScopeCurrent(owner)) {
    store.setSnapshot(toSnapshot(status));
  }
};

/**
 * Apply files from the last check: `null` every untouched official file with an update, names also add or restore, and
 * `overwriteModified` names the edited files the admin agreed to overwrite. Returns each file's outcome.
 */
export const updateExternalCatalogFiles = async (
  files: string[] | null,
  overwriteModified: string[] = []
): Promise<ExternalCatalogUpdateResult[]> => {
  const owner = captureAccountScope();
  const update = await updateCatalog({ files, overwrite_modified: overwriteModified }, owner.signal);

  await applyStatus(update.status, owner);
  return update.results;
};

export const removeExternalCatalogFile = async (fileName: string): Promise<void> => {
  const owner = captureAccountScope();

  await applyStatus(await removeFile(fileName, owner.signal), owner);
};

export const useExternalCatalogSelector = store.useSelector;

export const setExternalCatalogSnapshotForTests = (next: ExternalCatalogSnapshot): void => {
  store.setSnapshot(next);
};
