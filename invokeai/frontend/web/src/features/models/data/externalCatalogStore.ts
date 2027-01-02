import {
  captureAccountScope,
  isAccountScopeCurrent,
  registerAccountOwnedResource,
} from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';
import { createTrailingSingleFlight } from '@platform/state/singleFlight';

import { getExternalCatalogStatus, restoreExternalCatalogFile as restoreFile, type ExternalCatalogFile } from './api';
import { refreshExternalProviders } from './externalProvidersStore';
import { refreshModels } from './modelsStore';
import { refreshStarters } from './startersStore';

/** The external models folder's files as the admin sees them; absent for users the route refuses. */

export interface ExternalCatalogSnapshot {
  /** null = not fetched, or the route refused (a non-admin). */
  files: ExternalCatalogFile[] | null;
  folderError: string | null;
}

const EMPTY_SNAPSHOT: ExternalCatalogSnapshot = { files: null, folderError: null };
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
          store.setSnapshot({ files: status.files, folderError: status.folder_error });
        }
      })
      .catch(() => {});
  });

/**
 * Restore an official file, then reload everything it changes: provider cards (a restored file can add providers),
 * model records (definitions, locks) and starters.
 */
export const restoreExternalCatalogFile = async (fileName: string): Promise<void> => {
  const owner = captureAccountScope();
  const status = await restoreFile(fileName, owner.signal);

  if (!isAccountScopeCurrent(owner)) {
    return;
  }

  store.setSnapshot({ files: status.files, folderError: status.folder_error });
  await Promise.allSettled([refreshExternalProviders(), refreshModels(owner), refreshStarters()]);
};

export const useExternalCatalogSelector = store.useSelector;

export const setExternalCatalogSnapshotForTests = (next: ExternalCatalogSnapshot): void => {
  store.setSnapshot(next);
};
