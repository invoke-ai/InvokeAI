import type { ExternalCatalogFile } from '@features/models/data/api';

/** What the admin can do with one catalog file; `confirm` actions discard something and ask first. */
export type ExternalCatalogAction = 'update' | 'add' | 'overwrite' | 'restore' | 'remove';

export const CONFIRMED_EXTERNAL_CATALOG_ACTIONS: ReadonlySet<ExternalCatalogAction> = new Set([
  'overwrite',
  'remove',
  'restore',
]);

/**
 * The actions a file's status offers. A modified or broken file's Restore and Overwrite replace the admin's edits, so
 * they confirm; restoring a deleted file loses nothing and does not. A broken file is only overwritten when a higher
 * revision exists; otherwise Restore re-applies the current one; an own file is never touched.
 */
const hasHigherOnlineRevision = (file: ExternalCatalogFile): boolean =>
  typeof file.online_revision === 'number' && file.online_revision > (file.local_revision ?? 0);

export const getExternalCatalogActions = (file: ExternalCatalogFile): ExternalCatalogAction[] => {
  switch (file.status) {
    case 'update_available':
      return ['update'];
    case 'new':
      return ['add'];
    case 'modified_update_available':
      return ['overwrite'];
    case 'modified':
      return ['restore'];
    case 'removed':
      return ['restore'];
    case 'removed_online':
      return ['remove'];
    case 'broken':
      if (file.kind === 'online') {
        return []; // a bad entry in the online index: nothing in the folder to act on
      }
      return file.kind === 'user' ? [] : hasHigherOnlineRevision(file) ? ['overwrite', 'restore'] : ['restore'];
    default:
      return [];
  }
};

export const isConfirmedExternalCatalogAction = (file: ExternalCatalogFile, action: ExternalCatalogAction): boolean =>
  action === 'restore' ? file.status !== 'removed' : CONFIRMED_EXTERNAL_CATALOG_ACTIONS.has(action);
