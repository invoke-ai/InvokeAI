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

/**
 * Whether Restore would put an older revision than the installed one in place: only the shipped file is usable, because
 * the newer one needs a newer Invoke.
 */
export const isOlderExternalCatalogRestore = (file: ExternalCatalogFile): boolean =>
  typeof file.restore_revision === 'number' &&
  typeof file.installed_revision === 'number' &&
  file.restore_revision < file.installed_revision;

/** Restore is offered where the server has a source to restore from (`restore_revision`), never as a promise. */
const canRestore = (file: ExternalCatalogFile): boolean => typeof file.restore_revision === 'number';

export const getExternalCatalogActions = (file: ExternalCatalogFile): ExternalCatalogAction[] => {
  switch (file.status) {
    case 'update_available':
      return ['update'];
    case 'new':
      return ['add'];
    case 'modified_update_available':
      return ['overwrite'];
    case 'modified':
    case 'removed':
      return canRestore(file) ? ['restore'] : [];
    case 'removed_online':
      return ['remove'];
    case 'broken':
      if (file.kind === 'online') {
        return []; // a bad entry in the online index: nothing in the folder to act on
      }
      if (file.kind === 'user') {
        return [];
      }
      // Restore only where a route can do it: a file whose own bytes load, and only its index entry is unreadable, has
      // nothing to restore.
      return [
        ...(hasHigherOnlineRevision(file) ? ['overwrite' as const] : []),
        ...(canRestore(file) ? ['restore' as const] : []),
      ];
    case 'needs_newer_invoke':
      // An untouched file works at its current revision: restoring it would only downgrade it. An edited one can go back
      // to the shipped file.
      return file.kind === 'official_modified' && canRestore(file) ? ['restore'] : [];
    default:
      return [];
  }
};

export const isConfirmedExternalCatalogAction = (file: ExternalCatalogFile, action: ExternalCatalogAction): boolean =>
  action === 'restore'
    ? file.status !== 'removed' || isOlderExternalCatalogRestore(file)
    : CONFIRMED_EXTERNAL_CATALOG_ACTIONS.has(action);
