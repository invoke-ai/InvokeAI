import type { ExternalCatalogFile } from '@features/models/data/api';

export type ExternalCatalogRevisionLabel =
  | { kind: 'change'; local: number; target: number }
  | { kind: 'single'; revision: number }
  | null;

/**
 * The revision a file row shows. An arrow names the revision the offered action would install, so it appears only when
 * there is such an action and it differs from the file's own revision (going back from a fork's revision 9 to the
 * catalog's 3 is a truthful "9 → 3"). Otherwise the row shows the file's own revision, or the online one for a file
 * that is not in the folder.
 */
export const getExternalCatalogRevisionLabel = (file: ExternalCatalogFile): ExternalCatalogRevisionLabel => {
  const local = file.local_revision;
  const target = file.update_revision;

  if (typeof local === 'number' && typeof target === 'number' && target !== local) {
    return { kind: 'change', local, target };
  }

  const shown = local ?? target ?? file.online_revision;

  return typeof shown === 'number' ? { kind: 'single', revision: shown } : null;
};
