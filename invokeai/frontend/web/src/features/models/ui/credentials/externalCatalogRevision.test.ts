import type { ExternalCatalogFile } from '@features/models/data/api';

import { describe, expect, it } from 'vitest';

import { getExternalCatalogRevisionLabel } from './externalCatalogRevision';

const file = (overrides: Partial<ExternalCatalogFile>): ExternalCatalogFile => ({
  errors: [],
  kind: 'official',
  name: 'gemini.json',
  status: 'current',
  update_available: false,
  ...overrides,
});

describe('getExternalCatalogRevisionLabel', () => {
  it.each([
    [
      'an update to a higher revision',
      { local_revision: 1, update_revision: 3 },
      { kind: 'change', local: 1, target: 3 },
    ],
    [
      'an update back to a lower one',
      { local_revision: 9, update_revision: 3 },
      { kind: 'change', local: 9, target: 3 },
    ],
    [
      'an edited file whose shipped update is newer than the online revision',
      { local_revision: 5, online_revision: 3, status: 'modified_update_available', update_revision: 6 },
      { kind: 'change', local: 5, target: 6 },
    ],
    ['a file ahead of a stale index', { local_revision: 5, online_revision: 3 }, { kind: 'single', revision: 5 }],
    [
      'a file whose action installs its own revision',
      { local_revision: 2, update_revision: 2 },
      { kind: 'single', revision: 2 },
    ],
    [
      'a new file',
      { kind: 'online', online_revision: 4, status: 'new', update_revision: 4 },
      { kind: 'single', revision: 4 },
    ],
    ['a deleted file the index lists', { online_revision: 2, status: 'removed' }, { kind: 'single', revision: 2 }],
    ['a file without any revision', {}, null],
  ] as const)('shows %s', (_name, overrides, expected) => {
    expect(getExternalCatalogRevisionLabel(file(overrides))).toEqual(expected);
  });
});
