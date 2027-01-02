import type { ExternalCatalogFile } from '@features/models/data/api';

import { describe, expect, it } from 'vitest';

import { getExternalCatalogActions, isConfirmedExternalCatalogAction } from './externalCatalogActions';

const file = (overrides: Partial<ExternalCatalogFile>): ExternalCatalogFile => ({
  errors: [],
  kind: 'official',
  name: 'gemini.json',
  status: 'current',
  update_available: false,
  ...overrides,
});

describe('getExternalCatalogActions', () => {
  it.each([
    ['current', {}, []],
    ['own', { kind: 'user' }, []],
    ['needs_newer_invoke', { required_version: '7.2.0' }, []],
    ['needs_newer_invoke', { kind: 'online', restore_revision: 1 }, []],
    ['needs_newer_invoke', { restore_revision: 1, installed_revision: 2 }, []],
    ['needs_newer_invoke', { kind: 'official_modified' }, []],
    ['needs_newer_invoke', { kind: 'official_modified', restore_revision: 1, installed_revision: 2 }, ['restore']],
    ['update_available', {}, ['update']],
    ['new', { kind: 'online' }, ['add']],
    ['modified_update_available', { kind: 'official_modified' }, ['overwrite']],
    ['modified', { kind: 'official_modified', restore_revision: 2 }, ['restore']],
    ['modified', { kind: 'official_modified' }, []],
    ['removed', { kind: 'official_removed', restore_revision: 2 }, ['restore']],
    ['removed', { kind: 'official_removed' }, []],
    ['removed_online', {}, ['remove']],
    ['broken', { local_revision: 1, online_revision: 3, restore_revision: 3 }, ['overwrite', 'restore']],
    ['broken', { local_revision: 3, online_revision: 3, restore_revision: 3 }, ['restore']],
    ['broken', { online_revision: null, restore_revision: 1 }, ['restore']],
    // Only the index entry is unreadable: the file itself loads, and no restore is offered.
    ['broken', { local_revision: 2, online_revision: null }, []],
    ['broken', { local_revision: 1, online_revision: 3 }, ['overwrite']],
    ['broken', { kind: 'user' }, []],
    ['broken', { kind: 'online' }, []],
    ['update_available', { update_source: 'bundled' }, ['update']],
    ['modified_update_available', { kind: 'official_modified', update_source: 'bundled' }, ['overwrite']],
  ] as const)('maps %s %j to %j', (status, overrides, expected) => {
    expect(getExternalCatalogActions(file({ ...overrides, status }))).toEqual(expected);
  });

  it('confirms what discards edits or files, but not restoring a deleted file', () => {
    expect(isConfirmedExternalCatalogAction(file({ status: 'removed' }), 'restore')).toBe(false);
    expect(isConfirmedExternalCatalogAction(file({ status: 'modified' }), 'restore')).toBe(true);
    expect(isConfirmedExternalCatalogAction(file({ status: 'removed_online' }), 'remove')).toBe(true);
    expect(
      isConfirmedExternalCatalogAction(
        file({ installed_revision: 2, restore_revision: 1, status: 'removed' }),
        'restore'
      )
    ).toBe(true);
    expect(
      isConfirmedExternalCatalogAction(
        file({ installed_revision: 2, restore_revision: 2, status: 'removed' }),
        'restore'
      )
    ).toBe(false);
    expect(isConfirmedExternalCatalogAction(file({ status: 'modified_update_available' }), 'overwrite')).toBe(true);
    expect(isConfirmedExternalCatalogAction(file({ status: 'update_available' }), 'update')).toBe(false);
  });
});

describe('the older-revision confirmation text', () => {
  const en = Object.values(
    import.meta.glob('../../../../../public/locales/en.json', { eager: true, import: 'default' })
  )[0] as { models: { externalCatalog: { confirm: Record<string, string> } } };
  const { restoreBodyOlder, restoreBodyOlderEdited } = en.models.externalCatalog.confirm;

  it('names the shipped revision that replaces the installed one, whatever kept the newer one from being used', () => {
    for (const text of [restoreBodyOlder, restoreBodyOlderEdited]) {
      expect(text.indexOf('{{older}}')).toBeGreaterThan(-1);
      expect(text.indexOf('{{installed}}')).toBeGreaterThan(text.indexOf('{{older}}'));
      expect(text).toContain('shipped');
      expect(text).not.toMatch(/newer one needs|needs a newer Invoke/i);
    }
  });

  it('says that edits are lost only for an edited file', () => {
    expect(restoreBodyOlder).not.toMatch(/edit/i);
    expect(restoreBodyOlderEdited).toMatch(/edits.*lost/i);
  });
});
