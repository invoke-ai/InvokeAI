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
    ['update_available', {}, ['update']],
    ['new', { kind: 'online' }, ['add']],
    ['modified_update_available', { kind: 'official_modified' }, ['overwrite']],
    ['modified', { kind: 'official_modified' }, ['restore']],
    ['removed', { kind: 'official_removed' }, ['restore']],
    ['removed_online', {}, ['remove']],
    ['broken', { local_revision: 1, online_revision: 3 }, ['overwrite', 'restore']],
    ['broken', { local_revision: 3, online_revision: 3 }, ['restore']],
    ['broken', { online_revision: null }, ['restore']],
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
    expect(isConfirmedExternalCatalogAction(file({ status: 'modified_update_available' }), 'overwrite')).toBe(true);
    expect(isConfirmedExternalCatalogAction(file({ status: 'update_available' }), 'update')).toBe(false);
  });
});
