import type * as ModelsApi from '@features/models/data/api';

import { ChakraProvider } from '@chakra-ui/react';
import { setExternalCatalogSnapshotForTests } from '@features/models/data/externalCatalogStore';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ExternalCatalogNotice } from './ExternalCatalogNotice';

const api = vi.hoisted(() => ({
  checkExternalCatalog: vi.fn(),
  getExternalCatalogStatus: vi.fn(),
  getExternalProviderConfigs: vi.fn(() => Promise.resolve([])),
  getStarterModels: vi.fn(() => Promise.resolve({ starter_bundles: {}, starter_models: [] })),
  listMissingModels: vi.fn(() => Promise.resolve([])),
  listModels: vi.fn(() => Promise.resolve([])),
  restoreExternalCatalogFile: vi.fn(),
  updateExternalCatalog: vi.fn(),
}));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  ...api,
}));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    i18n: { resolvedLanguage: 'en' },
    t: (key: string, values?: { file?: string }) => (values?.file ? `${key}:${values.file}` : key),
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const status = (files: unknown[], extra: Record<string, unknown> = {}) => ({ files, folder_error: null, ...extra });

const file = (name: string, overrides: Record<string, unknown> = {}) => ({
  errors: [],
  kind: 'official',
  name,
  status: 'current',
  update_available: false,
  ...overrides,
});

describe('ExternalCatalogNotice', () => {
  let host: HTMLDivElement;
  let root: Root;

  const render = async (files: unknown[], folderError: string | null = null) => {
    api.getExternalCatalogStatus.mockResolvedValue(status(files, { folder_error: folderError }));
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ExternalCatalogNotice />
        </ChakraProvider>
      );
    });
  };
  const buttonFor = (name: string) => host.querySelector<HTMLButtonElement>(`button[aria-label$=":${name}"]`)!;

  const buttonByText = (text: string) =>
    [...host.querySelectorAll<HTMLButtonElement>('button')].find((button) => button.textContent === text);

  beforeEach(() => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    Object.values(api).forEach((mock) => mock.mockClear());
    setExternalCatalogSnapshotForTests({
      files: null,
      folderError: null,
      onlineAttemptedAt: null,
      onlineCheckedAt: null,
      onlineError: null,
    });
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
  });

  it('lists every file with its status, and load errors under the file', async () => {
    await render([
      file('gemini.json', {
        local_revision: 1,
        online_revision: 3,
        status: 'update_available',
        update_available: true,
        update_revision: 3,
        update_source: 'bundled',
      }),
      file('odd.json', { errors: [{ location: 'index.json', message: 'bad entry' }] }),
      file('future.json', { kind: 'online', required_version: '9.0.0', status: 'needs_newer_invoke' }),
      file('my.json', { errors: [{ location: 'models[0]', message: 'broken' }], kind: 'user', status: 'own' }),
    ]);

    await vi.waitFor(() => expect(host.textContent).toContain('models[0]: broken'));
    expect(host.textContent).toContain('models.externalCatalog.revisionChange');
    expect(host.textContent).toContain('models.externalCatalog.requiresVersion');
    expect(host.textContent).toContain('models.externalCatalog.status.own');
    expect(host.textContent).toContain('models.externalCatalog.source.bundled');
    expect(host.textContent).toContain('index.json: bad entry');
    expect(buttonFor('future.json')).toBeNull();
  });

  it('shows an arrow only for the revision an action would install', async () => {
    await render([file('ahead.json', { local_revision: 5, online_revision: 3 })]);

    await vi.waitFor(() => expect(host.textContent).toContain('ahead.json'));
    expect(host.textContent).toContain('models.externalCatalog.revision');
    expect(host.textContent).not.toContain('models.externalCatalog.revisionChange');
  });

  it('checks online, then updates every file with an update and reloads what that changes', async () => {
    const outdated = file('gemini.json', { status: 'update_available', update_available: true });

    api.checkExternalCatalog.mockResolvedValue(status([outdated], { online_checked_at: '2026-12-10T10:00:00Z' }));
    api.updateExternalCatalog.mockResolvedValue({
      results: [{ message: '', name: 'gemini.json', outcome: 'updated' }],
      status: status([file('gemini.json', { local_revision: 3 })]),
    });
    await render([file('gemini.json')]);
    expect(buttonByText('models.externalCatalog.updateAll')).toBeUndefined();

    await act(() => buttonByText('models.externalCatalog.check')!.click());
    await vi.waitFor(() => expect(buttonByText('models.externalCatalog.updateAll')).toBeDefined());
    expect(host.textContent).toContain('models.externalCatalog.checkedAt');

    await act(() => buttonByText('models.externalCatalog.updateAll')!.click());
    await vi.waitFor(() => {
      expect(api.updateExternalCatalog).toHaveBeenCalledWith(
        { files: null, overwrite_modified: [] },
        expect.anything()
      );
      expect(api.getExternalProviderConfigs).toHaveBeenCalled();
      expect(api.listModels).toHaveBeenCalled();
      expect(api.getStarterModels).toHaveBeenCalled();
      expect(buttonByText('models.externalCatalog.updateAll')).toBeUndefined();
    });
  });

  it('overwrites an edited file only after confirmation, and restores a deleted one at once', async () => {
    const edited = file('gemini.json', { kind: 'official_modified', status: 'modified_update_available' });
    const removed = file('atlascloud.json', { kind: 'official_removed', status: 'removed' });

    api.updateExternalCatalog.mockResolvedValue({
      results: [{ message: '', name: 'gemini.json', outcome: 'updated' }],
      status: status([removed, file('gemini.json')]),
    });
    api.restoreExternalCatalogFile.mockResolvedValue(status([file('atlascloud.json'), edited]));
    await render([removed, edited]);
    await vi.waitFor(() => expect(buttonFor('atlascloud.json')).not.toBeNull());

    await act(() => buttonFor('atlascloud.json').click());
    await vi.waitFor(() =>
      expect(api.restoreExternalCatalogFile).toHaveBeenCalledWith('atlascloud.json', expect.anything())
    );
    await vi.waitFor(() => expect(buttonFor('gemini.json')?.disabled).toBe(false));

    await act(() => buttonFor('gemini.json').click());
    expect(api.updateExternalCatalog).not.toHaveBeenCalled();

    const confirmButton = () =>
      [...document.querySelectorAll<HTMLButtonElement>('button')].find(
        (button) =>
          button.textContent === 'models.externalCatalog.actions.overwrite' && button.closest('[role$="dialog"]')
      );

    await vi.waitFor(() => expect(confirmButton()).toBeDefined());
    await act(() => confirmButton()!.click());
    await vi.waitFor(() =>
      expect(api.updateExternalCatalog).toHaveBeenCalledWith(
        { files: ['gemini.json'], overwrite_modified: ['gemini.json'] },
        expect.anything()
      )
    );
  });

  it('reports a note after a successful check as a note, and a newer failed attempt as a failure', async () => {
    const snapshot = { files: [file('gemini.json')] as never, folderError: null, onlineError: 'refused alpha.json' };

    await render([file('gemini.json')]);
    await act(() => {
      setExternalCatalogSnapshotForTests({
        ...snapshot,
        onlineAttemptedAt: '2026-12-10T10:00:00Z',
        onlineCheckedAt: '2026-12-10T10:00:00Z',
      });
    });
    expect(host.textContent).toContain('models.externalCatalog.checkedAt');
    expect(host.textContent).toContain('models.externalCatalog.onlineNote');
    expect(host.textContent).toContain('refused alpha.json');
    expect(host.textContent).not.toContain('models.externalCatalog.checkFailedAt');

    await act(() => {
      setExternalCatalogSnapshotForTests({
        ...snapshot,
        onlineAttemptedAt: '2026-12-10T11:00:00Z',
        onlineCheckedAt: '2026-12-10T10:00:00Z',
      });
    });
    expect(host.textContent).toContain('models.externalCatalog.checkFailedAt');
    expect(host.textContent).toContain('models.externalCatalog.onlineError');
  });

  it('says so when the folder cannot be used', async () => {
    await render([file('gemini.json')], 'permission denied');

    await vi.waitFor(() => expect(host.querySelector('[role="alert"]')?.textContent).toContain('permission denied'));
  });
});
