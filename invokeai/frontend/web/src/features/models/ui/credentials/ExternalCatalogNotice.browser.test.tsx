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
  getModelsDir: vi.fn(() => Promise.resolve('/models')),
  getStarterModels: vi.fn(() => Promise.resolve({ starter_bundles: {}, starter_models: [] })),
  listMissingModels: vi.fn(() => Promise.resolve([])),
  listModelKeysByDateAdded: vi.fn(() => Promise.resolve([])),
  listModels: vi.fn(() => Promise.resolve([])),
  removeExternalCatalogFile: vi.fn(),
  restoreExternalCatalogFile: vi.fn(),
  updateExternalCatalog: vi.fn(),
}));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  ...api,
}));
const notify = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }));

vi.mock('@features/models/ui/useModelsNotify', () => ({ useNotify: () => notify }));
// A translated text shows its key, every value it was given (`key[a=1;b=2]`) and then the file (`:name.json`), so a
// test sees which text was chosen and with which revisions.
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    i18n: { resolvedLanguage: 'en' },
    t: (key: string, values: Record<string, unknown> = {}) => {
      const { file, ...rest } = values;
      const given = Object.entries(rest)
        .map(([name, value]) => `${name}=${String(value)}`)
        .join(';');

      return `${key}${given ? `[${given}]` : ''}${file ? `:${String(file)}` : ''}`;
    },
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
    Object.values(notify).forEach((mock) => mock.mockClear());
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
    const removed = file('atlascloud.json', { kind: 'official_removed', restore_revision: 1, status: 'removed' });

    api.updateExternalCatalog.mockResolvedValue({
      results: [{ message: '', name: 'gemini.json', outcome: 'updated' }],
      status: status([removed, file('gemini.json')]),
    });
    api.restoreExternalCatalogFile.mockResolvedValue({
      results: [{ message: 'revision 1', name: 'atlascloud.json', outcome: 'added', revision: 1 }],
      status: status([file('atlascloud.json'), edited]),
    });
    await render([removed, edited]);
    await vi.waitFor(() => expect(buttonFor('atlascloud.json')).not.toBeNull());

    await act(() => buttonFor('atlascloud.json').click());
    await vi.waitFor(() =>
      expect(api.restoreExternalCatalogFile).toHaveBeenCalledWith('atlascloud.json', false, expect.anything())
    );
    await vi.waitFor(() => expect(buttonFor('gemini.json')?.disabled).toBe(false));
    expect(notify.success).toHaveBeenCalledWith('models.externalCatalog.updateDone[count=1]');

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

  const confirmButton = (label: string) =>
    [...document.querySelectorAll<HTMLButtonElement>('button')].find(
      (button) => button.textContent === label && button.closest('[role$="dialog"]')
    );
  const confirmRestore = async () => {
    await vi.waitFor(() => expect(confirmButton('models.externalCatalog.actions.restore')).toBeDefined());
    await act(() => confirmButton('models.externalCatalog.actions.restore')!.click());
  };
  // What the open dialog tells a screen reader on opening: its accessible description.
  const dialogDescription = () => {
    const id = document.querySelector('[role="alertdialog"]')?.getAttribute('aria-describedby');

    return id ? document.getElementById(id)?.textContent : undefined;
  };
  const restored = (name: string, extra: Record<string, unknown> = {}) => ({
    results: [{ message: 'revision 1', name, outcome: 'added', revision: 1, ...extra }],
    status: status([file(name)]),
  });

  it('calls the restore route for a broken file, so the server decides where the file comes from', async () => {
    const broken = file('alpha.json', {
      errors: [{ location: '', message: 'bad' }],
      local_revision: 2,
      restore_revision: 2,
      status: 'broken',
    });

    api.restoreExternalCatalogFile.mockResolvedValue(restored('alpha.json'));
    await render([broken]);
    await vi.waitFor(() => expect(buttonFor('alpha.json')).not.toBeNull());

    await act(() => buttonFor('alpha.json').click());
    await confirmRestore();

    await vi.waitFor(() =>
      expect(api.restoreExternalCatalogFile).toHaveBeenCalledWith('alpha.json', false, expect.anything())
    );
    expect(api.updateExternalCatalog).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(notify.success).toHaveBeenCalledWith('models.externalCatalog.updateDone[count=1]'));
  });

  it('asks with both revisions before an older one replaces the installed one, allows it only then, and says so', async () => {
    const removed = file('alpha.json', {
      installed_revision: 2,
      kind: 'official_removed',
      restore_revision: 1,
      status: 'removed',
    });

    api.restoreExternalCatalogFile.mockResolvedValue(restored('alpha.json', { replaced_revision: 2 }));
    await render([removed]);
    await vi.waitFor(() => expect(buttonFor('alpha.json')).not.toBeNull());

    await act(() => buttonFor('alpha.json').click());
    await vi.waitFor(() => expect(dialogDescription()).toBeDefined());
    expect(dialogDescription()).toBe('models.externalCatalog.confirm.restoreBodyOlder[installed=2;older=1]:alpha.json');
    expect(api.restoreExternalCatalogFile).not.toHaveBeenCalled();

    await confirmRestore();
    await vi.waitFor(() =>
      expect(api.restoreExternalCatalogFile).toHaveBeenCalledWith('alpha.json', true, expect.anything())
    );
    await vi.waitFor(() =>
      expect(notify.info).toHaveBeenCalledWith('models.externalCatalog.restoredOlder[replaced=2;revision=1]:alpha.json')
    );
    expect(notify.success).not.toHaveBeenCalled();
  });

  it('tells an edited file that its edits are lost, and an unedited one not', async () => {
    await render([
      file('alpha.json', {
        installed_revision: 2,
        kind: 'official_modified',
        restore_revision: 1,
        status: 'needs_newer_invoke',
      }),
    ]);
    await vi.waitFor(() => expect(buttonFor('alpha.json')).not.toBeNull());

    await act(() => buttonFor('alpha.json').click());

    await vi.waitFor(() => expect(dialogDescription()).toBeDefined());
    expect(dialogDescription()).toBe(
      'models.externalCatalog.confirm.restoreBodyOlderEdited[installed=2;older=1]:alpha.json'
    );
  });

  it('offers no Restore for an unedited file whose update needs a newer Invoke', async () => {
    await render([
      file('alpha.json', {
        installed_revision: 2,
        required_version: '9.0.0',
        restore_revision: 1,
        status: 'needs_newer_invoke',
      }),
    ]);
    await vi.waitFor(() => expect(host.textContent).toContain('alpha.json'));

    expect(buttonFor('alpha.json')).toBeNull();
  });

  it('asks after the server refuses a restore that would go back, shows the listing again, and retries with consent', async () => {
    const { ApiError } = await import('@platform/transport/http');
    const refusal = JSON.stringify({
      detail: { available_revision: 1, code: 'older_revision_only', installed_revision: 2, message: 'only 1' },
    });

    // The listing did not know: it offers revision 3, which then turns out unusable.
    const removed = file('alpha.json', {
      installed_revision: 2,
      kind: 'official_removed',
      restore_revision: 3,
      status: 'removed',
    });

    api.restoreExternalCatalogFile
      .mockRejectedValueOnce(new ApiError(refusal, 409))
      .mockResolvedValueOnce(restored('alpha.json', { replaced_revision: 2 }));
    await render([removed]);
    await vi.waitFor(() => expect(buttonFor('alpha.json')).not.toBeNull());
    api.getExternalCatalogStatus.mockClear();

    await act(() => buttonFor('alpha.json').click());

    await vi.waitFor(() => expect(dialogDescription()).toBeDefined());
    expect(dialogDescription()).toBe('models.externalCatalog.confirm.restoreBodyOlder[installed=2;older=1]:alpha.json');
    expect(api.getExternalCatalogStatus).toHaveBeenCalledTimes(1);
    expect(notify.error).not.toHaveBeenCalled();

    await confirmRestore();
    await vi.waitFor(() =>
      expect(api.restoreExternalCatalogFile).toHaveBeenLastCalledWith('alpha.json', true, expect.anything())
    );
  });

  it('keeps the question open when the confirmed restore of an edited file is refused as going back', async () => {
    const { ApiError } = await import('@platform/transport/http');
    const refusal = JSON.stringify({
      detail: { available_revision: 1, code: 'older_revision_only', installed_revision: 2, message: 'only 1' },
    });

    api.restoreExternalCatalogFile.mockRejectedValueOnce(new ApiError(refusal, 409));
    await render([file('alpha.json', { kind: 'official_modified', restore_revision: 3, status: 'modified' })]);
    await vi.waitFor(() => expect(buttonFor('alpha.json')).not.toBeNull());

    await act(() => buttonFor('alpha.json').click());
    await confirmRestore();

    await vi.waitFor(() =>
      expect(dialogDescription()).toBe(
        'models.externalCatalog.confirm.restoreBodyOlderEdited[installed=2;older=1]:alpha.json'
      )
    );
  });

  it('shows the error and the changed listing after a Remove the server refused', async () => {
    const { ApiError } = await import('@platform/transport/http');

    api.removeExternalCatalogFile.mockRejectedValue(new ApiError('{"detail":"another operation is running"}', 409));
    await render([file('gone.json', { status: 'removed_online' })]);
    await vi.waitFor(() => expect(buttonFor('gone.json')).not.toBeNull());
    api.getExternalCatalogStatus.mockResolvedValue(status([file('other.json')]));

    await act(() => buttonFor('gone.json').click());
    await vi.waitFor(() => expect(confirmButton('models.externalCatalog.actions.remove')).toBeDefined());
    await act(() => confirmButton('models.externalCatalog.actions.remove')!.click());

    await vi.waitFor(() =>
      expect(notify.error).toHaveBeenCalledWith(
        'models.externalCatalog.fileActionFailed.remove:gone.json',
        'another operation is running'
      )
    );
    await vi.waitFor(() => expect(host.textContent).toContain('other.json'));
    expect(host.textContent).not.toContain('gone.json');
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
