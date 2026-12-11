import type * as ModelsApi from '@features/models/data/api';

import { ChakraProvider } from '@chakra-ui/react';
import { setExternalCatalogSnapshotForTests } from '@features/models/data/externalCatalogStore';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ExternalCatalogNotice } from './ExternalCatalogNotice';

const api = vi.hoisted(() => ({
  getExternalCatalogStatus: vi.fn(),
  getExternalProviderConfigs: vi.fn(() => Promise.resolve([])),
  getStarterModels: vi.fn(() => Promise.resolve({ starter_bundles: {}, starter_models: [] })),
  listMissingModels: vi.fn(() => Promise.resolve([])),
  listModels: vi.fn(() => Promise.resolve([])),
  restoreExternalCatalogFile: vi.fn(),
}));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  ...api,
}));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: { file?: string }) => (values?.file ? `${key}:${values.file}` : key),
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const file = (name: string, overrides: Record<string, unknown> = {}) => ({
  errors: [],
  kind: 'official',
  name,
  update_available: false,
  ...overrides,
});

describe('ExternalCatalogNotice', () => {
  let host: HTMLDivElement;
  let root: Root;

  const render = async (files: unknown[], folderError: string | null = null) => {
    api.getExternalCatalogStatus.mockResolvedValue({ files, folder_error: folderError });
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ExternalCatalogNotice />
        </ChakraProvider>
      );
    });
  };
  const buttonFor = (name: string) =>
    host.querySelector<HTMLButtonElement>(`button[aria-label="models.externalCatalog.actionFor:${name}"]`)!;

  beforeEach(() => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    Object.values(api).forEach((mock) => mock.mockClear());
    setExternalCatalogSnapshotForTests({ files: null, folderError: null });
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
  });

  it('stays out of the way while every file is fine, and lists load errors by file', async () => {
    await render([file('gemini.json')]);
    expect(host.textContent).toBe('');

    await act(() => {
      setExternalCatalogSnapshotForTests({
        folderError: null,
        files: [file('my.json', { errors: [{ location: 'models[0]', message: 'broken' }], kind: 'user' })] as never,
      });
    });
    expect(host.textContent).toContain('my.json');
    expect(host.textContent).toContain('models[0]: broken');
  });

  it('restores a deleted file at once, and overwrites an edited one only after confirmation', async () => {
    const edited = file('gemini.json', { kind: 'official_modified', update_available: true });

    api.restoreExternalCatalogFile.mockResolvedValue({ files: [file('atlascloud.json'), edited] });
    await render([file('atlascloud.json', { kind: 'official_removed' }), edited]);
    await vi.waitFor(() => expect(buttonFor('atlascloud.json')).not.toBeNull());

    await act(() => buttonFor('atlascloud.json').click());
    await vi.waitFor(() => expect(buttonFor('gemini.json')?.disabled).toBe(false));
    expect(api.restoreExternalCatalogFile).toHaveBeenCalledWith('atlascloud.json', expect.anything());

    api.restoreExternalCatalogFile.mockClear();
    await act(() => buttonFor('gemini.json').click());
    expect(api.restoreExternalCatalogFile).not.toHaveBeenCalled();

    const confirmButton = () =>
      [...document.querySelectorAll<HTMLButtonElement>('button')].find(
        (button) => button.textContent === 'models.externalCatalog.overwrite' && button.closest('[role$="dialog"]')
      );

    await vi.waitFor(() => expect(confirmButton()).toBeDefined());
    const confirm = confirmButton()!;
    await act(() => confirm.click());

    // The restore reloads what it can change.
    await vi.waitFor(() => {
      expect(api.restoreExternalCatalogFile).toHaveBeenCalledWith('gemini.json', expect.anything());
      expect(api.getExternalProviderConfigs).toHaveBeenCalled();
      expect(api.listModels).toHaveBeenCalled();
      expect(api.getStarterModels).toHaveBeenCalled();
    });
  });

  it('says so when the folder cannot be used', async () => {
    await render([file('gemini.json')], 'permission denied');

    await vi.waitFor(() => expect(host.querySelector('[role="alert"]')?.textContent).toContain('permission denied'));
  });
});
