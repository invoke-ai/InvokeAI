import type { FoundModel } from '@features/models/core/types';
import type { ReactNode } from 'react';

import { ChakraProvider } from '@chakra-ui/react';
import { getHuggingFaceModels, scanFolderForModels } from '@features/models/data/api';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { type ModelsUiAdapter, ModelsUiProvider, NO_DEFAULTS_RULES } from '@features/models/ui/ModelsUiContext';
import { getModelsUiSnapshotForTests, setAddModelsQuery, updateModelsUi } from '@features/models/ui/uiStore';
import { createExternalStore } from '@platform/state/externalStore';
import { ApiError } from '@platform/transport/http';
import { system } from '@theme/system';
import { act, StrictMode, useMemo } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { AddModelsView } from './AddModelsView';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: { reason?: string }) =>
      key === 'models.scanFailedDescription' ? `${key}: ${values?.reason ?? ''}` : key,
  }),
}));

vi.mock('@features/models/data/startersStore', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureStartersLoaded: vi.fn(),
}));
vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getHuggingFaceModels: vi.fn(),
  getModelsDir: vi.fn(),
  listMissingModels: vi.fn(),
  listModels: vi.fn(),
  listModelInstalls: () => Promise.resolve([]),
  scanFolderForModels: vi.fn(),
}));

const installActions = vi.hoisted(() => ({ install: vi.fn(), installMany: vi.fn() }));

vi.mock('./useInstallActions', () => ({
  useInstallActions: () => ({ ...installActions, pendingSources: new Set() }),
}));

const notify = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }));

vi.mock('@features/models/ui/useModelsNotify', () => ({ useNotify: () => notify }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const accountPreferences = createExternalStore({ installInPlace: true });
const setInstallInPlace = (installInPlace: boolean) => accountPreferences.setSnapshot({ installInPlace });

const WithAccountPreferences = ({ children }: { children: ReactNode }) => {
  const { installInPlace } = accountPreferences.useSnapshot();
  const adapter = useMemo<ModelsUiAdapter>(
    () => ({
      canManageModels: true,
      enableModelDescriptions: true,
      installInPlace,
      isProjectActive: () => true,
      managerProjectId: null,
      defaultsRules: NO_DEFAULTS_RULES,
      setInstallInPlace,
    }),
    [installInPlace]
  );

  return <ModelsUiProvider adapter={adapter}>{children}</ModelsUiProvider>;
};

const resetSessionAndPreferences = () => {
  setAddModelsQuery('');
  setInstallInPlace(true);
};

describe('AddModelsView search box', () => {
  let host: HTMLDivElement;
  let root: Root;

  const searchBox = () => document.querySelector<HTMLInputElement>('input[aria-label="models.searchOrAdd"]');

  const mount = async () => {
    root = createRoot(host);

    await act(async () => {
      root.render(
        <StrictMode>
          <ChakraProvider value={system}>
            <WithAccountPreferences>
              <AddModelsView />
            </WithAccountPreferences>
          </ChakraProvider>
        </StrictMode>
      );
      // Chakra's observer-driven commits land a task after the render that armed them; awaiting inside this scope keeps
      // them in it.
      await new Promise<void>((resolve) => {
        setTimeout(resolve, 0);
      });
    });
  };

  const unmount = async () => {
    await act(() => root.unmount());
  };

  beforeEach(() => {
    host = document.createElement('div');
    host.style.cssText = 'height:600px;width:950px';
    document.body.append(host);

    resetSessionAndPreferences();
  });

  afterEach(() => {
    host.remove();
    resetSessionAndPreferences();
  });

  it('keeps the typed text and the Install in place choice when the view is reopened', async () => {
    await mount();
    const outside = '/home/user/downloads/outside.safetensors';
    const inplaceInput = () =>
      [...document.querySelectorAll('label')]
        .find((label) => label.textContent === 'models.installInPlace')
        ?.querySelector('input');

    await act(() => userEvent.fill(searchBox()!, outside));
    expect(inplaceInput()?.checked).toBe(true);
    await act(() => userEvent.click(inplaceInput()!.closest('label')!));
    expect(inplaceInput()?.checked).toBe(false);

    await unmount();
    await mount();

    expect(searchBox()?.value).toBe(outside);
    expect(inplaceInput()?.checked).toBe(false);

    await unmount();
  });

  it('sends FP8 storage with a pulled file only while it is ticked', async () => {
    installActions.install.mockReset();
    await mount();

    const source = '/models/qwen_image.safetensors';
    const pull = () => [...document.querySelectorAll('button')].find((button) => button.textContent === 'models.pull');

    await act(() => userEvent.fill(searchBox()!, source));
    await act(() => userEvent.click(pull()!));

    expect(installActions.install).toHaveBeenLastCalledWith(
      expect.objectContaining({ config: undefined, inplace: true, source })
    );

    const fp8Storage = [...document.querySelectorAll('label')].find(
      (label) => label.textContent === 'models.installFp8Storage'
    );
    await act(() => userEvent.click(fp8Storage!));
    await act(() => userEvent.click(pull()!));

    expect(installActions.install).toHaveBeenLastCalledWith(
      expect.objectContaining({ config: { default_settings: { fp8_storage: true } }, inplace: true, source })
    );

    await unmount();
  });
});

describe('AddModelsView models folder scan', () => {
  let host: HTMLDivElement;
  let root: Root;

  const mount = async () => {
    root = createRoot(host);

    await act(async () => {
      root.render(
        <ChakraProvider value={system}>
          <WithAccountPreferences>
            <AddModelsView />
          </WithAccountPreferences>
        </ChakraProvider>
      );
      await new Promise<void>((resolve) => {
        setTimeout(resolve, 0);
      });
    });
  };
  const buttonNamed = (label: string) =>
    [...document.querySelectorAll('button')].find((button) => button.textContent === label) ?? null;
  const scanModelsFolder = async () => {
    await act(() => userEvent.click(buttonNamed('models.importPanel.heading')!));
    const item = () => document.querySelector<HTMLElement>('[role="menuitem"][data-value="models-folder"]');
    await expect.poll(item).not.toBeNull();
    await act(() => userEvent.click(item()!));
  };

  const holdScan = () => {
    let settle!: (results: FoundModel[]) => void;
    let signal!: AbortSignal;

    vi.mocked(scanFolderForModels).mockImplementationOnce(
      (_path, requestSignal) =>
        new Promise<FoundModel[]>((resolve, reject) => {
          settle = resolve;
          signal = requestSignal!;
          signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        })
    );

    return { settle: (results: FoundModel[]) => settle(results), signal: () => signal };
  };

  beforeEach(() => {
    host = document.createElement('div');
    host.style.cssText = 'height:600px;width:950px';
    document.body.append(host);
    vi.mocked(scanFolderForModels).mockReset();
    notify.error.mockClear();
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    updateModelsUi({ hfLookup: null, scan: null });
    setModelsSnapshotForTests({ models: [], modelsDir: null, status: 'loaded' });
    resetSessionAndPreferences();
  });

  it('always installs from inside the models folder in place, showing the option on and disabled', async () => {
    const modelsDir = '/opt/invokeai/models';
    setModelsSnapshotForTests({ models: [], modelsDir, status: 'loaded' });
    installActions.install.mockReset();
    installActions.installMany.mockReset();
    await mount();

    const searchBox = document.querySelector<HTMLInputElement>('input[aria-label="models.searchOrAdd"]')!;
    const inplaceLabel = () =>
      [...document.querySelectorAll('label')].find((label) => label.textContent === 'models.installInPlace')!;
    const inplaceInput = () => inplaceLabel().querySelector('input')!;

    const outside = '/home/user/downloads/outside.safetensors';
    await act(() => userEvent.fill(searchBox, outside));
    await act(() => userEvent.click(inplaceLabel()));
    expect(inplaceInput().checked).toBe(false);
    await act(() => userEvent.click(buttonNamed('models.pull')!));
    expect(installActions.install).toHaveBeenLastCalledWith(
      expect.objectContaining({ inplace: false, source: outside })
    );

    const inside = `${modelsDir}/loras/inside.safetensors`;
    await act(() => userEvent.fill(searchBox, inside));
    expect(inplaceInput().checked).toBe(true);
    expect(inplaceInput().disabled).toBe(true);
    expect(document.getElementById(inplaceInput().getAttribute('aria-describedby')!)?.textContent).toBe(
      'models.installInPlaceLockedTooltip'
    );
    await act(() => userEvent.click(buttonNamed('models.pull')!));
    expect(installActions.install).toHaveBeenLastCalledWith(expect.objectContaining({ inplace: true, source: inside }));

    expect(accountPreferences.getSnapshot().installInPlace).toBe(false);
    await act(() => userEvent.fill(searchBox, outside));
    expect(inplaceInput().checked).toBe(false);
    expect(inplaceInput().disabled).toBe(false);

    await act(() =>
      updateModelsUi({
        scan: {
          path: '/home/user/invokeai/models',
          results: [
            { is_installed: false, path: `${modelsDir}/main/a.safetensors` },
            { is_installed: false, path: `${modelsDir}/main/b.safetensors` },
          ],
        },
      })
    );
    expect(inplaceInput().checked).toBe(true);
    expect(inplaceInput().disabled).toBe(true);
    await act(() =>
      userEvent.click(
        host.querySelector<HTMLInputElement>('input[aria-label="models.importPanel.selectVisible"]')!.closest('label')!
      )
    );
    await act(() => userEvent.click(buttonNamed('models.importPanel.selected')!));

    const [requests] = installActions.installMany.mock.lastCall as [{ inplace?: boolean }[]];
    expect(requests.map((request) => request.inplace)).toEqual([true, true]);
  });

  it('stops a models folder scan without reporting a failure, and can scan again', async () => {
    setModelsSnapshotForTests({ models: [], modelsDir: '/opt/invokeai/models', status: 'loaded' });
    const scan = holdScan();
    await mount();

    await scanModelsFolder();
    await act(() => userEvent.click(buttonNamed('models.stopScan')!));

    expect(scan.signal().aborted).toBe(true);
    await vi.waitFor(() => expect(buttonNamed('models.scan')).toBeEnabled());
    expect(notify.error).not.toHaveBeenCalled();
    expect(getModelsUiSnapshotForTests().scan).toBeNull();
  });

  it('reports a failed scan with the server’s reason, not its raw response, and leaves the action ready to retry', async () => {
    setModelsSnapshotForTests({ models: [], modelsDir: '/opt/invokeai/models', status: 'loaded' });
    vi.mocked(scanFolderForModels).mockRejectedValueOnce(
      new ApiError(JSON.stringify({ detail: "Permission denied: '/opt/invokeai/models'" }), 500)
    );
    await mount();

    await scanModelsFolder();

    expect(notify.error).toHaveBeenCalledWith(
      'models.scanFailed',
      "models.scanFailedDescription: Permission denied: '/opt/invokeai/models'"
    );
    await vi.waitFor(() => expect(buttonNamed('models.scan')).toBeEnabled());
  });

  it('discards a superseded lookup before it can install or replace the new query', async () => {
    installActions.install.mockReset();
    let complete!: (result: { is_diffusers: boolean; urls: string[] }) => void;
    vi.mocked(getHuggingFaceModels).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          complete = resolve;
        })
    );
    await mount();
    const field = host.querySelector<HTMLInputElement>('input[aria-label="models.searchOrAdd"]')!;
    await act(() => userEvent.fill(field, 'owner/repo'));
    await act(() => userEvent.click(buttonNamed('models.pull')!));
    await act(() => userEvent.fill(field, 'other model'));
    await act(() => complete({ is_diffusers: false, urls: ['https://example.test/model.gguf'] }));
    expect(installActions.install).not.toHaveBeenCalled();
    expect(getModelsUiSnapshotForTests()).toMatchObject({ addModelsQuery: 'other model', hfLookup: null });
  });

  it('queues only checked repo files and shows their total, then clears the source on Back', async () => {
    installActions.installMany.mockReset();
    const urls = ['https://example.test/a.gguf', 'https://example.test/b.gguf'];
    vi.mocked(getHuggingFaceModels).mockResolvedValueOnce({
      is_diffusers: false,
      urls,
      sizes: { [urls[0]!]: 2e9, [urls[1]!]: 3e9 },
    });
    await mount();
    const field = host.querySelector<HTMLInputElement>('input[aria-label="models.searchOrAdd"]')!;
    await act(() => userEvent.fill(field, 'owner/repo'));
    await act(() => userEvent.click(buttonNamed('models.pull')!));
    const files = () => host.querySelectorAll<HTMLButtonElement>('[data-list-primary]');
    await expect.poll(() => files().length).toBe(2);
    await act(() => userEvent.click(files()[1]!));
    const pull = [...host.querySelectorAll('button')].find((item) =>
      item.textContent?.includes('models.importPanel.pull')
    )!;
    expect(pull.textContent).toMatch(/3.0.*GB/);
    await act(() => userEvent.click(pull));
    expect(installActions.installMany).toHaveBeenCalledExactlyOnceWith([expect.objectContaining({ source: urls[1] })]);
    await act(() => userEvent.click(buttonNamed('models.importPanel.back')!));
    expect(field).toHaveFocus();
    expect(getModelsUiSnapshotForTests()).toMatchObject({ addModelsQuery: '', hfLookup: null });
  });
});
