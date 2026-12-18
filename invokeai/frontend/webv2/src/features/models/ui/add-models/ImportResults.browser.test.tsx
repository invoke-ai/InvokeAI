import type { ModelConfig, ModelInstallJob } from '@features/models/core/types';

import { ChakraProvider } from '@chakra-ui/react';
import { addInstallJob, replaceInstallJob } from '@features/models/data/installsStore';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { getModelsUiSnapshotForTests, updateModelsUi } from '@features/models/ui/uiStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { ImportResults } from './ImportResults';

vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const SCANNED_PATH = '/home/user/downloads/juggernaut.safetensors';

const queuedJob: ModelInstallJob = {
  id: 1,
  source: { inplace: true, path: SCANNED_PATH, type: 'local' },
  status: 'waiting',
};

const installedModel = {
  base: 'sdxl',
  file_size: 1024,
  format: 'checkpoint',
  hash: 'hash',
  key: 'installed-key',
  name: 'Juggernaut',
  path: SCANNED_PATH,
  source: SCANNED_PATH,
  source_type: 'path',
  type: 'main',
} as ModelConfig;

const noop = () => undefined;
const NO_PENDING: ReadonlySet<string> = new Set<string>();
const SCAN = { path: '/home/user/downloads', results: [{ is_installed: false, path: SCANNED_PATH }] };
// What a scan on Windows reports: OS-native separators.
const WINDOWS_SCAN = {
  path: 'C:\\Users\\me\\loras',
  results: [{ is_installed: false, path: 'C:\\Users\\me\\loras\\x.safetensors' }],
};

const Harness = () => (
  <ChakraProvider value={system}>
    <ImportResults busy={false} options={null} pendingSources={NO_PENDING} results={SCAN} onInstall={noop} />
  </ChakraProvider>
);

describe('ImportResults install badge lifecycle', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(async () => {
    accountLifecycle.activate('scan-results-test-a', ':user:scan-results-test-a');
    setModelsSnapshotForTests({ models: [], status: 'loaded' });
    host = document.createElement('div');
    host.style.cssText = 'display:flex;flex-direction:column;height:600px;width:1000px';
    document.body.append(host);
    root = createRoot(host);

    await act(() => {
      root.render(<Harness />);
    });
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  });

  it('walks Install -> Installing -> Installed as the job progresses', async () => {
    expect(host.querySelector('[data-list-row] input[type=checkbox]')).toBeEnabled();
    expect(host.textContent).not.toContain('models.installing');

    await act(async () => {
      addInstallJob(queuedJob);
      await Promise.resolve();
    });

    expect(host.textContent).toContain('models.installing');
    expect(host.querySelector('[data-list-row] input[type=checkbox]')).toBeNull();

    await act(async () => {
      replaceInstallJob({ ...queuedJob, status: 'completed' });
      setModelsSnapshotForTests({ models: [installedModel], status: 'loaded' });
      await Promise.resolve();
    });

    expect(host.textContent).not.toContain('models.installing');
    expect(host.textContent).toContain('models.installed');

    updateModelsUi({ activeModelKey: null, activeTab: 'add' });
    const viewModel = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.viewModel');
    expect(viewModel).toBeDefined();
    await act(() => viewModel!.click());
    expect(getModelsUiSnapshotForTests()).toMatchObject({ activeModelKey: 'installed-key', activeTab: 'details' });
  });
});

describe('ImportResults on Windows paths', () => {
  let host: HTMLDivElement;
  let root: Root;

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  });

  it('marks a backslash row installed once the library holds it under forward slashes, with no rescan', async () => {
    accountLifecycle.activate('scan-results-windows', ':user:scan-results-windows');
    setModelsSnapshotForTests({ models: [], status: 'loaded' });
    host = document.createElement('div');
    host.style.cssText = 'display:flex;flex-direction:column;height:600px;width:1000px';
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ImportResults
            busy={false}
            options={null}
            pendingSources={NO_PENDING}
            results={WINDOWS_SCAN}
            onInstall={noop}
          />
        </ChakraProvider>
      );
    });
    expect(host.textContent).not.toContain('models.installed');

    await act(async () => {
      setModelsSnapshotForTests({
        models: [
          {
            ...installedModel,
            key: 'windows-lora',
            path: 'C:/Users/me/loras/x.safetensors',
            source: 'C:/Users/me/loras/x.safetensors',
          },
        ],
        status: 'loaded',
      });
      await Promise.resolve();
    });

    expect(host.textContent).toContain('models.installed');
    expect([...host.querySelectorAll('button')].some((button) => button.textContent === 'models.viewModel')).toBe(true);
  });
});

describe('ImportResults row context menu', () => {
  let host: HTMLDivElement;
  let root: Root;
  const onInstall = vi.fn<(paths: string[]) => void>();

  const menuItem = (value: string) => document.querySelector<HTMLElement>(`[role="menuitem"][data-value="${value}"]`);
  const openRowMenu = async (value: string) => {
    await act(() => userEvent.click(host.querySelector<HTMLElement>('[data-list-primary]')!, { button: 'right' }));
    await expect.poll(() => menuItem(value)).not.toBeNull();
  };

  beforeEach(async () => {
    accountLifecycle.activate('scan-results-test-b', ':user:scan-results-test-b');
    setModelsSnapshotForTests({ models: [], status: 'loaded' });
    updateModelsUi({ activeModelKey: null, activeTab: 'add', queueExpanded: false });
    onInstall.mockClear();
    host = document.createElement('div');
    host.style.cssText = 'display:flex;flex-direction:column;height:600px;width:1000px';
    document.body.append(host);
    root = createRoot(host);

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ImportResults busy={false} options={null} pendingSources={NO_PENDING} results={SCAN} onInstall={onInstall} />
        </ChakraProvider>
      );
    });
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  });

  it('selects a file with the keyboard and queues it through the selection action', async () => {
    const file = host.querySelector<HTMLElement>('[data-list-primary]')!;
    file.focus();
    await act(() => userEvent.keyboard('{Enter}'));
    const submit = [...host.querySelectorAll('button')].find(
      (button) => button.textContent === 'models.importPanel.selected'
    )!;
    await act(() => userEvent.click(submit));
    expect(onInstall).toHaveBeenCalledExactlyOnceWith([SCANNED_PATH]);
  });

  it('installs the row from its context menu', async () => {
    await openRowMenu('install');

    await act(() => userEvent.click(menuItem('install')!));

    expect(onInstall).toHaveBeenCalledExactlyOnceWith([SCANNED_PATH]);
  });

  it('follows an install that starts while the menu is open to the queue', async () => {
    await openRowMenu('install');

    await act(async () => {
      addInstallJob(queuedJob);
      await Promise.resolve();
    });

    await expect.poll(() => menuItem('view-queue')).not.toBeNull();
    expect(menuItem('install')).toBeNull();
    await act(() => userEvent.click(menuItem('view-queue')!));

    expect(getModelsUiSnapshotForTests().queueExpanded).toBe(true);
    expect(onInstall).not.toHaveBeenCalled();
  });

  it('opens the model an installed row became', async () => {
    await act(async () => {
      setModelsSnapshotForTests({ models: [installedModel], status: 'loaded' });
      await Promise.resolve();
    });
    await openRowMenu('view-model');

    await act(() => userEvent.click(menuItem('view-model')!));

    expect(getModelsUiSnapshotForTests()).toMatchObject({ activeModelKey: 'installed-key', activeTab: 'details' });
  });
});
