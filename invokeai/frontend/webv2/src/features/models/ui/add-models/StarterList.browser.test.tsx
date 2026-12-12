/* oxlint-disable react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-object-as-prop -- Test fixtures deliberately vary for each render. */
import type { StarterModel, StarterBuild, StarterRow } from '@features/models/core/types';

import { ChakraProvider } from '@chakra-ui/react';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { invalidateStarterPlan, refreshStarters } from '@features/models/data/startersStore';
import { getModelsUiSnapshotForTests } from '@features/models/ui/uiStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { StarterCatalog } from './StarterCatalog';

const api = vi.hoisted(() => ({
  getStarterModels: vi.fn(),
  getFp8StorageSupport: vi.fn(() =>
    Promise.resolve([{ base: 'sdxl', type: 'main', format: 'checkpoint', supported: true }])
  ),
  installModel: vi.fn((request: { source: string }) =>
    Promise.resolve({ source: request.source, id: 42, status: 'waiting' })
  ),
}));
vi.mock('@features/models/data/api', async (importOriginal) => ({ ...(await importOriginal<object>()), ...api }));
vi.mock('@features/models/ui/useModelsNotify', () => ({ useNotify: () => ({ success: vi.fn(), error: vi.fn() }) }));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const SOURCE = 'https://example.com/model.safetensors';
const PAGE = 'https://example.com/model';
const noop = () => undefined;

const contextMenuEvent = () =>
  new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 100, clientY: 100 });

describe('starter model builds', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    api.installModel.mockClear();
    accountLifecycle.activate('starter-list-test', ':user:starter-list-test');
    setModelsSnapshotForTests({ models: [], status: 'loaded' });
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    setModelsSnapshotForTests({ models: [], status: 'idle' });
    accountLifecycle.invalidate();
  });

  const render = async (source_urls: string[], overrides: Partial<StarterBuild> = {}) => {
    const model: StarterModel = {
      base: 'sdxl',
      description: 'Example model',
      is_installed: false,
      name: 'Example',
      source: SOURCE,
      source_urls,
      type: 'main',
    };
    const build: StarterBuild = {
      source: SOURCE,
      label: 'int8',
      meaning: 'Eight-bit',
      fit: 'fits',
      estimated: true,
      reason: null,
      gated: false,
      download_bytes: 6e9,
      memory_bytes: 6e9,
      files: [{ source: SOURCE, role: 'Model', size_bytes: 6e9, installed_key: null }],
      ...overrides,
    };
    const q8 = { ...model, source: 'q8', name: 'Example Q8' };
    const alternative = {
      ...build,
      source: 'q8',
      label: 'GGUF Q8',
      download_bytes: 4e9,
      files: [
        { source: 'q8', role: 'Model', size_bytes: 4e9, installed_key: null },
        { source: 'existing-vae', role: 'VAE', size_bytes: 3e8, installed_key: 'shared-key' },
      ],
    };
    const blocked = { ...model, source: 'blocked', name: 'Example NVFP4' };
    const row: StarterRow = {
      name: model.name,
      scope: 'models',
      summary: 'Example',
      task: 'Image',
      license: null,
      builds: [
        build,
        alternative,
        {
          ...build,
          label: 'NVFP4',
          source: 'blocked',
          files: [{ source: 'blocked', role: 'Model', size_bytes: 6e9, installed_key: null }],
          fit: 'blocked',
          reason: 'CUDA only',
        },
      ],
    };
    const other = { ...model, base: 'z-image', source: 'z-image', name: 'Other', source_urls: [] };
    const rows = [row, { ...row, name: other.name, builds: [{ ...build, source: other.source }] }];
    api.getStarterModels.mockResolvedValueOnce({
      starter_models: [model, q8, blocked, other],
      starter_bundles: {},
      catalog: { rows, devices: [], free_bytes: 1e12, ram_bytes: null, offer: null },
    });
    await refreshStarters();
    return act(() =>
      root.render(
        <ChakraProvider value={system}>
          <StarterCatalog query="" onClearQuery={noop} />
        </ChakraProvider>
      )
    );
  };

  const expand = () => act(() => userEvent.click(host.querySelector<HTMLButtonElement>('[data-list-primary]')!));

  it('routes a missing file to the registered record instead of queuing a duplicate', async () => {
    await render([], {
      files: [
        { source: SOURCE, role: 'Model', size_bytes: 6e9, installed_key: 'main' },
        { source: 'vae', role: 'VAE', size_bytes: 3e8, installed_key: null, missing_key: 'lost-vae' },
      ],
    });
    await expand();
    const row = host.querySelector('[role=listitem]')!;
    const recovery = [...row.querySelectorAll('button')].filter(
      (button) => button.textContent === 'models.missingFile'
    );
    expect(recovery).toHaveLength(2);
    expect(row.textContent).not.toContain('models.starter.repair');
    expect(row.textContent).not.toContain('models.installed');
    await act(() => userEvent.click(recovery[1]!));
    expect(getModelsUiSnapshotForTests().activeModelKey).toBe('lost-vae');
    expect(api.installModel).not.toHaveBeenCalled();
  });

  it('disables stale submissions while a completed job is awaiting its inventory refresh', async () => {
    await render([]);
    await expand();
    const actions = [...host.querySelector('[role=listitem]')!.querySelectorAll('button')].filter((button) =>
      button.textContent.includes('models.install')
    );
    expect(actions).toHaveLength(2);
    await act(() => {
      invalidateStarterPlan();
      actions[0]!.click();
    });
    expect(actions.every((button) => button.disabled)).toBe(true);
    expect(api.installModel).not.toHaveBeenCalled();
  });

  it('offers FP8 for a resolved checkpoint without adding a format to the install metadata', async () => {
    await render([], { storage_format: 'checkpoint' });
    await expand();
    const button = (key: string) => [...host.querySelectorAll('button')].find((item) => item.textContent === key);
    await expect.poll(() => button('models.catalog.options')).toBeDefined();
    await act(() => userEvent.click(button('models.catalog.options')!));
    const checkbox = host.querySelector<HTMLInputElement>('input[type=checkbox]')!;
    await act(() => userEvent.click(checkbox.closest('label')!));
    await act(() => userEvent.click(host.querySelector<HTMLButtonElement>('[data-actions] button')!));
    expect(api.installModel).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        source: SOURCE,
        config: {
          base: 'sdxl',
          name: 'Example',
          type: 'main',
          description: 'Example model',
          default_settings: { fp8_storage: true },
        },
      }),
      expect.anything()
    );
  });

  it('clears the active family with Home and Enter and restores focus to the filter', async () => {
    await render([]);
    const family = host.querySelector<HTMLButtonElement>('button[aria-label="models.catalog.family"]')!;
    await userEvent.click(family);
    const zImage = () => document.querySelector<HTMLElement>('[role=menuitemradio][data-value="z-image"]');
    await expect.poll(zImage).not.toBeNull();
    await userEvent.click(zImage()!);
    await expect.poll(() => host.querySelectorAll('[data-list-row]').length).toBe(1);
    await expect.poll(() => document.activeElement).toBe(family);
    await userEvent.keyboard('{Enter}');
    await expect.poll(() => document.activeElement?.getAttribute('role')).toBe('menu');
    await userEvent.keyboard('{Home}{Enter}');
    await expect.poll(() => host.querySelectorAll('[data-list-row]').length).toBe(2);
    await expect.poll(() => document.activeElement).toBe(family);
  });

  it('requires explicit review of an unsupported build before offering an override', async () => {
    await render([]);
    await expand();
    const button = (key: string) => [...host.querySelectorAll('button')].find((item) => item.textContent.includes(key));
    expect(button('models.catalog.installAnyway')).toBeUndefined();
    await act(() => userEvent.click(button('models.catalog.reviewAnyway')!));
    expect(api.installModel).not.toHaveBeenCalled();
    expect(host.querySelector('[role="alert"]')?.textContent).toContain('CUDA only');
    await act(() => userEvent.click(button('models.catalog.installAnyway')!));
    expect(api.installModel).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ source: 'blocked' }),
      expect.anything()
    );
  });

  it('changes both install actions with the radio selection and submits only missing files from that build', async () => {
    await render([PAGE]);
    await expand();
    expect(host.querySelector<HTMLInputElement>('input[value=blocked]')?.disabled).toBe(true);
    expect(host.textContent).toContain('CUDA only');
    await act(() => userEvent.click(host.querySelector<HTMLInputElement>('input[value=q8]')!));
    expect(host.textContent).toContain('models.starter.reuse');
    const actions = [...host.querySelectorAll('button')].filter((button) => button.textContent.includes('4.0 GB'));
    expect(actions).toHaveLength(2);
    for (const action of actions) {
      expect(action.getAttribute('aria-label')).toBe(`${action.textContent} · Example`);
    }
    const described = host
      .querySelector('input[value=q8]')!
      .getAttribute('aria-describedby')!
      .split(' ')
      .map((id) => document.getElementById(id)!.textContent)
      .join(' ');
    expect(described).toMatch(
      /Eight-bit.*models.catalog.download.*4.0 GB.*models.catalog.memory.*6.0 GB.*models.catalog.fits/
    );
    await act(() => userEvent.click(actions[1]!));
    expect(api.installModel).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ source: 'q8', config: expect.objectContaining({ name: 'Example Q8' }) }),
      expect.anything()
    );
    expect(host.textContent).toContain('models.launchpad.openQueue');
  });

  it('keeps native link actions while row right-click still opens the install menu', async () => {
    await render([PAGE]);
    await expand();
    const link = host.querySelector('a')!;
    const linkEvent = contextMenuEvent();
    await act(() => link.dispatchEvent(linkEvent));
    expect(linkEvent.defaultPrevented).toBe(false);
    expect(document.querySelector('[role="menuitem"]')).toBeNull();

    const rowEvent = contextMenuEvent();
    await act(() => host.querySelector('[data-list-row]')!.dispatchEvent(rowEvent));
    expect(rowEvent.defaultPrevented).toBe(true);
    await expect.poll(() => document.querySelector('[role="menuitem"]')?.textContent).toContain('models.install');
  });

  it('keeps native link actions for links in the source menu', async () => {
    await render([PAGE, 'https://example.org/quantized']);
    await expand();
    const trigger = host.querySelector<HTMLButtonElement>('button[aria-label="models.visitModelSource"]')!;
    await userEvent.click(trigger);
    await expect.poll(() => document.querySelectorAll('a[role="menuitem"]').length).toBe(2);
    const linkEvent = contextMenuEvent();
    await act(() => document.querySelector('a[role="menuitem"]')!.dispatchEvent(linkEvent));
    expect(linkEvent.defaultPrevented).toBe(false);
    expect(document.querySelector('[role="menuitem"][data-value="install"]')).toBeNull();
    expect(host.querySelector('[data-list-row]')?.hasAttribute('data-menu-open')).toBe(false);
  });
});
