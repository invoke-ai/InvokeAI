/* oxlint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-function-as-prop */
import type { ModelConfig, ModelInstallJob, StarterModelResponse } from '@features/models/core/types';
import type { ModelsUiAdapter } from '@features/models/ui/ModelsUiContext';

import { ChakraProvider } from '@chakra-ui/react';
import { ModelsUiProvider } from '@features/models/ui/ModelsUiContext';
import { getModelsUiSnapshotForTests, updateModelsUi } from '@features/models/ui/uiStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import {
  createMemoryHistory,
  createRootRoute,
  createRoute,
  createRouter,
  Outlet,
  RouterProvider,
} from '@tanstack/react-router';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { ModelsNotice, ModelsRequiredHint } from './ModelsNotice';

const api = vi.hoisted(() => ({
  getModelsDir: vi.fn(),
  getStarterModels: vi.fn(),
  installModel: vi.fn(),
  listMissingModels: vi.fn(),
  listModelInstalls: vi.fn(),
  listModels: vi.fn(),
}));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ...api,
}));

vi.mock('@features/models/ui/useModelsNotify', () => ({
  useNotify: () => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }),
}));

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const starter = (name: string, base: 'sdxl', source: string) =>
  ({
    base,
    description: name,
    format: 'diffusers',
    is_installed: false,
    name,
    source,
    type: 'main',
  }) as const;

const STARTERS: StarterModelResponse = {
  starter_bundles: {},
  starter_models: [
    starter('SDXL base', 'sdxl', 'sdxl-source'),
    { ...starter('SDXL VAE', 'sdxl', 'sdxl-vae-source'), type: 'vae' },
  ],
  catalog: {
    devices: [{ id: 'cuda:0', name: 'RTX 4070', kind: 'cuda', memory_bytes: 12000000000 }],
    ram_bytes: 32000000000,
    free_bytes: 400000000000,
    offer: { source: 'sdxl-source', evidence: 'Tested on 12 GB NVIDIA', width: 1024, height: 1024, steps: 30 },
    rows: [
      {
        name: 'SDXL base',
        scope: 'models',
        task: 'Image',
        summary: 'Photorealistic',
        license: null,
        builds: [
          {
            source: 'sdxl-source',
            label: 'Full',
            meaning: 'Full precision',
            memory_bytes: 6600000000,
            download_bytes: 6900000000,
            fit: 'fits',
            reason: null,
            estimated: false,
            gated: false,
            files: [
              { source: 'sdxl-source', role: 'Model', size_bytes: 6600000000, installed_key: null },
              { source: 'sdxl-vae-source', role: 'VAE', size_bytes: 300000000, installed_key: null },
            ],
          },
        ],
      },
    ],
  },
};

const ENCODER_ONLY = [{ base: 'any', key: 'encoder', name: 'T5', type: 't5_encoder' }] as unknown as ModelConfig[];
const MAIN_MODEL = [{ base: 'sdxl', key: 'main', name: 'SDXL base', type: 'main' }] as unknown as ModelConfig[];

let host: HTMLDivElement;
let root: Root;

const adapter = (canManageModels: boolean): ModelsUiAdapter => ({
  canManageModels,
  enableModelDescriptions: true,
  installInPlace: true,
  isProjectActive: () => false,
  managerProjectId: null,
  defaultsRules: {
    getSnapshot: () => ({ status: 'loading' }),
    load: () => undefined,
    subscribe: () => () => undefined,
  },
  setInstallInPlace: () => undefined,
});

const render = async (canManageModels: boolean) => {
  const rootRoute = createRootRoute({
    component: () => (
      <ModelsUiProvider adapter={adapter(canManageModels)}>
        <ModelsRequiredHint />
        <ModelsNotice />
        <Outlet />
      </ModelsUiProvider>
    ),
  });
  const router = createRouter({
    history: createMemoryHistory({ initialEntries: ['/'] }),
    routeTree: rootRoute.addChildren([
      createRoute({ getParentRoute: () => rootRoute, path: '/' }),
      createRoute({ getParentRoute: () => rootRoute, path: 'models' }),
    ]),
  });
  await act(async () => {
    root.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <RouterProvider router={router} />
        </I18nextProvider>
      </ChakraProvider>
    );
    await router.load();
  });
  return router;
};

beforeEach(() => {
  accountLifecycle.invalidate();
  accountLifecycle.activate('models-notice-test');
  for (const mock of Object.values(api)) {
    mock.mockReset();
  }
  api.getModelsDir.mockResolvedValue('/models');
  api.listMissingModels.mockResolvedValue([]);
  api.listModels.mockResolvedValue([]);
  api.getStarterModels.mockResolvedValue(STARTERS);
  api.listModelInstalls.mockResolvedValue([]);
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

describe('Home models notice', () => {
  it('tells accounts that cannot manage models who can add them, without asking for the admin-only catalog', async () => {
    await render(false);

    await expect.element(page.getByText(i18n.t('models.launchpad.noModelsAskAdmin'))).toBeVisible();
    await expect.element(page.getByText(i18n.t('models.launchpad.startNeedsModelAskAdmin'))).toBeVisible();
    expect(page.getByRole('button').query()).toBeNull();
    expect(api.getStarterModels).not.toHaveBeenCalled();
    expect(api.listModelInstalls).not.toHaveBeenCalled();
  });

  it('counts only models that can generate: encoders alone still leave Invoke without one', async () => {
    api.listModels.mockResolvedValue(ENCODER_ONLY);
    await render(false);
    await expect.element(page.getByText(i18n.t('models.launchpad.noModelsAskAdmin'))).toBeVisible();

    await act(() => root.unmount());
    root = createRoot(host);
    accountLifecycle.invalidate();
    accountLifecycle.activate('models-notice-test-main');
    api.listModels.mockResolvedValue(MAIN_MODEL);
    await render(false);
    await expect.poll(() => api.listModels.mock.calls.length).toBe(2);
    expect(host.textContent).toBe('');
  });

  it('queues the first-image plan from Home and links to the running installs', async () => {
    api.installModel.mockImplementation((request: { source: string }) =>
      Promise.resolve({ id: request.source.length, source: request.source, status: 'waiting' } as ModelInstallJob)
    );
    const router = await render(true);

    const install = page.getByRole('button', { exact: true, name: /Install.*6.9.*GB/ });
    await expect.element(install).toBeVisible();
    await expect.element(page.getByText(/1024 × 1024.*30 steps/)).toBeVisible();

    await userEvent.click(install);
    await expect
      .poll(() => api.installModel.mock.calls.map(([request]) => request.source))
      .toEqual(['sdxl-vae-source', 'sdxl-source']);
    await expect.element(page.getByText(/Setting up SDXL base/)).toBeVisible();
    await expect.element(page.getByText(i18n.t('models.launchpad.startAfterInstall'))).toBeVisible();
    expect(router.state.location.pathname).toBe('/');

    await userEvent.click(page.getByRole('button', { name: i18n.t('models.launchpad.openQueue') }));
    await expect.poll(() => router.state.location.pathname).toBe('/models');
    expect(getModelsUiSnapshotForTests().queueExpanded).toBe(true);
  });

  it('keeps repair available after a partial install and shows unrelated queue activity', async () => {
    const response = structuredClone(STARTERS);
    const build = response.catalog!.rows[0]!.builds[0]!;
    build.files[0]!.installed_key = 'main';
    build.download_bytes = 300_000_000;
    api.getStarterModels.mockResolvedValue(response);
    api.listModels.mockResolvedValue(MAIN_MODEL);
    api.listModelInstalls.mockResolvedValue([{ id: 4, source: 'other-model', status: 'downloading' }]);
    api.installModel.mockResolvedValue({ id: 5, source: 'sdxl-vae-source', status: 'waiting' });
    await render(true);

    await expect.element(page.getByRole('button', { name: i18n.t('models.launchpad.openQueue') })).toBeVisible();
    await userEvent.click(page.getByRole('button', { name: /Repair.*300.*MB/ }));
    await expect
      .poll(() => api.installModel.mock.calls.map(([request]) => request.source))
      .toEqual(['sdxl-vae-source']);
  });

  it('opens the affected record when a registered first-image companion is missing on disk', async () => {
    const response = structuredClone(STARTERS);
    const files = response.catalog!.rows[0]!.builds[0]!.files;
    files[0]!.installed_key = 'main';
    files[1]!.missing_key = 'lost-vae';
    api.getStarterModels.mockResolvedValue(response);
    api.listModels.mockResolvedValue([...MAIN_MODEL, { key: 'lost-vae', type: 'vae', name: 'VAE', base: 'sdxl' }]);
    api.listMissingModels.mockResolvedValue([{ key: 'lost-vae' }]);
    const router = await render(true);
    await userEvent.click(page.getByRole('button', { name: /Missing file.*SDXL base/ }));
    await expect.poll(() => router.state.location.pathname).toBe('/models');
    expect(getModelsUiSnapshotForTests().activeModelKey).toBe('lost-vae');
    expect(api.installModel).not.toHaveBeenCalled();
  });

  it('waits for usable primary and companion records and allows retry after an inventory lookup fails', async () => {
    const response = structuredClone(STARTERS);
    const files = response.catalog!.rows[0]!.builds[0]!.files;
    files[0]!.installed_key = 'main';
    files[1]!.installed_key = 'vae';
    api.getStarterModels.mockResolvedValue(response);
    api.listModels
      .mockResolvedValueOnce(MAIN_MODEL)
      .mockRejectedValueOnce(new Error('Offline'))
      .mockResolvedValue([...MAIN_MODEL, { key: 'vae', type: 'vae', name: 'VAE', base: 'sdxl' }]);
    updateModelsUi({ firstImageOpen: true });
    await render(true);
    const open = page.getByRole('button', { name: i18n.t('models.starter.open') });
    const refresh = page.getByRole('button', { name: i18n.t('models.refreshList') });
    await expect.element(refresh).toBeVisible();
    expect(open.query()).toBeNull();
    await userEvent.click(refresh);
    await expect.element(page.getByText(i18n.t('models.refreshFailed'))).toBeVisible();
    expect(open.query()).toBeNull();
    await userEvent.click(page.getByRole('button', { name: i18n.t('common.retry') }));
    await expect.element(open).toBeVisible();
    expect(api.installModel).not.toHaveBeenCalled();
  });

  it('says how many installs need attention and opens the install queue to review them', async () => {
    api.listModels.mockResolvedValue(MAIN_MODEL);
    api.listModelInstalls.mockResolvedValue([
      { error: 'boom', id: 1, source: 'https://example.com/a.safetensors', status: 'error' },
      { error: 'boom', id: 2, source: 'https://example.com/b.safetensors', status: 'error' },
    ] as ModelInstallJob[]);
    const router = await render(true);

    await expect.element(page.getByText('2 installs failed or need attention.')).toBeVisible();
    await userEvent.click(page.getByRole('button', { name: i18n.t('models.launchpad.reviewInstalls') }));

    await expect.poll(() => router.state.location.pathname).toBe('/models');
    expect(getModelsUiSnapshotForTests().queueExpanded).toBe(true);
  });
});
