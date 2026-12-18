import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

import type { WorkbenchSearch } from './projects/session';

const harness = vi.hoisted(() => ({
  hydrate: vi.fn(),
  apply: vi.fn(),
  notify: vi.fn(),
  starter: vi.fn(),
  models: vi.fn(),
  navigate: vi.fn(),
  open: vi.fn(),
  switchTo: vi.fn(),
}));

vi.mock('@features/models', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getModelsSnapshot: harness.models,
  getStartersSnapshot: harness.starter,
}));
vi.mock('@tanstack/react-router', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useNavigate: () => harness.navigate,
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));
vi.mock('./WorkbenchContext', () => ({
  useWorkbenchCommands: () => ({
    notifications: { add: harness.notify },
    generation: { setSettings: harness.apply, setSource: vi.fn() },
    layout: { applyPreset: vi.fn() },
    projects: { open: harness.open, switchTo: harness.switchTo },
  }),
  useWorkbenchHasHydrated: () => true,
  useWorkbenchPersistenceService: () => ({ hydrateProjectFromServer: harness.hydrate }),
  useWorkbenchSelector: () => ['previous'],
}));

import { WorkbenchSessionController } from './WorkbenchSessionController';

let host: HTMLDivElement;
let root: Root;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  vi.resetAllMocks();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const render = (search: WorkbenchSearch) => act(() => root.render(<WorkbenchSessionController search={search} />));

it('consumes an open-project link so reload cannot override a later project selection', async () => {
  await render({ project: 'previous' });
  expect(harness.switchTo).toHaveBeenCalledWith('previous');
  expect(harness.navigate).toHaveBeenCalledWith({ replace: true, search: {}, to: '/app' });
});

it('consumes a library link only after the requested project loads', async () => {
  let resolve!: (result: unknown) => void;
  harness.hydrate.mockReturnValue(
    new Promise((done) => {
      resolve = done;
    })
  );
  await render({ project: 'library' });
  expect(harness.navigate).not.toHaveBeenCalled();
  const project = { id: 'library' };
  await act(() => resolve({ project, status: 'loaded' }));
  expect(harness.open).toHaveBeenCalledWith(project);
  expect(harness.navigate).toHaveBeenCalledWith({ replace: true, search: {}, to: '/app' });
});

it('does not consume a newer link when an older load finishes', async () => {
  let resolve!: (result: unknown) => void;
  harness.hydrate.mockReturnValue(
    new Promise((done) => {
      resolve = done;
    })
  );
  await render({ project: 'library' });
  await render({});
  await act(() => resolve({ project: { id: 'library' }, status: 'loaded' }));
  expect(harness.open).not.toHaveBeenCalled();
  expect(harness.navigate).not.toHaveBeenCalled();
});

seedArchitectureCapabilities();

it('applies the installed setup and its companions to a new Generate draft, refusing a stale model link', async () => {
  const model = { key: 'main', type: 'main', base: 'sdxl', name: 'Starter XL', format: 'checkpoint' };
  const vae = { key: 'vae', type: 'vae', base: 'sdxl', name: 'VAE', format: 'checkpoint' };
  harness.models.mockReturnValue({
    models: [model, vae],
    modelsByKey: new Map([
      [model.key, model],
      [vae.key, vae],
    ]),
  });
  harness.starter.mockReturnValue({
    response: {
      catalog: {
        offer: { source: 'starter', width: 896, height: 1152, steps: 21 },
        rows: [
          {
            builds: [
              {
                source: 'starter',
                files: [
                  { source: 'starter', installed_key: 'main' },
                  { source: 'helper', installed_key: 'vae' },
                ],
              },
            ],
          },
        ],
      },
    },
  });
  await render({ new: true, intent: 'generate', starter: 'main' });
  expect(harness.apply).toHaveBeenCalledExactlyOnceWith(
    expect.objectContaining({ modelKey: 'main', model, vae, width: 896, height: 1152, steps: 21 })
  );
  await render({ new: true, intent: 'generate', starter: 'stale' });
  expect(harness.apply).toHaveBeenCalledTimes(1);
  expect(harness.notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error' }));
});
