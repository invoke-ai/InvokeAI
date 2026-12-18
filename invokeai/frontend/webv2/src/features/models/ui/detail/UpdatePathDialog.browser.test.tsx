import type { ModelConfig } from '@features/models/core/types';

import { ChakraProvider } from '@chakra-ui/react';
import { getModelsSnapshot, setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { getStartersSnapshot, refreshStarters, resolveStarterPreset } from '@features/models/data/startersStore';
import { MaintenanceMenu } from '@features/models/ui/library/MaintenanceMenu';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { it, expect, vi } from 'vitest';
import { page } from 'vitest/browser';

import { UpdatePathDialog } from './UpdatePathDialog';

const api = vi.hoisted(() => ({
  getModelsDir: () => Promise.resolve('/models'),
  getStarterModels: vi.fn(),
  listMissingModels: vi.fn(),
  listModels: vi.fn(),
  updateModel: vi.fn(),
}));
vi.mock('@features/models/data/api', async (importOriginal) => ({ ...(await importOriginal<object>()), ...api }));
vi.mock('@features/models/ui/useModelsNotify', () => ({ useNotify: () => ({ error: vi.fn(), success: vi.fn() }) }));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const noop = () => undefined;
const model: ModelConfig = {
  key: 'main',
  name: 'SDXL',
  type: 'main',
  base: 'sdxl',
  format: 'checkpoint',
  file_size: 1024,
  hash: 'hash',
  source: 'org/model',
  source_type: 'hf_repo_id',
  path: '/external/model.safetensors',
};
const preset = () => resolveStarterPreset(model.key, getStartersSnapshot().response, getModelsSnapshot().modelsByKey);

it.each(['relink', 'refresh'])('makes a missing starter available after a library %s', async (action) => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  accountLifecycle.activate('relink-test');
  setModelsSnapshotForTests({
    models: [{ ...model, is_missing: true }],
    missingModelKeys: new Set([model.key]),
    status: 'loaded',
  });
  const newPath = '/restored/model.safetensors';
  let path = model.path;
  let available = false;
  api.updateModel.mockImplementation((_key: string, changes: { path: string }) => {
    path = changes.path;
    available = path === newPath;
    return Promise.resolve({ ...model, path });
  });
  api.listModels.mockImplementation(() => Promise.resolve([{ ...model, path }]));
  api.listMissingModels.mockImplementation(() => Promise.resolve(available ? [] : [model]));
  api.getStarterModels.mockImplementation(() =>
    Promise.resolve({
      catalog: {
        offer: { source: model.source, width: 1024, height: 1024, steps: 30 },
        rows: [
          {
            builds: [
              {
                source: model.source,
                files: [
                  {
                    source: model.source,
                    installed_key: available ? model.key : null,
                    missing_key: available ? null : model.key,
                  },
                ],
              },
            ],
          },
        ],
      },
    })
  );
  try {
    await refreshStarters();
    expect(preset()).toBeNull();
    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          {action === 'relink' ? (
            <UpdatePathDialog isOpen model={model} onClose={noop} onExitComplete={noop} />
          ) : (
            <MaintenanceMenu />
          )}
        </ChakraProvider>
      )
    );
    if (action === 'relink') {
      await page.getByRole('textbox').fill(newPath);
      await page.getByRole('button', { name: 'models.updatePath' }).click();
    } else {
      available = true;
      await page.getByRole('button', { name: 'models.libraryMaintenance' }).click();
      await page.getByRole('menuitem', { name: 'models.refreshList' }).click();
    }
    await expect
      .poll(preset)
      .toMatchObject({ model: { key: model.key, path: action === 'relink' ? newPath : model.path } });
  } finally {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  }
});
