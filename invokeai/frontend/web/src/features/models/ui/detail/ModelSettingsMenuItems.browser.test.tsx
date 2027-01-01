import type { ModelConfig } from '@features/models/core/types';
import type * as ModelsApi from '@features/models/data/api';

import { ChakraProvider } from '@chakra-ui/react';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act, createRef } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

const api = vi.hoisted(() => ({ getFp8StorageSupport: vi.fn(), updateModel: vi.fn(), updateModelImage: vi.fn() }));
const notify = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  ...api,
}));
vi.mock('@features/models/ui/useModelsNotify', () => ({ useNotify: () => notify }));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: Record<string, unknown>) => (values?.fields ? `${key}:${String(values.fields)}` : key),
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const { ModelSettingsImportInput } = await import('./ModelSettingsMenuItems');

describe('ModelSettingsImportInput', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    api.getFp8StorageSupport.mockReset();
    api.updateModel.mockReset();
    api.updateModelImage.mockReset();
    notify.error.mockReset();
    notify.info.mockReset();
    notify.success.mockReset();
    accountLifecycle.activate('settings-import-test', ':user:settings-import-test');
    setModelsSnapshotForTests({
      models: [
        {
          base: 'sdxl',
          default_settings: {},
          description: null,
          file_size: 1,
          format: 'checkpoint',
          hash: 'hash',
          key: 'model-key',
          name: 'Model',
          path: '/models/model.safetensors',
          source: '/models/model.safetensors',
          source_type: 'path',
          trigger_phrases: [],
          type: 'main',
          weight_storage_options: ['default', 'dense'],
        } as ModelConfig,
      ],
      status: 'loaded',
    });
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  });

  it('applies compatible defaults and reports unavailable storage fields as partial import', async () => {
    api.getFp8StorageSupport.mockResolvedValue([]);
    api.updateModel.mockImplementation((_key: string, changes: Record<string, unknown>) =>
      Promise.resolve({ ...changes, key: 'model-key', name: 'Renamed' })
    );
    const input = createRef<HTMLInputElement>();
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelSettingsImportInput modelKey="model-key" onBusyChange={vi.fn()} ref={input} />
        </ChakraProvider>
      );
    });

    const file = new File(
      [
        JSON.stringify({
          name: 'Renamed',
          description: 'Keep description',
          default_settings: {
            steps: 28,
            cfg_scale: 6.5,
            weight_storage: 'nvfp4',
            fp8_storage: true,
          },
          trigger_phrases: ['first', 'second'],
        }),
      ],
      'settings.json',
      { type: 'application/json' }
    );
    await act(async () => {
      await userEvent.upload(input.current!, file);
    });

    expect(api.updateModel).toHaveBeenCalledWith(
      'model-key',
      {
        name: 'Renamed',
        description: 'Keep description',
        default_settings: { steps: 28, cfg_scale: 6.5 },
        trigger_phrases: ['first', 'second'],
      },
      expect.anything()
    );
    expect(notify.info).toHaveBeenCalledWith(
      'models.settingsImportedPartial:default_settings.weight_storage, default_settings.fp8_storage'
    );
    expect(notify.success).not.toHaveBeenCalled();
  });

  it('uses wildcard FP8 capability for a legacy adapter default without selector choices', async () => {
    api.getFp8StorageSupport.mockResolvedValue([
      { base: 'any', format: 'diffusers', supported: true, type: 't2i_adapter' },
    ]);
    const adapter = {
      base: 'sdxl',
      default_settings: {},
      description: null,
      file_size: 1,
      format: 'diffusers',
      hash: 'hash',
      key: 'adapter-key',
      name: 'Adapter',
      path: '/models/adapter',
      source: '/models/adapter',
      source_type: 'path',
      trigger_phrases: [],
      type: 't2i_adapter',
    } as ModelConfig;
    setModelsSnapshotForTests({ models: [adapter], status: 'loaded' });
    api.updateModel.mockImplementation((_key: string, changes: Record<string, unknown>) =>
      Promise.resolve({ ...adapter, ...changes })
    );
    const input = createRef<HTMLInputElement>();
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelSettingsImportInput modelKey="adapter-key" onBusyChange={vi.fn()} ref={input} />
        </ChakraProvider>
      );
    });

    const file = new File([JSON.stringify({ default_settings: { fp8_storage: true } })], 'adapter.json', {
      type: 'application/json',
    });
    await act(async () => {
      await userEvent.upload(input.current!, file);
    });

    expect(api.getFp8StorageSupport).toHaveBeenCalledTimes(1);
    expect(api.updateModel).toHaveBeenCalledWith(
      'adapter-key',
      { default_settings: { fp8_storage: true } },
      expect.anything()
    );
    expect(notify.success).toHaveBeenCalledWith('models.settingsImported', 'Adapter');
  });

  it('does not load FP8 capabilities for imports with no legacy storage field', async () => {
    const input = createRef<HTMLInputElement>();
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelSettingsImportInput modelKey="model-key" onBusyChange={vi.fn()} ref={input} />
        </ChakraProvider>
      );
    });
    const file = new File([JSON.stringify({ name: 'Renamed' })], 'metadata.json', { type: 'application/json' });
    api.updateModel.mockImplementation((_key: string, changes: Record<string, unknown>) =>
      Promise.resolve({ key: 'model-key', name: 'Renamed', ...changes })
    );

    await act(async () => {
      await userEvent.upload(input.current!, file);
    });

    expect(api.getFp8StorageSupport).not.toHaveBeenCalled();
    expect(api.updateModel).toHaveBeenCalledWith('model-key', { name: 'Renamed' }, expect.anything());
  });
});
