import type { ModelConfig } from '@features/models/core/types';
import type { WorkingMemorySummary } from '@features/models/core/workingMemory';
import type * as ModelsApi from '@features/models/data/api';

import { ChakraProvider } from '@chakra-ui/react';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import {
  CalibrationGraphCompilerProvider,
  type ModelsUiAdapter,
  ModelsUiProvider,
} from '@features/models/ui/ModelsUiContext';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { socketHub } from '@platform/transport/socketHub';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { ModelDetail } from './ModelDetail';

const library = vi.hoisted(() => ({ models: [] as Record<string, unknown>[] }));
/** `update` holds back the next save, `running` is a calibration of another model. */
const server = vi.hoisted(() => ({ running: false, summaryReads: 0, update: null as Promise<void> | null }));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  getFp8StorageSupport: () => Promise.resolve([]),
  getModelsDir: () => Promise.resolve(''),
  listMissingModels: () => Promise.resolve([]),
  listModels: () => Promise.resolve(library.models),
  updateModel: async (key: string, changes: object) => {
    await server.update;
    library.models = library.models.map((model) => (model.key === key ? { ...model, ...changes } : model));
    return library.models.find((model) => model.key === key);
  },
}));

// The server's side of it: a VAE decodes on the CPU while it is `cpu_only`, a main model while its default VAE is, and
// then neither reads the lines measured on the GPU.
const onCpu = vi.hoisted(() => (key: string): boolean => {
  const model = library.models.find((entry) => entry.key === key)!;
  const vaeKey = model.type === 'main' ? (model.default_settings as { vae: string }).vae : key;

  return library.models.find((entry) => entry.key === vaeKey)?.cpu_only === true;
});

const api = vi.hoisted(() => ({
  getWorkingMemoryPlan: (key: string) =>
    Promise.resolve({
      calibrated_through: null,
      cases: [],
      device_class: { id: 'gpu', name: 'Fixture GPU' },
      estimated_seconds: 0,
      estimators: [],
      model_key: key,
      not_covered: [],
      reason: onCpu(key) ? 'The VAE runs on the CPU.' : null,
      repetitions: { measured: 2, warm_up: 1 },
      shared_with: [],
      supported: !onCpu(key),
    }),
  getWorkingMemoryStatus: () =>
    Promise.resolve({
      available: true,
      current_device_class_id: 'gpu',
      current_env_id: 'env',
      device_classes: server.running
        ? [
            {
              is_current: true,
              runs: [{ attempt_id: 'other', model_key: 'other', run_id: 'run-1', status: 'running' }],
            },
          ]
        : [],
      unavailable_reason: null,
    }),
  getWorkingMemorySummary: (key: string): Promise<WorkingMemorySummary> => {
    const cpu = onCpu(key);
    server.summaryReads += 1;

    return Promise.resolve({
      current_env_id: 'env',
      decode_lines: cpu ? [] : ['decode_fp16'],
      decodes_on_cpu: cpu,
      device_class_id: 'gpu',
      excluded_windows: 0,
      lines: [
        {
          base_bytes: 1,
          carrier: 'sdxl_vae_decode',
          changed_facts: [],
          env_id: 'env',
          estimator: 'sdxl_vae_decode',
          line: 'decode_fp16',
          measured_by: [],
          measured_range: null,
          problem: null,
          sizes: [],
          slope_bytes_per_pixel: 1,
          own_windows: 0,
          state: cpu ? 'unusable' : 'in_use',
          version: 1,
        },
      ],
      measurement_method: 'allocator',
      measurement_verified: true,
      model_key: key,
      problem: null,
      runs: [],
      usable: true,
    });
  },
}));

vi.mock('@features/models/data/workingMemoryApi', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ...api,
}));
vi.mock('./RelatedModelsSection', () => ({ RelatedModelsSection: () => null }));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({ i18n: { resolvedLanguage: 'en' }, t: (key: string) => key }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const record = (key: string, name: string, type: string, fields: object) => ({
  base: 'sdxl',
  file_size: 1024,
  format: 'checkpoint',
  hash: `hash-${key}`,
  key,
  name,
  path: `/models/${key}.safetensors`,
  source: `/models/${key}.safetensors`,
  source_type: 'path',
  type,
  ...fields,
});

const RULES = {
  acceptsDefaultVae: () => true,
  pruneComponents: (_model: unknown, components: Readonly<Record<string, string>>) => components,
  read: () => ({ appliesToGraph: false, defaultValue: 'euler', options: [] }),
  readComponentSlots: () => [],
  status: 'ready' as const,
  usesDefaultVae: () => true,
};

const MANAGER: ModelsUiAdapter = {
  canManageModels: true,
  defaultsRules: { getSnapshot: () => RULES, load: () => undefined, subscribe: () => () => undefined },
  enableModelDescriptions: true,
  installInPlace: true,
  isProjectActive: () => false,
  managerProjectId: null,
  setInstallInPlace: () => undefined,
};

describe('ModelDetail working memory', () => {
  let host: HTMLDivElement;
  let root: Root;
  let queryClient: QueryClient;

  beforeEach(() => {
    Object.assign(server, { running: false, summaryReads: 0, update: null });
    queryClient = new QueryClient();
    accountLifecycle.activate('model-detail-wm-test', ':user:model-detail-wm-test');
    library.models = [
      record('main-1', 'Main Model', 'main', { default_settings: { vae: 'cpu-vae' } }),
      record('cpu-vae', 'CPU VAE', 'vae', { cpu_only: true }),
      record('gpu-vae', 'GPU VAE', 'vae', { cpu_only: null }),
      record('lora-1', 'A LoRA', 'lora', {}),
    ];
    setModelsSnapshotForTests({ models: library.models as unknown as ModelConfig[], status: 'loaded' });
    host = document.createElement('div');
    host.style.width = '720px';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    await act(() => root.unmount());
    host.remove();
    setModelsSnapshotForTests({ models: [], status: 'idle' });
    accountLifecycle.invalidate();
  });

  const button = (name: string) =>
    [...host.querySelectorAll<HTMLButtonElement>('button')].find((item) => item.textContent.trim() === name)!;

  const saveDefaultVae = async (name: string) => {
    const field = [...host.querySelectorAll('p')].find((label) => label.textContent === 'models.defaultFields.vae')!;
    const picker = field.parentElement!.parentElement!.querySelector<HTMLElement>('[aria-haspopup="listbox"]')!;

    await act(() => userEvent.click(picker));
    const option = () =>
      [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((item) => item.textContent.includes(name));
    await expect.poll(option).toBeDefined();
    await act(() => userEvent.click(option()!));
    await act(() => userEvent.click(button('models.saveDefaults')));
  };

  const shown = () => host.textContent;

  const showDetails = (modelKey: string) =>
    act(() =>
      root.render(
        <ChakraProvider value={system}>
          <QueryClientProvider client={queryClient}>
            <CalibrationGraphCompilerProvider compile={vi.fn()}>
              <ModelsUiProvider adapter={MANAGER}>
                <ModelDetail key={modelKey} modelKey={modelKey} onRequestConfirm={vi.fn()} />
              </ModelsUiProvider>
            </CalibrationGraphCompilerProvider>
          </QueryClientProvider>
        </ChakraProvider>
      )
    );

  const openWorkingMemory = async (modelKey: string) => {
    await showDetails(modelKey);
    await act(() => userEvent.click(host.querySelector<HTMLButtonElement>('h3 button')!));
  };

  const toggleRunVaeOnCpu = () =>
    act(() =>
      [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')]
        .find((input) => input.labels?.[0]?.textContent === 'models.runVaeOnCpu')!
        .click()
    );

  it('follows a saved default VAE between the CPU and the GPU while it stays open', async () => {
    await openWorkingMemory('main-1');

    await expect.poll(shown).toContain('models.workingMemory.helpUnusableCpu');
    expect(shown()).toContain('models.workingMemory.stateUnusable');

    await saveDefaultVae('GPU VAE');
    await expect.poll(shown).toContain('models.workingMemory.helpInUse');
    expect(shown()).toContain('models.workingMemory.stateInUse');
    expect(shown()).not.toContain('models.workingMemory.helpUnusableCpu');
    expect(shown()).not.toContain('models.workingMemory.stateUnusable');

    await saveDefaultVae('CPU VAE');
    await expect.poll(shown).toContain('models.workingMemory.helpUnusableCpu');
    expect(shown()).toContain('models.workingMemory.stateUnusable');
    expect(shown()).not.toContain('models.workingMemory.stateInUse');
  });

  it('follows a saved Run VAE on CPU setting of the VAE whose details are open', async () => {
    await openWorkingMemory('cpu-vae');
    await expect.poll(shown).toContain('models.workingMemory.helpUnusableCpu');

    await toggleRunVaeOnCpu();

    await expect.poll(shown).toContain('models.workingMemory.helpInUse');
    expect(shown()).not.toContain('models.workingMemory.helpUnusableCpu');
  });

  it('shows a save that finished while a model without the section was open', async () => {
    await openWorkingMemory('cpu-vae');
    await expect.poll(shown).toContain('models.workingMemory.helpUnusableCpu');

    let finishSave: () => void = () => {};
    server.update = new Promise((resolve) => {
      finishSave = resolve;
    });
    await toggleRunVaeOnCpu();
    // The optimistic switch has the summary read again, before the server has the change.
    await expect.poll(() => server.summaryReads).toBe(2);
    await showDetails('lora-1');
    await act(async () => {
      finishSave();
      await server.update;
    });
    await openWorkingMemory('cpu-vae');

    await expect.poll(shown).toContain('models.workingMemory.helpInUse');
    expect(shown()).not.toContain('models.workingMemory.helpUnusableCpu');
  });

  it('makes Calibrate available once the run that was active during a VAE CPU switch has ended', async () => {
    const on = vi.spyOn(socketHub, 'on');
    server.running = true;
    await openWorkingMemory('cpu-vae');
    const calibrate = () => button('models.workingMemory.calibrate');
    await expect.poll(calibrate).toBeDefined();
    expect(calibrate().disabled).toBe(true);

    await toggleRunVaeOnCpu();
    await expect.poll(shown).toContain('models.workingMemory.helpInUse');
    expect(calibrate().disabled).toBe(true);

    server.running = false;
    const [, calibrationEvent] = on.mock.calls.find(([event]) => event === 'queue_item_status_changed')!;
    await act(() => calibrationEvent({ origin: 'invokeai:wm-calibration:run-1' } as never));

    await expect.poll(() => calibrate().disabled).toBe(false);
    expect(shown()).not.toContain('The VAE runs on the CPU.');
  });
});
