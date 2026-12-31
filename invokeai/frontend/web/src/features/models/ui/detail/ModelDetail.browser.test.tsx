import type { ModelConfig, ModelInstallJob } from '@features/models/core/types';
import type { QuantizedCopyOptions } from '@features/models/data/api';

import { ChakraProvider } from '@chakra-ui/react';
import { getInstallsSnapshot } from '@features/models/data/installsStore';
import { getModelsSnapshot, setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { type ModelsUiAdapter, ModelsUiProvider, NO_DEFAULTS_RULES } from '@features/models/ui/ModelsUiContext';
import { auditAccessibility } from '@platform/browser/auditAccessibility.testing';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act, Activity, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { ModelDetail } from './ModelDetail';

const { section } = vi.hoisted(() => ({
  section: (name: string) => () => <section data-section={name} />,
}));
const notify = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }));

vi.mock('./DefaultSettingsSection', () => ({ DefaultSettingsSection: section('default-settings') }));
vi.mock('./RelatedModelsSection', () => ({ RelatedModelsSection: section('related-models') }));
vi.mock('./TriggerPhrasesEditor', () => ({ MemoizedTriggerPhrasesEditor: section('trigger-phrases') }));
vi.mock('./WorkingMemorySection', () => ({ WorkingMemorySection: section('working-memory') }));
const { getQuantizedCopyOptions, saveQuantizedCopy, updateModel } = vi.hoisted(() => ({
  getQuantizedCopyOptions: vi.fn(),
  saveQuantizedCopy: vi.fn(),
  updateModel: vi.fn(),
}));
vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getModelIdentification: () => Promise.resolve({ changed: false, proposed: null, refusal: null }),
  getQuantizedCopyOptions,
  saveQuantizedCopy,
  updateModel,
}));
vi.mock('@features/models/ui/useModelsNotify', () => ({ useNotify: () => notify }));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    i18n: { resolvedLanguage: 'en' },
    t: (key: string, values?: { error?: string }) => (values?.error ? `${key}: ${values.error}` : key),
  }),
}));

const ActivityModelDetail = ({ modelKey }: { modelKey: string }) => {
  const [visible, setVisible] = useState(true);

  return (
    <>
      <button type="button" data-activity-hide="" onClick={() => setVisible(false)}>
        Hide detail
      </button>
      <button type="button" data-activity-show="" onClick={() => setVisible(true)}>
        Show detail
      </button>
      <Activity mode={visible ? 'visible' : 'hidden'}>
        <ModelDetail modelKey={modelKey} onRequestConfirm={ignoreConfirm} />
      </Activity>
    </>
  );
};

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const MAIN = {
  base: 'sdxl',
  description: null,
  file_size: 1024,
  format: 'checkpoint',
  hash: 'hash-main',
  key: 'main-1',
  name: 'Main Model',
  path: '/models/main.safetensors',
  source: '/models/main.safetensors',
  source_type: 'path',
  source_url: null,
  trigger_phrases: [],
  type: 'main',
  variant: 'normal',
} as unknown as ModelConfig;
// The backend serializes `cpu_only` and `trigger_phrases` only on configs that store them, whatever the type.
const config = (key: string, type: string, fields: Partial<ModelConfig>) =>
  ({
    base: 'any',
    file_size: 1024,
    format: 'checkpoint',
    hash: `hash-${key}`,
    key,
    name: key,
    path: `/models/${key}.safetensors`,
    source: `/models/${key}.safetensors`,
    source_type: 'path',
    type,
    ...fields,
  }) as unknown as ModelConfig;

// The server computes each record's storage choices; the panel offers a copy exactly when one of them is a copy format.
const COPY_OPTIONS = ['default', 'dense', 'fp8_invokeai', 'int8', 'nvfp4'];
const KREA2_MAIN = config('krea2-main', 'main', {
  base: 'krea-2',
  format: 'checkpoint',
  weight_storage_options: COPY_OPTIONS,
});
const Z_IMAGE_MAIN = config('z-image-main', 'main', {
  base: 'z-image',
  format: 'checkpoint',
  weight_storage_options: COPY_OPTIONS,
});
const LTX25_CHECKPOINT = config('ltx25-main', 'main', {
  base: 'ltx-2',
  format: 'checkpoint',
  generation: '2.5',
  weight_storage_options: ['default', 'fp8', 'fp8_invokeai', 'int8', 'nvfp4'],
});

const GEMMA4_ENCODER = config('gemma4-encoder', 'gemma4_encoder', { cpu_only: null });
const QWEN3_VL_ENCODER_WITHOUT_CPU_ONLY = config('qwen3-vl-encoder', 'qwen3_vl_encoder', {});
const LORA = config('lora-1', 'lora', { trigger_phrases: null });
const EMBEDDING = config('embedding-1', 'embedding', {});
const CONTROL_LORA = config('control-lora-1', 'control_lora', { trigger_phrases: null });

const ignoreConfirm = () => undefined;

const QUANTIZED_COPY_CHOICES = [
  { available: false, reason: 'FP8 is unavailable for this source.', weight_storage: 'fp8_invokeai' },
  { available: true, reason: null, weight_storage: 'int8' },
  { available: true, reason: null, weight_storage: 'nvfp4' },
] as const;

const queuedCopy = (sourceModelKey: string): ModelInstallJob => ({
  config_in: { name: 'Compact copy' },
  id: 0,
  operation: 'quantized_copy',
  progress: 0,
  source: `/models/${sourceModelKey}.safetensors`,
  source_model_key: sourceModelKey,
  stage: 'waiting',
  status: 'waiting',
});

const MANAGER: ModelsUiAdapter = {
  canManageModels: true,
  enableModelDescriptions: true,
  installInPlace: true,
  isProjectActive: () => false,
  managerProjectId: null,
  defaultsRules: NO_DEFAULTS_RULES,
  setInstallInPlace: () => undefined,
};
const NON_ADMIN_MANAGER: ModelsUiAdapter = { ...MANAGER, canManageModels: false };

describe('ModelDetail', () => {
  let host: HTMLDivElement;
  let root: Root;
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient();
    accountLifecycle.activate('model-detail-test', ':user:model-detail-test');
    setModelsSnapshotForTests({ models: [MAIN], status: 'loaded' });
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    getQuantizedCopyOptions.mockReset().mockResolvedValue({ choices: QUANTIZED_COPY_CHOICES });
    saveQuantizedCopy.mockReset().mockResolvedValue(queuedCopy(KREA2_MAIN.key));
    notify.error.mockReset();
    notify.info.mockReset();
    notify.success.mockReset();
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    updateModel.mockReset();
    getQuantizedCopyOptions.mockReset();
    saveQuantizedCopy.mockReset();
    await act(() => root.unmount());
    host.remove();
    setModelsSnapshotForTests({ models: [], status: 'idle' });
    accountLifecycle.invalidate();
  });

  const renderDetail = (modelKey: string, canManageModels = true) =>
    act(() =>
      root.render(
        <ChakraProvider value={system}>
          <QueryClientProvider client={queryClient}>
            <ModelsUiProvider adapter={canManageModels ? MANAGER : NON_ADMIN_MANAGER}>
              <ModelDetail key={modelKey} modelKey={modelKey} onRequestConfirm={ignoreConfirm} />
            </ModelsUiProvider>
          </QueryClientProvider>
        </ChakraProvider>
      )
    );

  const renderDetailInActivity = (modelKey: string) =>
    act(() =>
      root.render(
        <ChakraProvider value={system}>
          <QueryClientProvider client={queryClient}>
            <ModelsUiProvider adapter={MANAGER}>
              <ActivityModelDetail modelKey={modelKey} />
            </ModelsUiProvider>
          </QueryClientProvider>
        </ChakraProvider>
      )
    );

  it('shows preserved source links once alongside the original download source', async () => {
    const source = 'https://example.com/model';
    setModelsSnapshotForTests({
      models: [{ ...MAIN, source_url: source, source_urls: [source, 'https://example.org/model'] }],
      status: 'loaded',
    });
    await renderDetail(MAIN.key);

    const links = [...host.querySelectorAll<HTMLAnchorElement>('a[target="_blank"]')];
    expect(links.map((link) => link.href)).toEqual([source, 'https://example.org/model']);
    expect(links.map((link) => link.closest('dd')?.previousElementSibling?.textContent)).toEqual([
      'models.sourceUrl',
      'models.modelPage',
    ]);
    expect(host.textContent).toContain(MAIN.source);
  });

  it('does not repeat the Hugging Face page the source already links to', async () => {
    const page = 'https://huggingface.co/org/repo';
    setModelsSnapshotForTests({
      models: [{ ...MAIN, source: 'org/repo::model.safetensors', source_type: 'hf_repo_id', source_urls: [page] }],
      status: 'loaded',
    });
    await renderDetail(MAIN.key);

    expect([...host.querySelectorAll<HTMLAnchorElement>('a[target="_blank"]')].map((link) => link.href)).toEqual([
      page,
    ]);
  });

  it('shows unsafe source links as text instead of anchors', async () => {
    setModelsSnapshotForTests({
      models: [
        { ...MAIN, source_url: 'javascript:alert(1)', source_urls: ['javascript:alert(2)', 'httpx://example.com'] },
      ],
      status: 'loaded',
    });
    await renderDetail(MAIN.key);

    expect(host.querySelector('a[target="_blank"]')).toBeNull();
    expect(host.textContent).toContain('javascript:alert(1)');
    expect(host.textContent).toContain('javascript:alert(2)');
    expect(host.textContent).toContain('httpx://example.com');
  });

  it('lists the roles a model also serves, and no row without any', async () => {
    const withRoles = config('llm', 'text_llm', {
      roles: [
        { type: 'qwen3_5_encoder', variant: 'qwen3_5_9b' },
        { format: null, type: 'qwen3_encoder' },
      ],
    });
    setModelsSnapshotForTests({ models: [MAIN, withRoles], status: 'loaded' });
    const alsoUsableAs = () =>
      [...host.querySelectorAll('dt')].find((label) => label.textContent === 'models.alsoUsableAs')?.nextElementSibling
        ?.textContent;

    await renderDetail(withRoles.key);
    expect(alsoUsableAs()).toBe('Qwen3.5 Encoder · Qwen3.5 9B (MOSS-Image) and Qwen3 Encoder');

    await renderDetail(MAIN.key);
    expect(alsoUsableAs()).toBeUndefined();
  });

  it('offers Related Models to a Text LLM only when it serves as a linkable type', async () => {
    const encoderLlm = config('encoder-llm', 'text_llm', {
      roles: [{ type: 'qwen3_5_encoder', variant: 'qwen3_5_9b' }],
    });
    const plainLlm = config('plain-llm', 'text_llm', { roles: [] });
    setModelsSnapshotForTests({ models: [encoderLlm, plainLlm], status: 'loaded' });
    const hasRelated = () => host.querySelector('[data-section="related-models"]') !== null;

    await renderDetail(encoderLlm.key);
    expect(hasRelated()).toBe(true);

    await renderDetail(plainLlm.key);
    expect(hasRelated()).toBe(false);
  });

  it('offers Run on CPU exactly when the config carries cpu_only', async () => {
    setModelsSnapshotForTests({ models: [GEMMA4_ENCODER, QWEN3_VL_ENCODER_WITHOUT_CPU_ONLY], status: 'loaded' });
    const hasCpuSwitch = () =>
      [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].some(
        (input) => input.labels?.[0]?.textContent === 'models.runOnCpu'
      );

    await renderDetail(GEMMA4_ENCODER.key);
    expect(hasCpuSwitch()).toBe(true);

    await renderDetail(QWEN3_VL_ENCODER_WITHOUT_CPU_ONLY.key);
    expect(hasCpuSwitch()).toBe(false);
  });

  it('offers trigger phrases when the config carries trigger_phrases, except on Control LoRAs', async () => {
    setModelsSnapshotForTests({ models: [LORA, EMBEDDING, CONTROL_LORA], status: 'loaded' });
    const hasTriggerPhrases = () => host.querySelector('[data-section="trigger-phrases"]') !== null;

    await renderDetail(LORA.key);
    expect(hasTriggerPhrases()).toBe(true);

    await renderDetail(EMBEDDING.key);
    expect(hasTriggerPhrases()).toBe(false);

    await renderDetail(CONTROL_LORA.key);
    expect(hasTriggerPhrases()).toBe(false);
  });

  it('applies a settings file picked from the actions menu after the menu has closed', async () => {
    let finishUpdate: () => void = () => undefined;
    updateModel.mockImplementation(
      (_key: string, changes: object) =>
        new Promise((resolve) => {
          finishUpdate = () => resolve({ ...MAIN, ...changes });
        })
    );
    // The browser opens no real chooser in tests; record which input the menu item asks to open instead.
    const openPicker = vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => undefined);
    await renderDetail(MAIN.key);
    const trigger = () => host.querySelector<HTMLButtonElement>('[data-model-actions-trigger]');
    const findImportItem = () =>
      [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find(
        (item) => item.textContent === 'models.importSettings'
      );

    await act(async () => {
      trigger()?.click();
      await vi.waitFor(() => expect(findImportItem()).toBeDefined());
    });
    // Choosing the item closes the menu before the user has picked a file.
    await act(async () => {
      findImportItem()?.click();
      await vi.waitFor(() => expect(findImportItem()).toBeUndefined());
    });

    const input = openPicker.mock.contexts.at(-1) as HTMLInputElement | undefined;
    expect(input?.isConnected).toBe(true);

    const transfer = new DataTransfer();
    transfer.items.add(
      new File([JSON.stringify({ description: 'Imported', source_url: 'https://example.com/m' })], 's.json')
    );
    await act(async () => {
      input!.files = transfer.files;
      input!.dispatchEvent(new Event('change', { bubbles: true }));
      await vi.waitFor(() => expect(updateModel).toHaveBeenCalled());
    });

    expect(updateModel).toHaveBeenCalledWith(
      MAIN.key,
      { description: 'Imported', source_url: 'https://example.com/m' },
      expect.any(AbortSignal)
    );
    // A second import while this one runs would be dropped silently, so the menu stays closed until it settles.
    expect(trigger()?.disabled).toBe(true);
    finishUpdate();
    await vi.waitFor(() => expect(trigger()?.disabled).toBe(false));
  });

  it('offers a source-backed copy choice, validates the name, queues ID zero, and leaves source settings alone', async () => {
    const source = { ...KREA2_MAIN, default_settings: { weight_storage: 'fp8_invokeai' } };
    setModelsSnapshotForTests({ models: [source], status: 'loaded' });
    saveQuantizedCopy.mockResolvedValue(queuedCopy(source.key));
    await renderDetail(source.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalledWith(source.key, expect.any(AbortSignal)));

    const dialog = page.getByRole('dialog');
    const unavailableFp8 = dialog.getByRole('radio', { name: 'models.weightStorageOption.fp8_invokeai' });
    expect(unavailableFp8).toBeDisabled();
    const reasonId = unavailableFp8.element().getAttribute('aria-describedby');
    expect(reasonId).not.toBeNull();
    expect(document.getElementById(reasonId!)?.textContent).toBe('FP8 is unavailable for this source.');
    expect(dialog.element().textContent).toContain('FP8 is unavailable for this source.');
    expect(await auditAccessibility(dialog.element())).toEqual([]);

    const submit = dialog.getByRole('button', { name: 'models.saveQuantizedCopy' });
    await userEvent.click(submit);
    expect(dialog.element().textContent).toContain('models.quantizedCopyNameRequired');
    expect(saveQuantizedCopy).not.toHaveBeenCalled();

    await userEvent.fill(dialog.getByRole('textbox', { name: 'models.quantizedCopyName' }), 'Compact copy');
    await userEvent.click(dialog.getByText('models.weightStorageOption.nvfp4'));
    await userEvent.click(dialog.getByRole('textbox', { name: 'models.quantizedCopyName' }));
    await userEvent.keyboard('{Enter}');

    await vi.waitFor(() =>
      expect(saveQuantizedCopy).toHaveBeenCalledWith(
        source.key,
        { name: 'Compact copy', weight_storage: 'nvfp4' },
        expect.any(AbortSignal)
      )
    );
    expect(getInstallsSnapshot().jobs).toContainEqual(queuedCopy(source.key));
    expect(updateModel).not.toHaveBeenCalled();
    expect(getModelsSnapshot().modelsByKey.get(source.key)?.default_settings).toEqual({
      weight_storage: 'fp8_invokeai',
    });

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalledTimes(2));
    expect(page.getByRole('dialog').element().textContent).not.toContain('models.quantizedCopyNameRequired');
  });

  it('keeps unsupported format reasons visible and prevents queuing when no source format is eligible', async () => {
    getQuantizedCopyOptions.mockResolvedValue({
      choices: QUANTIZED_COPY_CHOICES.map((choice) => ({
        ...choice,
        available: false,
        reason:
          choice.weight_storage === 'fp8_invokeai'
            ? null
            : `${choice.weight_storage} cannot be created from this source.`,
      })),
    });
    setModelsSnapshotForTests({ models: [Z_IMAGE_MAIN], status: 'loaded' });
    await renderDetail(Z_IMAGE_MAIN.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalled());

    const dialog = page.getByRole('dialog');
    expect(dialog.element().textContent).toContain('models.quantizedCopyNoFormats');
    expect(dialog.element().textContent).toContain('nvfp4 cannot be created from this source.');
    const unsupportedFp8 = dialog.getByRole('radio', { name: 'models.weightStorageOption.fp8_invokeai' });
    const reasonId = unsupportedFp8.element().getAttribute('aria-describedby');
    expect(document.getElementById(reasonId!)?.textContent).toBe('models.quantizedCopyFormatUnavailable');
    expect(dialog.getByRole('button', { name: 'models.saveQuantizedCopy' })).toBeDisabled();
    expect(saveQuantizedCopy).not.toHaveBeenCalled();
  });

  it('shows the duplicate-name message in the open dialog and allows retry', async () => {
    const errorMessage = "A model with name 'z_image_turbo_nvfp4' is already installed";
    saveQuantizedCopy
      .mockRejectedValueOnce(new ApiError(JSON.stringify({ detail: errorMessage }), 409))
      .mockResolvedValueOnce(queuedCopy(Z_IMAGE_MAIN.key));
    setModelsSnapshotForTests({ models: [Z_IMAGE_MAIN], status: 'loaded' });
    await renderDetail(Z_IMAGE_MAIN.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalled());

    const dialog = page.getByRole('dialog');
    const name = dialog.getByRole('textbox', { name: 'models.quantizedCopyName' });
    await userEvent.fill(name, 'z_image_turbo_nvfp4');
    await userEvent.keyboard('{Enter}');

    await expect.element(dialog.getByRole('alert').getByText(errorMessage, { exact: true })).toBeVisible();
    const save = dialog.getByRole('button', { name: 'models.saveQuantizedCopy' });
    await expect.element(name).toBeEnabled();
    await expect.element(save).toBeEnabled();
    expect(saveQuantizedCopy).toHaveBeenCalledTimes(1);

    await userEvent.fill(name, 'z_image_turbo_nvfp4_2');
    await userEvent.click(save);

    await expect.element(dialog).not.toBeInTheDocument();
    expect(saveQuantizedCopy).toHaveBeenCalledTimes(2);
    expect(saveQuantizedCopy).toHaveBeenLastCalledWith(
      Z_IMAGE_MAIN.key,
      expect.objectContaining({ name: 'z_image_turbo_nvfp4_2' }),
      expect.any(AbortSignal)
    );
  });

  it('warns before retrying an uncertain POST and recovers after the user edits', async () => {
    saveQuantizedCopy
      .mockRejectedValueOnce(new Error('connection lost'))
      .mockResolvedValueOnce(queuedCopy(KREA2_MAIN.key));
    setModelsSnapshotForTests({ models: [KREA2_MAIN], status: 'loaded' });
    await renderDetail(KREA2_MAIN.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalled());

    const dialog = page.getByRole('dialog');
    const name = dialog.getByRole('textbox', { name: 'models.quantizedCopyName' });
    await userEvent.fill(name, 'Compact copy');
    const save = dialog.getByRole('button', { name: 'models.saveQuantizedCopy' });
    await userEvent.click(save);
    await vi.waitFor(() =>
      expect(dialog.getByRole('alert').element().textContent).toContain('models.quantizedCopyRequestUncertain')
    );
    expect(save).toBeDisabled();

    await userEvent.fill(name, 'Compact copy after queue check');
    expect(dialog.getByRole('alert').elements()).toHaveLength(0);
    expect(save).toBeEnabled();
    await userEvent.click(save);

    await vi.waitFor(() => expect(saveQuantizedCopy).toHaveBeenCalledTimes(2));
    await vi.waitFor(() => expect(getInstallsSnapshot().jobs).toContainEqual(queuedCopy(KREA2_MAIN.key)));
  });

  it('aborts a dismissed options read, restores trigger focus, and ignores its late response', async () => {
    let finishFirstRead: ((value: QuantizedCopyOptions) => void) | undefined;
    getQuantizedCopyOptions.mockReturnValueOnce(
      new Promise<QuantizedCopyOptions>((resolve) => {
        finishFirstRead = resolve;
      })
    );
    setModelsSnapshotForTests({ models: [KREA2_MAIN], status: 'loaded' });
    await renderDetail(KREA2_MAIN.key);

    const trigger = () => host.querySelector<HTMLButtonElement>('[data-model-actions-trigger]');
    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalledTimes(1));
    const firstSignal = getQuantizedCopyOptions.mock.calls[0]?.[1] as AbortSignal;

    await userEvent.keyboard('{Escape}');
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());
    expect(firstSignal.aborted).toBe(true);
    expect(document.activeElement).toBe(trigger());
    expect(trigger()?.disabled).toBe(false);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalledTimes(2));
    await vi.waitFor(() => expect(page.getByRole('radio', { name: 'models.weightStorageOption.nvfp4' })).toBeEnabled());

    await act(async () => {
      finishFirstRead?.({
        choices: QUANTIZED_COPY_CHOICES.map((choice) => ({
          ...choice,
          available: false,
          reason: 'stale response from the closed dialog',
        })),
      });
      await Promise.resolve();
    });

    expect(page.getByRole('dialog').element().textContent).not.toContain('stale response');
    expect(page.getByRole('radio', { name: 'models.weightStorageOption.nvfp4' })).toBeEnabled();
  });

  it('completes a scoped options read while Activity is hidden and can reopen the dialog afterward', async () => {
    let finishRead: ((value: QuantizedCopyOptions) => void) | undefined;
    getQuantizedCopyOptions.mockReturnValueOnce(
      new Promise<QuantizedCopyOptions>((resolve) => {
        finishRead = resolve;
      })
    );
    setModelsSnapshotForTests({ models: [KREA2_MAIN], status: 'loaded' });
    await renderDetailInActivity(KREA2_MAIN.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalledTimes(1));
    const signal = getQuantizedCopyOptions.mock.calls[0]?.[1] as AbortSignal;

    await act(() => host.querySelector<HTMLButtonElement>('[data-activity-hide]')!.click());
    expect(signal.aborted).toBe(false);
    await act(async () => {
      finishRead?.({ choices: QUANTIZED_COPY_CHOICES.map((choice) => ({ ...choice })) });
      await Promise.resolve();
    });
    await act(() => host.querySelector<HTMLButtonElement>('[data-activity-show]')!.click());

    await vi.waitFor(() => expect(page.getByRole('radio', { name: 'models.weightStorageOption.nvfp4' })).toBeEnabled());
    await userEvent.keyboard('{Escape}');
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());
    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalledTimes(2));
    await vi.waitFor(() => expect(page.getByRole('radio', { name: 'models.weightStorageOption.nvfp4' })).toBeEnabled());
  });

  it('keeps a dismissed POST active, prevents duplicate submission, and adds its late job', async () => {
    let finishSave: ((job: ModelInstallJob) => void) | undefined;
    let postSignal: AbortSignal | undefined;
    saveQuantizedCopy.mockImplementation(
      (_key: string, _request: object, signal: AbortSignal) =>
        new Promise<ModelInstallJob>((resolve) => {
          finishSave = resolve;
          postSignal = signal;
        })
    );
    setModelsSnapshotForTests({ models: [KREA2_MAIN], status: 'loaded' });
    await renderDetail(KREA2_MAIN.key);

    const trigger = () => host.querySelector<HTMLButtonElement>('[data-model-actions-trigger]');
    const openDialog = async () => {
      await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
      await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    };
    await openDialog();
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalled());
    const dialog = page.getByRole('dialog');
    await userEvent.fill(dialog.getByRole('textbox', { name: 'models.quantizedCopyName' }), 'Compact copy');
    await userEvent.click(dialog.getByRole('button', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(saveQuantizedCopy).toHaveBeenCalledTimes(1));
    expect(dialog.getByRole('textbox', { name: 'models.quantizedCopyName' })).toBeDisabled();
    expect(dialog.getByRole('button', { name: 'models.closeQuantizedCopy' })).toBeEnabled();

    await userEvent.click(dialog.getByRole('button', { name: 'models.closeQuantizedCopy' }));
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());
    expect(postSignal?.aborted).toBe(false);
    expect(document.activeElement).toBe(trigger());

    await openDialog();
    const reopened = page.getByRole('dialog');
    expect(reopened.getByRole('status').element().textContent).toContain('models.quantizedCopyRequestPending');
    expect(reopened.getByRole('textbox', { name: 'models.quantizedCopyName' })).toBeDisabled();
    expect(reopened.getByRole('button', { name: 'models.saveQuantizedCopy' })).toBeDisabled();
    expect(saveQuantizedCopy).toHaveBeenCalledTimes(1);

    await act(async () => {
      finishSave?.(queuedCopy(KREA2_MAIN.key));
      await Promise.resolve();
    });
    await vi.waitFor(() => expect(getInstallsSnapshot().jobs).toContainEqual(queuedCopy(KREA2_MAIN.key)));
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());
    expect(postSignal?.aborted).toBe(false);
    expect(saveQuantizedCopy).toHaveBeenCalledTimes(1);
  });

  it('notifies the same account when a dismissed POST is later refused by the server', async () => {
    let rejectSave: ((error: ApiError) => void) | undefined;
    saveQuantizedCopy.mockImplementationOnce(
      () =>
        new Promise<ModelInstallJob>((_resolve, reject) => {
          rejectSave = reject;
        })
    );
    setModelsSnapshotForTests({ models: [KREA2_MAIN], status: 'loaded' });
    await renderDetail(KREA2_MAIN.key);

    const openDialog = async () => {
      await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
      await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    };
    await openDialog();
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalled());
    const dialog = page.getByRole('dialog');
    await userEvent.fill(dialog.getByRole('textbox', { name: 'models.quantizedCopyName' }), 'Compact copy');
    await userEvent.click(dialog.getByRole('button', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(saveQuantizedCopy).toHaveBeenCalledTimes(1));
    await userEvent.click(dialog.getByRole('button', { name: 'models.closeQuantizedCopy' }));
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());

    const rejection = new ApiError('The copy conflicts with an existing model.', 409);
    await act(async () => {
      rejectSave?.(rejection);
      await Promise.resolve();
    });
    await vi.waitFor(() => expect(notify.error).toHaveBeenCalledWith('models.saveQuantizedCopy', rejection.message));

    await openDialog();
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalledTimes(2));
    const reopened = page.getByRole('dialog');
    const name = reopened.getByRole('textbox', { name: 'models.quantizedCopyName' });
    await userEvent.fill(name, 'Renamed copy');
    await userEvent.click(reopened.getByRole('button', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(saveQuantizedCopy).toHaveBeenCalledTimes(2));
    await vi.waitFor(() => expect(getInstallsSnapshot().jobs).toContainEqual(queuedCopy(KREA2_MAIN.key)));
  });

  it('notifies the same account when a POST is rejected after ModelDetail unmounts', async () => {
    let rejectSave: ((error: Error) => void) | undefined;
    saveQuantizedCopy.mockImplementationOnce(
      () =>
        new Promise<ModelInstallJob>((_resolve, reject) => {
          rejectSave = reject;
        })
    );
    setModelsSnapshotForTests({ models: [KREA2_MAIN], status: 'loaded' });
    await renderDetail(KREA2_MAIN.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalled());
    const dialog = page.getByRole('dialog');
    await userEvent.fill(dialog.getByRole('textbox', { name: 'models.quantizedCopyName' }), 'Compact copy');
    await userEvent.click(dialog.getByRole('button', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(saveQuantizedCopy).toHaveBeenCalledTimes(1));
    await act(() => root.render(null));

    const rejection = new Error('The connection was lost.');
    await act(async () => {
      rejectSave?.(rejection);
      await Promise.resolve();
    });
    await vi.waitFor(() => expect(notify.error).toHaveBeenCalledWith('models.saveQuantizedCopy', expect.any(String)));
    expect(notify.error.mock.calls[0]?.[1]).toContain(rejection.message);
    expect(getInstallsSnapshot().jobs).toEqual([]);
  });

  it.each([
    ['non-admin', { model: KREA2_MAIN, canManageModels: false, missing: false }],
    ['unsupported architecture', { model: MAIN, canManageModels: true, missing: false }],
    ['missing checkpoint', { model: Z_IMAGE_MAIN, canManageModels: true, missing: true }],
  ])('hides the copy action for a %s model', async (_case, { model, canManageModels, missing }) => {
    setModelsSnapshotForTests({
      models: [model],
      missingModelKeys: missing ? new Set([model.key]) : new Set(),
      status: 'loaded',
    });
    await renderDetail(model.key, canManageModels);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));

    expect(
      [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].some((item) =>
        item.textContent?.includes('models.saveQuantizedCopy')
      )
    ).toBe(false);
    expect(getQuantizedCopyOptions).not.toHaveBeenCalled();
  });

  it('shows the copy action for a record that offers a copy format', async () => {
    setModelsSnapshotForTests({ models: [LTX25_CHECKPOINT], status: 'loaded' });
    await renderDetail(LTX25_CHECKPOINT.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));

    await expect.element(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' })).toBeVisible();
  });

  it.each([
    ['legacy FP8 only', ['default', 'fp8']],
    ['dense conversion only', ['default', 'dense']],
    ['no options', undefined],
  ])('hides the copy action for a record with %s', async (_case, weight_storage_options) => {
    const model = config('ltx-no-copy', 'main', {
      base: 'ltx-2',
      format: 'checkpoint',
      generation: '2.3',
      weight_storage_options,
    });
    setModelsSnapshotForTests({ models: [model], status: 'loaded' });
    await renderDetail(model.key);
    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await expect.element(page.getByRole('menu')).toBeVisible();

    await expect.element(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' })).not.toBeInTheDocument();
  });

  it('drops a copy result after the account changes while the request is pending', async () => {
    let finishSave: (job: ModelInstallJob) => void = () => undefined;
    saveQuantizedCopy.mockReturnValue(
      new Promise<ModelInstallJob>((resolve) => {
        finishSave = resolve;
      })
    );
    setModelsSnapshotForTests({ models: [KREA2_MAIN], status: 'loaded' });
    await renderDetail(KREA2_MAIN.key);

    await userEvent.click(page.getByRole('button', { name: 'models.actions' }));
    await userEvent.click(page.getByRole('menuitem', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(getQuantizedCopyOptions).toHaveBeenCalled());
    const dialog = page.getByRole('dialog');
    await userEvent.fill(dialog.getByRole('textbox', { name: 'models.quantizedCopyName' }), 'Compact copy');
    await userEvent.click(dialog.getByRole('button', { name: 'models.saveQuantizedCopy' }));
    await vi.waitFor(() => expect(saveQuantizedCopy).toHaveBeenCalled());

    accountLifecycle.activate('another-account');
    finishSave(queuedCopy(KREA2_MAIN.key));
    await act(() => Promise.resolve());

    expect(getInstallsSnapshot().jobs).toEqual([]);
  });
});
