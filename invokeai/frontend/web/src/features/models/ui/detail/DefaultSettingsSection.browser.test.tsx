import type { ModelConfig, ModelTaxonomyType } from '@features/models/core/types';
import type * as ModelsApi from '@features/models/data/api';
import type {
  DefaultComponentPruner,
  DefaultComponentSlotPolicy,
  DefaultComponentSlotReader,
  ModelDefaultsRulesSource,
  ModelDefaultsRulesState,
  ModelsUiAdapter,
} from '@features/models/ui/ModelsUiContext';

import { ChakraProvider } from '@chakra-ui/react';
import { getFp8StorageSupportSnapshot } from '@features/models/data/fp8StorageSupportStore';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { ModelsUiProvider, NO_DEFAULTS_RULES } from '@features/models/ui/ModelsUiContext';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import type { DefaultSettingsModel } from './defaultSettingsFields';

import { DefaultSettingsSection } from './DefaultSettingsSection';

const api = vi.hoisted(() => ({
  getFp8StorageSupport: vi.fn(),
  getModelsDir: vi.fn(() => Promise.resolve('')),
  listMissingModels: vi.fn(() => Promise.resolve([])),
  listModels: vi.fn(() => Promise.resolve([])),
  updateModel: vi.fn(),
}));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ModelsApi>()),
  ...api,
}));
// Interpolating rather than echoing the key: each row's switch is named `models.customizeDefaultField` with the field
// in it, so without this every switch on the panel has the same accessible name and none of them can be addressed by
// it.
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: Record<string, string>) => (values ? `${key}:${Object.values(values).join(',')}` : key),
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const FP8_LABEL = 'models.defaultFields.fp8Storage';
const PREPROCESSOR_LABEL = 'models.defaultFields.preprocessor';

const settingsModel = (overrides: Partial<DefaultSettingsModel>): DefaultSettingsModel =>
  ({
    base: 'flux',
    default_settings: null,
    format: 'checkpoint',
    key: 'model-key',
    type: 'main',
    ...overrides,
  }) as DefaultSettingsModel;

const row = (base: string, type: string, format: string, supported: boolean, weight_storage?: string[]) => ({
  base,
  format,
  supported,
  type,
  ...(weight_storage ? { weight_storage } : {}),
});

const deferred = <T,>() => {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });

  return { promise, reject, resolve };
};

const labels = (host: HTMLElement): string[] =>
  [...host.querySelectorAll('p, span, div')].map((node) => node.textContent ?? '');

const showsFp8Row = (host: HTMLElement): boolean => labels(host).includes(FP8_LABEL);
const storagePicker = (host: HTMLElement): HTMLElement => {
  let node: HTMLElement | null =
    [...host.querySelectorAll<HTMLElement>('label, span, p')].find(
      (candidate) => candidate.textContent === 'models.defaultFields.weightStorage'
    ) ?? null;

  while (node && !node.querySelector('[aria-haspopup="listbox"]')) {
    node = node.parentElement;
  }

  return node!.querySelector<HTMLElement>('[aria-haspopup="listbox"]')!;
};

const chooseStorage = async (host: HTMLElement, label: string) => {
  await act(() => storagePicker(host).click());
  await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBeGreaterThan(0);
  await act(() =>
    [...document.querySelectorAll<HTMLElement>('[role="option"]')]
      .find((option) => option.textContent === label)!
      .click()
  );
};

describe('DefaultSettingsSection FP8 Storage row', () => {
  let host: HTMLDivElement;
  let root: Root;

  const renderSection = async (model: DefaultSettingsModel, onError: (message: string) => void = vi.fn()) => {
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <DefaultSettingsSection model={model} onError={onError} onSaved={vi.fn()} />
        </ChakraProvider>
      );
    });
  };

  const render = (model: DefaultSettingsModel, onError?: (message: string) => void) => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    return renderSection(model, onError);
  };

  beforeEach(() => {
    vi.resetModules();
    api.getFp8StorageSupport.mockReset();
    api.updateModel.mockReset();
    accountLifecycle.activate('fp8-row-test', ':user:fp8-row-test');
    expect(getFp8StorageSupportSnapshot()).toMatchObject({ byKey: null, status: 'idle' });
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    accountLifecycle.invalidate();
  });

  it('shows the row for a model whose loader implements the cast', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('flux', 'main', 'checkpoint', true)]);

    await render(settingsModel({}));
    await act(async () => {
      await Promise.resolve();
    });

    expect(showsFp8Row(host)).toBe(true);
  });

  it('leaves it out for a FLUX ControlNet, whose loader never casts, and keeps the rest of the section', async () => {
    api.getFp8StorageSupport.mockResolvedValue([
      row('flux', 'main', 'checkpoint', true),
      row('flux', 'controlnet', 'checkpoint', false),
    ]);

    await render(settingsModel({ type: 'controlnet' }));
    await act(async () => {
      await Promise.resolve();
    });

    expect(showsFp8Row(host)).toBe(false);
    expect(labels(host)).toContain(PREPROCESSOR_LABEL);
  });

  it('leaves it out for a quantized main model', async () => {
    api.getFp8StorageSupport.mockResolvedValue([
      row('flux', 'main', 'checkpoint', true),
      row('flux', 'main', 'gguf_quantized', false),
    ]);

    await render(settingsModel({ format: 'gguf_quantized' }));
    await act(async () => {
      await Promise.resolve();
    });

    expect(showsFp8Row(host)).toBe(false);
  });

  it.each([null, { fp8_storage: true }])(
    'waits for FP8 support before rendering the legacy row (%j)',
    async (defaults) => {
      const request = deferred<ReturnType<typeof row>[]>();
      api.getFp8StorageSupport.mockReturnValue(request.promise);

      await render(settingsModel({ default_settings: defaults }));

      expect(showsFp8Row(host)).toBe(false);
      expect(labels(host)).not.toContain('models.weightStorageUnavailable');

      await act(async () => {
        request.resolve([row('flux', 'main', 'checkpoint', true)]);
        await request.promise;
      });

      expect(showsFp8Row(host)).toBe(true);
    }
  );

  it.each(['supported', 'unsupported', 'request failed'] as const)(
    'shows recovery for a saved legacy shadow only if FP8 support is ruled out (%s)',
    async (result) => {
      const request = deferred<ReturnType<typeof row>[]>();
      api.getFp8StorageSupport.mockReturnValue(request.promise);

      await render(
        settingsModel({
          base: 'z-image',
          default_settings: { fp8_storage: true },
          weight_storage_options: ['default', 'dense'],
        })
      );
      const picker = storagePicker(host);
      const resetButton = () =>
        [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.resetWeightStorage');
      expect(picker.textContent).toContain('models.weightStorageOption.legacyFp8');
      expect(labels(host)).not.toContain('models.weightStorageUnavailable');
      expect(resetButton()).toBeUndefined();

      await act(async () => {
        if (result === 'request failed') {
          request.reject(new Error('FP8 support unavailable'));
        } else {
          request.resolve([row('z-image', 'main', 'checkpoint', result === 'supported')]);
        }
        await request.promise.catch(() => undefined);
      });

      expect(storagePicker(host)).toBe(picker);
      expect(picker.textContent).toContain('models.weightStorageOption.legacyFp8');
      expect(labels(host).includes('models.weightStorageUnavailable')).toBe(result === 'unsupported');
      expect(resetButton() !== undefined).toBe(result === 'unsupported');
    }
  );

  it('saves the setting the row turns on', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('flux', 'main', 'checkpoint', true)]);
    api.updateModel.mockResolvedValue({ ...settingsModel({}), default_settings: { fp8_storage: true } });

    await render(settingsModel({}));
    await act(async () => {
      await Promise.resolve();
    });

    const fp8Switch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes(FP8_LABEL)
    );
    expect(fp8Switch, 'the FP8 Storage row renders no switch').toBeDefined();

    await act(async () => {
      fp8Switch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel).toHaveBeenCalledWith(
      'model-key',
      expect.objectContaining({ default_settings: expect.objectContaining({ fp8_storage: true }) }),
      expect.anything()
    );
  });

  it('keeps a default changed while another one is being dragged', async () => {
    api.getFp8StorageSupport.mockResolvedValue([]);
    api.updateModel.mockReturnValue(new Promise(() => {}));
    await render(settingsModel({ default_settings: { steps: 30 }, key: 'dragged-model' }));
    const switchOf = (label: string) =>
      [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
        input.closest('div')?.textContent?.includes(label)
      )!;
    const frame = [...host.querySelectorAll('[role="slider"]')]
      .find(
        (slider) =>
          document.getElementById(slider.getAttribute('aria-labelledby')!)?.textContent === 'models.defaultFields.steps'
      )!
      .closest('[data-scope="scrubber"]')!;
    const { left, width } = frame.getBoundingClientRect();
    const pointer = (target: EventTarget, type: string, fraction: number) =>
      act(() =>
        target.dispatchEvent(
          new PointerEvent(type, { bubbles: true, button: 0, clientX: left + width * fraction, pointerId: 1 })
        )
      );

    await pointer(frame, 'pointerdown', 0.3);
    await pointer(window, 'pointermove', 0.5);
    await act(() => switchOf('models.defaultFields.cfgScale').click());
    await pointer(window, 'pointermove', 0.6);
    await pointer(window, 'pointerup', 0.6);
    await act(async () => {
      [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults')!.click();
      await Promise.resolve();
    });

    const saved = api.updateModel.mock.calls[0]![1].default_settings;
    expect(saved.cfg_scale).toBe(7);
    expect(saved.steps).toBeGreaterThan(50);
  });

  it.each([
    { base: 'flux', stored: { fp8_storage: true } },
    { base: 'flux', stored: { fp8_storage: true, weight_storage: 'fp8' } },
    { base: 'sdxl', stored: { fp8_storage: true, weight_storage: 'fp8' } },
  ] as const)('keeps the legacy FP8 switch off after v2 normalization for $base $stored', async ({ base, stored }) => {
    api.getFp8StorageSupport.mockResolvedValue([row(base, 'main', 'checkpoint', true, ['default', 'fp8'])]);
    const normalized = { fp8_storage: null, weight_storage: 'default' };
    api.updateModel.mockResolvedValue({ ...settingsModel({ base }), default_settings: normalized });

    await render(
      settingsModel({
        base,
        default_settings: stored,
        weight_storage_options: ['default', 'fp8'],
      })
    );
    await act(async () => {
      await Promise.resolve();
    });

    const fp8Switch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes(FP8_LABEL)
    );
    await act(async () => {
      fp8Switch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });
    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ fp8_storage: null });

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <DefaultSettingsSection
            model={settingsModel({
              base,
              default_settings: normalized,
              weight_storage_options: ['default', 'fp8'],
            })}
            onError={vi.fn()}
            onSaved={vi.fn()}
          />
        </ChakraProvider>
      );
    });
    const reloadedSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes(FP8_LABEL)
    );
    expect(reloadedSwitch).toBeDefined();
    expect(reloadedSwitch?.checked).toBe(false);
    expect(host.querySelector('[aria-label="models.defaultFields.weightStorage"]')).toBeNull();
  });

  it('saves all LoRA defaults when one bound changes', async () => {
    const defaults = { weight: 3, weight_max: 6, weight_min: -4 };
    api.getFp8StorageSupport.mockResolvedValue([]);
    api.updateModel.mockResolvedValue({ ...settingsModel({ type: 'lora' }), default_settings: defaults });

    await render(settingsModel({ type: 'lora', default_settings: defaults }));
    const minField = page.getByRole('slider', { name: 'models.defaultFields.weightMin' }).element();
    expect(minField.getAttribute('aria-valuenow')).toBe('-4');
    await act(() =>
      minField.closest('[data-scope="scrubber"]')!.querySelector<HTMLElement>('button[data-part="value"]')!.click()
    );
    await act(() => userEvent.keyboard('-3{Enter}'));
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ weight: 3, weight_min: -3, weight_max: 6 });
  });

  it('saves the full ControlNet settings when its preprocessor changes with selector-shaped capabilities', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('flux', 'controlnet', 'checkpoint', true, ['default', 'dense'])]);
    api.updateModel.mockResolvedValue({
      ...settingsModel({ type: 'controlnet' }),
      default_settings: { fp8_storage: true, preprocessor: 'canny_edge_detection' },
    });

    await render(
      settingsModel({
        type: 'controlnet',
        default_settings: { fp8_storage: true, preprocessor: 'depth_anything_depth_estimation' },
      })
    );
    expect(showsFp8Row(host)).toBe(true);
    expect(host.querySelector('[aria-label="models.defaultFields.weightStorage"]')).toBeNull();

    const preprocessor = host.querySelector<HTMLElement>('[data-scope="select"][data-part="trigger"]');
    await act(() => preprocessor!.click());
    await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBeGreaterThan(0);
    await act(() =>
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((option) => option.textContent === 'canny_edge_detection')!
        .click()
    );
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({
      fp8_storage: true,
      preprocessor: 'canny_edge_detection',
    });
  });

  it('offers exactly the record options, whatever the class table says', async () => {
    api.getFp8StorageSupport.mockResolvedValue([
      row('ltx-2', 'main', 'checkpoint', true, ['default', 'fp8', 'fp8_invokeai', 'int8', 'nvfp4']),
    ]);

    await render(settingsModel({ base: 'ltx-2', weight_storage_options: ['default', 'dense', 'int8'] }));
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    );
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    await act(() => storagePicker(host).click());
    await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBeGreaterThan(0);

    expect([...document.querySelectorAll('[role="option"]')].map((option) => option.textContent)).toEqual([
      'models.weightStorageOption.default',
      'models.weightStorageOption.dense',
      'models.weightStorageOption.int8',
    ]);
  });

  it('discards an omitted storage choice toggled on and off before another default is saved', async () => {
    api.getFp8StorageSupport.mockResolvedValue([]);
    const model = settingsModel({
      base: 'z-image',
      default_settings: { steps: null },
      weight_storage_options: ['default', 'dense', 'nvfp4'],
    });
    const updated = { ...model, default_settings: { steps: null, weight_storage: 'dense' as const } };
    api.updateModel.mockResolvedValue({ ...updated, default_settings: { ...updated.default_settings, steps: 30 } });

    await render(model);
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    )!;
    const save = page.getByRole('button', { name: 'models.saveDefaults' });
    const reset = page.getByRole('button', { name: 'common.reset', exact: true });

    await act(() => storageSwitch.click());
    await expect.element(save).toBeEnabled();
    await act(() => storageSwitch.click());
    await expect.element(save).toBeDisabled();
    await expect.element(reset).not.toBeInTheDocument();

    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    )!;
    await act(() => stepsSwitch.click());
    await renderSection(updated);

    expect(storageSwitch.checked).toBe(true);
    expect(storagePicker(host).textContent).toContain('models.weightStorageOption.dense');
    await act(() => save.click());
    expect(api.updateModel).toHaveBeenCalledTimes(1);
    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ steps: 30 });
  });

  it('passes the server detail from a refused storage choice to the toast', async () => {
    api.getFp8StorageSupport.mockResolvedValue([]);
    const detail = 'Weight storage choice is unavailable for this model.';
    api.updateModel.mockRejectedValueOnce(new ApiError(JSON.stringify({ detail }), 422));
    const onError = vi.fn();

    await render(settingsModel({ base: 'z-image', weight_storage_options: ['default', 'dense', 'nvfp4'] }), onError);
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    )!;
    await act(() => storageSwitch.click());
    await act(() => page.getByRole('button', { name: 'models.saveDefaults' }).click());

    expect(onError).toHaveBeenCalledExactlyOnceWith(detail);
  });

  it('keeps a saved weight selector when changing another default', async () => {
    api.getFp8StorageSupport.mockResolvedValue([]);
    const settings = { steps: null, weight_storage: 'nvfp4' };
    api.updateModel.mockResolvedValue({ ...settingsModel({}), default_settings: { ...settings, steps: 30 } });

    await render(settingsModel({ default_settings: settings as DefaultSettingsModel['default_settings'] }));

    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    );
    await act(async () => {
      stepsSwitch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ steps: 30 });
  });

  it('sends only the changed selector and keeps a pending edit without echoing saved settings', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('z-image', 'main', 'checkpoint', false)]);
    const options = ['default', 'dense', 'fp8_invokeai'];
    const original = { fp8_storage: true, steps: 20 };
    const serverSettings = { fp8_storage: null, steps: 20, weight_storage: 'fp8_invokeai' };
    const pending = deferred<DefaultSettingsModel>();
    api.updateModel.mockReturnValueOnce(pending.promise).mockResolvedValueOnce({
      ...settingsModel({ base: 'z-image' }),
      default_settings: serverSettings,
    });

    await render(
      settingsModel({
        base: 'z-image',
        default_settings: original as DefaultSettingsModel['default_settings'],
        weight_storage_options: options,
      })
    );
    await chooseStorage(host, 'models.weightStorageOption.fp8_invokeai');
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    );
    await act(async () => {
      stepsSwitch!.click();
      await Promise.resolve();
    });
    await act(async () => {
      pending.resolve({
        ...settingsModel({ base: 'z-image' }),
        default_settings: serverSettings,
      });
      await pending.promise;
    });

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <DefaultSettingsSection
            model={settingsModel({
              base: 'z-image',
              default_settings: serverSettings,
              weight_storage_options: options,
            })}
            onError={vi.fn()}
            onSaved={vi.fn()}
          />
        </ChakraProvider>
      );
    });
    const saveAgain = [...host.querySelectorAll('button')].find(
      (button) => button.textContent === 'models.saveDefaults'
    );
    await act(async () => {
      saveAgain!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ weight_storage: 'fp8_invokeai' });
    expect(api.updateModel.mock.calls[1][1].default_settings).toEqual({ steps: null });
  });

  it.each(['success', 'failure'] as const)(
    'locks storage controls during a pending legacy-only FP8 save and re-enables them after %s',
    async (outcome) => {
      api.getFp8StorageSupport.mockResolvedValue([row('krea-2', 'main', 'checkpoint', true)]);
      const pending = deferred<DefaultSettingsModel>();
      const serverSettings = { fp8_storage: null, weight_storage: 'dense' };
      api.updateModel.mockReturnValueOnce(pending.promise);

      await render(
        settingsModel({
          base: 'krea-2',
          default_settings: { fp8_storage: true },
          weight_storage_options: ['default', 'dense'],
        })
      );
      await chooseStorage(host, 'models.weightStorageOption.dense');
      const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
      await act(async () => {
        save!.click();
        await Promise.resolve();
      });

      const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
        input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
      );
      expect(storageSwitch?.disabled).toBe(true);
      expect(storagePicker(host).hasAttribute('disabled')).toBe(true);
      const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
        input.closest('div')?.textContent?.includes('models.defaultFields.steps')
      );
      expect(stepsSwitch?.disabled).toBe(false);
      const storageSelection = storagePicker(host).textContent;
      await userEvent.keyboard('{ArrowDown}');
      expect(storagePicker(host).textContent).toBe(storageSelection);

      if (outcome === 'success') {
        await act(async () => {
          pending.resolve({ ...settingsModel({ base: 'krea-2' }), default_settings: serverSettings });
          await pending.promise;
        });
      } else {
        await act(async () => {
          pending.reject(new Error('save failed'));
          await pending.promise.catch(() => undefined);
        });
      }

      await expect.poll(() => storageSwitch?.disabled).toBe(false);
      await expect.poll(() => storagePicker(host).hasAttribute('disabled')).toBe(false);
    }
  );

  it('keeps storage editable while an unrelated Steps save is pending', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('krea-2', 'main', 'checkpoint', true)]);
    const pending = deferred<DefaultSettingsModel>();
    const serverSettings = { fp8_storage: true, steps: 30 };
    api.updateModel.mockReturnValueOnce(pending.promise).mockResolvedValueOnce({
      ...settingsModel({ base: 'krea-2' }),
      default_settings: { ...serverSettings, weight_storage: 'dense' },
    });

    await render(
      settingsModel({
        base: 'krea-2',
        default_settings: { fp8_storage: true, steps: null },
        weight_storage_options: ['default', 'dense'],
      })
    );
    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    );
    await act(async () => {
      stepsSwitch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(storagePicker(host).hasAttribute('disabled')).toBe(false);
    await chooseStorage(host, 'models.weightStorageOption.dense');
    expect(storagePicker(host).hasAttribute('disabled')).toBe(false);
    await act(async () => {
      pending.resolve({ ...settingsModel({ base: 'krea-2' }), default_settings: serverSettings });
      await pending.promise;
    });
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <DefaultSettingsSection
            model={settingsModel({
              base: 'krea-2',
              default_settings: serverSettings,
              weight_storage_options: ['default', 'dense'],
            })}
            onError={vi.fn()}
            onSaved={vi.fn()}
          />
        </ChakraProvider>
      );
    });
    const saveAgain = [...host.querySelectorAll('button')].find(
      (button) => button.textContent === 'models.saveDefaults'
    );
    await act(async () => {
      saveAgain!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ steps: 30 });
    expect(api.updateModel.mock.calls[1][1].default_settings).toEqual({ weight_storage: 'dense' });
  });

  it('persists explicit Default separately from reset', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('z-image', 'main', 'checkpoint', false)]);
    api.updateModel.mockResolvedValue({
      ...settingsModel({ base: 'z-image' }),
      default_settings: { weight_storage: 'default' },
    });

    await render(settingsModel({ base: 'z-image', weight_storage_options: ['default', 'dense', 'nvfp4'] }));
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    );
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ weight_storage: 'default' });
  });

  it('resets a legacy selection explicitly when the migrated selector is disabled', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('z-image', 'main', 'checkpoint', false)]);
    api.updateModel.mockResolvedValue({
      ...settingsModel({ base: 'z-image' }),
      default_settings: { fp8_storage: null, weight_storage: 'default' },
    });

    await render(
      settingsModel({
        base: 'z-image',
        default_settings: { fp8_storage: true },
        weight_storage_options: ['default', 'dense', 'nvfp4'],
      })
    );
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    );
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ weight_storage: null, fp8_storage: null });
  });

  it('preserves a reselected scaled choice while clearing the v2 FP8 shadow in one save', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('z-image', 'main', 'checkpoint', false)]);
    const options = ['default', 'dense', 'fp8_invokeai'];
    api.updateModel.mockResolvedValue({
      ...settingsModel({ base: 'z-image' }),
      default_settings: { weight_storage: 'fp8_invokeai', fp8_storage: null, steps: 30 },
    });

    await render(
      settingsModel({
        base: 'z-image',
        default_settings: { weight_storage: 'fp8_invokeai', fp8_storage: true },
        weight_storage_options: options,
      })
    );
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    );
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    const enabledSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    );
    await act(async () => {
      enabledSwitch!.click();
      await Promise.resolve();
    });
    await chooseStorage(host, 'models.weightStorageOption.fp8_invokeai');
    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    );
    await act(async () => {
      stepsSwitch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({
      fp8_storage: null,
      steps: 30,
      weight_storage: 'fp8_invokeai',
    });
  });

  it('keeps a legacy-only FP8 round trip out of a sparse patch when another default changes', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('flux', 'main', 'checkpoint', true)]);
    api.updateModel.mockResolvedValue({ ...settingsModel({}), default_settings: { fp8_storage: true, steps: 30 } });

    await render(
      settingsModel({
        default_settings: { fp8_storage: true },
        weight_storage_options: ['default', 'dense'],
      })
    );
    await chooseStorage(host, 'models.weightStorageOption.dense');
    await chooseStorage(host, 'models.weightStorageOption.legacyFp8');
    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    );
    await act(async () => {
      stepsSwitch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ steps: 30 });
  });

  it('leaves no draft after turning a legacy-only FP8 choice off, on, and back on', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('flux', 'main', 'checkpoint', true)]);

    await render(
      settingsModel({
        default_settings: { fp8_storage: true },
        weight_storage_options: ['default', 'dense'],
      })
    );
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    );
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    await chooseStorage(host, 'models.weightStorageOption.legacyFp8');

    expect(
      [...host.querySelectorAll<HTMLButtonElement>('button')].find(
        (button) => button.textContent === 'models.saveDefaults'
      )?.disabled
    ).toBe(true);
    expect(api.updateModel).not.toHaveBeenCalled();
  });

  it('keeps an off/on/reselected legacy-only FP8 choice out of the patch with another default edit', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('flux', 'main', 'checkpoint', true)]);
    api.updateModel.mockResolvedValue({ ...settingsModel({}), default_settings: { fp8_storage: true, steps: 30 } });

    await render(
      settingsModel({
        default_settings: { fp8_storage: true },
        weight_storage_options: ['default', 'dense'],
      })
    );
    const storageSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.weightStorage')
    );
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    await act(async () => {
      storageSwitch!.click();
      await Promise.resolve();
    });
    await chooseStorage(host, 'models.weightStorageOption.legacyFp8');
    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    );
    await act(async () => {
      stepsSwitch!.click();
      await Promise.resolve();
    });
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ steps: 30 });
  });

  it.each(['fp8_invokeai', 'fp8'])(
    'keeps and explains unsupported saved %s until the user resets it',
    async (storage) => {
      api.getFp8StorageSupport.mockResolvedValue([row('krea-2', 'main', 'checkpoint', false)]);
      api.updateModel.mockResolvedValue({ ...settingsModel({ base: 'krea-2' }), default_settings: {} });

      await render(
        settingsModel({
          base: 'krea-2',
          default_settings: { weight_storage: storage },
          weight_storage_options: ['default', 'dense', 'nvfp4'],
        })
      );
      expect(labels(host)).toContain('models.weightStorageUnavailable');
      const reset = [...host.querySelectorAll('button')].find(
        (button) => button.textContent === 'models.resetWeightStorage'
      );
      await act(async () => {
        reset!.click();
        await Promise.resolve();
      });
      const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
      await act(async () => {
        save!.click();
        await Promise.resolve();
      });

      expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ weight_storage: null });
    }
  );

  it('clears a stale FP8 warning when the draft selects a supported storage value', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('krea-2', 'main', 'checkpoint', false)]);
    api.updateModel.mockResolvedValue({
      ...settingsModel({ base: 'krea-2' }),
      default_settings: { weight_storage: 'default' },
    });

    await render(
      settingsModel({
        base: 'krea-2',
        default_settings: { weight_storage: 'fp8' },
        weight_storage_options: ['default', 'dense', 'nvfp4'],
      })
    );
    expect(labels(host)).toContain('models.weightStorageUnavailable');
    await chooseStorage(host, 'models.weightStorageOption.default');
    expect(labels(host)).not.toContain('models.weightStorageUnavailable');
    const save = [...host.querySelectorAll('button')].find((button) => button.textContent === 'models.saveDefaults');
    await act(async () => {
      save!.click();
      await Promise.resolve();
    });

    expect(api.updateModel.mock.calls[0][1].default_settings).toEqual({ weight_storage: 'default' });
  });

  it('asks the backend once, not once per model the user opens', async () => {
    api.getFp8StorageSupport.mockResolvedValue([row('flux', 'main', 'checkpoint', true)]);

    await render(settingsModel({}));
    await act(async () => {
      await Promise.resolve();
    });
    await act(() => root.unmount());
    host.remove();
    await render(settingsModel({ key: 'another-model' }));
    await act(async () => {
      await Promise.resolve();
    });

    expect(api.getFp8StorageSupport).toHaveBeenCalledTimes(1);
  });
});

describe('DefaultSettingsSection default components', () => {
  let host: HTMLDivElement;
  let root: Root;

  const component = (key: string, name: string, type: string) => ({ base: 'any', key, name, type }) as ModelConfig;
  const catalog = [
    component('t5-a', 'T5 A', 't5_encoder'),
    component('t5-b', 'T5 B', 't5_encoder'),
    component('qwen3-a', 'Qwen3 A', 'qwen3_encoder'),
    component('tower-a', 'Tower A', 'qwen3_vl_vision_tower'),
    { ...component('flux2-vae', 'FLUX.2 VAE', 'vae'), base: 'flux2' },
    { ...component('sdxl-vae', 'SDXL VAE', 'vae'), base: 'sdxl' },
    { ...component('moss-vae', 'MOSS VAE', 'vae'), base: 'moss-image' },
  ];
  // The `vae.accepted` bases of the served rows these tests read: MOSS-Image decodes with FLUX.2's VAE as well as
  // its own; a row without the facet accepts its own base only. The real rule is covered beside the reader.
  const ACCEPTED_VAE_BASES: Record<string, string[]> = { 'moss-image': ['flux2', 'moss-image'] };
  const acceptsDefaultVae: Extract<ModelDefaultsRulesState, { status: 'ready' }>['acceptsDefaultVae'] = (
    model,
    candidate
  ) => (ACCEPTED_VAE_BASES[String(model.base)] ?? [String(model.base)]).includes(String(candidate.base));
  const slot = (persistenceKey: string, label: string, type: string): DefaultComponentSlotPolicy => ({
    filter: (candidate) => candidate.type === type,
    label,
    modelTypes: [type as ModelTaxonomyType],
    persistenceKey,
  });
  // Generation's rules are the app's to supply; this stands in for them with a family whose vision tower is offered
  // only beside a Qwen3 encoder, and whose PiD decoder has no installed model.
  const readComponentSlots: DefaultComponentSlotReader = (_model, components) => [
    slot('t5_encoder', 'T5 Encoder', 't5_encoder'),
    slot('qwen3_vl_encoder', 'Qwen3 Encoder', 'qwen3_encoder'),
    ...(components.qwen3_vl_encoder ? [slot('qwen3_vl_vision_tower', 'Vision Tower', 'qwen3_vl_vision_tower')] : []),
    slot('pid_decoder', 'PiD Decoder', 'pid_decoder'),
  ];
  // The tower goes with the encoder it hangs on, as Generate's rules prune it.
  const pruneComponents: DefaultComponentPruner = (_model, components) =>
    Object.fromEntries(
      Object.entries(components).filter(([key]) => key !== 'qwen3_vl_vision_tower' || components.qwen3_vl_encoder)
    );
  const readyState: ModelDefaultsRulesState = {
    acceptsDefaultVae,
    pruneComponents,
    usesDefaultVae: (model) => model.format !== 'sdnq_quantized',
    read: () => ({ appliesToGraph: false, defaultValue: 'euler', options: [] }),
    readComponentSlots,
    status: 'ready',
  };
  /** A rules source whose state a test moves, as the lazy loader does. */
  const createSource = (initial: ModelDefaultsRulesState) => {
    let state = initial;
    const listeners = new Set<() => void>();
    const source: ModelDefaultsRulesSource = {
      getSnapshot: () => state,
      load: () => undefined,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };

    return {
      set: (next: ModelDefaultsRulesState) => {
        state = next;
        listeners.forEach((listener) => listener());
      },
      source,
    };
  };
  const adapterFor = (source: ModelDefaultsRulesSource): ModelsUiAdapter => ({
    canManageModels: true,
    defaultsRules: source,
    enableModelDescriptions: true,
    installInPlace: true,
    isProjectActive: () => true,
    managerProjectId: null,
    setInstallInPlace: () => undefined,
  });
  const readyAdapter = adapterFor(createSource(readyState).source);
  const unavailableAdapter = adapterFor(NO_DEFAULTS_RULES);

  const render = async (model: DefaultSettingsModel, uiAdapter: ModelsUiAdapter = readyAdapter) => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelsUiProvider adapter={uiAdapter}>
            <DefaultSettingsSection model={model} onError={vi.fn()} onSaved={vi.fn()} />
          </ModelsUiProvider>
        </ChakraProvider>
      );
    });
    await act(async () => {
      await Promise.resolve();
    });
  };

  /** The picker's trigger, found from the slot's label. */
  const pickerOf = (label: string): HTMLElement => {
    let node: HTMLElement | null =
      [...host.querySelectorAll<HTMLElement>('label, span, p')].find((candidate) => candidate.textContent === label) ??
      null;

    while (node && !node.querySelector('[aria-haspopup="listbox"]')) {
      node = node.parentElement;
    }

    return node!.querySelector<HTMLElement>('[aria-haspopup="listbox"]')!;
  };
  const choose = async (label: string, name: string) => {
    await act(() => pickerOf(label).click());
    await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBeGreaterThan(0);
    await act(() =>
      [...document.querySelectorAll<HTMLElement>('[role="option"]')]
        .find((option) => option.textContent?.includes(name))!
        .click()
    );
  };
  const clear = (label: string) =>
    act(() => {
      let node: HTMLElement | null = pickerOf(label);

      while (node && !node.querySelector('[aria-label="models.clearSelectedModel"]')) {
        node = node.parentElement;
      }
      node!.querySelector<HTMLElement>('[aria-label="models.clearSelectedModel"]')!.click();
    });
  const saveButton = () =>
    [...host.querySelectorAll('button')].find((candidate) => candidate.textContent === 'models.saveDefaults')!;
  const save = async () => {
    await act(async () => {
      saveButton().click();
      await Promise.resolve();
    });
  };
  const savedDefaults = () => api.updateModel.mock.calls[0]?.[1]?.default_settings;

  beforeEach(() => {
    api.getFp8StorageSupport.mockReset();
    api.getFp8StorageSupport.mockResolvedValue([]);
    api.updateModel.mockReset();
    api.updateModel.mockImplementation((_key, body) => Promise.resolve({ ...settingsModel({}), ...body }));
    accountLifecycle.activate('default-components-test', ':user:default-components-test');
    setModelsSnapshotForTests({ error: null, models: catalog, status: 'loaded' });
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    document.querySelectorAll('[data-scope="popover"]').forEach((element) => element.remove());
    setModelsSnapshotForTests({ error: null, models: [], status: 'idle' });
    accountLifecycle.invalidate();
  });

  it('offers a picker for each component slot with a candidate and saves the choice under its slot name', async () => {
    await render(settingsModel({}));

    expect(labels(host)).toEqual(expect.arrayContaining(['T5 Encoder', 'Qwen3 Encoder']));
    // Nothing installed fills the PiD decoder, so it stays out of the way.
    expect(labels(host)).not.toContain('PiD Decoder');

    await choose('T5 Encoder', 'T5 B');
    await save();

    expect(savedDefaults()).toMatchObject({ components: { t5_encoder: 't5-b' } });
  });

  it('keeps a slot that holds a value, even one nothing installed can fill, so it can be cleared', async () => {
    await render(settingsModel({ default_settings: { components: { pid_decoder: 'gone' } } }));
    await clear('PiD Decoder');
    await save();

    expect(savedDefaults().components).toBeNull();
  });

  describe('a default whose file is missing', () => {
    const gone = { ...component('t5-gone', 'T5 Gone', 't5_encoder'), is_missing: true } as ModelConfig;

    beforeEach(() => {
      setModelsSnapshotForTests({ error: null, models: [...catalog, gone], status: 'loaded' });
    });

    it('is not offered as a new choice', async () => {
      await render(settingsModel({}));
      await act(() => pickerOf('T5 Encoder').click());
      await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBeGreaterThan(0);

      const options = [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent ?? '');

      expect(options.some((text) => text.includes('T5 A'))).toBe(true);
      expect(options.some((text) => text.includes('T5 Gone'))).toBe(false);
    });

    it('leaves a slot out when only missing models could fill it', async () => {
      setModelsSnapshotForTests({
        error: null,
        models: [...catalog.filter((candidate) => candidate.type !== 't5_encoder'), gone],
        status: 'loaded',
      });
      await render(settingsModel({}));

      expect(labels(host)).not.toContain('T5 Encoder');
    });

    it('is labelled by its name when it is the saved one, and can be cleared', async () => {
      await render(settingsModel({ default_settings: { components: { t5_encoder: gone.key } } }));

      expect(pickerOf('T5 Encoder').textContent).toContain('models.missingModelKey:T5 Gone');

      await clear('T5 Encoder');
      await save();

      expect(savedDefaults()).toHaveProperty('components', null);
    });
  });

  it("judges the slots by the catalog's record of the model, not the fields this section projects", async () => {
    const read = vi.fn(readComponentSlots);
    const main = { ...component('model-key', 'Main', 'main'), base: 'wan', expert: 'high' } as unknown as ModelConfig;
    setModelsSnapshotForTests({ error: null, models: [...catalog, main], status: 'loaded' });

    await render(
      settingsModel({ base: 'wan' }),
      adapterFor(createSource({ ...readyState, readComponentSlots: read }).source)
    );

    expect(read).toHaveBeenCalled();
    expect(read.mock.calls.at(-1)![0]).toMatchObject({ expert: 'high' });
  });

  describe('clearing a slot', () => {
    it('removes it from the stored map and keeps the others', async () => {
      await render(
        settingsModel({ default_settings: { components: { qwen3_vl_encoder: 'qwen3-a', t5_encoder: 't5-a' } } })
      );
      await clear('T5 Encoder');
      await save();

      expect(savedDefaults().components).toEqual({ qwen3_vl_encoder: 'qwen3-a' });
    });

    it('stores no map once the last slot is cleared', async () => {
      await render(settingsModel({ default_settings: { components: { t5_encoder: 't5-a' } } }));
      await clear('T5 Encoder');
      await save();

      expect(savedDefaults().components).toBeNull();
    });

    it('says a stored component that is no longer installed is missing, with its key, and clears it', async () => {
      await render(settingsModel({ default_settings: { components: { t5_encoder: 'deleted-t5' } } }));

      expect(host.textContent).toContain('models.missingModelKey:deleted-t5');

      await clear('T5 Encoder');
      await save();

      expect(savedDefaults()).toHaveProperty('components', null);
    });

    it('takes the dependent slot of a missing encoder along when the encoder is cleared', async () => {
      await render(
        settingsModel({
          default_settings: { components: { qwen3_vl_encoder: 'deleted-encoder', qwen3_vl_vision_tower: 'tower-a' } },
        })
      );
      await clear('Qwen3 Encoder');
      await save();

      expect(savedDefaults()).toHaveProperty('components', null);
    });

    it('takes a dependent slot along when the slot it hangs on is cleared', async () => {
      await render(
        settingsModel({
          default_settings: { components: { qwen3_vl_encoder: 'qwen3-a', qwen3_vl_vision_tower: 'tower-a' } },
        })
      );
      expect(labels(host)).toContain('Vision Tower');

      await clear('Qwen3 Encoder');
      await save();

      expect(savedDefaults().components).toBeNull();
    });
  });

  it('keeps a stored key for a slot this version does not offer through an unrelated edit', async () => {
    // Deliberate: another version or client may know slots this one does not, and an edit elsewhere must not drop them.
    await render(settingsModel({ default_settings: { components: { t5_encoder: 't5-a', unknown_slot: 'x' } } }));
    await choose('T5 Encoder', 'T5 B');
    await save();

    expect(savedDefaults().components).toEqual({ t5_encoder: 't5-b', unknown_slot: 'x' });
  });

  it('is clean again when the choice is put back to the saved one', async () => {
    await render(settingsModel({ default_settings: { components: { t5_encoder: 't5-a' } } }));
    expect(saveButton().disabled).toBe(true);

    await choose('T5 Encoder', 'T5 B');
    expect(saveButton().disabled).toBe(false);

    await choose('T5 Encoder', 'T5 A');
    expect(saveButton().disabled).toBe(true);
  });

  it('is clean after a save', async () => {
    await render(settingsModel({}));
    await choose('T5 Encoder', 'T5 B');
    await save();

    expect(api.updateModel).toHaveBeenCalledTimes(1);
    expect(saveButton().disabled).toBe(true);
  });

  it('shows no group while the rules are unavailable, and still saves the stored components with other edits', async () => {
    await render(settingsModel({ default_settings: { components: { t5_encoder: 't5-a' } } }), unavailableAdapter);

    expect(labels(host)).not.toContain('models.defaultComponents');

    const stepsSwitch = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((input) =>
      input.closest('div')?.textContent?.includes('models.defaultFields.steps')
    );
    await act(async () => {
      stepsSwitch!.click();
      await Promise.resolve();
    });
    await save();

    expect(savedDefaults()).toEqual({ steps: 30 });
  });

  it('shows the pickers once the rules arrive', async () => {
    const rules = createSource({ status: 'unavailable' });

    await render(settingsModel({}), adapterFor(rules.source));
    expect(labels(host)).not.toContain('T5 Encoder');

    await act(() => rules.set(readyState));

    expect(labels(host)).toContain('T5 Encoder');
  });

  describe('the default VAE picker', () => {
    const mossModel = settingsModel({ base: 'moss-image', default_settings: { vae: 'default' } });
    const offeredVaes = async () => {
      await act(() => pickerOf('models.defaultFields.vae').click());
      await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBeGreaterThan(0);

      return [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent ?? '');
    };

    it('offers the VAEs Generate accepts for the model, whatever their base, and not the ones it rejects', async () => {
      await render(mossModel);
      const offered = (await offeredVaes()).join('|');

      expect(offered).toContain('FLUX.2 VAE');
      expect(offered).toContain('MOSS VAE');
      expect(offered).not.toContain('SDXL VAE');
    });

    it('offers no replacement until the rules arrive, while the stored VAE stays visible and clearable', async () => {
      await render(settingsModel({ base: 'moss-image', default_settings: { vae: 'moss-vae' } }), unavailableAdapter);

      expect(host.textContent).toContain('MOSS VAE');
      expect((await offeredVaes()).join('|')).not.toContain('FLUX.2 VAE');
      await act(() => document.body.click());
      await clear('models.defaultFields.vae');
      await save();

      expect(savedDefaults().vae).toBe('default');
    });

    it('offers no default VAE for a model whose graph decodes with its own VAE', async () => {
      await render(settingsModel({ base: 'flux', default_settings: { vae: 'flux2-vae' }, format: 'sdnq_quantized' }));

      expect(labels(host)).not.toContain('models.defaultFields.vae');
      expect(labels(host)).toContain('models.defaultFields.steps');
    });

    it('does not offer a VAE whose files are missing, and names a stored one by its name', async () => {
      const goneVae = { ...component('gone-vae', 'Gone VAE', 'vae'), base: 'flux2', is_missing: true } as ModelConfig;
      setModelsSnapshotForTests({ error: null, models: [...catalog, goneVae], status: 'loaded' });

      await render(mossModel);
      expect((await offeredVaes()).join('|')).not.toContain('Gone VAE');

      await act(() => root.unmount());
      host.remove();
      await render(settingsModel({ base: 'moss-image', default_settings: { vae: goneVae.key } }));
      expect(host.textContent).toContain('models.missingModelKey:Gone VAE');
    });

    it('says a stored VAE that is no longer installed is missing, with its key', async () => {
      await render(settingsModel({ base: 'moss-image', default_settings: { vae: 'deleted-vae' } }));

      expect(host.textContent).toContain('models.missingModelKey:deleted-vae');
    });

    it('keeps a stored default VAE the rule no longer accepts, so it can be cleared', async () => {
      await render(settingsModel({ base: 'moss-image', default_settings: { vae: 'sdxl-vae' } }));

      expect(host.textContent).toContain('SDXL VAE');
      await clear('models.defaultFields.vae');
      await save();

      expect(savedDefaults().vae).toBe('default');
    });
  });
});
