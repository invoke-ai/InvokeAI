import type { ModelConfig } from '@features/models';

import { ChakraProvider } from '@chakra-ui/react';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { setRelationshipsSnapshotForTests } from '@features/models/data/relationshipsStore';
import { ModelsUiProvider, NO_DEFAULTS_RULES } from '@features/models/ui/ModelsUiContext';
import { Field } from '@platform/ui/Field';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { ModelSelect } from './ModelSelect';

// Browser tests run without an i18n provider, so translated copy renders as the raw key (e.g. 'models.compactRows');
// assertions below match the keys.
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, options?: { name?: string }) => (options?.name ? `${key}:${options.name}` : key),
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const model = {
  base: 'sdxl',
  description: null,
  file_size: 1024,
  format: 'checkpoint',
  hash: 'hash',
  key: 'sdxl-main',
  name: 'SDXL Main',
  source: 'sdxl.safetensors',
  type: 'main',
} as ModelConfig;
const loraModel = {
  ...model,
  base: 'sd-1',
  key: 'sd1-lora',
  name: 'Detail LoRA',
  type: 'lora',
} as ModelConfig;
const secondSdxlModel = { ...model, key: 'sdxl-other', name: 'Another SDXL' } as ModelConfig;
const MODELS_UI_ADAPTER = {
  canManageModels: true,
  enableModelDescriptions: true,
  installInPlace: true,
  isProjectActive: () => true,
  managerProjectId: null,
  defaultsRules: NO_DEFAULTS_RULES,
  setInstallInPlace: () => undefined,
};
const MAIN_MODEL_TYPES: ['main'] = ['main'];
const CROSS_TYPE_MODEL_TYPES: ['main', 'lora'] = ['main', 'lora'];
const CONTROLNET_TYPES = ['controlnet'] as const;

describe('ModelSelect loading states', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    document.querySelectorAll('[data-scope="popover"]').forEach((element) => element.remove());
    setModelsSnapshotForTests({ error: null, models: [], status: 'idle' });
  });

  it('shows compatible installed models through the public picker', async () => {
    setModelsSnapshotForTests({ error: null, models: [model], status: 'loaded' });

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
            <ModelSelect modelTypes={MAIN_MODEL_TYPES} showManagerButton={false} value={null} onChange={vi.fn()} />
          </ModelsUiProvider>
        </ChakraProvider>
      );
    });

    await act(() => host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')?.click());

    await expect.poll(() => document.querySelector('[role="option"]')?.textContent).toContain('SDXL Main');
  });

  it('lists the purpose of each option only when asked, and the whole description otherwise', async () => {
    const described = { ...model, description: 'Soft edges such as hair. 1024 px, Swin-L.' } as ModelConfig;
    setModelsSnapshotForTests({ error: null, models: [described], status: 'loaded' });
    const renderPicker = async (showPurpose: boolean) => {
      await act(() => {
        root.render(
          <ChakraProvider value={system}>
            <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
              <ModelSelect
                modelTypes={MAIN_MODEL_TYPES}
                showManagerButton={false}
                showPurpose={showPurpose}
                value={null}
                onChange={vi.fn()}
              />
            </ModelsUiProvider>
          </ChakraProvider>
        );
      });
      await act(() => host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')?.click());
      await expect.poll(() => document.querySelector('[role="option"]')).not.toBeNull();
      return document.querySelector('[role="option"]')?.textContent ?? '';
    };

    const plain = await renderPicker(false);
    expect(plain).toContain('Soft edges such as hair. 1024 px, Swin-L.');

    await act(() => root.unmount());
    document.querySelectorAll('[data-scope="popover"]').forEach((element) => element.remove());
    root = createRoot(host);

    const purposeOnly = await renderPicker(true);
    expect(purposeOnly).toContain('Soft edges such as hair.');
    expect(purposeOnly).not.toContain('1024 px');
  });

  it('shows the label of a slot whose empty value is meaningful, and still opens to say why nothing is offered', async () => {
    setModelsSnapshotForTests({ error: null, models: [model], status: 'loaded' });

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
            <ModelSelect
              emptyLabel="From Some pipeline"
              modelTypes={CONTROLNET_TYPES}
              showManagerButton={false}
              value={null}
              onChange={vi.fn()}
            />
          </ModelsUiProvider>
        </ChakraProvider>
      );
    });

    const trigger = host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')!;
    expect(trigger.disabled).toBe(false);
    expect(trigger.textContent).toContain('From Some pipeline');
    expect(trigger.textContent).not.toContain('scopeNoCompatibleInstalled');

    await act(() => trigger.click());

    await expect
      .poll(() => document.querySelector('[data-scope="popover"][data-part="content"]')?.textContent)
      .toContain('scopeNoCompatibleInstalled');
  });

  it('disables a required picker with no compatible model installed', async () => {
    setModelsSnapshotForTests({ error: null, models: [model], status: 'loaded' });

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
            <ModelSelect modelTypes={CONTROLNET_TYPES} showManagerButton={false} value={null} onChange={vi.fn()} />
          </ModelsUiProvider>
        </ChakraProvider>
      );
    });

    expect(host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')!.disabled).toBe(true);
  });

  it('gives the placeholder it truncates as hover text, with compatible models installed', async () => {
    setModelsSnapshotForTests({ error: null, models: [model], status: 'loaded' });

    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
            <ModelSelect
              modelTypes={MAIN_MODEL_TYPES}
              placeholder="From Some pipeline"
              showManagerButton={false}
              value={null}
              onChange={vi.fn()}
            />
          </ModelsUiProvider>
        </ChakraProvider>
      );
    });

    const shown = [...host.querySelectorAll<HTMLElement>('[aria-haspopup="listbox"] span')].find(
      (element) => element.textContent === 'From Some pipeline'
    );
    expect(shown?.title).toBe('From Some pipeline');
  });

  const renderPicker = async (props: Partial<Parameters<typeof ModelSelect>[0]> = {}) => {
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
            <ModelSelect
              modelTypes={MAIN_MODEL_TYPES}
              showManagerButton={false}
              value={null}
              onChange={vi.fn()}
              {...props}
            />
          </ModelsUiProvider>
        </ChakraProvider>
      );
    });

    await act(() => host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')?.click());
    await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBeGreaterThan(0);
  };

  const optionTexts = (): string[] =>
    [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent ?? '');

  it('offers a Text LLM that serves a role in a picker of that type, without a type badge, and shows the role type in a mixed picker', async () => {
    const textLlm = {
      ...model,
      base: 'any',
      key: 'text-llm',
      name: 'Qwen3.5 VLM',
      roles: [{ type: 'qwen3_5_encoder', variant: 'qwen3_5_9b' }],
      type: 'text_llm',
    } as ModelConfig;
    const encoder = {
      ...model,
      base: 'any',
      key: 'encoder',
      name: 'Plain Encoder',
      type: 'qwen3_5_encoder',
    } as ModelConfig;

    setModelsSnapshotForTests({ error: null, models: [textLlm, model], status: 'loaded' });
    await renderPicker({ id: 'test-role-only', modelTypes: ['qwen3_5_encoder'] });

    // Only the role-serving model qualifies; a single-type picker shows no type badge at all.
    expect(optionTexts()).toHaveLength(1);
    expect(optionTexts()[0]).toContain('Qwen3.5 VLM');
    expect(optionTexts()[0]).not.toContain('Text LLM');
    expect(optionTexts()[0]).not.toContain('Qwen3.5 Encoder');

    await act(() => root.unmount());
    root = createRoot(host);
    document.querySelectorAll('[data-scope="popover"]').forEach((element) => element.remove());
    setModelsSnapshotForTests({ error: null, models: [textLlm, encoder], status: 'loaded' });
    await renderPicker({ id: 'test-role-and-primary', modelTypes: ['qwen3_5_encoder'] });

    expect(optionTexts().join(' ')).not.toContain('Qwen3.5 Encoder');
    expect(optionTexts().join(' ')).not.toContain('Text LLM');

    await act(() => root.unmount());
    root = createRoot(host);
    document.querySelectorAll('[data-scope="popover"]').forEach((element) => element.remove());
    setModelsSnapshotForTests({ error: null, models: [textLlm, model], status: 'loaded' });
    await renderPicker({ id: 'test-role-mixed', modelTypes: ['main', 'qwen3_5_encoder'] });

    // In a mixed picker the role candidate shows the type it qualifies as, never its primary type.
    expect(optionTexts().find((text) => text.includes('Qwen3.5 VLM'))).toContain('Qwen3.5 Encoder');
    expect(optionTexts().find((text) => text.includes('Qwen3.5 VLM'))).not.toContain('Text LLM');
    expect(optionTexts().find((text) => text.includes('SDXL Main'))).toContain('Main');
  });

  it('moves the active row across a group boundary and selects with Enter', async () => {
    const onChange = vi.fn();

    setModelsSnapshotForTests({ error: null, models: [model, loraModel], status: 'loaded' });
    await renderPicker({ id: 'test-keyboard', modelTypes: CROSS_TYPE_MODEL_TYPES, onChange });

    const search = document
      .querySelector<HTMLInputElement>('[role="listbox"]')!
      .closest('[data-scope="popover"]')!
      .querySelector<HTMLInputElement>('input')!;

    // sd-1 sorts before sdxl, so the LoRA leads and one step lands on the main model in the next group.
    await expect.poll(() => document.querySelector('[data-active]')?.textContent).toContain('Detail LoRA');

    await act(() => {
      search.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'ArrowDown' }));
    });
    await expect.poll(() => document.querySelector('[data-active]')?.textContent).toContain('SDXL Main');

    await act(() => {
      search.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Enter' }));
    });

    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ key: 'sdxl-main' }));
  });

  it('remembers the base filter across a close and reopen', async () => {
    const sd1Main = { ...model, base: 'sd-1', key: 'sd1-main', name: 'SD1 Main' } as ModelConfig;
    setModelsSnapshotForTests({ error: null, models: [model, sd1Main], status: 'loaded' });
    await renderPicker({ id: 'test-base-filter' });

    const chip = () =>
      Array.from(document.querySelectorAll<HTMLElement>('[data-scope="popover"] [role="button"][aria-pressed]')).find(
        (badge) => badge.textContent === 'SDXL'
      ) ?? null;
    await expect.poll(chip).not.toBeNull();
    await act(() => chip()!.click());
    await expect.poll(() => chip()?.getAttribute('aria-pressed')).toBe('true');
    await expect
      .poll(() => [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent ?? ''))
      .not.toContainEqual(expect.stringContaining('SD1 Main'));

    await act(() => host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')?.click());
    await act(() => host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')?.click());

    await expect.poll(() => chip()?.getAttribute('aria-pressed')).toBe('true');
    await expect
      .poll(() => [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent ?? ''))
      .not.toContainEqual(expect.stringContaining('SD1 Main'));
  });

  describe('inside a Field', () => {
    const renderInField = (field: { error?: string; helpText?: string }, onChange = vi.fn()) =>
      act(() => {
        root.render(
          <ChakraProvider value={system}>
            <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
              <Field label="Base model" {...field}>
                <ModelSelect
                  id="test-field"
                  modelTypes={MAIN_MODEL_TYPES}
                  showManagerButton={false}
                  value="sdxl-main"
                  onChange={onChange}
                />
              </Field>
            </ModelsUiProvider>
          </ChakraProvider>
        );
      });
    const trigger = () => host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')!;
    const describedText = () =>
      (trigger().getAttribute('aria-describedby') ?? '')
        .split(' ')
        .map((id) => document.getElementById(id)?.textContent)
        .join(' ');

    it('takes its name from the field label and its description from the help text', async () => {
      setModelsSnapshotForTests({ error: null, models: [model], status: 'loaded' });
      await renderInField({ helpText: 'Used for every generation' });

      await expect
        .element(page.getByRole('button', { exact: true, name: 'Base model SDXL Main SDXL' }))
        .toBeInTheDocument();
      expect(describedText()).toBe('Used for every generation');
      expect(trigger().hasAttribute('aria-invalid')).toBe(false);
    });

    it('returns focus to the trigger after a keyboard choice and after Escape', async () => {
      const onChange = vi.fn();
      setModelsSnapshotForTests({ error: null, models: [model, secondSdxlModel], status: 'loaded' });
      await renderInField({}, onChange);

      await userEvent.click(trigger());
      await expect.poll(() => document.activeElement?.getAttribute('role')).toBe('combobox');
      await userEvent.keyboard('{ArrowUp}{Enter}');
      expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ key: 'sdxl-other' }));
      await expect.poll(() => document.activeElement).toBe(trigger());

      await userEvent.click(trigger());
      await expect.poll(() => document.activeElement?.getAttribute('role')).toBe('combobox');
      await userEvent.keyboard('{Escape}');
      await expect.poll(() => document.activeElement).toBe(trigger());
      expect(onChange).toHaveBeenCalledOnce();
    });
  });
});

describe('ModelSelect related-model ranking', () => {
  let host: HTMLDivElement;
  let root: Root;
  const vaeA = { ...model, key: 'vae-a', name: 'Alpha VAE', type: 'vae' } as ModelConfig;
  const vaeB = { ...model, key: 'vae-b', name: 'Beta VAE', type: 'vae' } as ModelConfig;
  const vaeTypes = ['vae'] as const;

  const renderVaePicker = async (props: { relatedTo?: string | null; value: string | null }) => {
    await act(() => {
      root.render(
        <ChakraProvider value={system}>
          <ModelsUiProvider adapter={MODELS_UI_ADAPTER}>
            <ModelSelect modelTypes={vaeTypes} showManagerButton={false} onChange={vi.fn()} {...props} />
          </ModelsUiProvider>
        </ChakraProvider>
      );
    });
    await act(() => host.querySelector<HTMLButtonElement>('[aria-haspopup="listbox"]')?.click());
    await expect.poll(() => document.querySelectorAll('[role="option"]').length).toBe(2);
  };
  const options = () => [...document.querySelectorAll<HTMLElement>('[role="option"]')];
  const optionNames = () => options().map((option) => option.textContent ?? '');

  beforeEach(() => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    setModelsSnapshotForTests({ error: null, models: [model, vaeA, vaeB], status: 'loaded' });
    setRelationshipsSnapshotForTests({ relatedKeysByModelKey: { 'sdxl-main': ['vae-b'], 'vae-a': ['vae-b'] } });
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    document.querySelectorAll('[data-scope="popover"]').forEach((element) => element.remove());
    setModelsSnapshotForTests({ error: null, models: [], status: 'idle' });
    setRelationshipsSnapshotForTests({ relatedKeysByModelKey: {} });
  });

  it('ranks models linked to the anchor first and names the anchor in the option', async () => {
    await renderVaePicker({ relatedTo: 'sdxl-main', value: null });

    await expect.poll(() => optionNames()[0]).toContain('Beta VAE');
    await expect.element(options()[0]!).toHaveAccessibleName(/^Beta VAE\s*, models\.linkedToModel:SDXL Main/);
    await expect.element(options()[1]!).toHaveAccessibleName(/^Alpha VAE/);
    await expect.element(options()[1]!).not.toHaveAccessibleName(/linked/i);
  });
});
