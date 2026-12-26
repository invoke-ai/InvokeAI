/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type { GenerateModelConfig, GenerateSettings } from '@features/generation/core/types';
import type { ExternalModelOption } from '@features/models';

import { ChakraProvider } from '@chakra-ui/react';
import { getDefaultGenerateSettings } from '@features/generation/core/baseGenerationPolicies';
import {
  externalModelWithOptions,
  GEMINI_IMAGE_OPTIONS,
  GPT_IMAGE_OPTIONS,
  SEEDREAM_OPTIONS,
} from '@features/generation/core/externalOptions.testing';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { GenerateProviderOptionsSection } from './GenerateProviderOptionsSection';

vi.mock('./GenerationUiContext', () => ({
  useGenerationUi: () => ({
    project: { invocationSourceId: 'generate' },
    sectionPreferences: { sectionsOpen: { providerOptions: true }, setSectionsOpen: vi.fn() },
  }),
}));

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        common: { scrubber: { editValue: 'Edit {{label}}' } },
        widgets: {
          generate: {
            overridesCount_one: '{{count}} override',
            overridesCount_other: '{{count}} overrides',
            providerOptions: { providerDefault: 'Provider default', title: 'Provider options' },
          },
        },
      },
    },
  },
});

const external = (
  providerId: string,
  options: ExternalModelOption[],
  capabilities: Record<string, unknown> = { modes: ['txt2img'] }
): GenerateModelConfig => externalModelWithOptions(providerId, options, capabilities);

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const settle = (action: () => void): Promise<void> =>
  act(async () => {
    action();
    await new Promise<void>((resolve) => {
      globalThis.setTimeout(resolve, 50);
    });
  });

const render = async (model: GenerateModelConfig, settings: Partial<GenerateSettings> = {}, isCanvasSource = false) => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  const draft = createExternalStoreCore({ ...getDefaultGenerateSettings(model), ...settings });
  const onCommit = vi.fn((patch: Partial<GenerateSettings>) => draft.setSnapshot({ ...draft.getSnapshot(), ...patch }));

  await settle(() => {
    root?.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <GenerateProviderOptionsSection
            draft={draft}
            isCanvasSource={isCanvasSource}
            selectedModel={model}
            onCommit={onCommit}
          />
        </I18nextProvider>
      </ChakraProvider>
    );
  });

  return onCommit;
};

const selectTriggers = () => [
  ...(host?.querySelectorAll<HTMLButtonElement>('[data-scope="select"][data-part="trigger"]') ?? []),
];
const selectNames = () =>
  selectTriggers().map((trigger) =>
    (trigger.getAttribute('aria-labelledby') ?? '')
      .split(' ')
      .map((id) => document.getElementById(id)?.textContent?.trim() ?? '')
      .join(' ')
      .trim()
  );
const switches = () => [...(host?.querySelectorAll<HTMLInputElement>('input[type="checkbox"]') ?? [])];
const option = (label: string) =>
  [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((item) => item.textContent === label) ?? null;

afterEach(async () => {
  await settle(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

describe('GenerateProviderOptionsSection', () => {
  it('renders the declared options, adding the ones that need image inputs only when there are any', async () => {
    await render(external('openai', GPT_IMAGE_OPTIONS));
    expect(selectNames()).toEqual(['Quality', 'Background']);

    await settle(() => root?.unmount());
    const onCommit = await render(external('openai', GPT_IMAGE_OPTIONS), {}, true);
    expect(selectNames()).toEqual(['Quality', 'Background', 'Input fidelity']);

    await settle(() => selectTriggers()[1]?.click());
    await settle(() => option('transparent')?.click());
    expect(onCommit).toHaveBeenCalledWith({ externalOptions: { background: 'transparent' } });

    await settle(() => selectTriggers()[2]?.click());
    await settle(() => option('high')?.click());
    expect(onCommit).toHaveBeenLastCalledWith({
      externalOptions: { background: 'transparent', input_fidelity: 'high' },
    });
  });

  it('shows nothing for a model that declares no options', async () => {
    await render(external('openai', []));
    expect(host?.textContent).toBe('');
  });

  it('lets a nullable number be switched on at its midpoint and a nullable enum return to the provider default', async () => {
    const onCommit = await render(external('gemini', GEMINI_IMAGE_OPTIONS), {
      externalOptions: { thinking_level: 'high' },
    });

    expect(selectNames()).toEqual(['Thinking level']);
    expect(host?.querySelector('[role="slider"]')).toBeNull();

    await settle(() => switches()[0]?.click());
    expect(onCommit).toHaveBeenCalledWith({ externalOptions: { temperature: 1, thinking_level: 'high' } });
    expect(host?.querySelector('[role="slider"]')?.getAttribute('aria-valuenow')).toBe('1');

    await settle(() => selectTriggers()[0]?.click());
    await settle(() => option('Provider default')?.click());
    expect(onCommit).toHaveBeenLastCalledWith({ externalOptions: { temperature: 1, thinking_level: null } });
  });

  it('toggles boolean options, counts overrides, and resets them from the section menu', async () => {
    // `quality` is another model's value: this model does not show it, so its reset keeps it.
    const onCommit = await render(external('seedream', SEEDREAM_OPTIONS), {
      externalOptions: { quality: 'low', watermark: true },
    });
    const labelOf = (input: HTMLInputElement | undefined) =>
      document.getElementById(input?.getAttribute('aria-labelledby') ?? '');
    const [watermark, optimizePrompt] = switches();
    const title = () => host!.querySelector<HTMLElement>('.generate-section > [data-part="trigger"]')!;

    expect(host?.textContent).toContain('1 override');
    expect(watermark?.checked).toBe(true);
    expect(labelOf(optimizePrompt)?.textContent).toBe('Optimize prompt');

    await act(() => userEvent.click(labelOf(optimizePrompt)!));
    expect(onCommit).toHaveBeenLastCalledWith({
      externalOptions: { optimize_prompt: true, quality: 'low', watermark: true },
    });

    await act(() => {
      title().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }));
    });
    await act(() =>
      userEvent.click(page.getByRole('menuitem', { name: 'widgets.generate.sectionMenu.resetProviderOptions' }))
    );

    expect(onCommit).toHaveBeenLastCalledWith({ externalOptions: { quality: 'low' } });
    expect(host?.textContent).not.toContain('override');
  });
});
