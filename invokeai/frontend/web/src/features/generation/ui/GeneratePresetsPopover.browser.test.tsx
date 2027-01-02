import type { MainModelConfig } from '@features/generation/core/types';
import type { GeneratePresetRecord, GenerationUiAdapter } from '@features/generation/ui/GenerationUiContext';

import { ChakraProvider } from '@chakra-ui/react';
import { getDefaultGenerateSettings } from '@features/generation/core/baseGenerationPolicies';
import { GenerationUiProvider } from '@features/generation/ui/GenerationUiContext';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { system } from '@theme/system';
import i18next from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { GeneratePresetsPopover } from './GeneratePresetsPopover';

const { loadModelSwitchDefaults } = vi.hoisted(() => ({ loadModelSwitchDefaults: vi.fn() }));
vi.mock('./modelSelectionNotice', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  loadModelSwitchDefaults,
}));

const i18n = i18next.createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  lng: 'en',
  resources: {
    en: {
      translation: {
        widgets: {
          generate: {
            presetApplied: 'Applied preset {{name}}',
            presetDeleted: 'Deleted preset {{name}}',
            presetIncludePrompts: 'Include prompts',
            savePresetAction: 'Save',
            savePresetTitle: 'Save preset',
            switchChanges: { size: 'Size set to {{width}}×{{height}}.' },
          },
        },
      },
    },
  },
});
seedArchitectureCapabilities();

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const ADAPTER = {
  generateValues: { getSnapshot: () => ({}), subscribe: () => () => {} },
  models: { catalog: [] },
  notifications: { error: vi.fn(), info: vi.fn(), reportError: vi.fn(), undoable: vi.fn() },
  presets: {
    includePrompts: true,
    presets: [
      { id: 'preset-1', label: 'Portrait', values: {} },
      { id: 'preset-2', label: 'Landscape', values: {} },
    ],
    remove: vi.fn(),
    rename: vi.fn(),
  },
  project: { activeProjectId: 'project-1' },
  settings: { patchGenerateSettings: vi.fn() },
} as unknown as GenerationUiAdapter;

const modalDialog = () => document.querySelector('[data-scope="dialog"][data-part="content"]');
const renameInput = () => modalDialog()?.querySelector<HTMLInputElement>('input[name="renameValue"]');
const renameButtons = () => document.querySelectorAll<HTMLElement>('[aria-label="widgets.generate.renamePresetNamed"]');

const openRename = async (index: number) => {
  if (renameButtons().length === 0) {
    await act(() => userEvent.click(document.querySelector<HTMLElement>('[aria-label="widgets.generate.presets"]')!));
    await expect.poll(() => renameButtons().length).toBeGreaterThan(index);
  }

  await act(() => renameButtons()[index]!.click());
  await expect.poll(() => modalDialog()?.getAttribute('data-state')).toBe('open');
};

const renderAdapter = async (adapter: GenerationUiAdapter) => {
  await act(() =>
    root?.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <GenerationUiProvider adapter={adapter}>
            <GeneratePresetsPopover />
          </GenerationUiProvider>
        </ChakraProvider>
      </I18nextProvider>
    )
  );
};

beforeEach(async () => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await renderAdapter(ADAPTER);
});

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
});

describe('GeneratePresetsPopover', () => {
  const model: MainModelConfig = { base: 'sdxl', key: 'sdxl', name: 'SDXL', type: 'main' };
  const openPresets = () =>
    act(() => userEvent.click(document.querySelector<HTMLElement>('[aria-label="widgets.generate.presets"]')!));
  const clickPreset = async (label: string) => {
    const preset = await vi.waitFor(() => {
      const button = [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent === label);
      expect(button).toBeDefined();
      return button!;
    });
    await act(() => preset.click());
  };

  it.each(['omitted', 'null'] as const)(
    'applies a preset with %s refiner at once and offers an Undo that brings the refiner back',
    async (slot) => {
      const refiner: MainModelConfig = { base: 'sdxl-refiner', key: 'refiner', name: 'Refiner', type: 'main' };
      const olderPreset: Record<string, unknown> = { ...getDefaultGenerateSettings(model), steps: 12 };
      if (slot === 'omitted') {
        delete olderPreset.refinerModel;
      }
      const undoable = vi.fn();
      const values = {
        current: { ...olderPreset, model, refinerModel: refiner, steps: 30 } as Record<string, unknown>,
      };
      const patchGenerateSettings = vi.fn((patch: Record<string, unknown>) => {
        values.current = { ...values.current, ...patch };
      });
      const adapter = {
        ...ADAPTER,
        generateValues: { getSnapshot: () => values.current, subscribe: () => () => {} },
        models: { ...ADAPTER.models, catalog: [model, refiner] },
        presets: { ...ADAPTER.presets, presets: [{ id: 'older', label: 'Older preset', values: olderPreset }] },
        notifications: { ...ADAPTER.notifications, undoable },
        settings: { ...ADAPTER.settings, patchGenerateSettings, readGenerateValues: () => values.current },
      } as unknown as GenerationUiAdapter;
      await renderAdapter(adapter);
      await openPresets();
      await clickPreset('Older preset');

      expect(patchGenerateSettings).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ refinerModel: null, steps: 12 }),
        'project-1'
      );
      expect(undoable).toHaveBeenCalledExactlyOnceWith('Applied preset Older preset', {
        onUndo: expect.any(Function),
        projectId: 'project-1',
        supersedes: 'generate-settings:project-1',
      });

      undoable.mock.calls[0]![1].onUndo();

      expect(patchGenerateSettings).toHaveBeenLastCalledWith({ refinerModel: refiner, steps: 30 }, 'project-1');
    }
  );

  it('keeps settings newer than a preset, and an Undo leaves a template chosen after applying it', async () => {
    const olderPreset: Record<string, unknown> = { ...getDefaultGenerateSettings(model), steps: 12 };
    delete olderPreset.dynamicPromptsEnabled;
    delete olderPreset.autoInpaintEnabled;
    delete olderPreset.autoInpaintRules;
    delete olderPreset.autoInpaintSaveOriginal;
    const rule = {
      detector: null,
      id: 'rule',
      labels: [],
      maxObjects: 8,
      outline: false,
      prompt: 'typed by the user',
      scoreThreshold: 0.4,
      strength: 0.4,
      text: '',
      useMainPrompt: false,
    };
    const template = { id: 'cinematic', name: 'Cinematic', negativePrompt: '', positivePrompt: '{prompt}, 35mm' };
    const undoable = vi.fn();
    const values = {
      current: {
        ...getDefaultGenerateSettings(model),
        autoInpaintEnabled: true,
        autoInpaintRules: [rule],
        autoInpaintSaveOriginal: true,
        dynamicPromptsEnabled: false,
        model,
        promptTemplate: template,
        steps: 30,
      } as Record<string, unknown>,
    };
    const patchGenerateSettings = vi.fn((patch: Record<string, unknown>) => {
      values.current = { ...values.current, ...patch };
    });
    const adapter = {
      ...ADAPTER,
      generateValues: { getSnapshot: () => values.current, subscribe: () => () => {} },
      models: { ...ADAPTER.models, catalog: [model] },
      presets: { ...ADAPTER.presets, presets: [{ id: 'older', label: 'Older preset', values: olderPreset }] },
      notifications: { ...ADAPTER.notifications, undoable },
      settings: { ...ADAPTER.settings, patchGenerateSettings, readGenerateValues: () => values.current },
    } as unknown as GenerationUiAdapter;
    await renderAdapter(adapter);
    await openPresets();
    await clickPreset('Older preset');

    expect(values.current).toMatchObject({ dynamicPromptsEnabled: false, promptTemplate: null, steps: 12 });
    expect(values.current).toMatchObject({
      autoInpaintEnabled: true,
      autoInpaintRules: [rule],
      autoInpaintSaveOriginal: true,
    });

    const later = { ...template, id: 'noir', name: 'Noir' };
    values.current = { ...values.current, promptTemplate: later };
    undoable.mock.calls[0]![1].onUndo();

    expect(values.current).toMatchObject({ dynamicPromptsEnabled: false, promptTemplate: later, steps: 30 });
  });

  it("keeps a preset's values over its model's defaults, even with Apply model defaults when switching on", async () => {
    const tunedModel: MainModelConfig = { ...model, default_settings: { steps: 8 }, key: 'tuned', name: 'Tuned' };
    const preset = { ...getDefaultGenerateSettings(tunedModel), modelKey: tunedModel.key, steps: 12 };
    const values = { current: { ...getDefaultGenerateSettings(model), model, steps: 30 } as Record<string, unknown> };
    const patchGenerateSettings = vi.fn((patch: Record<string, unknown>) => {
      values.current = { ...values.current, ...patch };
    });
    const adapter = {
      ...ADAPTER,
      generateValues: { getSnapshot: () => values.current, subscribe: () => () => {} },
      models: { ...ADAPTER.models, catalog: [model, tunedModel] },
      presets: { ...ADAPTER.presets, presets: [{ id: 'tuned', label: 'Tuned preset', values: preset }] },
      project: { ...ADAPTER.project, applyModelDefaultsOnSwitch: true },
      settings: { ...ADAPTER.settings, patchGenerateSettings, readGenerateValues: () => values.current },
    } as unknown as GenerationUiAdapter;
    await renderAdapter(adapter);
    await openPresets();
    await clickPreset('Tuned preset');

    expect(loadModelSwitchDefaults).not.toHaveBeenCalled();
    expect(patchGenerateSettings).toHaveBeenCalledOnce();
    expect(values.current).toMatchObject({ modelKey: 'tuned', steps: 12 });
  });

  it('names the size a preset moved to when its stored size does not fit the model', async () => {
    // 1028 is off SDXL's 8 px grid, as a preset saved from a hosted model's size can be.
    const preset = { ...getDefaultGenerateSettings(model), height: 1024, width: 1028 };
    const currentValues = { ...preset, model, width: 1024 };
    const undoable = vi.fn();
    const patchGenerateSettings = vi.fn();
    const adapter = {
      ...ADAPTER,
      generateValues: { getSnapshot: () => currentValues, subscribe: () => () => {} },
      models: { ...ADAPTER.models, catalog: [model] },
      presets: { ...ADAPTER.presets, presets: [{ id: 'off-grid', label: 'Off grid', values: preset }] },
      notifications: { ...ADAPTER.notifications, undoable },
      settings: { ...ADAPTER.settings, patchGenerateSettings },
    } as unknown as GenerationUiAdapter;
    await renderAdapter(adapter);
    await openPresets();
    await clickPreset('Off grid');

    expect(patchGenerateSettings).toHaveBeenCalledWith(expect.objectContaining({ width: 1032 }), 'project-1');
    expect(undoable).toHaveBeenCalledWith(
      'Applied preset Off grid',
      expect.objectContaining({ message: 'Size set to 1032×1024.' })
    );
  });

  it('saves a preset without prompts when asked, remembers the choice, and keeps the prompts it is applied over', async () => {
    const save = vi.fn((label: string, values: Record<string, unknown>) => ({ id: 'saved', label, values }));
    const setIncludePrompts = vi.fn();
    const patchGenerateSettings = vi.fn();
    const saved = { ...getDefaultGenerateSettings(model), positivePrompt: 'a castle', steps: 12 };
    const values = { current: { ...saved, model } as Record<string, unknown> };
    const adapter = {
      ...ADAPTER,
      generateValues: { getSnapshot: () => values.current, subscribe: () => () => {} },
      models: { ...ADAPTER.models, catalog: [model] },
      presets: { ...ADAPTER.presets, presets: [], save, setIncludePrompts },
      settings: { ...ADAPTER.settings, patchGenerateSettings },
    } as unknown as GenerationUiAdapter;
    await renderAdapter(adapter);
    await openPresets();
    await act(() =>
      userEvent.click([...document.querySelectorAll('button')].find((b) => b.textContent === 'Save preset')!)
    );
    await expect.poll(() => modalDialog()?.getAttribute('data-state')).toBe('open');

    const includePrompts = modalDialog()!.querySelector<HTMLInputElement>('input[type="checkbox"]')!;
    expect(includePrompts.checked).toBe(true);
    await act(() =>
      userEvent.click(modalDialog()!.querySelector<HTMLElement>('[data-scope="checkbox"][data-part="control"]')!)
    );
    expect(includePrompts.checked).toBe(false);
    await act(() => userEvent.type(renameInput()!, 'Settings only{Enter}'));

    expect(save).toHaveBeenCalledOnce();
    const [label, presetValues] = save.mock.calls[0]! as [string, Record<string, unknown>];
    expect(label).toBe('Settings only');
    expect(presetValues).not.toHaveProperty('positivePrompt');
    expect(presetValues).toMatchObject({ steps: 12 });
    expect(setIncludePrompts).toHaveBeenCalledExactlyOnceWith(false);
    await expect.poll(() => document.activeElement?.getAttribute('aria-label')).toBe('widgets.generate.presets');

    values.current = { ...saved, model, positivePrompt: 'a lighthouse', steps: 30 };
    await renderAdapter({
      ...adapter,
      presets: { ...adapter.presets, presets: [{ id: 'saved', label: 'Settings only', values: presetValues }] },
    } as unknown as GenerationUiAdapter);
    await expect.poll(() => modalDialog()).toBeNull();
    await openPresets();
    await clickPreset('Settings only');

    expect(patchGenerateSettings).toHaveBeenCalledWith(
      expect.objectContaining({ positivePrompt: 'a lighthouse', steps: 12 }),
      'project-1'
    );
  });

  it('updates the loaded preset once the settings change, keeping its prompt choice, and Undo restores it', async () => {
    const presetValues: Record<string, unknown> = { ...getDefaultGenerateSettings(model), steps: 12 };
    delete presetValues.positivePrompt;
    delete presetValues.negativePrompt;
    const stored = { current: [{ id: 'p', label: 'Mine', values: presetValues }] as GeneratePresetRecord[] };
    const values = { current: { ...getDefaultGenerateSettings(model), model, steps: 30 } as Record<string, unknown> };
    const undoable = vi.fn();
    const update = vi.fn((id: string, next: Record<string, unknown>) => {
      stored.current = stored.current.map((preset) => (preset.id === id ? { ...preset, values: next } : preset));
    });
    const buildAdapter = () =>
      ({
        ...ADAPTER,
        generateValues: { getSnapshot: () => values.current, subscribe: () => () => {} },
        models: { ...ADAPTER.models, catalog: [model] },
        notifications: { ...ADAPTER.notifications, undoable },
        presets: { ...ADAPTER.presets, presets: stored.current, update },
        settings: {
          ...ADAPTER.settings,
          patchGenerateSettings: (patch: Record<string, unknown>) => {
            values.current = { ...values.current, ...patch };
          },
        },
      }) as unknown as GenerationUiAdapter;
    const updateButton = () =>
      document.querySelector<HTMLButtonElement>('[aria-label^="widgets.generate.updatePreset"]')!;
    await renderAdapter(buildAdapter());
    await openPresets();

    // Nothing loaded yet: the settings differ from the preset, but there is nothing to update.
    expect(updateButton().disabled).toBe(true);

    await clickPreset('Mine');
    await renderAdapter(buildAdapter());
    // The trigger now names the active preset after the section label.
    await act(() => userEvent.click(document.querySelector<HTMLElement>('[aria-label^="widgets.generate.presets"]')!));

    // Just loaded, the settings match it.
    expect(values.current).toMatchObject({ steps: 12 });
    expect(updateButton().disabled).toBe(true);

    values.current = { ...values.current, positivePrompt: 'a castle', steps: 20 };
    await renderAdapter(buildAdapter());

    expect(updateButton().disabled).toBe(false);
    await act(() => userEvent.click(updateButton()));

    expect(update).toHaveBeenCalledOnce();
    expect(stored.current[0]!.values).toMatchObject({ steps: 20 });
    expect(stored.current[0]!.values).not.toHaveProperty('positivePrompt');
    await renderAdapter(buildAdapter());
    expect(updateButton().disabled).toBe(true);

    expect(undoable).toHaveBeenLastCalledWith('widgets.generate.presetUpdated', {
      onUndo: expect.any(Function),
      supersedes: 'generate-preset-update:p',
    });
    undoable.mock.lastCall![1].onUndo();
    expect(stored.current[0]!.values).toBe(presetValues);
  });

  it("puts back the update target an apply's Undo returns to, so Update never overwrites the undone preset", async () => {
    const presetA = { ...getDefaultGenerateSettings(model), steps: 12 };
    const presetB = { ...getDefaultGenerateSettings(model), steps: 20 };
    const values = { current: { ...getDefaultGenerateSettings(model), model, steps: 30 } as Record<string, unknown> };
    const undoable = vi.fn();
    const update = vi.fn();
    const buildAdapter = () =>
      ({
        ...ADAPTER,
        generateValues: { getSnapshot: () => values.current, subscribe: () => () => {} },
        models: { ...ADAPTER.models, catalog: [model] },
        notifications: { ...ADAPTER.notifications, undoable },
        presets: {
          ...ADAPTER.presets,
          presets: [
            { id: 'a', label: 'Alpha', values: presetA },
            { id: 'b', label: 'Beta', values: presetB },
          ],
          update,
        },
        settings: {
          ...ADAPTER.settings,
          patchGenerateSettings: (patch: Record<string, unknown>) => {
            values.current = { ...values.current, ...patch };
          },
          readGenerateValues: () => values.current,
        },
      }) as unknown as GenerationUiAdapter;
    const openTrigger = () =>
      act(() => userEvent.click(document.querySelector<HTMLElement>('[aria-label^="widgets.generate.presets"]')!));
    const updateButton = () =>
      document.querySelector<HTMLButtonElement>('[aria-label^="widgets.generate.updatePreset"]')!;
    const applyAndUndo = async (label: string) => {
      await openTrigger();
      await clickPreset(label);
      await act(() => undoable.mock.lastCall![1].onUndo());
      await renderAdapter(buildAdapter());
    };
    await renderAdapter(buildAdapter());

    // Nothing was loaded before the apply, so after its Undo there is nothing to update, even after an edit.
    await applyAndUndo('Alpha');
    values.current = { ...values.current, steps: 31 };
    await renderAdapter(buildAdapter());
    await openTrigger();
    expect(updateButton().disabled).toBe(true);
    await act(() => userEvent.keyboard('{Escape}'));

    // Apply A, apply B, undo B, edit: Update targets A.
    await openTrigger();
    await clickPreset('Alpha');
    await renderAdapter(buildAdapter());
    await applyAndUndo('Beta');
    expect(values.current).toMatchObject({ steps: 12 });
    values.current = { ...values.current, steps: 13 };
    await renderAdapter(buildAdapter());
    await openTrigger();

    expect(updateButton().getAttribute('aria-label')).toBe('widgets.generate.updatePresetNamed');
    await act(() => userEvent.click(updateButton()));
    expect(update).toHaveBeenCalledExactlyOnceWith('a', expect.objectContaining({ steps: 13 }));
  });

  it('deletes a preset at once, and its Undo puts it back where it was, active again while the settings match', async () => {
    const portrait = { ...getDefaultGenerateSettings(model), steps: 12 };
    const stored = {
      current: [
        { id: 'preset-1', label: 'Landscape', values: { ...portrait, steps: 40 } },
        { id: 'preset-2', label: 'Portrait', values: portrait },
        { id: 'preset-3', label: 'Square', values: { ...portrait, steps: 20 } },
      ] as GeneratePresetRecord[],
    };
    const undoable = vi.fn();
    const buildAdapter = () =>
      ({
        ...ADAPTER,
        generateValues: { getSnapshot: () => ({ ...portrait, model }), subscribe: () => () => {} },
        models: { ...ADAPTER.models, catalog: [model] },
        notifications: { ...ADAPTER.notifications, undoable },
        presets: {
          ...ADAPTER.presets,
          presets: stored.current,
          remove: (id: string) => {
            stored.current = stored.current.filter((preset) => preset.id !== id);
          },
          restore: (preset: GeneratePresetRecord, index: number) => {
            stored.current = [...stored.current.slice(0, index), preset, ...stored.current.slice(index)];
          },
        },
      }) as unknown as GenerationUiAdapter;
    const trigger = () => document.querySelector<HTMLElement>('[aria-label^="widgets.generate.presets"]')!;
    const triggerLabel = () => trigger().getAttribute('aria-label');
    const rowLabels = () =>
      [...document.querySelectorAll('[data-scope="popover"][data-part="content"] button[type="button"]')]
        .map((button) => button.textContent)
        .filter((label) => label === 'Landscape' || label === 'Portrait' || label === 'Square');
    await renderAdapter(buildAdapter());
    expect(triggerLabel()).toBe('widgets.generate.presets · Portrait');
    await act(() => userEvent.click(trigger()));

    const deleteButtons = () => [
      ...document.querySelectorAll<HTMLElement>('[aria-label="widgets.generate.deletePresetNamed"]'),
    ];
    const deleteRow = async (index: number) => {
      await act(() => userEvent.click(deleteButtons()[index]!));
      await renderAdapter(buildAdapter());
    };
    const [, , squareDelete] = deleteButtons();
    await deleteRow(1);

    expect(modalDialog()).toBeNull();
    expect(rowLabels()).toEqual(['Landscape', 'Square']);
    expect(document.activeElement).toBe(squareDelete);
    expect(triggerLabel()).toBe('widgets.generate.presets');
    expect(undoable).toHaveBeenCalledExactlyOnceWith('Deleted preset Portrait', { onUndo: expect.any(Function) });

    await act(() => undoable.mock.calls[0]![1].onUndo());
    await renderAdapter(buildAdapter());

    expect(rowLabels()).toEqual(['Landscape', 'Portrait', 'Square']);
    expect(triggerLabel()).toBe('widgets.generate.presets · Portrait');

    const [landscapeDelete] = deleteButtons();
    await deleteRow(2);
    await deleteRow(1);
    expect(rowLabels()).toEqual(['Landscape']);
    expect(document.activeElement).toBe(landscapeDelete);

    await deleteRow(0);
    expect(rowLabels()).toEqual([]);
    expect(document.activeElement).toBe(document.querySelector('[data-scope="popover"][data-part="content"]'));
  });

  it('starts a rename reopened during the exit animation from the newly chosen preset', async () => {
    // The reopen has to land while the closed dialog is still animating out; on a loaded machine a real-length exit
    // animation can end before the Escape press even returns, so it is held for the whole test.
    const holdExit = document.createElement('style');
    holdExit.textContent =
      '[data-scope="dialog"][data-part="content"][data-state="closed"] { animation-duration: 3600s !important; }';
    document.head.append(holdExit);
    onTestFinished(() => holdExit.remove());

    await openRename(0);
    await act(() => userEvent.type(renameInput()!, ' draft'));
    await act(() => userEvent.keyboard('{Escape}'));
    expect(modalDialog()?.getAttribute('data-state')).toBe('closed');

    await openRename(1);

    expect(renameInput()?.value).toBe('Landscape');
  });
});
