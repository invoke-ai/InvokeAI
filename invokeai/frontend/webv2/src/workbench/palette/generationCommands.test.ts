import type {
  ExternalImageGeneratorModelConfig,
  GenerateModelConfig,
  GenerateSettings,
  LoraModelConfig,
  MainModelConfig,
} from '@features/generation/contracts';
import type { TFunction } from 'i18next';

import { getDefaultGenerateSettings } from '@features/generation/settings';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import i18n from 'i18next';
import { beforeAll, describe, expect, it, vi } from 'vitest';

import type { PaletteArgumentCommand } from './entries';

import { buildGenerationCommands, type GenerationCommandDeps } from './generationCommands';

seedArchitectureCapabilities();

const englishCatalog = Object.values(
  import.meta.glob('../../../public/locales/en.json', { eager: true, import: 'default' })
)[0] as Record<string, unknown>;
const instance = i18n.createInstance();
const t = ((key: string, values?: Record<string, unknown>) => instance.t(key, values)) as TFunction;

beforeAll(async () => {
  await instance.init({
    initAsync: false,
    interpolation: { escapeValue: false },
    lng: 'en',
    resources: { en: { translation: englishCatalog } },
  });
});

const main = (base: string, overrides: Partial<MainModelConfig> = {}): MainModelConfig => ({
  base,
  format: 'diffusers',
  key: `${base}-${overrides.variant ?? 'main'}`,
  name: `${base} model`,
  type: 'main',
  ...overrides,
});
const lora = (key: string, base: string): LoraModelConfig => ({ base, key, name: key, type: 'lora' });
const gemini: ExternalImageGeneratorModelConfig = {
  base: 'external',
  capabilities: { modes: ['txt2img'] },
  format: 'external_api',
  key: 'gemini',
  name: 'Gemini',
  provider_id: 'gemini',
  type: 'external_image_generator',
};
const sdxl = main('sdxl');
const klein = main('flux3', { variant: 'flux3_klein' });
const models = [sdxl, klein, gemini, lora('detail', 'sdxl'), lora('flux-style', 'flux')];

const valuesFor = (model: GenerateModelConfig, overrides: Partial<GenerateSettings> = {}) => ({
  ...getDefaultGenerateSettings(model),
  height: 1024,
  model,
  seed: 1,
  seedMode: 'fixed',
  steps: 25,
  width: 1024,
  ...overrides,
});

const loadedTemplates = (items: GenerationCommandDeps['templates']['items'] = []) => ({
  items,
  load: vi.fn(),
  retry: vi.fn(),
  status: 'loaded' as const,
});

const build = (model: GenerateModelConfig, overrides: Partial<GenerationCommandDeps> = {}) => {
  const context = { currentValues: valuesFor(model), isCanvasFrame: false, models };
  const deps = {
    applyPreset: vi.fn(),
    applyTemplate: vi.fn(),
    catalog: { retry: vi.fn(), status: 'loaded' as const },
    commit: vi.fn(),
    context,
    notifyInfo: vi.fn(),
    presets: [],
    readContext: () => ({ ...context, projectId: 'project-1' }),
    t,
    templates: loadedTemplates(),
    ...overrides,
  } satisfies GenerationCommandDeps;
  const commands = buildGenerationCommands(deps);
  const command = (id: string) => commands.find((candidate) => candidate.id === `generation.${id}`)!;

  return { command, deps };
};

const resolveRow = (command: PaletteArgumentCommand, argument: string) => command.resolve!(argument);

describe('buildGenerationCommands', () => {
  it('names what Enter sets, and writes the patch resolved against a fresh read', () => {
    const { command, deps } = build(sdxl);
    const steps = resolveRow(command('steps'), '30');

    expect(command('steps')).toMatchObject({ subtitle: '25', title: 'Set steps…' });
    expect(steps).toMatchObject({ subtitle: 'Currently 25', title: 'Set steps to 30' });
    expect(steps.disabled).toBeUndefined();

    steps.run();
    expect(deps.commit).toHaveBeenCalledWith({
      patch: { steps: 30 },
      projectId: 'project-1',
      title: 'Steps set to 30',
    });
  });

  it('titles a snapped size with the size it applies and notes the adjustment', () => {
    const { command, deps } = build(sdxl);
    const size = resolveRow(command('size'), '1210x830');

    expect(size).toMatchObject({
      subtitle: 'Adjusted to fit the model · currently 1024×1024',
      title: 'Set size to 1208×832',
    });

    size.run();
    expect(deps.commit).toHaveBeenCalledWith(
      expect.objectContaining({
        patch: expect.objectContaining({ height: 832, width: 1208 }),
        title: 'Size set to 1208×832',
      })
    );
  });

  it('explains an argument it cannot apply in a row that runs nothing', () => {
    const { command, deps } = build(sdxl);
    const fixedSizes = {
      ...gemini,
      capabilities: {
        ...gemini.capabilities,
        aspect_ratio_sizes: {
          '1:1': { height: 1024, width: 1024 },
          '16:9': { height: 768, width: 1344 },
          '3:4': { height: 1152, width: 864 },
          '9:16': { height: 1344, width: 768 },
        },
      },
    };
    const rows = [
      resolveRow(command('steps'), ''),
      resolveRow(command('steps'), '2.5'),
      resolveRow(build(klein).command('guidance'), '6'),
      resolveRow(build(gemini).command('steps'), '30'),
      resolveRow(
        build(fixedSizes, {
          context: { currentValues: valuesFor(fixedSizes), isCanvasFrame: false, models: [fixedSizes] },
        }).command('size'),
        'big'
      ),
    ];

    expect(rows.map((row) => [row.disabled, row.title])).toEqual([
      [true, 'Steps: enter a whole number, 1 or more'],
      [true, 'Steps: enter a whole number, 1 or more'],
      [true, 'FLUX.3 Klein samples without CFG. Set CFG Scale to 1, or use FLUX.3 Klein Base for CFG.'],
      [true, 'Steps: not used by Gemini'],
      [true, 'Size: enter width×height or a ratio like 16:9; the model takes 1024×1024, 1344×768, 864×1152 and 1 more'],
    ]);

    for (const row of rows) {
      row.run();
    }
    expect(deps.commit).not.toHaveBeenCalled();
  });

  it('tells why instead of writing when the values changed after the row was built', () => {
    const notifyInfo = vi.fn();
    const { command, deps } = build(sdxl, {
      notifyInfo,
      readContext: () => ({ currentValues: valuesFor(gemini), isCanvasFrame: false, models, projectId: 'project-1' }),
    });

    resolveRow(command('steps'), '30').run();
    expect(deps.commit).not.toHaveBeenCalled();
    expect(notifyInfo).toHaveBeenCalledWith('Steps: not used by Gemini');
  });

  it('offers the compatible LoRAs to add, or says why there are none', () => {
    const { command, deps } = build(sdxl);
    const stage = command('addLora').stage!;

    expect(command('addLora').aliases).toEqual(['add concept', 'add lora', 'concept', 'lora']);
    expect(stage.closesOnApply).toBe(true);
    expect(stage.options.map((option) => [option.label, option.subtitle])).toEqual([['detail', 'SDXL']]);

    void stage.options[0]?.apply();
    expect(deps.commit).toHaveBeenCalledWith(
      expect.objectContaining({
        patch: { loras: [expect.objectContaining({ model: expect.objectContaining({ key: 'detail' }) })] },
        title: 'Added concept detail',
      })
    );
    expect(build(gemini).command('addLora').stage).toMatchObject({
      emptyMessage: 'No compatible concepts for Gemini',
      options: [],
    });
  });

  it('applies presets and templates through their own functions, marking the current template', () => {
    const preset = { id: 'portrait', label: 'Portrait', values: {} };
    const template = { id: 'film', name: 'Film', negativePrompt: '', positivePrompt: '{prompt}, film grain' };
    const context = {
      currentValues: valuesFor(sdxl, { promptTemplate: template }),
      isCanvasFrame: false,
      models,
    };
    const { command, deps } = build(sdxl, { context, presets: [preset], templates: loadedTemplates([template]) });

    void command('applyPreset').stage?.options[0]?.apply();
    void command('applyTemplate').stage?.options[0]?.apply();
    expect(deps.applyPreset).toHaveBeenCalledWith(preset);
    expect(deps.applyTemplate).toHaveBeenCalledWith(template);
    expect(command('applyTemplate')).toMatchObject({ stage: { options: [{ isCurrent: true }] }, subtitle: 'Film' });
    expect(build(sdxl).command('applyPreset').stage).toMatchObject({
      emptyMessage: 'No presets saved yet',
      options: [],
    });
  });

  it('waits for the loads its rows need, and turns a failed load into a retry', () => {
    const catalog = { retry: vi.fn(), status: 'error' as const };
    const templates = { ...loadedTemplates(), status: 'error' as const };
    const noCatalog = { currentValues: valuesFor(sdxl), isCanvasFrame: false, models: [] };
    const { command } = build(sdxl, { catalog, context: noCatalog, templates });
    const steps = resolveRow(command('steps'), '30');

    expect(steps).toMatchObject({ keepOpen: true, title: "Couldn't load models. Retry" });
    expect(steps.disabled).toBeUndefined();
    steps.run();
    expect(catalog.retry).toHaveBeenCalledTimes(1);
    for (const id of ['scheduler', 'addLora', 'applyPreset']) {
      expect(command(id).stage).toMatchObject({
        emptyMessage: "Couldn't load models. Retry",
        retryEmpty: catalog.retry,
      });
    }
    expect(command('applyTemplate').stage).toMatchObject({
      emptyMessage: "Couldn't load prompt templates. Retry",
      retryEmpty: templates.retry,
    });
    expect(command('applyTemplate').onReach).toBe(templates.load);

    const loading = build(sdxl, {
      catalog: { retry: vi.fn(), status: 'loading' },
      presets: [{ id: 'portrait', label: 'Portrait', values: {} }],
      templates: { ...loadedTemplates(), status: 'loading' },
    });

    expect(loading.command('applyPreset').stage).toMatchObject({
      emptyMessage: 'Models are still loading…',
      options: [],
    });
    expect(loading.command('applyTemplate').stage).toMatchObject({
      emptyMessage: 'Loading prompt templates…',
      options: [],
    });
  });
});
