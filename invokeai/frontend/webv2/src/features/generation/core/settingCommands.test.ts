import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { SEED_MAX } from '@platform/core/seed';
import { describe, expect, it } from 'vitest';

import type {
  ExternalImageGeneratorModelConfig,
  GenerateModelConfig,
  GenerateSettings,
  LoraModelConfig,
  MainModelConfig,
} from './types';

import { getDefaultGenerateSettings, getGenerateInvocationIssues } from './baseGenerationPolicies';
import {
  describeGenerateSettingCommands,
  type GenerateSettingCommandContext,
  type GenerateSettingCommandId,
  getAddableConcepts,
  resolveAddConceptCommand,
  resolveGenerateSettingCommand,
} from './settingCommands';

seedArchitectureCapabilities();

const main = (base: string, overrides: Partial<MainModelConfig> = {}): MainModelConfig => ({
  base,
  format: 'diffusers',
  key: `${base}-${overrides.variant ?? 'main'}`,
  name: `${base} model`,
  type: 'main',
  ...overrides,
});
const external = (
  key: string,
  capabilities: ExternalImageGeneratorModelConfig['capabilities']
): ExternalImageGeneratorModelConfig => ({
  base: 'external',
  capabilities: { modes: ['txt2img'], ...capabilities },
  format: 'external_api',
  key,
  name: key,
  provider_id: 'gemini',
  type: 'external_image_generator',
});
const lora = (key: string, base: string): LoraModelConfig => ({ base, key, name: key, type: 'lora' });

const sdxl = main('sdxl');
const flux2 = main('flux2');
const ideogram = main('ideogram-4');
const klein = main('flux3', { variant: 'flux3_klein' });
const gemini = external('gemini', {
  resolution_presets: [
    { aspect_ratio: '1:1', height: 1024, image_size: '1K', label: 'Square', width: 1024 },
    { aspect_ratio: '16:9', height: 1152, image_size: '2K', label: 'Landscape', width: 2048 },
  ],
});
const freeForm = external('free-form', { max_image_size: { height: 1536, width: 1536 } });
const sdxlLora = lora('sdxl-lora', 'sdxl');
const models = [sdxl, flux2, ideogram, klein, gemini, freeForm, sdxlLora, lora('flux-lora', 'flux')];

const contextFor = (
  model: GenerateModelConfig,
  overrides: Partial<GenerateSettings> = {},
  isCanvasFrame = false
): GenerateSettingCommandContext => ({
  currentValues: { ...getDefaultGenerateSettings(model), seed: 1, seedMode: 'fixed', ...overrides, model },
  isCanvasFrame,
  models,
});

const resolve = (id: GenerateSettingCommandId, argument: string, context: GenerateSettingCommandContext) =>
  resolveGenerateSettingCommand(id, argument, context);

describe('describeGenerateSettingCommands', () => {
  it('offers only what the model reads, with its range and guidance name', () => {
    const byId = (model: GenerateModelConfig) =>
      Object.fromEntries(describeGenerateSettingCommands(contextFor(model)).map((state) => [state.id, state]));

    expect(byId(sdxl)).toMatchObject({
      guidance: { label: 'CFG', range: { max: 100, min: 1 }, status: 'available' },
      steps: { range: { max: Number.MAX_SAFE_INTEGER, min: 1 }, status: 'available' },
    });
    expect(byId(flux2).guidance).toMatchObject({ label: 'Guidance', range: { max: 20, min: 1 } });
    expect(byId(ideogram)).toMatchObject({
      guidance: { label: 'ideogram4GuidanceScale', range: { max: 20, min: 1 } },
      steps: { range: { max: 100, min: 2 }, value: 48 },
    });
    expect(byId(gemini)).toMatchObject({
      guidance: { reason: 'notUsedByModel', status: 'unavailable' },
      scheduler: { reason: 'notUsedByModel', status: 'unavailable' },
      seed: { reason: 'notUsedByModel', status: 'unavailable' },
      size: { constraints: { kind: 'fixed' }, status: 'available' },
      steps: { reason: 'notUsedByModel', status: 'unavailable' },
    });
  });

  it('reports every command unavailable until the form could resolve its values', () => {
    const states = describeGenerateSettingCommands({ ...contextFor(sdxl), models: [] });

    expect(states.every((state) => state.status === 'unavailable' && state.reason === 'notReady')).toBe(true);
  });
});

describe('resolveGenerateSettingCommand', () => {
  it('writes the steps field the model uses and clamps to its range', () => {
    expect(resolve('steps', '30', contextFor(sdxl))).toMatchObject({ adjusted: false, patch: { steps: 30 } });
    expect(resolve('steps', '0', contextFor(sdxl))).toMatchObject({ adjusted: true, patch: { steps: 1 } });
    expect(resolve('steps', '150', contextFor(ideogram))).toMatchObject({
      adjusted: true,
      patch: { ideogram4Steps: 100 },
    });
    expect(resolve('steps', '2.5', contextFor(sdxl))).toMatchObject({ reason: 'notWholeNumber', status: 'invalid' });
    expect(resolve('steps', '1e20', contextFor(sdxl))).toMatchObject({ reason: 'notANumber', status: 'invalid' });
    expect(resolve('steps', '99999999999999999999', contextFor(sdxl))).toMatchObject({
      adjusted: true,
      patch: { steps: Number.MAX_SAFE_INTEGER },
    });
    expect(resolve('steps', '30', contextFor(gemini))).toMatchObject({
      reason: 'notUsedByModel',
      status: 'unavailable',
    });
  });

  it('clamps guidance to the range the form allows', () => {
    expect(resolve('guidance', '6.5', contextFor(sdxl))).toMatchObject({ adjusted: false, patch: { cfgScale: 6.5 } });
    expect(resolve('guidance', '30', contextFor(flux2))).toMatchObject({ adjusted: true, patch: { cfgScale: 20 } });
    expect(resolve('guidance', '0.2', contextFor(ideogram))).toMatchObject({
      adjusted: true,
      patch: { ideogram4GuidanceScale: 1 },
    });
  });

  it('reads plain decimals only', () => {
    for (const argument of ['0x10', '1e1', '7abc', '6.', 'Infinity', '']) {
      expect(resolve('guidance', argument, contextFor(sdxl))).toMatchObject({ status: 'invalid' });
    }
    expect(resolve('guidance', ' .5 ', contextFor(sdxl))).toMatchObject({ adjusted: true, patch: { cfgScale: 1 } });
    expect(resolve('guidance', '-3', contextFor(sdxl))).toMatchObject({ adjusted: true, patch: { cfgScale: 1 } });
  });

  it('reads every size notation and snaps to the model grid', () => {
    for (const argument of ['1216x832', '1216×832', '1216*832', '1216 832', '1216, 832', ' 1216 X 832 ']) {
      expect(resolve('size', argument, contextFor(sdxl))).toMatchObject({
        adjusted: false,
        patch: { height: 832, width: 1216 },
        status: 'ready',
      });
    }

    expect(resolve('size', '1210x830', contextFor(sdxl))).toMatchObject({
      adjusted: true,
      patch: { height: 832, width: 1208 },
    });
    expect(resolve('size', '1000x1000', contextFor(sdxl, { pidMode: 'native' }))).toMatchObject({
      patch: { height: 992, width: 992 },
    });
    expect(resolve('size', 'wide', contextFor(sdxl))).toMatchObject({ reason: 'unrecognizedSize', status: 'invalid' });
  });

  it('keeps the pixel area for a ratio and locks it, as the ratio picker does', () => {
    expect(resolve('size', '16:9', contextFor(sdxl, { height: 1024, width: 1024 }))).toMatchObject({
      adjusted: false,
      patch: { aspectRatioId: '16:9', aspectRatioIsLocked: true, height: 768, width: 1368 },
      value: { aspectRatioId: '16:9', isAspectRatioLocked: true },
    });
  });

  it('never leaves a lock holding a ratio the new size does not have', () => {
    const lockedSquare = { aspectRatioId: '1:1', aspectRatioIsLocked: true, aspectRatioValue: 1 } as const;

    expect(resolve('size', '1216x832', contextFor(sdxl, lockedSquare))).toMatchObject({
      patch: { aspectRatioId: 'Free', aspectRatioIsLocked: true, aspectRatioValue: 1216 / 832 },
    });
    // 1368×768 is 16:9 to the grid, so the preset keeps its name.
    expect(
      resolve('size', '1368x768', contextFor(sdxl, { aspectRatioId: '16:9', aspectRatioValue: 16 / 9 }))
    ).toMatchObject({ patch: { aspectRatioId: '16:9', aspectRatioValue: 16 / 9 } });
    expect(
      resolve('size', '1216x832', contextFor(sdxl, { aspectRatioId: 'Free', aspectRatioIsLocked: false }))
    ).toMatchObject({
      patch: { aspectRatioId: 'Free', aspectRatioIsLocked: false, aspectRatioValue: 1216 / 832 },
    });
  });

  it("moves a fixed-size provider's size to the nearest one it lists, as its size select writes it", () => {
    const sizeSelectPatch = {
      aspectRatioId: '16:9',
      aspectRatioIsLocked: true,
      aspectRatioValue: 2048 / 1152,
      externalImageSize: '2K',
      height: 1152,
      width: 2048,
    };

    expect(resolve('size', '2000x1100', contextFor(gemini))).toEqual(
      expect.objectContaining({ adjusted: true, patch: sizeSelectPatch })
    );
    expect(resolve('size', '16:9', contextFor(gemini))).toEqual(
      expect.objectContaining({ adjusted: false, patch: sizeSelectPatch })
    );
  });

  it('fixes the seed, or makes it random, within the seed range', () => {
    expect(resolve('seed', '1234', contextFor(sdxl))).toMatchObject({ patch: { seed: 1234, seedMode: 'fixed' } });
    expect(resolve('seed', 'Random', contextFor(sdxl))).toMatchObject({ patch: { seedMode: 'random' } });
    expect(resolve('seed', String(SEED_MAX + 1), contextFor(sdxl))).toMatchObject({
      range: { max: SEED_MAX, min: 0 },
      reason: 'outOfRange',
    });
  });

  it("finds a scheduler by id or label among the model's own options", () => {
    expect(resolve('scheduler', 'dpm++ 2m karras', contextFor(sdxl))).toMatchObject({
      patch: { scheduler: 'dpmpp_2m_k' },
    });
    expect(resolve('scheduler', 'EULER_A', contextFor(sdxl))).toMatchObject({ patch: { scheduler: 'euler_a' } });

    const unknown = resolve('scheduler', 'ddim', contextFor(main('z-image')));

    expect(unknown).toMatchObject({ reason: 'unknownScheduler', status: 'invalid' });
    expect(unknown.status === 'invalid' && 'options' in unknown && unknown.options.map(({ value }) => value)).toEqual([
      'euler',
      'heun',
      'lcm',
    ]);
  });

  it('adds no invocation issue: it folds in one-step fixes and refuses the rest', () => {
    const issueIds = (context: GenerateSettingCommandContext, patch: Partial<GenerateSettings> = {}) => {
      const values = { ...(context.currentValues as GenerateSettings & { model: GenerateModelConfig }), ...patch };

      return getGenerateInvocationIssues(values, {
        ...(context.isCanvasFrame ? { canvasFrame: { height: values.height, width: values.width } } : {}),
        models,
      }).map(({ id }) => id);
    };
    const cases: [GenerateSettingCommandId, string, GenerateSettingCommandContext][] = [
      ['size', '4096x4096', contextFor(freeForm)],
      ['size', '1:8', contextFor(gemini, {}, true)],
      ['size', '4000x300', contextFor(sdxl, { aspectRatioId: '16:9' }, true)],
      ['guidance', '0', contextFor(sdxl)],
      ['steps', '1', contextFor(ideogram)],
    ];

    for (const [id, argument, context] of cases) {
      const resolution = resolve(id, argument, context);

      expect(resolution.status).toBe('ready');

      if (resolution.status === 'ready') {
        expect(issueIds(context, resolution.patch).filter((issue) => !issueIds(context).includes(issue))).toEqual([]);
      }
    }

    // The provider caps the size; its fix scales it down, keeping the shape.
    expect(resolve('size', '4096x2048', contextFor(freeForm))).toMatchObject({
      adjusted: true,
      patch: { height: 768, width: 1536 },
    });
    // Step-distilled Klein refuses CFG above 1, and no fix keeps the value asked for.
    expect(resolve('guidance', '6', contextFor(klein))).toMatchObject({ reason: 'createsIssue', status: 'invalid' });
  });
});

describe('concept commands', () => {
  it('offers the compatible LoRAs not listed yet, and adds one at its default weight', () => {
    const context = contextFor(sdxl);

    expect(getAddableConcepts(context).map(({ key }) => key)).toEqual(['sdxl-lora']);
    expect(resolveAddConceptCommand('sdxl-lora', context)).toMatchObject({
      patch: { loras: [{ isEnabled: true, model: sdxlLora }] },
      status: 'ready',
    });
    expect(resolveAddConceptCommand('flux-lora', context)).toMatchObject({ reason: 'incompatible' });

    const listed = contextFor(sdxl, { loras: [{ isEnabled: true, model: sdxlLora, weight: 0.75 }] });

    expect(getAddableConcepts(listed)).toEqual([]);
    expect(resolveAddConceptCommand('sdxl-lora', listed)).toMatchObject({ reason: 'alreadyAdded' });
    expect(getAddableConcepts(contextFor(gemini))).toEqual([]);
    expect(resolveAddConceptCommand('sdxl-lora', contextFor(gemini))).toMatchObject({
      reason: 'notUsedByModel',
      status: 'unavailable',
    });
  });
});
