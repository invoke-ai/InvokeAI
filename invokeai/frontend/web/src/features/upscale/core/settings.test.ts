import type { GenerateLora, VaeModelConfig } from '@features/generation/contracts';
import type { ModelConfig } from '@features/models';

import { getSchedulerOptions } from '@features/generation/settings';
import {
  resetArchitectureCapabilities,
  setArchitectureCapabilities,
} from '@features/models/core/architectureCapabilities';
import {
  architectureCapabilitiesFixture,
  seedArchitectureCapabilities,
} from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import type { UpscaleWidgetValues } from './types';

import {
  clearDeletedUpscaleInput,
  createDefaultUpscaleWidgetValues,
  getModelOnlyUpscalePlan,
  isUpscaleBatchCountFixed,
  resolveUpscaleSubmissionValues,
  getUpscaleOutputDimensions,
  getUpscaleValidationIssues,
  getUpscaleValidationReasons,
  normalizeUpscaleWidgetValues,
  readsUpscalePrompt,
  spandrelAutoscaleDimension,
  upscaleDenoiseDimension,
  isTileControlNetCandidate,
  selectUpscaleMainModel,
  selectUpscaleSrModel,
  syncUpscaleWidgetValuesWithModels,
  UPSCALE_PRESETS,
  upscaleSchedulerOptions,
} from './settings';

seedArchitectureCapabilities();

const model = (key: string, type: string, base: string, name = key): ModelConfig => ({
  base,
  file_size: 1,
  format: 'checkpoint',
  hash: `${key}-hash`,
  key,
  name,
  path: key,
  source: key,
  source_type: 'path',
  type,
  ...(type === 'clip_embed' ? { variant: 'large' } : {}),
});

const MODELS = [
  model('sd15', 'main', 'sd-1'),
  model('spandrel', 'spandrel_image_to_image', 'any'),
  model('tile', 'controlnet', 'sd-1', 'ControlNet Tile'),
  model('lora', 'lora', 'sd-1'),
  model('vae', 'vae', 'sd-1'),
];

describe('upscale settings', () => {
  it('preserves the legacy defaults and named presets', () => {
    expect(createDefaultUpscaleWidgetValues()).toMatchObject({
      batchCount: 1,
      cfgScale: 2,
      creativity: 0,
      negativePromptHeightPx: 56,
      positivePromptHeightPx: 96,
      scale: 4,
      scheduler: 'kdpm_2',
      seedMode: 'random',
      steps: 30,
      structure: 0,
      tileOverlap: 128,
      tileSize: 1024,
    });
    expect(UPSCALE_PRESETS).toEqual({
      artistic: { creativity: 8, structure: -5 },
      balanced: { creativity: 0, structure: 0 },
      conservative: { creativity: -5, structure: 5 },
      creative: { creativity: 5, structure: -2 },
    });
  });

  it('reads the seed mode saved before modes existed from the random toggle', () => {
    expect(normalizeUpscaleWidgetValues({ shouldRandomizeSeed: false })?.seedMode).toBe('fixed');
    expect(normalizeUpscaleWidgetValues({ shouldRandomizeSeed: true })?.seedMode).toBe('random');
    expect(normalizeUpscaleWidgetValues({ seedMode: 'decrement', shouldRandomizeSeed: true })?.seedMode).toBe(
      'decrement'
    );
    expect(normalizeUpscaleWidgetValues({})?.seedMode).toBe('random');
  });

  it('reads values saved before FLUX.2 and Qwen Image with their encoders unset, and checks the type of saved ones', () => {
    const mistral = { ...model('m', 'mistral_encoder', 'any'), variant: 'mistral3_24b' };

    expect(normalizeUpscaleWidgetValues({ t5EncoderModel: null })).toMatchObject({
      mistralEncoderModel: null,
      qwenVlEncoderModel: null,
    });
    expect(normalizeUpscaleWidgetValues({ mistralEncoderModel: mistral, qwenVlEncoderModel: mistral })).toMatchObject({
      mistralEncoderModel: { key: 'm' },
      qwenVlEncoderModel: null,
    });
  });

  it('keeps a saved Text LLM that serves as the encoder through a role, and drops one without the role', () => {
    const textLlm = {
      ...model('llm', 'text_llm', 'any'),
      roles: [{ type: 'qwen3_encoder', variant: 'qwen3_4b' }],
    };

    expect(normalizeUpscaleWidgetValues({ qwen3EncoderModel: textLlm })).toMatchObject({
      qwen3EncoderModel: { key: 'llm', type: 'text_llm' },
    });
    expect(normalizeUpscaleWidgetValues({ qwen3EncoderModel: { ...textLlm, roles: [] } })).toMatchObject({
      qwen3EncoderModel: null,
    });
  });

  it('normalizes partial persisted values and calculates multiple-of-eight output dimensions', () => {
    expect(
      normalizeUpscaleWidgetValues({ negativePromptHeightPx: 4, positivePrompt: 'detail', positivePromptHeightPx: 999 })
    ).toMatchObject({
      negativePromptHeightPx: 56,
      positivePrompt: 'detail',
      positivePromptHeightPx: 360,
      scale: 4,
      tileSize: 1024,
    });
    expect(
      getUpscaleOutputDimensions(
        { height: 101, width: 203 },
        { mode: 'refine', model: MODELS[0] as never, scale: 2.5, srFactor: 4, upscaleModel: null }
      )
    ).toEqual({
      height: 248,
      width: 504,
    });
  });

  it('reconciles required models, refreshes configs, and removes incompatible selections', () => {
    const defaults = createDefaultUpscaleWidgetValues(MODELS);
    const stale = {
      ...defaults,
      loras: [
        { isEnabled: true, model: model('missing', 'lora', 'sd-1') as GenerateLora['model'], weight: 1 },
        { isEnabled: true, model: model('lora', 'lora', 'sd-1', 'Old name') as GenerateLora['model'], weight: 0.5 },
      ],
      vae: model('vae', 'vae', 'sd-1', 'Old VAE') as VaeModelConfig,
    };
    const synced = syncUpscaleWidgetValuesWithModels(stale, MODELS);

    expect(synced.model?.key).toBe('sd15');
    expect(synced.upscaleModel?.key).toBe('spandrel');
    expect(synced.tileControlnetModel?.key).toBe('tile');
    expect(synced.loras).toHaveLength(1);
    expect(synced.loras[0]?.model.name).toBe('lora');
    expect(synced.vae?.name).toBe('vae');
  });

  it('validates required fields and ranges and clears a deleted input image', () => {
    const defaults = createDefaultUpscaleWidgetValues();

    expect(getUpscaleValidationReasons({ ...defaults, cfgScale: 0.5, scale: 17 })).toEqual(
      expect.arrayContaining([
        'Upscale needs an input image. Upload one or send one from Gallery.',
        'Scale must be between 1 and 16.',
        'CFG scale must be between 1 and 100.',
      ])
    );

    const values = { ...defaults, inputImage: { height: 10, image_name: 'delete.png', width: 10 } };

    expect(clearDeletedUpscaleInput(values, new Set(['delete.png'])).inputImage).toBeNull();
  });
});

describe('architecture-driven validation', () => {
  const upscaleReady = (models: ModelConfig[]) => ({
    ...createDefaultUpscaleWidgetValues(models),
    inputImage: { height: 64, image_name: 'in.png', width: 64 },
  });

  it('keeps a stored CFG rescale and loads projects saved before it with it off', () => {
    expect(normalizeUpscaleWidgetValues({ cfgRescaleMultiplier: 0.7 })?.cfgRescaleMultiplier).toBe(0.7);
    expect(normalizeUpscaleWidgetValues({ clipSkip: 0 })?.cfgRescaleMultiplier).toBe(0);
  });

  it('checks the CFG rescale range only where the field is shown', () => {
    const values = {
      ...upscaleReady([model('main', 'main', 'sdxl'), model('spandrel', 'spandrel_image_to_image', 'any')]),
      cfgRescaleMultiplier: 1,
    };

    expect(getUpscaleValidationReasons(values)).toContain('CFG rescale must be between 0 and 0.99.');

    setArchitectureCapabilities(
      architectureCapabilitiesFixture.map((row) =>
        row.base === 'sdxl' ? { ...row, features: { ...row.features, supports_cfg_rescale: false } } : row
      )
    );

    expect(getUpscaleValidationReasons(values)).not.toContain('CFG rescale must be between 0 and 0.99.');
  });

  it('does not demand a tile ControlNet for an architecture that has none', () => {
    const values = upscaleReady([
      model('main', 'main', 'flux'),
      model('spandrel', 'spandrel_image_to_image', 'any'),
      model('t5', 't5_encoder', 'any'),
      model('clip', 'clip_embed', 'any'),
      model('fluxvae', 'vae', 'flux'),
    ]);

    expect(getUpscaleValidationReasons(values)).toEqual([]);
    expect(values.tileControlnetModel).toBeNull();
  });

  it("refuses an architecture the backend does not describe, rather than guess its node's grid", () => {
    const values = upscaleReady([
      model('main', 'main', 'flux'),
      model('spandrel', 'spandrel_image_to_image', 'any'),
      model('t5', 't5_encoder', 'any'),
      model('clip', 'clip_embed', 'any'),
      model('fluxvae', 'vae', 'flux'),
    ]);

    setArchitectureCapabilities(architectureCapabilitiesFixture.filter((row) => row.base !== 'flux'));

    expect(getUpscaleValidationIssues(values)).toContainEqual({
      message: 'The backend does not describe the FLUX.1 architecture, so Upscale cannot run it.',
      section: 'generation',
    });
  });

  it('blocks a FLUX.1 Diffusers main, which the FLUX.1 loader cannot run, in the generation section', () => {
    const values = upscaleReady([
      { ...model('main', 'main', 'flux'), format: 'diffusers' } as ModelConfig,
      model('spandrel', 'spandrel_image_to_image', 'any'),
      model('t5', 't5_encoder', 'any'),
      model('clip', 'clip_embed', 'any'),
      model('fluxvae', 'vae', 'flux'),
    ]);

    expect(getUpscaleValidationIssues(values)).toEqual([
      {
        message:
          'Upscale cannot run FLUX.1 models in Diffusers format. Install a checkpoint, GGUF, BnB NF4 or SDNQ version instead.',
        section: 'generation',
      },
    ]);
  });

  it('exempts a self-contained SDNQ pipeline, which ships its own parts, and asks one that lacks them for its encoders', () => {
    const submodels = Object.fromEntries(
      ['transformer', 'vae', 'text_encoder', 'tokenizer', 'text_encoder_2', 'tokenizer_2'].map((name) => [name, {}])
    );
    const complete = { ...model('main', 'main', 'flux'), format: 'sdnq_quantized', submodels } as ModelConfig;
    const { text_encoder_2: _t5, ...withoutT5 } = submodels;
    const partial = { ...complete, submodels: withoutT5 } as ModelConfig;
    const spandrel = model('spandrel', 'spandrel_image_to_image', 'any');

    expect(getUpscaleValidationReasons(upscaleReady([complete, spandrel]))).toEqual([]);
    expect(getUpscaleValidationReasons(upscaleReady([partial, spandrel]))).toEqual([
      'Upscale needs a T5 encoder for this main model.',
      'Upscale needs a CLIP Embed model for this main model.',
      'Upscale needs a VAE for this main model.',
    ]);
  });

  it('blocks the run when a required component has been uninstalled', () => {
    const installed = [
      model('main', 'main', 'flux'),
      model('spandrel', 'spandrel_image_to_image', 'any'),
      model('t5', 't5_encoder', 'any'),
      model('clip', 'clip_embed', 'any'),
      model('fluxvae', 'vae', 'flux'),
    ];
    const values = upscaleReady(installed);
    const withoutT5 = installed.filter((candidate) => candidate.key !== 't5');

    expect(getUpscaleValidationReasons(values, withoutT5)).toContain('t5 is no longer installed.');
  });
});

const withVariant = (config: ModelConfig, variant: string): ModelConfig => ({ ...config, variant }) as ModelConfig;

const QWEN3_4B = withVariant(model('qwen3-4b', 'qwen3_encoder', 'any'), 'qwen3_4b');
const QWEN3_8B = withVariant(model('qwen3-8b', 'qwen3_encoder', 'any'), 'qwen3_8b');
const QWEN3_06B = withVariant(model('qwen3-06b', 'qwen3_encoder', 'any'), 'qwen3_06b');
describe('text encoder and VAE components', () => {
  it('offers a Qwen3 4B Text LLM to Z-Image upscale through its role and refuses an 8B one', () => {
    const roleLlm = (variant: string): ModelConfig =>
      ({ ...model(`llm-${variant}`, 'text_llm', 'any'), roles: [{ type: 'qwen3_encoder', variant }] }) as ModelConfig;
    const values = (llm: ModelConfig) => ({
      ...createDefaultUpscaleWidgetValues([
        model('spandrel', 'spandrel_image_to_image', 'any'),
        model('z', 'main', 'z-image'),
        model('flux-vae', 'vae', 'flux'),
        llm,
      ]),
      inputImage: { height: 64, image_name: 'in.png', width: 64 },
    });

    expect(values(roleLlm('qwen3_4b')).qwen3EncoderModel?.key).toBe('llm-qwen3_4b');
    expect(values(roleLlm('qwen3_8b')).qwen3EncoderModel).toBeNull();
  });

  const ready = (models: ModelConfig[]) => ({
    ...createDefaultUpscaleWidgetValues(models),
    inputImage: { height: 64, image_name: 'in.png', width: 64 },
  });

  it('gives each architecture the Qwen3 its loader reads and the VAE it decodes with', () => {
    const shared = [model('spandrel', 'spandrel_image_to_image', 'any'), QWEN3_06B, QWEN3_4B];
    const zImage = ready([
      model('z', 'main', 'z-image'),
      ...shared,
      model('anima-vae', 'vae', 'qwen-image'),
      model('flux-vae', 'vae', 'flux'),
    ]);
    const anima = ready([
      withVariant(model('a', 'main', 'anima'), 'anima_qwen3'),
      ...shared,
      model('flux-vae', 'vae', 'flux'),
      model('anima-vae', 'vae', 'qwen-image'),
    ]);

    expect([zImage.qwen3EncoderModel?.key, zImage.vae?.key]).toEqual(['qwen3-4b', 'flux-vae']);
    expect([anima.qwen3EncoderModel?.key, anima.vae?.key]).toEqual(['qwen3-06b', 'anima-vae']);
    expect(getUpscaleValidationReasons(zImage)).toEqual([]);
    expect(getUpscaleValidationReasons(anima)).toEqual([]);
  });

  it('names a missing Qwen3 encoder rather than failing in the loader', () => {
    const values = ready([
      model('z', 'main', 'z-image'),
      model('spandrel', 'spandrel_image_to_image', 'any'),
      QWEN3_06B,
    ]);

    expect(getUpscaleValidationReasons(values)).toEqual([
      'Upscale needs a Qwen3 4B encoder for this main model.',
      'Upscale needs a VAE for this main model.',
    ]);
  });

  it('gives each FLUX.2 the encoder its loader takes: Klein the Qwen3 of its size, [dev] a Mistral', () => {
    const ministral = withVariant(model('ministral', 'mistral_encoder', 'any'), 'ministral3_3b');
    const mistral = withVariant(model('mistral', 'mistral_encoder', 'any'), 'mistral3_24b');
    const shared = [
      model('spandrel', 'spandrel_image_to_image', 'any'),
      model('flux2-vae', 'vae', 'flux2'),
      QWEN3_8B,
      QWEN3_06B,
      QWEN3_4B,
      ministral,
      mistral,
    ];
    const pick = (variant: string) => ready([withVariant(model('f', 'main', 'flux2'), variant), ...shared]);

    expect(
      ['klein_4b', 'klein_4b_base', 'klein_9b', 'klein_9b_base', 'dev'].map((variant) => [
        pick(variant).qwen3EncoderModel?.key ?? null,
        pick(variant).mistralEncoderModel?.key ?? null,
      ])
    ).toEqual([
      ['qwen3-4b', null],
      ['qwen3-4b', null],
      ['qwen3-8b', null],
      ['qwen3-8b', null],
      [null, 'mistral'],
    ]);
    expect(getUpscaleValidationReasons(pick('klein_9b'))).toEqual([]);
    expect(getUpscaleValidationReasons(pick('dev'))).toEqual([]);
  });
});

describe('picking a main model', () => {
  const MODELS_BY_BASE = [
    model('sd15', 'main', 'sd-1'),
    model('flux', 'main', 'flux'),
    model('z-turbo', 'main', 'z-image'),
    withVariant(model('z-base', 'main', 'z-image'), 'zbase'),
    withVariant(model('anima', 'main', 'anima'), 'anima_qwen3'),
    withVariant(model('anima-38', 'main', 'anima'), 'anima_qwen35'),
    withVariant(model('krea2-turbo', 'main', 'krea-2'), 'krea2_turbo'),
    withVariant(model('krea2-raw', 'main', 'krea-2'), 'krea2_base'),
    withVariant(model('klein', 'main', 'flux2'), 'klein_4b'),
    withVariant(model('klein-base', 'main', 'flux2'), 'klein_9b_base'),
    withVariant(model('flux2-dev', 'main', 'flux2'), 'dev'),
    withVariant(model('qwen', 'main', 'qwen-image'), 'generate'),
  ];
  const cfgAfterPicking = (key: string) =>
    selectUpscaleMainModel(
      { ...createDefaultUpscaleWidgetValues(MODELS_BY_BASE), cfgScale: 3 },
      MODELS_BY_BASE.find((candidate) => candidate.key === key) as never,
      MODELS_BY_BASE
    ).cfgScale;

  it('runs Z-Image and Anima at the CFG their model is served with', () => {
    expect(['z-turbo', 'z-base', 'anima', 'anima-38'].map(cfgAfterPicking)).toEqual([1, 4, 4.5, 6]);
  });

  it('refuses to run without the served table, rather than compile its fallbacks', () => {
    const turbo = selectUpscaleMainModel(
      {
        ...createDefaultUpscaleWidgetValues(MODELS_BY_BASE),
        inputImage: { height: 8, image_name: 'in.png', width: 8 },
      },
      MODELS_BY_BASE[2] as never,
      MODELS_BY_BASE
    );

    resetArchitectureCapabilities();

    expect(getUpscaleValidationReasons(turbo)).toEqual([
      'Model capabilities are not available. Upscale is blocked until they load; if this persists, retry from the Upscale panel.',
    ]);
  });
});

describe('schedulers per architecture', () => {
  it('offers only the schedulers that start where Creativity puts the pass', () => {
    const offered = (base: string) =>
      upscaleSchedulerOptions(model(base, 'main', base) as never).map((option) => option.value);

    expect(offered('flux')).toEqual(['euler', 'heun', 'lcm']);
    expect(offered('z-image')).toEqual(['euler', 'heun', 'lcm']);
    expect(offered('anima')).toEqual(['euler', 'heun', 'dpmpp_2m', 'dpmpp_2m_sde', 'er_sde', 'lcm']);
    // `krea2_denoise` and `qwen_image_denoise` have no scheduler input.
    expect(offered('krea-2')).toEqual(['euler']);
    expect(offered('qwen-image')).toEqual(['euler']);
    expect(offered('flux2')).toEqual(['euler']);
    expect(offered('sdxl')).toEqual(
      getSchedulerOptions(model('sdxl', 'main', 'sdxl') as never).map((option) => option.value)
    );
  });
});

describe('tile ControlNet per architecture', () => {
  const zImage = { base: 'z-image' };
  const tile = model('zt', 'controlnet', 'z-image', 'Z-Image ControlNet Tile');
  const union = model('zu', 'controlnet', 'z-image', 'Z-Image ControlNet Union');

  it("accepts only Z-Image's tile model: its Union has no tile mode", () => {
    expect(isTileControlNetCandidate(tile, zImage)).toBe(true);
    expect(isTileControlNetCandidate(union, zImage)).toBe(false);
    expect(isTileControlNetCandidate(model('su', 'controlnet', 'sdxl', 'xinsir union'), { base: 'sdxl' })).toBe(true);
  });
});

describe('upscaleDenoiseDimension', () => {
  it('floors to the grid the architecture demands, not to the one Spandrel used', () => {
    // 1020 * 2 = 2040: a legal Spandrel size that flux_denoise rejects.
    expect(spandrelAutoscaleDimension(1020, 2)).toBe(2040);
    expect(upscaleDenoiseDimension(1020, 2, 8)).toBe(2040);
    expect(upscaleDenoiseDimension(1020, 2, 16)).toBe(2032);
  });
});

describe('upscale model-only mode', () => {
  const upscaler = (scale?: number | null) => ({
    ...model('ultrasharp', 'spandrel_image_to_image', 'any', '4x-UltraSharp'),
    type: 'spandrel_image_to_image' as const,
    ...(scale === undefined ? {} : { scale }),
  });
  const image = { height: 101, image_name: 'source.png', width: 203 };
  const modelOnly = (overrides = {}) => ({
    ...createDefaultUpscaleWidgetValues(),
    inputImage: image,
    mode: 'model-only' as const,
    upscaleModel: upscaler(4),
    ...overrides,
  });

  it('opens projects saved before modes, and anything unknown, in Refine', () => {
    expect(createDefaultUpscaleWidgetValues().mode).toBe('refine');
    expect(normalizeUpscaleWidgetValues({})?.mode).toBe('refine');
    expect(normalizeUpscaleWidgetValues({ mode: 'upscale-only' })?.mode).toBe('refine');
    expect(normalizeUpscaleWidgetValues({ mode: 'model-only' })?.mode).toBe('model-only');
    expect(normalizeUpscaleWidgetValues({ mode: 'sr-model' })?.mode).toBe('sr-model');
  });

  it('is ready with an image and an upscaler alone, even before the served table loads', () => {
    resetArchitectureCapabilities();

    try {
      expect(getUpscaleValidationReasons(modelOnly({ model: null, tileControlnetModel: null, vae: null }))).toEqual([]);
    } finally {
      seedArchitectureCapabilities();
    }
  });

  it('plans the passes the autoscale node runs and whether it resizes after them', () => {
    expect(getModelOnlyUpscalePlan(4, 2)).toEqual({ kind: 'passes', passes: 1, resizes: true });
    expect(getModelOnlyUpscalePlan(4, 4)).toEqual({ kind: 'passes', passes: 1, resizes: false });
    expect(getModelOnlyUpscalePlan(4, 16)).toEqual({ kind: 'passes', passes: 2, resizes: false });
    expect(getModelOnlyUpscalePlan(2, 4)).toEqual({ kind: 'passes', passes: 2, resizes: false });
    expect(getModelOnlyUpscalePlan(2, 5)).toEqual({ kind: 'passes', passes: 3, resizes: true });
    expect(getModelOnlyUpscalePlan(1, 4)).toEqual({ kind: 'no-enlarge' });
    expect(getModelOnlyUpscalePlan(null, 4)).toBeNull();
  });

  it('runs a Model only submission once, with no prompt and a fixed seed, for the input its metadata was read from', () => {
    const draft = { negativePrompt: 'blur', negativePromptEnabled: true, positivePrompt: 'the Generate draft' };
    const values = modelOnly({ batchCount: 3, seedMode: 'increment' as const });

    expect(resolveUpscaleSubmissionValues(values, { promptDraft: draft, sourceImageName: 'source.png' })).toMatchObject(
      { batchCount: 1, negativePrompt: '', positivePrompt: '', seedMode: 'fixed' }
    );
    expect(resolveUpscaleSubmissionValues(values, { promptDraft: draft, sourceImageName: 'earlier.png' })).toBeNull();
    expect(resolveUpscaleSubmissionValues(values, { promptDraft: draft, sourceImageName: undefined })).toBeNull();
  });

  it('fixes the iteration count only for the one-model modes, saved values included', () => {
    expect(isUpscaleBatchCountFixed({ batchCount: 3, mode: 'model-only' })).toBe(true);
    expect(isUpscaleBatchCountFixed({ batchCount: 3, mode: 'sr-model' })).toBe(true);
    expect(isUpscaleBatchCountFixed({ batchCount: 3, mode: 'refine' })).toBe(false);
    expect(isUpscaleBatchCountFixed({ batchCount: 3 })).toBe(false);
  });
});

describe('upscale SR model mode', () => {
  const srModel = (key: string, format: string) => ({
    ...model(key, 'kandinsky_image_sr', 'any', `Kandinsky ImageSR ${format}`),
    format,
    type: 'kandinsky_image_sr' as const,
  });
  const fluxVae = { ...model('flux-vae', 'vae', 'flux'), type: 'vae' as const };
  const flux2Vae = { ...model('flux2-vae', 'vae', 'flux2'), type: 'vae' as const };
  const image = { height: 101, image_name: 'source.png', width: 203 };
  const srValues = (overrides: Partial<UpscaleWidgetValues> = {}): UpscaleWidgetValues => ({
    ...createDefaultUpscaleWidgetValues(),
    inputImage: image,
    mode: 'sr-model',
    srModel: srModel('sr', 'diffusers'),
    ...overrides,
  });

  it('opens values saved before SR model at the node defaults, and drops a saved model of another type', () => {
    expect(normalizeUpscaleWidgetValues({ mode: 'model-only' })).toMatchObject({
      srCreativity: 4,
      srFactor: 4,
      srModel: null,
      srVae: null,
    });
    expect(
      normalizeUpscaleWidgetValues({ srModel: model('spandrel', 'spandrel_image_to_image', 'any') })?.srModel
    ).toBe(null);
  });

  it('runs a Diffusers folder on its own VAE and a transformer-only build only with a FLUX.1 VAE, without the served table', () => {
    resetArchitectureCapabilities();

    try {
      const gguf = srModel('sr-gguf', 'gguf_quantized');

      expect(getUpscaleValidationReasons(srValues({ model: null, upscaleModel: null, vae: null }))).toEqual([]);
      expect(getUpscaleValidationReasons(srValues({ srModel: gguf }))).toEqual([
        'Kandinsky ImageSR gguf_quantized holds only the transformer and needs a FLUX.1 VAE.',
      ]);
      expect(getUpscaleValidationReasons(srValues({ srModel: gguf, srVae: flux2Vae }))).toEqual([
        'flux2-vae is not a FLUX.1 VAE.',
      ]);
      expect(getUpscaleValidationReasons(srValues({ srModel: gguf, srVae: fluxVae }))).toEqual([]);
      expect(getUpscaleValidationReasons(srValues({ srModel: null }))).toEqual([
        'Upscale needs a Kandinsky ImageSR model.',
      ]);
    } finally {
      seedArchitectureCapabilities();
    }
  });

  it('judges the VAE need by the installed record, and blocks a model or VAE that was uninstalled', () => {
    // Stored as Diffusers, re-identified since as a GGUF build.
    const stored = srModel('sr', 'diffusers');
    const installed = [srModel('sr', 'gguf_quantized'), fluxVae];

    expect(getUpscaleValidationReasons(srValues({ srModel: stored }), installed)).toEqual([
      'Kandinsky ImageSR gguf_quantized holds only the transformer and needs a FLUX.1 VAE.',
    ]);
    expect(getUpscaleValidationReasons(srValues({ srModel: stored, srVae: fluxVae }), [installed[0]!])).toEqual([
      'flux-vae is no longer installed.',
    ]);
    expect(getUpscaleValidationReasons(srValues({ srModel: stored }), [fluxVae])).toEqual([
      'Kandinsky ImageSR diffusers is no longer installed.',
    ]);
  });

  it('accepts Scale 1, 2 or 4 and Creativity 0 to 8 in whole steps', () => {
    expect(getUpscaleValidationReasons(srValues({ srCreativity: 0, srFactor: 1 }))).toEqual([]);
    expect(getUpscaleValidationReasons(srValues({ srCreativity: 8, srFactor: 2 }))).toEqual([]);
    expect(getUpscaleValidationReasons(srValues({ srCreativity: 2.5, srFactor: 3 }))).toEqual([
      'Scale must be 1, 2 or 4.',
      'Creativity must be a whole number between 0 and 8.',
    ]);
    expect(getUpscaleValidationReasons(srValues({ srCreativity: 9 }))).toEqual([
      'Creativity must be a whole number between 0 and 8.',
    ]);
  });

  it('sizes the result at the factor exactly, and refuses a canvas larger than an image may be', () => {
    const at = (width: number, height: number, srFactor: number) =>
      srValues({ inputImage: { height, image_name: 'source.png', width }, srFactor });

    expect(getUpscaleOutputDimensions(image, srValues({ srFactor: 4 }))).toEqual({ height: 404, width: 812 });
    expect(getUpscaleOutputDimensions(image, srValues({ srFactor: 1 }))).toEqual({ height: 101, width: 203 });
    // 9456² = 89,415,936 fits under PIL's 89,478,485; 9460² does not.
    expect(getUpscaleValidationReasons(at(2364, 2364, 4))).toEqual([]);
    expect(getUpscaleValidationReasons(at(2365, 2365, 4))).toEqual([
      'A 9,460 × 9,460 result is larger than the 89,478,485 pixels an image may have. Use a lower scale or a smaller input.',
    ]);
    // A 400 × 88,000 result, but the 100 px side is padded to one 256 px input tile: a 1,024 × 88,000 canvas.
    expect(getUpscaleValidationReasons(at(100, 22_000, 4))).toEqual([
      'Sides shorter than one tile (1024 px ÷ Scale) are padded, so at 4× the model works on a 1,024 × 88,000 ' +
        'canvas, larger than the 89,478,485 pixels an image may have. Use a lower scale or a smaller input.',
    ]);
    expect(getUpscaleValidationReasons(at(100, 22_000, 2))).toEqual([]);
    // At 1× a lower scale is no way out.
    expect(getUpscaleValidationReasons(at(9460, 9460, 1))).toEqual([
      'A 9,460 × 9,460 result is larger than the 89,478,485 pixels an image may have. Use a smaller input.',
    ]);
  });

  it('refreshes the SR model from the catalog and picks a FLUX.1 VAE only for a build that needs one', () => {
    const gguf = srModel('sr-gguf', 'gguf_quantized');
    const diffusers = srModel('sr-diffusers', 'diffusers');
    const catalog = [flux2Vae, fluxVae, gguf, diffusers];

    expect(
      syncUpscaleWidgetValuesWithModels(srValues({ srModel: { ...gguf, name: 'Old name' }, srVae: null }), catalog)
    ).toMatchObject({ srModel: { key: 'sr-gguf', name: gguf.name }, srVae: { key: 'flux-vae' } });
    expect(syncUpscaleWidgetValuesWithModels(srValues({ srModel: diffusers, srVae: null }), catalog).srVae).toBeNull();
    // A pick the Diffusers folder does not read stays for the next transformer-only build.
    expect(syncUpscaleWidgetValuesWithModels(srValues({ srModel: diffusers, srVae: fluxVae }), catalog).srVae).toBe(
      fluxVae
    );
    expect(
      syncUpscaleWidgetValuesWithModels(srValues({ srModel: srModel('gone', 'diffusers') }), catalog).srModel
    ).toBe(gguf);
  });

  it('stores the FLUX.1 VAE with a picked transformer-only build, so the stored values Invoke checks are ready', () => {
    const gguf = srModel('sr-gguf', 'gguf_quantized');
    const catalog = [flux2Vae, fluxVae, gguf];
    const picked = { ...srValues({ srVae: null }), ...selectUpscaleSrModel(srValues({ srVae: null }), gguf, catalog) };

    expect(picked.srVae).toBe(fluxVae);
    expect(getUpscaleValidationReasons(picked, catalog)).toEqual([]);
    expect(selectUpscaleSrModel(srValues(), srModel('sr', 'diffusers'), catalog).srVae).toBeNull();
  });

  it('runs an SR model submission once, with no prompt and a fixed seed, for the input its metadata was read from', () => {
    const draft = { negativePrompt: 'blur', negativePromptEnabled: true, positivePrompt: 'the Generate draft' };
    const values = srValues({ batchCount: 3, seedMode: 'increment' });

    expect(readsUpscalePrompt(values as unknown as Record<string, unknown>)).toBe(false);
    expect(resolveUpscaleSubmissionValues(values, { promptDraft: draft, sourceImageName: 'source.png' })).toMatchObject(
      { batchCount: 1, negativePrompt: '', positivePrompt: '', seedMode: 'fixed' }
    );
    expect(resolveUpscaleSubmissionValues(values, { promptDraft: draft, sourceImageName: 'earlier.png' })).toBeNull();
  });
});
