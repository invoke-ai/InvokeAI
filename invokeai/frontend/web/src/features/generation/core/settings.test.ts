import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import {
  getIdenticalIterationCount,
  getSeedSequenceLength,
  getSeedStep,
  planSeedSubmission,
  SEED_MAX,
  wrapSeed,
} from '@platform/core/seed';
import { describe, expect, it } from 'vitest';

import type { GenerateWidgetValues, LoraModelConfig, MainModelConfig } from './types';

import { COMPONENT_SLOTS } from './componentSlots';
import {
  calculateNewSize,
  clampDimension,
  cloneGenerateWidgetValues,
  cloneReferenceImages,
  isLoraCompatibleWithModel,
  isGenerateSettings,
  MAX_REFERENCE_IMAGE_NAME_LENGTH,
  normalizeGenerateSettings,
  normalizeReferenceImages,
  parseMossImageSkipLayers,
  syncGenerateWidgetValuesWithModels,
} from './settings';

const legacyStoredValues = {
  batchCount: 2,
  cfgRescaleMultiplier: 0,
  cfgScale: 7,
  height: 768,
  modelKey: 'legacy-model',
  negativePrompt: 'blurry',
  positivePrompt: 'a castle',
  scheduler: 'euler_a',
  seed: 123,
  shouldRandomizeSeed: false,
  steps: 30,
  width: 512,
};

seedArchitectureCapabilities();

describe('normalizeGenerateSettings', () => {
  it.each([
    [undefined, 1],
    [null, 1],
    ['4', 1],
    [0, 1],
    [10, 1],
    [1.5, 1],
    [NaN, 1],
    [Infinity, 1],
    [4, 4],
    [9, 9],
  ])('normalizes SenseNova maximum revisions %s to %s', (value, expected) => {
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, sensenovaMaxRevisions: value })?.sensenovaMaxRevisions
    ).toBe(expected);
  });

  it.each([
    [undefined, 2048],
    [null, 2048],
    ['4096', 2048],
    [511, 2048],
    [32769, 2048],
    [512.5, 2048],
    [NaN, 2048],
    [Infinity, 2048],
    [512, 512],
    [4097, 4097],
    [32768, 32768],
  ])('normalizes SenseNova critique token limit %s to %s', (value, expected) => {
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, sensenovaCritiqueTokenLimit: value })
        ?.sensenovaCritiqueTokenLimit
    ).toBe(expected);
  });

  it.each([
    [undefined, false],
    [null, false],
    ['true', false],
    [1, false],
    [false, false],
    [true, true],
  ])('normalizes SenseNova self-correction %s to %s', (value, expected) => {
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, sensenovaSelfCorrection: value })?.sensenovaSelfCorrection
    ).toBe(expected);
  });

  it.each([
    [undefined, 1],
    [null, 1],
    [0, 1],
    [-1, 1],
    [Infinity, 1],
    [NaN, 1],
    ['2.5', 1],
    [1, 1],
    [2.5, 2.5],
    [12, 12],
  ])('normalizes SenseNova image CFG %s to %s', (scale, expected) => {
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, sensenovaImageCfgScale: scale })?.sensenovaImageCfgScale
    ).toBe(expected);
  });

  it.each([
    [undefined, 3],
    [null, 3],
    [0, 3],
    [-1, 3],
    [Infinity, 3],
    [NaN, 3],
    [11, 3],
    ['4.5', 3],
    [0.1, 0.1],
    [4.5, 4.5],
    [10, 10],
  ])('normalizes SenseNova timestep shift %s to %s', (shift, expected) => {
    expect(
      normalizeGenerateSettings({
        ...legacyStoredValues,
        sensenovaTimestepShift: shift,
      })?.sensenovaTimestepShift
    ).toBe(expected);
  });

  it.each([null, 0, 0.4])('preserves saved HiDiffusion ratio values (%s)', (ratio) => {
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, hiDiffusionT1Ratio: ratio, hiDiffusionT2Ratio: ratio })
    ).toMatchObject({ hiDiffusionT1Ratio: ratio, hiDiffusionT2Ratio: ratio });
  });

  it('reads the seed mode saved before modes existed from the random toggle', () => {
    expect(normalizeGenerateSettings(legacyStoredValues)?.seedMode).toBe('fixed');
    expect(normalizeGenerateSettings({ ...legacyStoredValues, shouldRandomizeSeed: true })?.seedMode).toBe('random');
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, seedMode: 'decrement', shouldRandomizeSeed: true })?.seedMode
    ).toBe('decrement');
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, seedMode: 'bogus', shouldRandomizeSeed: true })?.seedMode
    ).toBe('random');
  });

  it('reads prompt tool model picks, defaulting projects saved before them to none', () => {
    expect(normalizeGenerateSettings(legacyStoredValues)).toMatchObject({
      expandPromptModelKey: null,
      imageToPromptModelKey: null,
    });
    expect(
      normalizeGenerateSettings({ ...legacyStoredValues, expandPromptModelKey: 'llm', imageToPromptModelKey: 7 })
    ).toMatchObject({ expandPromptModelKey: 'llm', imageToPromptModelKey: null });
  });

  it('normalizes persisted reference images and drops invalid entries', () => {
    const normalized = normalizeGenerateSettings({
      ...legacyStoredValues,
      referenceImages: [
        {
          id: 'ref-1',
          isEnabled: true,
          config: {
            type: 'qwen_image_reference_image',
            image: {
              height: 768,
              imageName: 'reference.png',
              imageUrl: '/api/v1/images/i/reference.png/full',
              queuedAt: '2026-01-01T00:00:00.000Z',
              sourceQueueItemId: 'backend-gallery',
              thumbnailUrl: '/api/v1/images/i/reference.png/thumbnail',
              width: 512,
            },
          },
        },
        { id: 'broken', isEnabled: true, config: { type: 'qwen_image_reference_image', image: { imageName: 3 } } },
      ],
    });

    expect(normalized?.referenceImages).toHaveLength(1);
    expect(normalized?.referenceImages[0]).toMatchObject({
      id: 'ref-1',
      isEnabled: true,
      config: {
        type: 'qwen_image_reference_image',
        image: { original: { image: { height: 768, image_name: 'reference.png', width: 512 } } },
      },
    });
    expect(normalized && isGenerateSettings(normalized)).toBe(true);
    expect(
      isGenerateSettings({
        ...normalized,
        referenceImages: [
          {
            ...normalized?.referenceImages[0],
            config: {
              ...normalized?.referenceImages[0]?.config,
              image: {
                height: 768,
                imageName: 'reference.png',
                imageUrl: '/full',
                queuedAt: 'now',
                sourceQueueItemId: 'queue',
                thumbnailUrl: '/thumbnail',
                width: 512,
              },
            },
          },
        ],
      })
    ).toBe(false);
  });

  it('upgrades legacy persisted values without losing the core fields', () => {
    const normalized = normalizeGenerateSettings(legacyStoredValues);

    expect(normalized).not.toBeNull();
    expect(normalized?.positivePrompt).toBe('a castle');
    expect(normalized?.width).toBe(512);
    expect(normalized?.height).toBe(768);
    expect(normalized?.aspectRatioId).toBe('2:3');
    expect(normalized?.aspectRatioIsLocked).toBe(false);
    expect(normalized?.clipSkip).toBe(0);
    expect(normalized?.colorCompensation).toBe(false);
    expect(normalized?.hiDiffusionEnabled).toBe(false);
    expect(normalized?.hiDiffusionRauNetEnabled).toBe(true);
    expect(normalized?.hiDiffusionWindowAttentionEnabled).toBe(true);
    expect(normalized?.hiDiffusionT1Ratio).toBeNull();
    expect(normalized?.hiDiffusionT2Ratio).toBeNull();
    expect(normalized?.loras).toEqual([]);
    expect(normalized?.negativePromptEnabled).toBe(true);
    expect(normalized?.negativePromptHeightPx).toBe(56);
    expect(normalized?.positivePromptHeightPx).toBe(96);
    expect(normalized?.seamlessXAxis).toBe(false);
    expect(normalized?.vae).toBeNull();
    expect(normalized?.vaePrecision).toBe('fp32');
    expect(normalized && isGenerateSettings(normalized)).toBe(true);
  });

  it('rejects values missing core fields', () => {
    expect(normalizeGenerateSettings({})).toBeNull();
    expect(normalizeGenerateSettings({ ...legacyStoredValues, seed: Number.NaN })).toBeNull();
    expect(normalizeGenerateSettings({ ...legacyStoredValues, positivePrompt: undefined })).toBeNull();
    expect(normalizeGenerateSettings(null)).toBeNull();
  });

  it('drops malformed values for the newer fields back to defaults', () => {
    const normalized = normalizeGenerateSettings({
      ...legacyStoredValues,
      aspectRatioId: 'bogus',
      hiDiffusionEnabled: 'yes',
      hiDiffusionRauNetEnabled: null,
      hiDiffusionT1Ratio: Number.NaN,
      hiDiffusionT2Ratio: 'late',
      hiDiffusionWindowAttentionEnabled: 1,
      loras: [{ isEnabled: true, model: { key: 'k', name: 'n', type: 'main' }, weight: 1 }],
      vaePrecision: 'fp64',
    });

    expect(normalized?.aspectRatioId).toBe('2:3');
    expect(normalized?.hiDiffusionEnabled).toBe(false);
    expect(normalized?.hiDiffusionRauNetEnabled).toBe(true);
    expect(normalized?.hiDiffusionWindowAttentionEnabled).toBe(true);
    expect(normalized?.hiDiffusionT1Ratio).toBeNull();
    expect(normalized?.hiDiffusionT2Ratio).toBeNull();
    expect(normalized?.loras).toEqual([]);
    expect(normalized?.vaePrecision).toBe('fp32');
  });

  it('keeps valid hosted-provider options and drops the rest back to provider defaults', () => {
    const kept = normalizeGenerateSettings({
      ...legacyStoredValues,
      externalImageSize: '2K',
      geminiTemperature: 0.5,
      geminiThinkingLevel: 'minimal',
      openaiBackground: 'opaque',
      openaiInputFidelity: 'high',
      openaiQuality: 'medium',
      seedreamOptimizePrompt: true,
      seedreamWatermark: true,
    });

    expect(kept).toMatchObject({
      externalImageSize: '2K',
      geminiTemperature: 0.5,
      geminiThinkingLevel: 'minimal',
      openaiBackground: 'opaque',
      openaiInputFidelity: 'high',
      openaiQuality: 'medium',
      seedreamOptimizePrompt: true,
      seedreamWatermark: true,
    });

    const dropped = normalizeGenerateSettings({
      ...legacyStoredValues,
      externalImageSize: '',
      geminiTemperature: 2.5,
      geminiThinkingLevel: 'max',
      openaiBackground: 'clear',
      openaiInputFidelity: 'medium',
      openaiQuality: 'ultra',
      seedreamOptimizePrompt: 'yes',
      seedreamWatermark: 1,
    });

    expect(dropped).toMatchObject({
      externalImageSize: null,
      geminiTemperature: null,
      geminiThinkingLevel: null,
      openaiBackground: 'auto',
      openaiInputFidelity: null,
      openaiQuality: 'auto',
      seedreamOptimizePrompt: false,
      seedreamWatermark: false,
    });
  });

  it('bounds the model-family tuning fields and defaults the rest', () => {
    const normalized = normalizeGenerateSettings({
      ...legacyStoredValues,
      fluxDypeExponent: 5000,
      fluxDypePreset: 'turbo',
      fluxDypeScale: -1,
      qwenImageEncoderQuantization: 'fp8',
      qwenImageShift: 3,
      zImageSeedVarianceEnabled: 'yes',
      zImageSeedVarianceRandomizePercent: 0,
      zImageSeedVarianceStrength: 9,
      zImageShift: 42,
    });

    expect(normalized).toMatchObject({
      fluxDypeExponent: 1000,
      fluxDypePreset: 'off',
      fluxDypeScale: 0,
      qwenImageEncoderQuantization: 'none',
      qwenImageShift: 3,
      zImageSeedVarianceEnabled: false,
      zImageSeedVarianceRandomizePercent: 1,
      zImageSeedVarianceStrength: 2,
      zImageShift: null,
    });
    expect(normalizeGenerateSettings(legacyStoredValues)).toMatchObject({
      fluxDypeExponent: 2,
      fluxDypePreset: 'off',
      fluxDypeScale: 2,
      qwenImageEncoderQuantization: 'none',
      qwenImageShift: null,
      zImageSeedVarianceEnabled: false,
      zImageSeedVarianceRandomizePercent: 50,
      zImageSeedVarianceStrength: 0.1,
      zImageShift: null,
    });
  });

  it('drops persisted concepts whose model is missing a base', () => {
    const normalized = normalizeGenerateSettings({
      ...legacyStoredValues,
      loras: [{ isEnabled: true, model: { key: 'lora', name: 'LoRA', type: 'lora' }, weight: 1 }],
    });

    expect(normalized?.loras).toEqual([]);
  });

  it('is idempotent across persisted-value variations', () => {
    for (let index = 0; index < 128; index += 1) {
      const first = normalizeGenerateSettings({
        ...legacyStoredValues,
        aspectRatioId: index % 3 === 0 ? 'bogus' : index % 2 === 0 ? '1:1' : 'Free',
        batchCount: (index % 20) + 1,
        cfgScale: (index % 30) / 2,
        height: 64 + ((index * 8) % 1984),
        negativePromptEnabled: index % 2 === 0,
        seed: index * 7919,
        shouldRandomizeSeed: index % 5 === 0,
        width: 64 + ((index * 16) % 1984),
      });

      expect(first).not.toBeNull();
      expect(normalizeGenerateSettings(first)).toEqual(first);
    }
  });
});

describe('the FLUX.3 prompt upsampler settings', () => {
  const upsampler = {
    base: 'any',
    key: 'pup',
    name: 'FLUX.3 Prompt Upsampler',
    supports_images: true,
    type: 'text_llm',
  };

  it('defaults a project saved without them to off with no model, and keeps what a later one stored', () => {
    expect(normalizeGenerateSettings(legacyStoredValues)).toMatchObject({
      flux3PromptUpsamplerEnabled: false,
      flux3PromptUpsamplerModel: null,
    });
    expect(
      normalizeGenerateSettings({
        ...legacyStoredValues,
        flux3PromptUpsamplerEnabled: true,
        flux3PromptUpsamplerModel: upsampler,
      })
    ).toMatchObject({ flux3PromptUpsamplerEnabled: true, flux3PromptUpsamplerModel: upsampler });
    expect(
      normalizeGenerateSettings({
        ...legacyStoredValues,
        flux3PromptUpsamplerEnabled: 'yes',
        flux3PromptUpsamplerModel: { key: 'no-name' },
      })
    ).toMatchObject({ flux3PromptUpsamplerEnabled: false, flux3PromptUpsamplerModel: null });
  });
});

describe('the Anima inpaint adapter settings', () => {
  it('defaults the weight, clamps it to the node bounds, and drops a malformed adapter', () => {
    expect(normalizeGenerateSettings(legacyStoredValues)).toMatchObject({
      animaInpaintAdapterModel: null,
      animaInpaintAdapterWeight: 1,
    });
    const adapter = { base: 'anima', cond_in_channels: 4, key: 'inpaint', name: 'Inpainting', type: 'controlnet' };
    expect(
      normalizeGenerateSettings({
        ...legacyStoredValues,
        animaInpaintAdapterModel: adapter,
        animaInpaintAdapterWeight: 12,
      })
    ).toMatchObject({ animaInpaintAdapterModel: adapter, animaInpaintAdapterWeight: 10 });
    expect(
      normalizeGenerateSettings({
        ...legacyStoredValues,
        animaInpaintAdapterModel: { key: 'no-name' },
        animaInpaintAdapterWeight: 'heavy',
      })
    ).toMatchObject({ animaInpaintAdapterModel: null, animaInpaintAdapterWeight: 1 });
  });
});

describe('the MOSS-Image skip layers', () => {
  it('parses comma-separated block indices into unique ascending ones, an empty field into none', () => {
    expect(parseMossImageSkipLayers(' 26, 22,24 ,22')).toEqual([22, 24, 26]);
    expect(parseMossImageSkipLayers('22, ')).toEqual([22]);
    expect(parseMossImageSkipLayers('')).toEqual([]);
    expect(parseMossImageSkipLayers(' , ')).toEqual([]);
  });
});

describe('Generate widget value snapshots', () => {
  const model: MainModelConfig = { base: 'flux2', key: 'model', name: 'Old Model', type: 'main' };
  const lora: LoraModelConfig = { base: 'flux2', key: 'lora', name: 'Old LoRA', type: 'lora' };
  const values: GenerateWidgetValues = {
    ...normalizeGenerateSettings(legacyStoredValues)!,
    loras: [{ isEnabled: true, model: lora, weight: 0.5 }],
    model,
    modelKey: model.key,
  };

  it('deep-clones the model and concepts', () => {
    const clone = cloneGenerateWidgetValues(values);

    expect(clone).toEqual(values);
    expect(clone.model).not.toBe(values.model);
    expect(clone.loras[0]).not.toBe(values.loras[0]);
    expect(clone.loras[0]?.model).not.toBe(values.loras[0]?.model);
  });

  it('uses current backend model records for same-key stored selections', () => {
    const currentModel = { ...model, format: 'diffusers' as const, name: 'Current Model' };
    const currentLora = { ...lora, name: 'Current LoRA' };
    const synced = syncGenerateWidgetValuesWithModels(values, [currentModel, currentLora]);

    expect(synced.model).toBe(currentModel);
    expect(synced.loras[0]?.model).toBe(currentLora);
  });

  it('does not resync cloned current model snapshots by reference alone', () => {
    const clonedValues = cloneGenerateWidgetValues(values);

    expect(syncGenerateWidgetValuesWithModels(clonedValues, [{ ...model }, { ...lora }])).toBe(clonedValues);
  });

  const SLOT_MODELS = {
    component: {
      rejected: { name: 'No base', type: 't5_encoder' },
      own: { base: 'any', name: 'T5', type: 't5_encoder' },
    },
    main: {
      rejected: { base: 'sdxl', name: 'A VAE', type: 'vae' },
      own: { base: 'sdxl', name: 'Main', type: 'main' },
    },
    vae: { rejected: { base: 'sdxl', name: 'A main', type: 'main' }, own: { base: 'sdxl', name: 'VAE', type: 'vae' } },
  } as const;

  const slotPicks = COMPONENT_SLOTS.map(({ holds, setting }) => {
    const stored = { ...SLOT_MODELS[holds].own, key: 'picked' };

    return {
      rejected: { ...SLOT_MODELS[holds].rejected, key: 'picked' },
      setting,
      stored,
      withPick: { ...values, [setting]: stored } as GenerateWidgetValues,
    };
  });

  it('keeps a persisted slot pick and drops a malformed one or, for a main or VAE slot, one of another kind', () => {
    for (const { rejected, setting, stored } of slotPicks) {
      expect(normalizeGenerateSettings({ ...legacyStoredValues, [setting]: stored })?.[setting], setting).toEqual(
        stored
      );
      expect(normalizeGenerateSettings({ ...legacyStoredValues, [setting]: rejected })?.[setting], setting).toBeNull();
    }
  });

  it('clones every slot pick', () => {
    for (const { setting, stored, withPick } of slotPicks) {
      const cloned = cloneGenerateWidgetValues(withPick)[setting];

      expect(cloned, setting).toEqual(stored);
      expect(cloned, setting).not.toBe(stored);
    }
  });

  it("takes the catalog's record of every slot pick, unless that record is malformed or, for a main or VAE slot, of another kind", () => {
    for (const { rejected, setting, stored, withPick } of slotPicks) {
      const current = { ...stored, name: 'Current' };

      expect(syncGenerateWidgetValuesWithModels(withPick, [current])[setting], setting).toBe(current);
      expect(syncGenerateWidgetValuesWithModels(withPick, [{ ...stored }]), setting).toBe(withPick);
      expect(syncGenerateWidgetValuesWithModels(withPick, [rejected]), setting).toBe(withPick);
    }
  });
});

describe('LoRA settings helpers', () => {
  it('restricts FLUX.2 LoRAs by base and variant', () => {
    const flux2Model: MainModelConfig = { base: 'flux2', key: 'flux2', name: 'FLUX.2', type: 'main' };

    expect(isLoraCompatibleWithModel({ base: 'flux' }, flux2Model)).toBe(false);
    expect(
      isLoraCompatibleWithModel({ base: 'flux2', variant: 'klein_4b' }, { ...flux2Model, variant: 'klein_9b' })
    ).toBe(false);
  });
});

describe('dimension helpers', () => {
  it('fits a ratio into a pixel area on the dimension grid', () => {
    const { height, width } = calculateNewSize(1, 1024 * 1024, 8, 4096);

    expect(width).toBe(1024);
    expect(height).toBe(1024);

    const wide = calculateNewSize(16 / 9, 1024 * 1024, 8, 4096);

    expect(wide.width % 8).toBe(0);
    expect(wide.height % 8).toBe(0);
    expect(wide.width / wide.height).toBeCloseTo(16 / 9, 1);
  });

  it('fits and clamps against the architecture maximum it is given', () => {
    // 6272 is the largest side MiniMax H3 Image renders.
    expect(clampDimension(5472, 32, 6272)).toBe(5472);
    expect(clampDimension(6304, 32, 6272)).toBe(6272);
    expect(clampDimension(6304, 32, 4096)).toBe(4096);
    // 16:9 at 6144 wide x 3456 high is within 6272, so it is not scaled down.
    expect(calculateNewSize(16 / 9, 6144 * 3456, 32, 6272)).toEqual({ height: 3456, width: 6144 });
    expect(calculateNewSize(16 / 9, 8000 * 8000, 32, 6272).width).toBe(6272);
  });

  it('keeps the ratio at the size limits, scaling both sides instead of clamping one', () => {
    // 6144² at 16:9 is 8192×4608; halved to fit 4096.
    expect(calculateNewSize(16 / 9, 6144 * 6144, 8, 4096)).toEqual({ height: 2304, width: 4096 });
    // 2048² at 8:1 is 5792.6×724.1; scaled to fit 4096 wide, the height is exactly 512.
    expect(calculateNewSize(8, 2048 * 2048, 8, 4096)).toEqual({ height: 512, width: 4096 });
    // 32² is below the 64px minimum on both sides.
    expect(calculateNewSize(1, 32 * 32, 8, 4096)).toEqual({ height: 64, width: 64 });
    // 48² at 4:1 is 96×24; scaled so the short side is 64, then 256×64.
    expect(calculateNewSize(4, 48 * 48, 8, 4096)).toEqual({ height: 64, width: 256 });
    // 64:1 is the widest ratio both limits allow: 4096×64 exactly.
    expect(calculateNewSize(64, 1024 * 1024, 8, 4096)).toEqual({ height: 64, width: 4096 });
  });

  it('normalizes and clones saved SenseNova reference images', () => {
    const reference = {
      config: {
        image: { original: { image: { height: 512, image_name: 'edit.png', width: 512 } } },
        type: 'sensenova_reference_image',
      },
      id: 'edit',
      isEnabled: false,
      name: 'Reference',
    };
    const normalized = normalizeReferenceImages([reference]);
    const cloned = cloneReferenceImages(normalized);

    expect(normalized).toEqual([reference]);
    expect(cloned).toEqual(normalized);
    expect(cloned[0]?.config.image).not.toBe(normalized[0]?.config.image);
  });

  it('keeps a reference name through normalizing, trimmed and capped, and drops one that is empty or not text', () => {
    const config = { image: null, type: 'flux2_reference_image' as const };
    const long = `${'é'.repeat(MAX_REFERENCE_IMAGE_NAME_LENGTH)}tail`;
    const [named, untouched, blank, wrongType, capped] = normalizeReferenceImages([
      { config, id: 'named', isEnabled: true, name: '  Hero pose  ' },
      { config, id: 'untouched', isEnabled: true },
      { config, id: 'blank', isEnabled: true, name: '   ' },
      { config, id: 'wrong-type', isEnabled: true, name: 7 },
      { config, id: 'capped', isEnabled: true, name: long },
    ]);

    expect(named?.name).toBe('Hero pose');
    expect(untouched).toEqual({ config, id: 'untouched', isEnabled: true });
    expect(blank && 'name' in blank).toBe(false);
    expect(wrongType && 'name' in wrongType).toBe(false);
    expect(capped?.name).toBe('é'.repeat(80));
  });
});

describe('seed modes', () => {
  it('steps forward for random, since a random start still runs consecutive seeds', () => {
    expect(getSeedStep('random')).toBe(1);
    expect(getSeedStep('increment')).toBe(1);
    expect(getSeedStep('fixed')).toBe(0);
    expect(getSeedStep('decrement')).toBe(-1);
  });

  it('wraps over the inclusive seed range in both directions', () => {
    expect(wrapSeed(SEED_MAX)).toBe(SEED_MAX);
    expect(wrapSeed(SEED_MAX + 1)).toBe(0);
    expect(wrapSeed(-1)).toBe(SEED_MAX);
    expect(wrapSeed(-2)).toBe(SEED_MAX - 1);
  });
});

describe('getSeedSequenceLength', () => {
  it('takes one entry per iteration unless every image of a prompt set gets its own', () => {
    expect(
      getSeedSequenceLength({ batchCount: 3, promptCount: 1, seedBehaviour: 'per-image', seedMode: 'increment' })
    ).toBe(3);
    expect(
      getSeedSequenceLength({ batchCount: 3, promptCount: 2, seedBehaviour: 'per-iteration', seedMode: 'increment' })
    ).toBe(3);
    expect(
      getSeedSequenceLength({ batchCount: 3, promptCount: 2, seedBehaviour: 'per-image', seedMode: 'random' })
    ).toBe(6);
  });
});

describe('getIdenticalIterationCount', () => {
  it.each([
    ['fixed', 4, 4],
    ['fixed', 1, 0],
    ['increment', 4, 0],
    ['decrement', 4, 0],
    ['random', 4, 0],
  ] as const)('counts a %s seed over %i iterations as %i identical', (seedMode, batchCount, expected) => {
    expect(getIdenticalIterationCount({ batchCount, seedMode })).toBe(expected);
  });
});

describe('planSeedSubmission', () => {
  const plan = (seedMode: Parameters<typeof planSeedSubmission>[0]['seedMode'], startSeed = 42, batchCount = 3) =>
    planSeedSubmission({ batchCount, promptCount: 1, seedBehaviour: 'per-iteration', seedMode, startSeed });

  it('spans the seeds one submission walks from the entered seed, wrapping past 0', () => {
    expect(plan('increment')).toEqual({ lastSeed: 44, sequenceLength: 3, startSeed: 42 });
    expect(plan('decrement', 1)).toEqual({ lastSeed: 4_294_967_295, sequenceLength: 3, startSeed: 1 });
    expect(plan('fixed')).toEqual({ lastSeed: 42, sequenceLength: 1, startSeed: 42 });
  });
});

describe('normalizeGenerateSettings refiner fields', () => {
  it('defaults values saved before the refiner existed', () => {
    expect(normalizeGenerateSettings(legacyStoredValues)).toMatchObject({
      refinerCfgScale: 7.5,
      refinerModel: null,
      refinerNegativeAestheticScore: 2.5,
      refinerPositiveAestheticScore: 6,
      refinerScheduler: 'euler',
      refinerStart: 0.8,
      refinerSteps: 20,
    });
  });

  it('preserves valid Wan LoRA targets and lowNoiseWeight and strips invalid ones on normalizeGenerateSettings', () => {
    const loraModel = { base: 'wan', key: 'wan-lora', name: 'Wan LoRA', type: 'lora' };
    const normalized = normalizeGenerateSettings({
      ...legacyStoredValues,
      loras: [
        { isEnabled: true, lowNoiseWeight: 0.35, model: loraModel, target: 'both', weight: 0.85 },
        { isEnabled: true, lowNoiseWeight: 0.5, model: loraModel, target: 'high', weight: 0.9 },
        { isEnabled: true, lowNoiseWeight: Number.NaN, model: loraModel, target: 'invalid', weight: 0.7 },
      ],
    });

    expect(normalized?.loras).toEqual([
      { isEnabled: true, lowNoiseWeight: 0.35, model: loraModel, target: 'both', weight: 0.85 },
      { isEnabled: true, model: loraModel, target: 'high', weight: 0.9 },
      { isEnabled: true, model: loraModel, weight: 0.7 },
    ]);
    expect(normalized && isGenerateSettings(normalized)).toBe(true);
    expect(
      isGenerateSettings({
        ...normalized,
        loras: [{ isEnabled: true, lowNoiseWeight: 0.5, model: loraModel, target: 'high', weight: 0.9 }],
      })
    ).toBe(false);
  });
});
