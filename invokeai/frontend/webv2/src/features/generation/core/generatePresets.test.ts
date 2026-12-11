import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import type { MainModelConfig } from './types';

import { getDefaultGenerateSettings } from './baseGenerationPolicies';
import { resolveGeneratePreset } from './generatePresets';

seedArchitectureCapabilities();

const sdxl: MainModelConfig = { base: 'sdxl', key: 'sdxl', name: 'SDXL', type: 'main' };
const current = { ...getDefaultGenerateSettings(sdxl), model: sdxl, positivePrompt: 'a castle', steps: 30 };
const {
  negativePrompt: _negative,
  positivePrompt: _positive,
  ...withoutPrompts
} = {
  ...getDefaultGenerateSettings(sdxl),
  steps: 12,
};

describe('resolveGeneratePreset', () => {
  it('applies a readable preset whose model is installed, keeping the prompts it was saved without', () => {
    const resolution = resolveGeneratePreset({
      currentValues: current,
      models: [sdxl],
      preset: { id: 'fast', label: 'Fast', values: withoutPrompts },
    });

    expect(resolution).toMatchObject({
      model: sdxl,
      patch: { positivePrompt: 'a castle', steps: 12 },
      status: 'ready',
    });
  });

  it('reports a preset it cannot read and one whose model is gone', () => {
    expect(
      resolveGeneratePreset({ currentValues: current, models: [sdxl], preset: { id: 'x', label: 'X', values: {} } })
    ).toEqual({ status: 'unreadable' });
    expect(
      resolveGeneratePreset({
        currentValues: current,
        models: [sdxl],
        preset: { id: 'gone', label: 'Gone', values: { ...withoutPrompts, modelKey: 'uninstalled' } },
      })
    ).toEqual({ status: 'modelMissing' });
  });
});
