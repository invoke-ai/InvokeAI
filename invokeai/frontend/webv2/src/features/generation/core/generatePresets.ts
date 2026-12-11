import type { GenerationModelCatalogItem } from './contracts';
import type { GenerateModelConfig, GenerateSettings, GenerateWidgetValues } from './types';

import {
  type GenerateModelSelectionResult,
  getGenerateModelSelectionResult,
  isSupportedGenerateModel,
} from './baseGenerationPolicies';
import { resolveGenerateWidgetValues } from './resolveGenerateWidgetValues';
import { getGenerateFormCommitPatch, normalizeGenerateSettings } from './settings';

/** A named Generate settings snapshot; `values` is normalized by the feature on apply. */
export interface GeneratePresetRecord {
  id: string;
  label: string;
  values: Record<string, unknown>;
}

/** What "include prompts" covers: the prompt text and the template applied to it, with their panel arrangement. */
export const PRESET_PROMPT_KEYS = [
  'negativePrompt',
  'negativePromptEnabled',
  'negativePromptHeightPx',
  'positivePrompt',
  'positivePromptHeightPx',
  'promptTemplate',
  'promptTemplateViewMode',
] as const satisfies readonly (keyof GenerateSettings)[];

/** Settings newer than some saved presets: a preset without one keeps the current value instead of the default. */
export const PRESET_NEWER_KEYS = ['dynamicPromptsEnabled'] as const satisfies readonly (keyof GenerateSettings)[];

/**
 * A preset's settings; one saved without prompts keeps the current prompts, one saved before a newer setting keeps the
 * current value of it, and everything else comes from the preset.
 */
const getPresetSettings = (current: object, preset: GeneratePresetRecord): GenerateSettings | null => {
  const currentValues = current as Record<string, unknown>;

  return normalizeGenerateSettings({
    ...Object.fromEntries([...PRESET_PROMPT_KEYS, ...PRESET_NEWER_KEYS].map((key) => [key, currentValues[key]])),
    ...preset.values,
  });
};

export type GeneratePresetResolution =
  | { status: 'modelMissing' }
  | { status: 'unreadable' }
  | {
      model: GenerateModelConfig;
      patch: Partial<GenerateWidgetValues>;
      /** What the preset holds that its model cannot use now, as a switch to that model reports it. */
      result: GenerateModelSelectionResult;
      status: 'ready';
    };

/** The whole-form patch that applies `preset` over `currentValues`, through the same path as a model selection. */
export const resolveGeneratePreset = ({
  currentValues,
  models,
  preset,
}: {
  currentValues: object;
  models: readonly GenerationModelCatalogItem[];
  preset: GeneratePresetRecord;
}): GeneratePresetResolution => {
  const normalized = getPresetSettings(currentValues, preset);

  if (!normalized) {
    return { status: 'unreadable' };
  }

  const model = models.find(
    (candidate): candidate is GenerationModelCatalogItem & GenerateModelConfig =>
      candidate.key === normalized.modelKey && isSupportedGenerateModel(candidate)
  );

  if (!model) {
    return { status: 'modelMissing' };
  }

  const result = getGenerateModelSelectionResult({ currentValues: normalized, model, models });
  const resolved = resolveGenerateWidgetValues({ models, storedValues: { ...result.settings, model } });

  return resolved
    ? { model, patch: getGenerateFormCommitPatch(resolved.values), result, status: 'ready' }
    : { status: 'unreadable' };
};
