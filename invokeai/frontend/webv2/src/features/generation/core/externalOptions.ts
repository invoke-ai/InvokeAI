/** Pure policy for the request options an external model declares in the catalog (`ExternalModelOption`). */

import type { ExternalModelOption, ExternalModelOptionValue } from '@features/models';

import type { ExternalOptionValues, GenerateModelConfig } from './types';

type OptionModel = { type: string; options?: ExternalModelOption[] | null } | null | undefined;

const OPTION_KEY = /^[a-z][a-z0-9_]*$/;

export const getExternalModelOptions = (model: OptionModel): readonly ExternalModelOption[] =>
  model?.type === 'external_image_generator' && Array.isArray(model.options) ? model.options : [];

export const getExternalOption = (model: OptionModel, key: string): ExternalModelOption | undefined =>
  getExternalModelOptions(model).find((option) => option.key === key);

/** Whether `value` is one the server accepts for `option`; null only for nullable options. */
export const isValidExternalOptionValue = (option: ExternalModelOption, value: unknown): boolean => {
  if (value === null) {
    return option.nullable === true;
  }

  switch (option.type) {
    case 'enum':
      return typeof value === 'string' && (option.values ?? []).includes(value);
    case 'boolean':
      return typeof value === 'boolean';
    case 'string':
      return typeof value === 'string';
    case 'integer':
    case 'number':
      return (
        typeof value === 'number' &&
        Number.isFinite(value) &&
        (option.type === 'number' || Number.isInteger(value)) &&
        value >= (option.min ?? Number.NEGATIVE_INFINITY) &&
        value <= (option.max ?? Number.POSITIVE_INFINITY)
      );
  }
};

/** The declared default, or a neutral value for a declaration without one. */
export const getExternalOptionDefault = (option: ExternalModelOption): ExternalModelOptionValue | null => {
  if (option.default !== undefined && option.default !== null) {
    return option.default;
  }

  if (option.nullable === true) {
    return null;
  }

  switch (option.type) {
    case 'enum':
      return option.values?.[0] ?? '';
    case 'boolean':
      return false;
    case 'string':
      return '';
    case 'integer':
    case 'number':
      return option.min ?? 0;
  }
};

/** Where a nullable number option starts when switched on: the middle of its range, snapped to its step. */
export const getExternalOptionStartValue = (option: ExternalModelOption): number => {
  const min = option.min ?? 0;
  const max = option.max ?? min;
  const step = option.step && option.step > 0 ? option.step : option.type === 'integer' ? 1 : null;
  const middle = (min + max) / 2;

  if (step === null) {
    return middle;
  }

  const decimals = (String(step).split('.')[1] ?? '').length;
  const snapped = Number((min + Math.round((middle - min) / step) * step).toFixed(decimals));

  return Math.min(max, Math.max(min, snapped));
};

/** Options shown and sent for a request; the ones that only apply to edits need an init or reference image. */
export const getApplicableExternalOptions = (
  model: OptionModel,
  hasImageInputs: boolean
): readonly ExternalModelOption[] =>
  getExternalModelOptions(model).filter((option) => hasImageInputs || option.requires_image_inputs !== true);

/** Stored value when it is valid for the declaration, else the default. */
export const getEffectiveExternalOptionValue = (
  option: ExternalModelOption,
  stored: ExternalOptionValues
): ExternalModelOptionValue | null =>
  Object.hasOwn(stored, option.key) && isValidExternalOptionValue(option, stored[option.key])
    ? (stored[option.key] as ExternalModelOptionValue | null)
    : getExternalOptionDefault(option);

/** What a request carries: every applicable declared option with its effective value, nulls included. */
export const resolveExternalOptionValues = (
  model: OptionModel,
  stored: ExternalOptionValues,
  hasImageInputs: boolean
): ExternalOptionValues =>
  Object.fromEntries(
    getApplicableExternalOptions(model, hasImageInputs).map((option) => [
      option.key,
      getEffectiveExternalOptionValue(option, stored),
    ])
  );

/** On a model switch, values valid for the new model's declarations stay; the rest fall back to its defaults. */
export const reconcileExternalOptions = (
  model: GenerateModelConfig,
  stored: ExternalOptionValues
): ExternalOptionValues =>
  Object.fromEntries(
    getExternalModelOptions(model).flatMap((option) =>
      Object.hasOwn(stored, option.key) && isValidExternalOptionValue(option, stored[option.key])
        ? [[option.key, stored[option.key]]]
        : []
    )
  );

/** Metadata records decisions only: nulls (provider decides) and an empty set leave the key out. */
export const getExternalOptionsMetadata = (values: ExternalOptionValues): Record<string, unknown> => {
  const entries = Object.entries(values).filter(([, value]) => value !== null);

  return entries.length > 0 ? { external_options: Object.fromEntries(entries) } : {};
};

/** The seven flat Generate settings that predate catalog options, with the key and unset value each maps to. */
const LEGACY_FLAT_OPTIONS = {
  geminiTemperature: ['temperature', null, 'number'],
  geminiThinkingLevel: ['thinking_level', null, 'string'],
  openaiBackground: ['background', 'auto', 'string'],
  openaiInputFidelity: ['input_fidelity', null, 'string'],
  openaiQuality: ['quality', 'auto', 'string'],
  seedreamOptimizePrompt: ['optimize_prompt', false, 'boolean'],
  seedreamWatermark: ['watermark', false, 'boolean'],
} as const;

/** Legacy `openai_*`/`gemini_*`/`seedream_*` image metadata keys by the option key they record. */
export const LEGACY_METADATA_OPTION_KEYS: Record<string, string> = {
  gemini_temperature: 'temperature',
  gemini_thinking_level: 'thinking_level',
  openai_background: 'background',
  openai_input_fidelity: 'input_fidelity',
  openai_quality: 'quality',
  seedream_optimize_prompt: 'optimize_prompt',
  seedream_watermark: 'watermark',
};

const isOptionValue = (value: unknown): value is ExternalOptionValues[string] =>
  value === null || typeof value === 'string' || typeof value === 'boolean' || Number.isFinite(value);

/**
 * Reads the persisted `externalOptions` map and folds in the flat keys older documents, presets and queue records
 * stored. Values are kept as stored: they are checked against a model's declarations where they are used.
 */
export const normalizeExternalOptions = (values: Record<string, unknown>): ExternalOptionValues => {
  const options: ExternalOptionValues = {};
  const stored = values.externalOptions;

  if (typeof stored === 'object' && stored !== null && !Array.isArray(stored)) {
    for (const [key, value] of Object.entries(stored)) {
      if (OPTION_KEY.test(key) && isOptionValue(value)) {
        options[key] = value;
      }
    }
  }

  // Stored values keep the legacy keys, so folding them next to a map would bring old values back on a reset.
  if (!Object.hasOwn(values, 'externalOptions')) {
    for (const [legacyKey, [key, unset, type]] of Object.entries(LEGACY_FLAT_OPTIONS)) {
      const value = values[legacyKey];

      if (value !== unset && typeof value === type && isOptionValue(value)) {
        options[key] = value;
      }
    }
  }

  return Object.fromEntries(Object.entries(options).sort(([a], [b]) => (a < b ? -1 : 1)));
};

export interface ExternalOptionTexts {
  label: string;
  description: string | null;
  /** Falls back to the raw value for one the declaration does not label. */
  valueLabel: (value: string) => string;
}

/** Texts for the UI language, then its base language, then the catalog's English. */
export const getExternalOptionTexts = (
  option: ExternalModelOption,
  language: string | undefined
): ExternalOptionTexts => {
  const translations = option.translations ?? {};
  const base = language?.split('-')[0];
  const candidates = [language, base].flatMap((code) => (code && translations[code] ? [translations[code]] : []));
  const pick = <T>(read: (texts: NonNullable<ExternalModelOption['translations']>[string]) => T | null | undefined) => {
    for (const texts of candidates) {
      const value = read(texts);

      if (value !== null && value !== undefined && value !== '') {
        return value;
      }
    }

    return null;
  };

  return {
    description: pick((texts) => texts.description) ?? option.description ?? null,
    label: pick((texts) => texts.label) ?? option.label,
    valueLabel: (value) => pick((texts) => texts.value_labels?.[value]) ?? option.value_labels?.[value] ?? value,
  };
};
