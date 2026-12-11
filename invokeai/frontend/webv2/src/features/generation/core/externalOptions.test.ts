import { describe, expect, it } from 'vitest';

import {
  getExternalOptionStartValue,
  getExternalOptionTexts,
  normalizeExternalOptions,
  reconcileExternalOptions,
  resolveExternalOptionValues,
} from './externalOptions';
import {
  externalModelWithOptions,
  GEMINI_IMAGE_OPTIONS,
  GPT_IMAGE_OPTIONS,
  SEEDREAM_OPTIONS,
} from './externalOptions.testing';

describe('external model options', () => {
  it('sends declared options with their effective values, and input fidelity only with image inputs', () => {
    const model = externalModelWithOptions('openai', GPT_IMAGE_OPTIONS);

    expect(resolveExternalOptionValues(model, { quality: 'low', stale: 'x' }, false)).toEqual({
      background: 'auto',
      quality: 'low',
    });
    expect(resolveExternalOptionValues(model, { input_fidelity: 'high', quality: 'nope' }, true)).toEqual({
      background: 'auto',
      input_fidelity: 'high',
      quality: 'auto',
    });
    expect(resolveExternalOptionValues(externalModelWithOptions('openai', null), { quality: 'low' }, true)).toEqual({});
  });

  it('keeps values valid for the new model on a switch and drops the rest', () => {
    const gemini = externalModelWithOptions('gemini', GEMINI_IMAGE_OPTIONS);

    expect(reconcileExternalOptions(gemini, { quality: 'low', temperature: 0.4, thinking_level: 'extreme' })).toEqual({
      temperature: 0.4,
    });
    expect(reconcileExternalOptions(gemini, { temperature: 9 })).toEqual({});
  });

  it('starts a nullable number at the middle of its range snapped to its step', () => {
    expect(getExternalOptionStartValue(GEMINI_IMAGE_OPTIONS[0]!)).toBe(1);
    expect(getExternalOptionStartValue({ ...GEMINI_IMAGE_OPTIONS[0]!, max: 1, step: 0.3 })).toBe(0.6);
  });

  it('maps the flat keys older documents stored into the map, skipping their unset values', () => {
    expect(
      normalizeExternalOptions({
        geminiTemperature: 0.4,
        geminiThinkingLevel: null,
        openaiBackground: 'auto',
        openaiInputFidelity: 'high',
        openaiQuality: 'low',
        seedreamOptimizePrompt: false,
        seedreamWatermark: true,
      })
    ).toEqual({ input_fidelity: 'high', quality: 'low', temperature: 0.4, watermark: true });
    expect(
      normalizeExternalOptions({ externalOptions: { quality: 'high', 'Bad Key': 1 }, openaiQuality: 'low' })
    ).toEqual({
      quality: 'high',
    });
    expect(normalizeExternalOptions({})).toEqual({});
  });

  it('prefers the UI language, then its base language, then the catalog English', () => {
    const temperature = GEMINI_IMAGE_OPTIONS[0]!;

    expect(getExternalOptionTexts(temperature, 'de-DE').label).toBe('Temperatur');
    expect(getExternalOptionTexts(temperature, 'fr').label).toBe('Temperature');
    expect(getExternalOptionTexts(temperature, 'de').description).toBe(temperature.description);
    expect(getExternalOptionTexts(SEEDREAM_OPTIONS[0]!, 'en').valueLabel('x')).toBe('x');
  });
});
