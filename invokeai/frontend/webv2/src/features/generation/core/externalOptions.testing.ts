import type { ExternalModelOption } from '@features/models';

import type { ExternalImageGeneratorModelConfig } from './types';

/** The bundled catalog's option declarations (`catalog/openai.json`, `gemini.json`, `seedream.json`), for tests. */
export const GPT_IMAGE_OPTIONS: ExternalModelOption[] = [
  {
    default: 'auto',
    key: 'quality',
    label: 'Quality',
    type: 'enum',
    value_labels: { auto: 'Auto', high: 'High', low: 'Low', medium: 'Medium' },
    values: ['auto', 'high', 'medium', 'low'],
  },
  {
    default: 'auto',
    key: 'background',
    label: 'Background',
    type: 'enum',
    values: ['auto', 'transparent', 'opaque'],
  },
  {
    default: null,
    key: 'input_fidelity',
    label: 'Input fidelity',
    nullable: true,
    requires_image_inputs: true,
    type: 'enum',
    values: ['low', 'high'],
  },
];

export const GEMINI_IMAGE_OPTIONS: ExternalModelOption[] = [
  {
    default: null,
    description: 'Sampling temperature from 0 to 2; the provider default is 1.',
    key: 'temperature',
    label: 'Temperature',
    max: 2,
    min: 0,
    nullable: true,
    step: 0.05,
    translations: { de: { label: 'Temperatur' } },
    type: 'number',
  },
  {
    default: null,
    key: 'thinking_level',
    label: 'Thinking level',
    nullable: true,
    type: 'enum',
    value_labels: { high: 'High', minimal: 'Minimal' },
    values: ['minimal', 'high'],
  },
];

export const SEEDREAM_OPTIONS: ExternalModelOption[] = [
  { default: false, key: 'watermark', label: 'Watermark', type: 'boolean' },
  { default: false, key: 'optimize_prompt', label: 'Optimize prompt', type: 'boolean' },
];

export const externalModelWithOptions = (
  providerId: string,
  options: ExternalModelOption[] | null,
  capabilities: ExternalImageGeneratorModelConfig['capabilities'] = { modes: ['txt2img'] }
): ExternalImageGeneratorModelConfig => ({
  base: 'external',
  capabilities,
  format: 'external_api',
  key: `${providerId}-model`,
  name: providerId,
  options,
  provider_id: providerId,
  provider_model_id: `${providerId}-model`,
  type: 'external_image_generator',
});
