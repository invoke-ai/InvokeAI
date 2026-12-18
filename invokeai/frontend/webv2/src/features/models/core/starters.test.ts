import { describe, expect, it } from 'vitest';

import type { StarterBuild, StarterModel, StarterRow } from './types';

import { DEFAULT_FILTERS, filterStarters, indexStarters } from './starters';

const config = (name: string, base: string, type: string, source = name): StarterModel => ({
  base,
  name,
  source,
  type,
  description: '',
  is_installed: false,
});

const build = (source: string, label: string, download_bytes: number): StarterBuild => ({
  source,
  label,
  download_bytes,
  memory_bytes: null,
  fit: 'fits',
  reason: null,
  estimated: true,
  gated: false,
  meaning: '',
  files: [{ source, installed_key: null, role: 'Model', size_bytes: download_bytes }],
});

const configs = [
  config('Krea Turbo (int8)', 'krea-2', 'main', 'int8'),
  config('Krea Turbo (GGUF)', 'krea-2', 'main', 'gguf'),
  config('Krea Control', 'krea-2', 'controlnet'),
  config('Universal upscale', 'any', 'spandrel_image_to_image'),
  { ...config('Preview', 'flux', 'tiny_autoencoder'), compatible_bases: ['krea-2'] },
  config('Krea hosted', 'external', 'external_image_generator', 'external://openai/krea'),
  config('Other hosted', 'external', 'external_image_generator', 'external://openai/other'),
];
const rows: StarterRow[] = [
  {
    name: 'Krea Turbo',
    scope: 'models',
    task: 'Image',
    license: 'Restricted',
    summary: '',
    builds: [build('int8', 'int8', 10), build('gguf', 'GGUF Q8_0', 20)],
  },
  {
    name: 'Krea Control',
    scope: 'addons',
    task: 'Control',
    license: null,
    summary: '',
    builds: [build('Krea Control', 'Full', 3)],
  },
  {
    name: 'Universal upscale',
    scope: 'addons',
    task: 'Upscale',
    license: null,
    summary: '',
    builds: [build('Universal upscale', 'Full', 1)],
  },
  {
    name: 'Preview',
    scope: 'components',
    task: 'Live previews',
    license: null,
    summary: '',
    builds: [build('Preview', 'Full', 2)],
  },
];
const index = indexStarters(configs);

describe('Add Models scopes', () => {
  it('retargets a specific build without losing the other options or mixing terms from separate builds', () => {
    const result = filterStarters(rows, index, 'krea q8', DEFAULT_FILTERS, []);
    expect(result.matches.models[0]?.build.download_bytes).toBe(20);
    expect(result.matches.models[0]?.row.builds.map((option) => option.label)).toEqual(['int8', 'GGUF Q8_0']);
    expect(filterStarters(rows, index, 'krea q8 int8', DEFAULT_FILTERS, []).counts.models).toBe(0);
  });

  it('scopes add-ons to owned families until search reaches across scopes and counts hosted models by name', () => {
    const owned = ['sdxl'];
    expect(filterStarters(rows, index, '', DEFAULT_FILTERS, owned).matches.addons.map((item) => item.row.name)).toEqual(
      ['Universal upscale']
    );
    expect(filterStarters(rows, index, 'krea', DEFAULT_FILTERS, owned).counts).toEqual({
      models: 1,
      addons: 1,
      components: 0,
      hosted: 1,
    });
    const providers = filterStarters(rows, index, 'OpenAI', DEFAULT_FILTERS, owned);
    expect(providers.counts.hosted).toBe(2);
    expect([...providers.hosted.keys()]).toEqual(['openai']);
  });

  it('includes the SDXL refiner for SDXL owners and in SDXL family filters', () => {
    const refiner = config('SDXL refiner', 'sdxl-refiner', 'main');
    const refinerRow: StarterRow = { ...rows[1]!, name: refiner.name, builds: [build(refiner.source, 'Full', 10)] };
    const starters = indexStarters([refiner]);
    expect(filterStarters([refinerRow], starters, '', DEFAULT_FILTERS, ['sdxl']).counts.addons).toBe(1);
    expect(filterStarters([refinerRow], starters, '', { ...DEFAULT_FILTERS, family: 'sdxl' }, []).counts.addons).toBe(
      1
    );
    expect(filterStarters([refinerRow], starters, '', DEFAULT_FILTERS, ['flux']).counts.addons).toBe(0);
  });

  it('finds cross-family decoders and sorts by missing bytes when asked', () => {
    const filters = { ...DEFAULT_FILTERS, family: 'krea-2', type: 'tiny_autoencoder' };
    expect(filterStarters(rows, index, '', filters, []).matches.components[0]?.row.name).toBe('Preview');
    const sorted = filterStarters(rows, index, '', { ...DEFAULT_FILTERS, sort: 'size' }, []);
    expect(sorted.matches.addons.map((item) => item.row.name)).toEqual(['Universal upscale', 'Krea Control']);
  });
});
