import type { StarterModel, StarterBuild } from '@features/models/core/types';

import { describe, expect, it } from 'vitest';

import type { StarterInstallSource } from './starterModelInstallSources';

import { getPlanInstallSources, getStarterModelInstallSources } from './starterModelInstallSources';

const model = (source: string, overrides: Partial<StarterModel> = {}): StarterModel => ({
  base: 'sdxl',
  description: source,
  is_installed: false,
  name: source,
  source,
  type: 'main',
  ...overrides,
});

const sourcesOf = (entries: StarterInstallSource[]): string[] => entries.map((entry) => entry.source);

describe('starter model install sources', () => {
  it('queues uninstalled dependencies before the model', () => {
    const sources = getStarterModelInstallSources(
      model('main', { dependencies: [model('vae'), model('encoder', { is_installed: true })] })
    );

    expect(sourcesOf(sources)).toEqual(['vae', 'main']);
  });

  it('registers each entry with its own curated config', () => {
    const sources = getStarterModelInstallSources(
      model('main', {
        base: 'flux',
        source_urls: ['https://example.com/main'],
        dependencies: [model('vae', { base: 'sdxl', type: 'vae', source_urls: ['https://example.com/vae'] })],
      })
    );

    expect(sources).toEqual([
      {
        config: {
          base: 'sdxl',
          description: 'vae',
          name: 'vae',
          source_urls: ['https://example.com/vae'],
          type: 'vae',
        },
        source: 'vae',
      },
      {
        config: {
          base: 'flux',
          description: 'main',
          name: 'main',
          source_urls: ['https://example.com/main'],
          type: 'main',
        },
        source: 'main',
      },
    ]);
  });

  it('uses resolved reuse over stale starter flags and applies FP8 only to the primary model', () => {
    const bySource = new Map(['main', 'encoder', 'vae'].map((source) => [source, model(source)]));
    const build: StarterBuild = {
      source: 'main',
      label: 'Full',
      meaning: '',
      fit: 'fits',
      estimated: true,
      reason: null,
      gated: false,
      download_bytes: 5,
      memory_bytes: 5,
      files: [
        { source: 'main', role: 'Model', size_bytes: 3, installed_key: null },
        { source: 'encoder', role: 'Text encoder', size_bytes: 2, installed_key: null },
        { source: 'vae', role: 'VAE', size_bytes: 1, installed_key: 'shared-key' },
      ],
    };
    const requests = getPlanInstallSources(build, bySource, true)!;
    expect(sourcesOf(requests)).toEqual(['encoder', 'main']);
    expect(requests.map((request) => request.config.default_settings)).toEqual([undefined, { fp8_storage: true }]);
    build.files[0]!.installed_key = 'main-key';
    expect(sourcesOf(getPlanInstallSources(build, bySource, false)!)).toEqual(['encoder']);
    build.files[1]!.missing_key = 'registered-without-weights';
    expect(getPlanInstallSources(build, bySource, false)).toBeNull();
    build.files[1]!.missing_key = null;
    bySource.delete('encoder');
    expect(getPlanInstallSources(build, bySource, false)).toBeNull();
  });
});
