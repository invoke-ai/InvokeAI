import type { ModelRecordChanges, StarterModel, StarterBuild } from '@features/models/core/types';

/** A source to install plus the curated config metadata to register it with. */
export interface StarterInstallSource {
  source: string;
  config: ModelRecordChanges;
}

/**
 * Pass each starter dependency's own curated config so installation preserves known identity instead of relying
 * entirely on probing.
 */
const buildStarterConfig = (model: StarterModel | Omit<StarterModel, 'dependencies'>): ModelRecordChanges => ({
  base: model.base,
  description: model.description,
  name: model.name,
  type: model.type,
  ...(model.source_urls?.length ? { source_urls: model.source_urls } : {}),
  ...(model.format ? { format: model.format } : {}),
  ...(model.variant ? { variant: model.variant } : {}),
});

export const getStarterModelInstallSources = (model: StarterModel): StarterInstallSource[] => {
  const sources = new Map<string, StarterInstallSource>();
  for (const entry of [...(model.dependencies ?? []), model]) {
    if (!entry.is_installed) {
      sources.set(entry.source, { config: buildStarterConfig(entry), source: entry.source });
    }
  }
  return [...sources.values()];
};

// The resolved plan is authoritative for reuse. A compatible installed file may have a different source.
export const getPlanInstallSources = (
  build: StarterBuild,
  bySource: ReadonlyMap<string, StarterModel>,
  fp8Storage: boolean
): StarterInstallSource[] | null => {
  const requests: StarterInstallSource[] = [];
  for (const file of build.files) {
    // A registered record with missing weights must be repaired in the library before installing again.
    if (file.missing_key) {
      return null;
    }
    if (file.installed_key !== null) {
      continue;
    }
    const model = bySource.get(file.source);
    if (!model) {
      return null;
    }
    const config = buildStarterConfig(model);
    if (fp8Storage && file.source === build.source) {
      config.default_settings = { fp8_storage: true };
    }
    requests.push({ config, source: file.source });
  }
  // Queue companions before their main so a partially accepted plan can be completed.
  return requests.sort((a, b) => Number(a.source === build.source) - Number(b.source === build.source));
};
