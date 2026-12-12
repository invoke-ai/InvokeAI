import type { ModelBase, ModelTaxonomyType, StarterBuild, StarterModel, StarterRow } from './types';

import { getModelBaseLabel } from './baseIdentity';
import { getModelTypeLabel } from './taxonomy';

export const SCOPES = ['models', 'addons', 'hosted', 'components'] as const;
export type StarterScope = (typeof SCOPES)[number];
export type StarterFilters = {
  family: ModelBase | null;
  task: string | null;
  license: string | null;
  type: ModelTaxonomyType | null;
  mine: boolean;
  sort: 'fit' | 'name' | 'size' | 'family';
};

export const DEFAULT_FILTERS: StarterFilters = {
  family: null,
  task: null,
  license: null,
  type: null,
  mine: true,
  sort: 'fit',
};

const PROVIDERS: Record<string, string> = {
  openai: 'OpenAI',
  gemini: 'Google Gemini',
  alibabacloud: 'Alibaba Cloud',
  atlascloud: 'Atlas Cloud',
  seedream: 'Seedream',
};

const normalize = (value: string) => value.toLowerCase().replaceAll(/[-_.\s]+/g, '');

export const hasFamily = (model: StarterModel, family: ModelBase) =>
  model.base === family ||
  (model.base === 'sdxl-refiner' && family === 'sdxl') ||
  model.compatible_bases?.includes(family) === true;

export const missingRecord = (build: StarterBuild) => build.files.find((file) => file.missing_key);

export const isReady = (build: StarterBuild) =>
  build.files.length > 0 && build.files.every((file) => !file.missing_key && file.installed_key !== null);

export const isRepair = (build: StarterBuild) =>
  !missingRecord(build) &&
  !isReady(build) &&
  build.files.some((file) => file.source === build.source && file.installed_key !== null);

export const indexStarters = (models: StarterModel[]) => {
  const bySource = new Map<string, StarterModel>();
  const hosted: { id: string; name: string; model: StarterModel }[] = [];
  for (const model of models) {
    bySource.set(model.source, model);
    for (const dep of model.dependencies ?? []) {
      if (!bySource.has(dep.source)) {
        bySource.set(dep.source, dep);
      }
    }
    if (model.source.startsWith('external://')) {
      const id = model.source.slice('external://'.length).split('/')[0];
      if (id) {
        hosted.push({ id, name: PROVIDERS[id] ?? id, model });
      }
    }
  }
  return { bySource, hosted };
};

export interface StarterMatch {
  row: StarterRow;
  model: StarterModel;
  build: StarterBuild;
}

// The server ranks builds best first. Only change its pick if the search singles out a different build.
const matchStarter = (row: StarterRow, bySource: ReadonlyMap<string, StarterModel>, terms: string[]) => {
  const first = row.builds[0];
  const model = first && bySource.get(first.source);
  if (!model) {
    return null;
  }
  const shared = normalize(
    [
      row.name,
      row.summary,
      row.task,
      row.license,
      model.base,
      getModelBaseLabel(model.base),
      model.type,
      getModelTypeLabel(model.type),
    ].join(' ')
  );
  const buildTerms = terms.filter((term) => !shared.includes(term));
  const build = buildTerms.length
    ? row.builds.find((candidate) => {
        const config = bySource.get(candidate.source);
        const text = normalize(
          [candidate.label, config?.name, config?.format, config?.variant, config?.description].join(' ')
        );
        return buildTerms.every((term) => text.includes(term));
      })
    : first;
  const selected = build && bySource.get(build.source);
  return selected && build ? { row, model: selected, build } : null;
};

const FIT_RANK = { fits: 0, slower: 1, unknown: 2, blocked: 3 };

export const filterStarters = (
  rows: StarterRow[],
  index: ReturnType<typeof indexStarters>,
  query: string,
  filters: StarterFilters,
  installedFamilies: readonly ModelBase[]
) => {
  const terms = query.split(/\s+/).map(normalize).filter(Boolean);
  const matches: Record<StarterRow['scope'], StarterMatch[]> = { models: [], addons: [], components: [] };
  const hosted = new Map<string, { name: string; models: StarterModel[] }>();
  let hostedCount = 0;
  for (const { id, name, model } of index.hosted) {
    const text = normalize([id, name, model.name, model.description].join(' '));
    if (terms.every((term) => text.includes(term))) {
      const provider = hosted.get(id) ?? { name, models: [] };
      provider.models.push(model);
      hosted.set(id, provider);
      hostedCount++;
    }
  }
  for (const row of rows) {
    if ((filters.task && filters.task !== row.task) || (filters.license && filters.license !== row.license)) {
      continue;
    }
    const match = matchStarter(row, index.bySource, terms);
    if (!match) {
      continue;
    }
    const { model } = match;
    if (filters.type && model.type !== filters.type) {
      continue;
    }
    if (filters.family && !hasFamily(model, filters.family)) {
      continue;
    }
    if (
      row.scope === 'addons' &&
      filters.mine &&
      !filters.family &&
      !terms.length &&
      installedFamilies.length &&
      model.base !== 'any' &&
      !installedFamilies.some((base) => hasFamily(model, base))
    ) {
      continue;
    }
    matches[row.scope].push(match);
  }
  for (const scope of Object.values(matches)) {
    scope.sort((a, b) => {
      switch (filters.sort) {
        case 'fit':
          return FIT_RANK[a.build.fit] - FIT_RANK[b.build.fit];
        case 'name':
          return a.row.name.localeCompare(b.row.name);
        case 'size':
          return (a.build.download_bytes ?? Infinity) - (b.build.download_bytes ?? Infinity);
        case 'family':
          return getModelBaseLabel(a.model.base).localeCompare(getModelBaseLabel(b.model.base));
      }
    });
  }
  return {
    matches,
    hosted,
    counts: {
      models: matches.models.length,
      addons: matches.addons.length,
      components: matches.components.length,
      hosted: hostedCount,
    },
  };
};
