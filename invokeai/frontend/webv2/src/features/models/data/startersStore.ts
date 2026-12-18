import type { ModelConfig, StarterModelResponse } from '@features/models/core/types';

import {
  captureAccountScope,
  isAccountScopeCurrent,
  registerAccountOwnedResource,
} from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';
import { createTrailingSingleFlight } from '@platform/state/singleFlight';
import { getApiErrorMessage } from '@platform/transport/http';

import { getStarterModels } from './api';

/** Cache the large starter catalog across revisits; install refreshes update flags without blanking the UI. */

export interface StartersSnapshot {
  /** Invalidates per-device previews when the installed inventory changes. */
  revision: number;
  isCurrent: boolean;
  response: StarterModelResponse | null;
  status: 'idle' | 'loading' | 'loaded' | 'error';
  error: string | null;
}

const EMPTY_STARTERS_SNAPSHOT: StartersSnapshot = {
  error: null,
  response: null,
  revision: 0,
  isCurrent: false,
  status: 'idle',
};
const store = createExternalStore<StartersSnapshot>(EMPTY_STARTERS_SNAPSHOT);

const refreshFlight = createTrailingSingleFlight();
let inventoryRevision = 0;
let nextRevision = 1;

registerAccountOwnedResource({
  clear: () => {
    refreshFlight.reset();
    inventoryRevision = 0;
    store.setSnapshot(EMPTY_STARTERS_SNAPSHOT);
  },
  name: 'starter-models',
});

export const refreshStarters = (): Promise<void> =>
  refreshFlight.run(() => {
    const owner = captureAccountScope();
    const inventory = inventoryRevision;
    store.patchSnapshot({ error: null, status: store.getSnapshot().response ? 'loaded' : 'loading' });

    return getStarterModels(owner.signal)
      .then((response) => {
        if (!isAccountScopeCurrent(owner) || inventory !== inventoryRevision) {
          return;
        }

        store.patchSnapshot({ error: null, response, revision: nextRevision++, isCurrent: true, status: 'loaded' });
      })
      .catch((error: unknown) => {
        if (!isAccountScopeCurrent(owner) || inventory !== inventoryRevision) {
          return;
        }

        store.patchSnapshot({
          isCurrent: false,
          error: getApiErrorMessage(error, 'Failed to load starter models.'),
          status: store.getSnapshot().response ? 'loaded' : 'error',
        });
      });
  });

/** Fetch on first use or retry after an error, so one failed load never sticks. */
export const ensureStartersLoaded = (): void => {
  const { status, error } = store.getSnapshot();

  if (status === 'idle' || status === 'error' || error !== null) {
    void refreshStarters();
  }
};

// Invalidate synchronously, before a completed job stops protecting its source in the queue.
// Keep the visible rows mounted while install bursts coalesce into one authoritative read.
export const invalidateStarterPlan = (): void => {
  inventoryRevision += 1;
  if (store.getSnapshot().isCurrent) {
    store.patchSnapshot({ isCurrent: false });
  }
};

export const refreshStartersIfLoaded = (): void => {
  if (store.getSnapshot().status !== 'idle') {
    invalidateStarterPlan();
    void refreshStarters();
  }
};

// A callback from the previous preview can outlive the render that started its replacement.
export const isStarterPlanCurrent = (expectedRevision?: number): boolean => {
  const { isCurrent, revision } = store.getSnapshot();
  return isCurrent && (expectedRevision === undefined || expectedRevision === revision);
};

export const getStartersSnapshot = (): StartersSnapshot => store.getSnapshot();

export const useStartersSelector = store.useSelector;

export const offerBuild = (response: StarterModelResponse | null) => {
  const offer = response?.catalog?.offer;
  if (!offer) {
    return null;
  }
  for (const row of response?.catalog?.rows ?? []) {
    const build = row.builds.find((candidate) => candidate.source === offer.source);
    if (build) {
      return { offer, row, build };
    }
  }
  return null;
};

// Custom mains have no catalog plan. Known components, paired weights and refiners cannot
// count as a generator on their own, even when their database type is "main".
export const hasGenerator = (models: readonly ModelConfig[], response: StarterModelResponse | null): boolean => {
  const available = models.filter((model) => !model.is_missing);
  if (available.some((model) => model.type === 'external_image_generator')) {
    return true;
  }
  const mains = new Set(
    available.filter((model) => model.type === 'main' && model.base !== 'sdxl-refiner').map((model) => model.key)
  );
  if (!mains.size || !response?.catalog) {
    return mains.size > 0;
  }
  const installed = new Set(available.map((model) => model.key));
  for (const row of response.catalog.rows) {
    for (const build of row.builds) {
      if (
        row.scope === 'models' &&
        build.fit !== 'blocked' &&
        build.files.length &&
        build.files.every((file) => !file.missing_key && file.installed_key && installed.has(file.installed_key))
      ) {
        return true;
      }
      for (const file of build.files) {
        if (file.installed_key) {
          mains.delete(file.installed_key);
        }
        if (file.missing_key) {
          mains.delete(file.missing_key);
        }
      }
    }
  }
  return mains.size > 0;
};

// A link identifies the offered main only. Resolve its actual files from the current account.
export const resolveStarterPreset = (
  key: string,
  response: StarterModelResponse | null,
  modelsByKey: ReadonlyMap<string, ModelConfig>
) => {
  const setup = offerBuild(response);
  const model = modelsByKey.get(key);
  if (!setup || !model || model.is_missing || setup.build.files.some((file) => file.missing_key)) {
    return null;
  }
  const { offer, build } = setup;
  if (build.files.find((file) => file.source === offer.source)?.installed_key !== key) {
    return null;
  }
  const companions: ModelConfig[] = [];
  for (const file of build.files) {
    if (file.source === offer.source) {
      continue;
    }
    const companion = file.installed_key ? modelsByKey.get(file.installed_key) : null;
    if (!companion || companion.is_missing) {
      return null;
    }
    companions.push(companion);
  }
  const { width, height, steps } = offer;
  return { model, companions, width, height, steps };
};
