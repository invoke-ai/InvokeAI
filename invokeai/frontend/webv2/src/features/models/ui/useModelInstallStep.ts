import type { StarterModel } from '@features/models/core/types';

import { useActiveInstallSources } from '@features/models/data/installsStore';
import { ensureStartersLoaded, useStartersSelector } from '@features/models/data/startersStore';
import { getStarterModelInstallSources } from '@features/models/ui/add-models/starterModelInstallSources';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useCallback, useMemo } from 'react';

import { useOpenAddModelsSearch } from './ModelsUiContext';

/** What a surface that needs a missing model can offer next. */
export type ModelInstallStep =
  /** This session cannot manage models. */
  | { kind: 'ask-admin' }
  /** No starter installs it, so only the Model Manager can. */
  | { kind: 'manual' }
  | { kind: 'installing' }
  /** Opens Add Models searched to the starter, so the user reviews it before installing. */
  | { kind: 'install'; open: () => void };

const EMPTY_STARTERS: readonly StarterModel[] = [];
const ASK_ADMIN: ModelInstallStep = { kind: 'ask-admin' };
const MANUAL: ModelInstallStep = { kind: 'manual' };
const INSTALLING: ModelInstallStep = { kind: 'installing' };

const selectStarterModels = (snapshot: {
  response: { starter_models: StarterModel[] } | null;
}): readonly StarterModel[] => snapshot.response?.starter_models ?? EMPTY_STARTERS;

/** The next step toward installing the starter named `modelName`. */
export const useModelInstallStep = (modelName: string): ModelInstallStep => {
  const openAddModelsSearch = useOpenAddModelsSearch();
  const starterModels = useStartersSelector(selectStarterModels);
  const activeInstallSources = useActiveInstallSources();

  useMountEffect(() => {
    if (openAddModelsSearch) {
      ensureStartersLoaded();
    }
  });

  const sources = useMemo(() => {
    const starter = starterModels.find((candidate) => candidate.name === modelName);

    return starter ? getStarterModelInstallSources(starter) : [];
  }, [modelName, starterModels]);
  const isInstalling = sources.some((entry) => activeInstallSources.has(entry.source));
  const open = useCallback(() => openAddModelsSearch?.(modelName), [modelName, openAddModelsSearch]);

  return useMemo(() => {
    if (!openAddModelsSearch) {
      return ASK_ADMIN;
    }
    if (isInstalling) {
      return INSTALLING;
    }

    return sources.length === 0 ? MANUAL : { kind: 'install', open };
  }, [isInstalling, open, openAddModelsSearch, sources.length]);
};
