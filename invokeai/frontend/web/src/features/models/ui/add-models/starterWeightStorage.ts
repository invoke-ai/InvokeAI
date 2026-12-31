import type { StarterModel, WeightStorage } from '@features/models/core/types';
import type { Fp8StorageSupportSnapshot } from '@features/models/data/fp8StorageSupportStore';

import { getWeightStorageOptions } from '@features/models/data/fp8StorageSupportStore';

export const getStarterWeightStorageOptions = (
  snapshot: Fp8StorageSupportSnapshot,
  model: StarterModel
): readonly string[] | null => {
  if (model.type !== 'main' || !model.format) {
    return null;
  }

  const options = getWeightStorageOptions(snapshot, { base: model.base, format: model.format, type: model.type });

  if (!options?.includes('dense')) {
    return null;
  }

  return options.includes('fp8') ? options.filter((option) => option !== 'fp8') : options;
};

export const getStarterWeightStorageSelection = (
  snapshot: Fp8StorageSupportSnapshot,
  model: StarterModel,
  selection: WeightStorage | undefined
): WeightStorage | undefined => {
  const options = getStarterWeightStorageOptions(snapshot, model);

  return selection !== undefined && options?.includes(selection) ? selection : undefined;
};
