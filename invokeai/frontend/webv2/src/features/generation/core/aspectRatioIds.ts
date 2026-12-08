/** The built-in ratios; a leaf, so provider policy can name them without importing settings. */

import type { AspectRatioId } from './types';

/** Preset ratios, with the preset to switch to when dimensions are swapped. */
export const ASPECT_RATIO_MAP: Record<Exclude<AspectRatioId, 'Free'>, { ratio: number; inverseId: AspectRatioId }> = {
  '8:1': { inverseId: '1:8', ratio: 8 / 1 },
  '4:1': { inverseId: '1:4', ratio: 4 / 1 },
  '21:9': { inverseId: '9:21', ratio: 21 / 9 },
  '16:9': { inverseId: '9:16', ratio: 16 / 9 },
  '3:2': { inverseId: '2:3', ratio: 3 / 2 },
  '5:4': { inverseId: '4:5', ratio: 5 / 4 },
  '4:3': { inverseId: '3:4', ratio: 4 / 3 },
  '1:1': { inverseId: '1:1', ratio: 1 },
  '3:4': { inverseId: '4:3', ratio: 3 / 4 },
  '4:5': { inverseId: '5:4', ratio: 4 / 5 },
  '2:3': { inverseId: '3:2', ratio: 2 / 3 },
  '9:16': { inverseId: '16:9', ratio: 9 / 16 },
  '1:4': { inverseId: '4:1', ratio: 1 / 4 },
  '9:21': { inverseId: '21:9', ratio: 9 / 21 },
  '1:8': { inverseId: '8:1', ratio: 1 / 8 },
};

export const ASPECT_RATIO_OPTIONS: AspectRatioId[] = [
  'Free',
  '21:9',
  '16:9',
  '3:2',
  '4:3',
  '1:1',
  '3:4',
  '2:3',
  '9:16',
  '9:21',
];

export const isAspectRatioId = (value: unknown): value is AspectRatioId =>
  value === 'Free' || (typeof value === 'string' && value in ASPECT_RATIO_MAP);
