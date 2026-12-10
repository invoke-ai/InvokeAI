/**
 * None snaps the bbox to the model grid; auto grows undersized content toward optimal area at its aspect ratio; manual
 * uses the selected size. Restore final output to the exact bbox. Hosted providers ignore the scaling method: they are
 * asked for one of their own sizes nearest the bbox (or the bbox itself when free-form), and the compiler restores
 * their output to the bbox.
 */

import type { GenerateModelConfig, PidMode } from '@features/generation/core/types';

import { getGenerationDimensions } from '@features/generation/core/baseGenerationPolicies';
import { resolveExternalCanvasRequestSize } from '@features/generation/core/externalProvider';
import { getMiniMaxH3ImageCanvasSize } from '@features/generation/core/minimaxH3ImageCanvas';
import { clampDimension } from '@features/generation/core/settings';

import type { CanvasScalingSettings } from './types';

export interface CanvasSize {
  width: number;
  height: number;
}

const snap = (value: number, grid: number): number => Math.max(grid, Math.round(value / grid) * grid);

/** SDXL's trained resolutions (either orientation): already optimal, so auto scaling leaves them alone. */
const SDXL_TRAINING_DIMENSIONS: readonly (readonly [number, number])[] = [
  [512, 2048],
  [512, 1984],
  [512, 1920],
  [512, 1856],
  [576, 1792],
  [576, 1728],
  [576, 1664],
  [640, 1600],
  [640, 1536],
  [704, 1472],
  [704, 1408],
  [704, 1344],
  [768, 1344],
  [768, 1280],
  [832, 1216],
  [832, 1152],
  [896, 1152],
  [896, 1088],
  [960, 1088],
  [960, 1024],
  [1024, 1024],
];

const isSdxlTrainingSize = (base: string, { height, width }: CanvasSize): boolean =>
  base === 'sdxl' &&
  SDXL_TRAINING_DIMENSIONS.some(([a, b]) => (a === width && b === height) || (a === height && b === width));

/** Auto grows only below optimal area, preserving aspect ratio on the model grid. */
const growToOptimalArea = (size: CanvasSize, optimal: number, grid: number, max: number): CanvasSize => {
  const width = snap(size.width, grid);
  const height = snap(size.height, grid);
  const targetArea = optimal * optimal;
  if (width * height >= targetArea) {
    return { height, width };
  }
  if (width === height) {
    return { height: optimal, width: optimal };
  }
  const ratio = width / height;
  const scaled = { height, width };
  let longest = optimal - grid;
  while (scaled.width * scaled.height < targetArea && longest < max) {
    longest += grid;
    if (ratio > 1) {
      scaled.width = longest;
      scaled.height = snap(longest / ratio, grid);
    } else {
      scaled.height = longest;
      scaled.width = snap(longest * ratio, grid);
    }
  }
  return scaled;
};

export const resolveCanvasProcessingSize = (
  // Keep the variant (Wan 5B and A14B use different grids) and a provider's capabilities (its sizes).
  model: GenerateModelConfig,
  pidMode: PidMode,
  bbox: CanvasSize,
  scaling: CanvasScalingSettings | undefined
): CanvasSize => {
  if (model.type === 'external_image_generator') {
    return resolveExternalCanvasRequestSize(model, bbox);
  }
  const { grid, max, optimal } = getGenerationDimensions(model, pidMode);
  const size = ((): CanvasSize => {
    switch (scaling?.method) {
      case 'auto': {
        const grown = isSdxlTrainingSize(model.base, bbox) ? bbox : growToOptimalArea(bbox, optimal, grid, max);
        return { height: clampDimension(grown.height, grid, max), width: clampDimension(grown.width, grid, max) };
      }
      case 'manual':
        return {
          height: clampDimension(scaling.height ?? bbox.height, grid, max),
          width: clampDimension(scaling.width ?? bbox.width, grid, max),
        };
      default:
        return { height: clampDimension(bbox.height, grid, max), width: clampDimension(bbox.width, grid, max) };
    }
  })();

  // MiniMax-H3-Image renders below its minimum area on a larger canvas; the compiler resizes the result to the bbox.
  return model.base === 'minimax-h3-image' ? getMiniMaxH3ImageCanvasSize(size, grid, max) : size;
};
