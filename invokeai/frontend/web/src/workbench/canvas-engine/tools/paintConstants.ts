import { MAX_BRUSH_SIZE, MIN_BRUSH_SIZE } from '@workbench/canvas-engine/engineStores';

/** Strokes and shapes paint a mask as an opaque stencil: only alpha matters, compositing colorizes it. */
export const MASK_PAINT_COLOR = '#ffffff';

/** Freehand `thinning` applied when brush pressure sensitivity is on. */
export const PRESSURE_THINNING = 0.5;

/** Fraction to grow/shrink the brush/eraser diameter per size-step notch (ctrl/cmd+wheel or `[`/`]`). */
export const SIZE_STEP_FACTOR = 0.1;

/** Clamps a brush/eraser diameter while retaining hundredth-pixel precision. */
export const clampBrushSize = (value: number): number =>
  Math.max(MIN_BRUSH_SIZE, Math.min(MAX_BRUSH_SIZE, Math.round(value * 100) / 100));

export const stepBrushSize = (size: number, direction: 1 | -1): number =>
  clampBrushSize(size * (1 + direction * SIZE_STEP_FACTOR));

/** Steps a 0–1 paint option to the next multiple of 5%, or by 1% when `fine`. */
export const stepPaintFraction = (value: number, direction: 1 | -1, fine: boolean): number => {
  const step = fine ? 1 : 5;
  const percent = Math.round(value * 100);
  const next = direction > 0 ? Math.floor(percent / step) + 1 : Math.ceil(percent / step) - 1;
  return Math.max(0, Math.min(100, next * step)) / 100;
};
