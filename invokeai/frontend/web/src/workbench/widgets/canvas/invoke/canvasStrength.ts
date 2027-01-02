import { getExternalSamplingControl } from '@features/generation/settings';

/** Persisted canvas denoising key, default and clamp, shared by UI and invocation; txt2img ignores it. */

/** The persisted key inside the canvas widget's `state.values`. */
export const CANVAS_DENOISING_STRENGTH_KEY = 'denoisingStrength';

/** Default strength when unset — a moderate img2img denoise (legacy parity). */
export const DEFAULT_CANVAS_DENOISING_STRENGTH = 0.75;

/** Inclusive slider/value bounds. */
export const MIN_CANVAS_DENOISING_STRENGTH = 0.01;
export const MAX_CANVAS_DENOISING_STRENGTH = 1;

/** Clamps to `[MIN, MAX]`, snapping a non-finite value to the default. */
export const clampCanvasDenoisingStrength = (value: number): number =>
  Number.isFinite(value)
    ? Math.min(MAX_CANVAS_DENOISING_STRENGTH, Math.max(MIN_CANVAS_DENOISING_STRENGTH, value))
    : DEFAULT_CANVAS_DENOISING_STRENGTH;

/**
 * The strength a canvas starts from: a hosted model that takes a strength names its own default; every other model
 * uses the shared one.
 */
export const getCanvasStrengthDefault = (generateValues: Record<string, unknown> | undefined): number => {
  const model = generateValues?.model as Parameters<typeof getExternalSamplingControl>[0];
  const modelDefault = getExternalSamplingControl(model, 'strength')?.defaultValue ?? null;

  return modelDefault === null ? DEFAULT_CANVAS_DENOISING_STRENGTH : clampCanvasDenoisingStrength(modelDefault);
};

/** A value the user set, else `fallback` (the default for the model in use). */
export const readCanvasDenoisingStrength = (
  values: Record<string, unknown> | undefined,
  fallback: number = DEFAULT_CANVAS_DENOISING_STRENGTH
): number => {
  const raw = values?.[CANVAS_DENOISING_STRENGTH_KEY];
  return typeof raw === 'number' && Number.isFinite(raw) ? clampCanvasDenoisingStrength(raw) : fallback;
};
