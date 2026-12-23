/** Pure policy for hosted image providers' options, named sizes and the invocation fields they compile to. */

import type {
  ExternalGenerationMode,
  ExternalImageSize,
  ExternalModelCapabilities,
  ExternalOptionValues,
  ExternalResolutionPreset,
  GenerateModelConfig,
  GenerateReferenceImageAsset,
  GenerateSettings,
} from './types';

import { DEFAULT_MAX_DIMENSION } from './dimensionLimits';
import { getExternalOptionsMetadata, resolveExternalOptionValues } from './externalOptions';

export const isExternalGenerationMode = (value: unknown): value is ExternalGenerationMode =>
  value === 'txt2img' || value === 'img2img' || value === 'inpaint';

const getCapabilities = (model: GenerateModelConfig | undefined): ExternalModelCapabilities | null =>
  model?.type === 'external_image_generator' ? (model.capabilities ?? null) : null;

export type ExternalSamplingControlName = 'guidance' | 'steps' | 'strength';

/** The range a model's panel schema gives one numeric control; a missing bound is null, and the UI picks its own. */
export interface ExternalSamplingControl {
  min: number | null;
  max: number | null;
  sliderMax: number | null;
  step: number | null;
  /** The model's default value, if it names one. */
  defaultValue: number | null;
}

const SAMPLING_CAPABILITY = {
  guidance: 'supports_guidance',
  steps: 'supports_steps',
  strength: 'supports_strength',
} as const satisfies Record<ExternalSamplingControlName, keyof ExternalModelCapabilities>;

const finiteOrNull = (value: number | null | undefined): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

/** The control's range when the model supports it, else null: the control is hidden and nothing is sent. */
export const getExternalSamplingControl = (
  model: GenerateModelConfig | undefined,
  name: ExternalSamplingControlName
): ExternalSamplingControl | null => {
  if (model?.type !== 'external_image_generator' || model.capabilities?.[SAMPLING_CAPABILITY[name]] !== true) {
    return null;
  }

  const panel = model.panel_schema?.generation?.find((control) => control.name === name);

  return {
    defaultValue: finiteOrNull(model.default_settings?.[name]),
    // The server bounds a value by the input range, else the slider range.
    max: finiteOrNull(panel?.number_input_max) ?? finiteOrNull(panel?.slider_max),
    min: finiteOrNull(panel?.number_input_min) ?? finiteOrNull(panel?.slider_min),
    sliderMax: finiteOrNull(panel?.slider_max),
    step: finiteOrNull(panel?.fine_step),
  };
};

/** Why `value` is outside the model's range for `name`, or null; the server rejects the same values. */
export const getExternalSamplingReason = (
  model: GenerateModelConfig | undefined,
  name: Exclude<ExternalSamplingControlName, 'strength'>,
  value: number
): string | null => {
  const control = getExternalSamplingControl(model, name);

  if (!control || !model) {
    return null;
  }

  const label = name === 'steps' ? 'Steps' : 'Guidance';

  if (control.min !== null && value < control.min) {
    return `${label} must be at least ${control.min} for ${model.name}.`;
  }

  return control.max !== null && value > control.max
    ? `${label} must be at most ${control.max} for ${model.name}.`
    : null;
};

/** The model's range clamp for a default or a canvas value; unbounded sides stay open. */
export const clampToExternalSamplingControl = (control: ExternalSamplingControl, value: number): number =>
  Math.min(control.max ?? Number.POSITIVE_INFINITY, Math.max(control.min ?? Number.NEGATIVE_INFINITY, value));

/** Canvas modes beyond image-to-image need the model's `inpaint` mode (a provider mask). */
export const supportsExternalInpaint = (model: GenerateModelConfig | undefined): boolean =>
  getCapabilities(model)?.modes?.includes('inpaint') === true;

/** Init, reference and output images of one request share this total; null when the model sets none. */
export const getExternalMaxTotalImages = (model: GenerateModelConfig | undefined): number | null =>
  getCapabilities(model)?.max_total_images ?? null;

/** Init and reference images of one request share this total; null when the model sets none. */
export const getExternalMaxInputImages = (model: GenerateModelConfig | undefined): number | null =>
  getCapabilities(model)?.max_input_images ?? null;

/** The smallest output area (width times height) the provider accepts; null when the model sets none. */
export const getExternalMinImagePixels = (model: GenerateModelConfig | undefined): number | null =>
  getCapabilities(model)?.min_image_pixels ?? null;

/** The largest output aspect ratio (long side over short side) the provider accepts; null when the model sets none. */
export const getExternalMaxAspectRatio = (model: GenerateModelConfig | undefined): number | null =>
  getCapabilities(model)?.max_aspect_ratio ?? null;

export const getExternalResolutionPresets = (model: GenerateModelConfig | undefined): ExternalResolutionPreset[] => {
  const presets = getCapabilities(model)?.resolution_presets;

  return Array.isArray(presets) ? presets : [];
};

/** Fixed sizes per ratio, as `[ratio, size]` pairs in the provider's order; empty for free-form providers. */
export const getExternalAspectRatioSizes = (
  model: GenerateModelConfig | undefined
): Array<[ratio: string, size: ExternalImageSize]> => {
  const sizes = getCapabilities(model)?.aspect_ratio_sizes;

  return sizes ? Object.entries(sizes) : [];
};

/** Dimensions select the preset; the stored name breaks ties if the provider advertises duplicate sizes. */
export const findExternalResolutionPreset = (
  settings: Pick<GenerateSettings, 'externalImageSize' | 'height' | 'width'>,
  model: GenerateModelConfig | undefined
): ExternalResolutionPreset | null => {
  const presets = getExternalResolutionPresets(model).filter(
    (preset) => preset.width === settings.width && preset.height === settings.height
  );

  return presets.find((preset) => preset.image_size === settings.externalImageSize) ?? presets[0] ?? null;
};

/** Only an exact match of the current size; a pick left over from another model never overrides dimensions. */
export const resolveExternalImageSize = (
  settings: Pick<GenerateSettings, 'externalImageSize' | 'height' | 'width'>,
  model: GenerateModelConfig | undefined
): string | null => findExternalResolutionPreset(settings, model)?.image_size ?? null;

/** A "W:H" ratio of whole numbers, the only form the backend sizes from (`_size_for_ratio`). */
const parseWholeRatio = (ratio: string): ExternalImageSize | null => {
  const match = /^(\d+):(\d+)$/.exec(ratio);
  const width = Number(match?.[1]);
  const height = Number(match?.[2]);

  return width > 0 && height > 0 ? { height, width } : null;
};

/**
 * Resolution presets, else fixed per-ratio sizes, else each allowed ratio's smallest exact multiple covering the
 * frame. The backend's `_bucket_request` passes all of these through unchanged.
 */
const getCanvasRequestSizes = (
  model: GenerateModelConfig,
  frame: ExternalImageSize
): Array<{ ratio: string; size: ExternalImageSize }> => {
  const presets = getExternalResolutionPresets(model);

  if (presets.length > 0) {
    return presets.map((preset) => ({ ratio: preset.aspect_ratio, size: preset }));
  }

  const sizes = getExternalAspectRatioSizes(model);

  if (sizes.length > 0) {
    return sizes.map(([ratio, size]) => ({ ratio, size }));
  }

  const capabilities = getCapabilities(model);
  const maxSize = capabilities?.max_image_size;

  return (capabilities?.allowed_aspect_ratios ?? []).flatMap((ratio) => {
    const unit = parseWholeRatio(ratio);

    if (!unit) {
      return [];
    }

    const scale = Math.min(
      Math.ceil(Math.max(frame.width / unit.width, frame.height / unit.height)),
      Math.floor(Math.min(maxSize?.width ?? DEFAULT_MAX_DIMENSION, DEFAULT_MAX_DIMENSION) / unit.width),
      Math.floor(Math.min(maxSize?.height ?? DEFAULT_MAX_DIMENSION, DEFAULT_MAX_DIMENSION) / unit.height)
    );

    return scale >= 1 ? [{ ratio, size: { height: unit.height * scale, width: unit.width * scale } }] : [];
  });
};

/** Shape-limited providers get the closest ratio's smallest covering size, else its largest; free-form, the frame. */
export const resolveExternalCanvasRequestSize = (
  model: GenerateModelConfig,
  frame: ExternalImageSize
): ExternalImageSize => {
  const candidates = getCanvasRequestSizes(model, frame);

  if (candidates.length === 0) {
    return { height: frame.height, width: frame.width };
  }

  const frameRatio = frame.width / frame.height;
  const ratioDistance = ({ size }: (typeof candidates)[number]) =>
    Math.abs(Math.log(size.width / size.height / frameRatio));
  const closest = candidates.reduce((best, candidate) =>
    ratioDistance(candidate) < ratioDistance(best) ? candidate : best
  );
  const area = ({ size }: (typeof candidates)[number]) => size.width * size.height;
  const sameRatio = candidates.filter((candidate) => candidate.ratio === closest.ratio);
  const covering = sameRatio.filter(({ size }) => size.width >= frame.width && size.height >= frame.height);
  const { size } =
    covering.length > 0
      ? covering.reduce((best, candidate) => (area(candidate) < area(best) ? candidate : best))
      : sameRatio.reduce((best, candidate) => (area(candidate) > area(best) ? candidate : best));

  return { height: size.height, width: size.width };
};

export const getExternalReferenceImages = (
  settings: Pick<GenerateSettings, 'referenceImages'>,
  model: GenerateModelConfig
): GenerateReferenceImageAsset[] =>
  getCapabilities(model)?.supports_reference_images === true
    ? settings.referenceImages.flatMap((referenceImage) =>
        referenceImage.isEnabled &&
        referenceImage.config.type === 'external_reference_image' &&
        referenceImage.config.image !== null
          ? [referenceImage.config.image]
          : []
      )
    : [];

/** Worded once for readiness and for the invoke-time pixel-coverage check. */
export const describeExternalCanvasRefusal = (
  model: Pick<GenerateModelConfig, 'name'>,
  refusal: { kind: 'control_layer' | 'regional_guidance'; layerName: string } | { kind: 'raster_content' }
): string => {
  switch (refusal.kind) {
    case 'control_layer':
      return `${model.name} does not support control layer "${refusal.layerName}". Disable it to generate.`;
    case 'regional_guidance':
      return `${model.name} does not support regional guidance layer "${refusal.layerName}". Disable it to generate.`;
    case 'raster_content':
      return `${model.name} cannot use image content in the generation frame. Hide or move raster content out of the frame to generate.`;
  }
};

/** Canvas edits (image-to-image, inpaint, outpaint) all need the frame content as an init image. */
export const isExternalTextOnlyCanvasModel = (model: GenerateModelConfig): boolean =>
  model.type === 'external_image_generator' &&
  !(model.capabilities?.modes ?? ['txt2img']).some((mode) => mode === 'img2img' || mode === 'inpaint');

/** Whether a request has an init image (a Canvas edit mode) or enabled reference images. */
export const hasExternalImageInputs = (
  settings: Pick<GenerateSettings, 'referenceImages'>,
  model: GenerateModelConfig,
  mode: ExternalGenerationMode
): boolean => mode !== 'txt2img' || getExternalReferenceImages(settings, model).length > 0;

export interface ExternalSamplingFields {
  steps?: number;
  guidance?: number;
  strength?: number;
}

/**
 * The generic node's sampling inputs: each only when the model supports it, clamped to its range. Strength is the
 * canvas strength of an edit and absent for text-to-image, which has no init image to keep.
 */
export const getExternalSamplingFields = (
  settings: Pick<GenerateSettings, 'cfgScale' | 'steps'>,
  model: GenerateModelConfig,
  canvasStrength: number | null
): ExternalSamplingFields => {
  const steps = getExternalSamplingControl(model, 'steps');
  const guidance = getExternalSamplingControl(model, 'guidance');
  const strength = canvasStrength === null ? null : getExternalSamplingControl(model, 'strength');

  return {
    ...(steps ? { steps: Math.round(clampToExternalSamplingControl(steps, settings.steps)) } : {}),
    ...(guidance ? { guidance: clampToExternalSamplingControl(guidance, settings.cfgScale) } : {}),
    ...(strength && canvasStrength !== null
      ? { strength: clampToExternalSamplingControl(strength, canvasStrength) }
      : {}),
  };
};

/** The `provider_options` of the generic external node: every applicable declared option with its effective value. */
export const getExternalProviderOptions = (
  settings: Pick<GenerateSettings, 'externalOptions' | 'referenceImages'>,
  model: GenerateModelConfig,
  mode: ExternalGenerationMode
): ExternalOptionValues =>
  resolveExternalOptionValues(model, settings.externalOptions, hasExternalImageInputs(settings, model, mode));

/** Metadata mirrors what the node records itself (`external_options`), so Generate and Canvas outputs recall alike. */
export const getExternalProviderMetadata = (
  settings: GenerateSettings,
  model: GenerateModelConfig,
  providerOptions: ExternalOptionValues,
  sampling: ExternalSamplingFields = {}
): Record<string, unknown> => {
  // Steps and CFG are recorded only where the request carries them, so a recall never shows a value the model ignored.
  const metadata: Record<string, unknown> = {
    cfg_scale: sampling.guidance,
    steps: sampling.steps,
    ...(sampling.strength === undefined ? {} : { strength: sampling.strength }),
  };
  const imageSize = resolveExternalImageSize(settings, model);

  if (imageSize !== null) {
    metadata.image_size = imageSize;
  }

  return { ...metadata, ...getExternalOptionsMetadata(providerOptions) };
};
