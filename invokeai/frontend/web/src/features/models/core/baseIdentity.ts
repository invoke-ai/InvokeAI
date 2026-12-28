import type { components } from '@api/schema';

import type { ModelBase, ModelConfig } from './types';

// Model identity registry: base labels, colors and scalar display facts, and the known model types.
// Generation behavior keyed by base lives in @features/generation/settings.

/** Fallback display casing for open-union taxonomy values ("t5_encoder" -> "T5 Encoder"). */
export const toTitleCase = (value: string): string =>
  value.replaceAll(/[_-]+/g, ' ').replace(/\w\S*/g, (word) => word.charAt(0).toUpperCase() + word.slice(1));

export type ModelBaseColorPalette =
  | 'aqua'
  | 'azure'
  | 'blue'
  | 'coral'
  | 'cyan'
  | 'gold'
  | 'gray'
  | 'green'
  | 'ice'
  | 'lavender'
  | 'lime'
  | 'mint'
  | 'orange'
  | 'peach'
  | 'periwinkle'
  | 'pink'
  | 'purple'
  | 'red'
  | 'sage'
  | 'silver'
  | 'steel'
  | 'teal';

export interface ModelBaseInfo {
  base: ModelBase;
  /** Short form, for badges and filter chips. */
  label: string;
  /** Spelled-out form for list group headers; falls back to `label`. */
  longLabel?: string;
  colorPalette: ModelBaseColorPalette;
  description?: string;
  supportsDiffusersConversion?: boolean;
}

export const MODEL_BASES = {
  'sd-1': {
    base: 'sd-1',
    label: 'SD 1.x',
    longLabel: 'Stable Diffusion 1.x',
    colorPalette: 'green',
    supportsDiffusersConversion: true,
  },
  'sd-2': {
    base: 'sd-2',
    label: 'SD 2.x',
    longLabel: 'Stable Diffusion 2.x',
    colorPalette: 'sage',
    supportsDiffusersConversion: true,
  },
  sdxl: {
    base: 'sdxl',
    label: 'SDXL',
    longLabel: 'Stable Diffusion XL',
    colorPalette: 'blue',
    supportsDiffusersConversion: true,
  },
  'sdxl-refiner': {
    base: 'sdxl-refiner',
    label: 'SDXL Refiner',
    longLabel: 'Stable Diffusion XL Refiner',
    colorPalette: 'steel',
  },
  'sd-3': {
    base: 'sd-3',
    label: 'SD 3.x',
    longLabel: 'Stable Diffusion 3.x',
    colorPalette: 'purple',
  },
  flux: {
    base: 'flux',
    label: 'FLUX',
    colorPalette: 'teal',
  },
  flux2: {
    base: 'flux2',
    label: 'FLUX.2',
    colorPalette: 'ice',
  },
  flux3: {
    base: 'flux3',
    label: 'FLUX.3',
    // A deeper sky blue: the next step on from FLUX.2's ice, as ice is from FLUX.1's teal.
    colorPalette: 'azure',
  },
  cogview4: {
    base: 'cogview4',
    label: 'CogView4',
    colorPalette: 'red',
  },
  'ernie-image': {
    base: 'ernie-image',
    label: 'ERNIE-Image',
    colorPalette: 'orange',
  },
  'qwen-image': {
    base: 'qwen-image',
    label: 'Qwen Image',
    colorPalette: 'cyan',
  },
  'qwen-image-2-1': {
    base: 'qwen-image-2-1',
    label: 'Qwen-Image-2.1',
    // A deeper cyan: of the Qwen-Image family, yet told apart from it, as their models and LoRAs do not mix.
    colorPalette: 'aqua',
  },
  'z-image': {
    base: 'z-image',
    label: 'Z-Image',
    colorPalette: 'gold',
  },
  'ideogram-4': {
    base: 'ideogram-4',
    label: 'Ideogram 4',
    colorPalette: 'lavender',
  },
  'krea-2': {
    base: 'krea-2',
    label: 'Krea-2',
    colorPalette: 'silver',
  },
  anima: {
    base: 'anima',
    label: 'Anima',
    colorPalette: 'pink',
  },
  'moss-image': {
    base: 'moss-image',
    label: 'MOSS-Image',
    colorPalette: 'lime',
  },
  'minimax-h3-image': {
    base: 'minimax-h3-image',
    label: 'MiniMax-H3-Image',
    colorPalette: 'peach',
  },
  wan: {
    base: 'wan',
    label: 'Wan 2.2',
    colorPalette: 'periwinkle',
    description: 'Video architecture used for image generation at a single frame.',
  },
  'minimax-h3': {
    base: 'minimax-h3',
    label: 'MiniMax H3',
    colorPalette: 'coral',
    description: 'Video architecture that generates video with synchronized audio.',
  },
  'ltx-2': {
    base: 'ltx-2',
    label: 'LTX-2',
    colorPalette: 'mint',
    description: 'Video architecture that generates video with synchronized audio.',
  },
  any: {
    base: 'any',
    label: 'Any',
    colorPalette: 'gray',
  },
  external: {
    base: 'external',
    label: 'External',
    colorPalette: 'gray',
  },
  unknown: {
    base: 'unknown',
    label: 'Unknown',
    colorPalette: 'gray',
  },
} satisfies Record<string, ModelBaseInfo>;

export type KnownModelBase = keyof typeof MODEL_BASES;

export const KNOWN_MODEL_BASES = Object.keys(MODEL_BASES) as KnownModelBase[];

// Unknown bases are display-safe here, but generation support is decided in baseGenerationPolicies.ts.
export const getModelBaseInfo = (base: ModelBase): ModelBaseInfo =>
  (MODEL_BASES as Record<string, ModelBaseInfo>)[base] ?? {
    base,
    label: toTitleCase(base),
    colorPalette: 'gray',
  };

export const getModelBaseLabel = (base: ModelBase): string => getModelBaseInfo(base).label;

/** Spelled-out base name for list group headers; short bases read the same either way. */
export const getModelBaseLongLabel = (base: ModelBase): string => {
  const info = getModelBaseInfo(base);

  return info.longLabel ?? info.label;
};

export const getModelBaseColorPalette = (base: ModelBase): ModelBaseColorPalette => getModelBaseInfo(base).colorPalette;

export const isConvertibleToDiffusers = (model: Pick<ModelConfig, 'base' | 'format' | 'type'>): boolean =>
  model.format === 'checkpoint' &&
  model.type === 'main' &&
  Boolean(getModelBaseInfo(model.base).supportsDiffusersConversion);

// Move a type here when the backend drops it: old image records still hold it.
type DroppedModelType = 'video';

const KNOWN_MODEL_TYPES: Record<components['schemas']['ModelType'] | DroppedModelType, true> = {
  onnx: true,
  main: true,
  vae: true,
  lora: true,
  control_lora: true,
  controlnet: true,
  embedding: true,
  ip_adapter: true,
  clip_vision: true,
  clip_embed: true,
  t2i_adapter: true,
  t5_encoder: true,
  qwen3_encoder: true,
  qwen_vl_encoder: true,
  qwen3_vl_encoder: true,
  qwen3_vl_vision_tower: true,
  qwen3_5_encoder: true,
  mistral_encoder: true,
  wan_t5_encoder: true,
  gemma2_encoder: true,
  gemma4_encoder: true,
  spandrel_image_to_image: true,
  siglip: true,
  flux_redux: true,
  llava_onevision: true,
  prompt_enhancer: true,
  text_llm: true,
  external_image_generator: true,
  pid_decoder: true,
  ltx2_duration_head: true,
  tiny_autoencoder: true,
  unknown: true,
  video: true,
};

export const isKnownModelType = (type: string): boolean => Object.hasOwn(KNOWN_MODEL_TYPES, type);

/** FLUX.1 Fill edits an image under a mask: it needs fill conditioning, so it cannot text-to-image, upscale or take a Control LoRA. */
export const isFluxFillModel = (model: { base: string; variant?: unknown }): boolean =>
  model.base === 'flux' && model.variant === 'dev_fill';
