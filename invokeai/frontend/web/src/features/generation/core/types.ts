import type { ComponentSlotDefinition } from '@features/generation/core/componentSlots';
import type { BackendGraphContract, GraphContract } from '@features/generation/core/contracts';
import type { DynamicPromptsSeedBehaviour } from '@features/generation/core/dynamicPrompts';
import type { PromptTemplateSnapshot } from '@features/generation/core/promptTemplates';
import type { ModelRole } from '@features/models';
import type { ObjectDetectorRef } from '@features/models/objectDetectors';
import type { SeedMode } from '@platform/core/seed';

export type ModelIdentifierConfig = {
  key: string;
  name: string;
  base: string;
  type: string;
  format?: string;
  variant?: string | null;
  roles?: readonly ModelRole[];
  hash?: string;
  /** Registered, but its files are gone: listed in the library, never loadable. */
  is_missing?: boolean;
  submodel_type?: string;
  [key: string]: unknown;
};

export type MainModelConfig = ModelIdentifierConfig & {
  type: 'main';
  default_settings?: {
    scheduler?: string | null;
    steps?: number | null;
    cfg_scale?: number | null;
    guidance?: number | null;
    cfg_rescale_multiplier?: number | null;
    width?: number | null;
    height?: number | null;
    vae?: string | null;
    vae_precision?: string | null;
    components?: Record<string, string> | null;
  } | null;
};

export type ExternalGenerationMode = 'txt2img' | 'img2img' | 'inpaint';

export interface ExternalImageSize {
  width: number;
  height: number;
}

/** A provider's named size at one aspect ratio, e.g. Gemini's `1K` at `16:9`. */
export interface ExternalResolutionPreset {
  label: string;
  aspect_ratio: string;
  image_size: string;
  width: number;
  height: number;
}

/** The capability matrix the backend records for an external model (`ExternalModelCapabilities`). */
export interface ExternalModelCapabilities {
  modes?: string[];
  supports_seed?: boolean;
  supports_negative_prompt?: boolean;
  supports_reference_images?: boolean;
  max_reference_images?: number | null;
  max_images_per_request?: number | null;
  max_image_size?: ExternalImageSize | null;
  allowed_aspect_ratios?: string[] | null;
  /** Fixed output size per aspect ratio, for providers that accept no free-form dimensions. */
  aspect_ratio_sizes?: Record<string, ExternalImageSize> | null;
  resolution_presets?: ExternalResolutionPreset[] | null;
}

export type ExternalImageGeneratorModelConfig = ModelIdentifierConfig & {
  base: 'external';
  type: 'external_image_generator';
  format: 'external_api';
  provider_id?: string;
  capabilities?: ExternalModelCapabilities | null;
  default_settings?: {
    width?: number | null;
    height?: number | null;
    num_images?: number | null;
  } | null;
};

export type GenerateModelConfig = MainModelConfig | ExternalImageGeneratorModelConfig;

export type ComponentModelConfig = ModelIdentifierConfig;

export type VaeModelConfig = ModelIdentifierConfig & {
  type: 'vae';
};

export type LoraModelConfig = ModelIdentifierConfig & {
  type: 'lora';
  trigger_phrases?: string[] | null;
  default_settings?: {
    weight?: number | null;
    weight_max?: number | null;
    weight_min?: number | null;
  } | null;
  variant?: string | null;
};

export type WanLoraTarget = 'high' | 'low' | 'both';

export interface GenerateLora {
  isEnabled: boolean;
  model: LoraModelConfig;
  weight: number;
  target?: WanLoraTarget;
  lowNoiseWeight?: number;
}

export interface ImageWithDims {
  image_name: string;
  width: number;
  height: number;
}

/** Each part applies only until the user picks a model or system prompt themselves. */
export interface ExpandPromptSuggestion {
  modelSource: string | null;
  /** File names of single-file builds of the same model, matched against the end of an installed model's source. */
  modelFileNames?: readonly string[];
  modelName: string | null;
  /** For a text-only rewrite. */
  systemPromptId: string | null;
  /** Replaces `systemPromptId` whenever `image` is actually sent; a prompt written for an image must not run without one. */
  imageSystemPromptId: string | null;
  image: ImageWithDims | null;
}

export interface CroppableImageWithDims {
  original: { image: ImageWithDims };
  crop?: {
    image: ImageWithDims;
    box: { x: number; y: number; width: number; height: number };
    ratio: number | null;
  };
}

/** Canonical persisted/metadata asset for global Generate reference images. */
export type GenerateReferenceImageAsset = CroppableImageWithDims;

export type ClipVisionModel = 'ViT-H' | 'ViT-G' | 'ViT-L';

export type IPAdapterMethod = 'full' | 'style' | 'composition' | 'style_strong' | 'style_precise';

export type FluxReduxImageInfluence = 'lowest' | 'low' | 'medium' | 'high' | 'highest';

type IPAdapterReferenceImageConfig<TImage> = {
  type: 'ip_adapter';
  image: TImage | null;
  model: ComponentModelConfig | null;
  weight: number;
  beginEndStepPct: [number, number];
  method: IPAdapterMethod;
  clipVisionModel: ClipVisionModel;
};

type FluxReduxReferenceImageConfig<TImage> = {
  type: 'flux_redux';
  image: TImage | null;
  model: ComponentModelConfig | null;
  imageInfluence: FluxReduxImageInfluence;
};

export type GenerateReferenceImageConfig =
  | IPAdapterReferenceImageConfig<GenerateReferenceImageAsset>
  | FluxReduxReferenceImageConfig<GenerateReferenceImageAsset>
  | {
      type: 'flux_kontext_reference_image';
      image: GenerateReferenceImageAsset | null;
      model: MainModelConfig | null;
    }
  | { type: 'flux2_reference_image'; image: GenerateReferenceImageAsset | null }
  | { type: 'qwen_image_reference_image'; image: GenerateReferenceImageAsset | null }
  /** Krea-2 training-free style transfer: no adapter model, a single reference, `styleStrength` 0–2 (0 bypasses). */
  | { type: 'krea2_reference_image'; image: GenerateReferenceImageAsset | null; styleStrength: number }
  /** For ai-toolkit edit LoRAs: up to three, in list order, never beside a style reference. */
  | { type: 'krea2_edit_reference_image'; image: GenerateReferenceImageAsset | null }
  | { type: 'qwen_image_2_1_reference_image'; image: GenerateReferenceImageAsset | null }
  | { type: 'minimax_h3_image_reference_image'; image: GenerateReferenceImageAsset | null }
  | { type: 'external_reference_image'; image: GenerateReferenceImageAsset | null };

export interface GenerateReferenceImage {
  id: string;
  /** Trimmed, capped, non-empty; absent shows the positional default. A label only: prompt tags stay positional. */
  name?: string;
  isEnabled: boolean;
  config: GenerateReferenceImageConfig;
}

export type VaePrecision = 'fp16' | 'fp32';

export type AspectRatioId =
  | 'Free'
  | '8:1'
  | '4:1'
  | '21:9'
  | '16:9'
  | '3:2'
  | '5:4'
  | '4:3'
  | '1:1'
  | '3:4'
  | '4:5'
  | '2:3'
  | '9:16'
  | '1:4'
  | '9:21'
  | '1:8';

export interface ComponentSlotModels {
  component: ComponentModelConfig;
  main: MainModelConfig;
  vae: VaeModelConfig;
}

/** Each component slot (`COMPONENT_SLOTS`) holds a model of its kind, or null for none. */
export type ComponentSlotSettings = {
  [Slot in ComponentSlotDefinition as Slot['setting']]: ComponentSlotModels[Slot['holds']] | null;
};

/** GENERATE_UI_STATE_KEYS defines the UI-only keys; this module owns their types. */
export interface GenerateSettings extends ComponentSlotSettings {
  batchCount: number;
  modelKey: string;
  positivePrompt: string;
  positivePromptHeightPx: number;
  /** The text LLM last picked for Expand Prompt; unset or uninstalled falls back to the first installed one. */
  expandPromptModelKey: string | null;
  /** The vision model last picked for Image to Prompt, with the same fallback. */
  imageToPromptModelKey: string | null;
  negativePromptEnabled: boolean;
  negativePrompt: string;
  negativePromptHeightPx: number;
  /** Stored template snapshots allow pure submission without catalog lookup. */
  promptTemplate: PromptTemplateSnapshot | null;
  promptTemplateViewMode: boolean;
  /** Backend dynamic prompt expansion; projects saved before the toggle read as on. */
  dynamicPromptsEnabled: boolean;
  dynamicPromptsCombinatorial: boolean;
  /** Upper bound on expanded prompts (the sample size when not combinatorial). */
  dynamicPromptsMaxPrompts: number;
  /** Seeds the random sampler so the preview matches what generates. */
  dynamicPromptsSampleSeed: number;
  dynamicPromptsResample: boolean;
  dynamicPromptsSeedBehaviour: DynamicPromptsSeedBehaviour;
  width: number;
  height: number;
  aspectRatioId: AspectRatioId;
  /** width / height ratio enforced while locked. Tracks the preset, or the captured ratio in Free mode. */
  aspectRatioValue: number;
  aspectRatioIsLocked: boolean;
  steps: number;
  cfgScale: number;
  cfgRescaleMultiplier: number;
  scheduler: string;
  clipSkip: number;
  colorCompensation: boolean;
  hiDiffusionEnabled: boolean;
  hiDiffusionRauNetEnabled: boolean;
  hiDiffusionWindowAttentionEnabled: boolean;
  hiDiffusionT1Ratio: number | null;
  hiDiffusionT2Ratio: number | null;
  /** Manual slider positions retained while the active ratios use automatic presets. */
  hiDiffusionManualRatios?: { t1: number; t2: number };
  seed: number;
  seedMode: SeedMode;
  seamlessXAxis: boolean;
  seamlessYAxis: boolean;
  vaePrecision: VaePrecision;
  loras: GenerateLora[];
  referenceImages: GenerateReferenceImage[];
  /** Off skips the adapter on the canvas and keeps the selected model and weight. */
  animaInpaintAdapterEnabled: boolean;
  animaInpaintAdapterWeight: number;
  /** FLUX.3 prompt upsampling before every generation; off keeps the selected model. */
  flux3PromptUpsamplerEnabled: boolean;
  /** Guidance for the low-noise half of a Wan A14B schedule; null reuses `cfgScale`. */
  wanGuidanceScaleLowNoise: number | null;
  ideogram4SamplerPreset: Ideogram4SamplerPreset;
  /** Null lets the sampler preset decide. */
  ideogram4Steps: number | null;
  ideogram4GuidanceScale: number | null;
  ideogram4Mu: number | null;
  ideogram4ColorPalette: string[];
  krea2RebalanceEnabled: boolean;
  krea2RebalanceMultiplier: number;
  /** Comma-separated per-layer weights, forwarded verbatim to the backend parser. */
  krea2RebalanceWeights: string;
  krea2SeedVarianceEnabled: boolean;
  krea2SeedVarianceStrength: number;
  krea2SeedVarianceRandomizePercent: number;
  /** Runs Krea-2 edit references once through the transformer, for edit LoRAs trained with isolated references. */
  krea2ReferenceKvCache: boolean;
  /** FLUX.1 DyPE position extrapolation for sizes above the training resolution. `off` sends nothing. */
  fluxDypePreset: FluxDypePreset;
  /** DyPE magnitude (λs) and decay speed (λt); the denoise node reads them only under the `manual` preset. */
  fluxDypeScale: number;
  fluxDypeExponent: number;
  /** Z-Image sigma-schedule shift; null lets the node derive it from the image size. */
  zImageShift: number | null;
  zImageSeedVarianceEnabled: boolean;
  zImageSeedVarianceStrength: number;
  zImageSeedVarianceRandomizePercent: number;
  /** Qwen-Image sigma-schedule shift (Lightning LoRAs train at 3); null keeps the model's dynamic shift. */
  qwenImageShift: number | null;
  sensenovaTimestepShift: number;
  /** BitsAndBytes quantization applied to the Qwen2.5-VL encoder on load, trading quality for VRAM. */
  qwenImageEncoderQuantization: QwenImageEncoderQuantization;
  /** Unique and ascending; empty skips none. No effect at CFG 1, which runs no negative branch. */
  mossImageUncondSkipLayers: number[];
  /** PiD replaces VAE decode with caption-conditioned 4× output; requires a PiD decoder and Gemma-2 encoder. */
  pidMode: PidMode;
  pidSteps: number;
  /** A provider's named size (e.g. `1K`); sent only when the selected model lists it in a resolution preset. */
  externalImageSize: string | null;
  openaiQuality: OpenAIImageQuality;
  openaiBackground: OpenAIImageBackground;
  /** Null lets OpenAI pick; only meaningful with image inputs. */
  openaiInputFidelity: OpenAIInputFidelity | null;
  /** Null uses the provider default. */
  geminiTemperature: number | null;
  geminiThinkingLevel: GeminiThinkingLevel | null;
  seedreamWatermark: boolean;
  seedreamOptimizePrompt: boolean;
  /** SDXL only: a refiner-family main model that finishes the schedule from `refinerStart`; null runs none. */
  refinerModel: MainModelConfig | null;
  refinerSteps: number;
  refinerCfgScale: number;
  refinerScheduler: string;
  /** Aesthetic-score conditioning for the refiner's positive and negative prompts, 1 to 10. */
  refinerPositiveAestheticScore: number;
  refinerNegativeAestheticScore: number;
  refinerStart: number;
  /** Redraws the objects each rule finds in the finished image, one after another; Generate only. */
  autoInpaintEnabled: boolean;
  autoInpaintRules: AutoInpaintRule[];
  /** Keeps the image from before the redraws as a gallery image of its own. */
  autoInpaintSaveOriginal: boolean;
}

/** One thing to find and how to redraw it. */
export interface AutoInpaintRule {
  id: string;
  detector: ObjectDetectorRef | null;
  /** Classes picked from the detector's list; unused by a text detector. */
  labels: string[];
  /** What a text detector looks for, commas between things; unused by a class detector. */
  text: string;
  /** What the object is redrawn with; empty leaves it to `useMainPrompt`. */
  prompt: string;
  useMainPrompt: boolean;
  /** Denoising strength, 0.01 to 1. */
  strength: number;
  scoreThreshold: number;
  maxObjects: number;
  /** Trace each object's exact outline with Segment Anything instead of taking the detector's own mask. */
  outline: boolean;
}

/** The dynamic prompts fields every surface whose prompt expands persists (Generate, Video). */
export type DynamicPromptsSettings = Pick<
  GenerateSettings,
  | 'dynamicPromptsCombinatorial'
  | 'dynamicPromptsEnabled'
  | 'dynamicPromptsMaxPrompts'
  | 'dynamicPromptsResample'
  | 'dynamicPromptsSampleSeed'
  | 'dynamicPromptsSeedBehaviour'
>;

export type OpenAIImageQuality = 'auto' | 'high' | 'medium' | 'low';
export type OpenAIImageBackground = 'auto' | 'transparent' | 'opaque';
export type OpenAIInputFidelity = 'low' | 'high';
export type GeminiThinkingLevel = 'minimal' | 'high';

/**
 * - `off`: ordinary VAE decode.
 * - `fit`: generate at the requested size, decode 4x, downscale back to it.
 * - `native`: the requested size IS the 4x target; generate at size / 4 and keep the full 4x output.
 */
export type PidMode = 'off' | 'fit' | 'native';

/** Use preset defaults unless steps, guidance, or mu is explicitly overridden. */
export type Ideogram4SamplerPreset = 'V4_QUALITY_48' | 'V4_DEFAULT_20' | 'V4_TURBO_12';

/** `flux_denoise.dype_preset`: `auto` turns on above 1536px, `area` by image area, `4k` is a fixed tuning. */
export type FluxDypePreset = 'off' | 'manual' | 'auto' | 'area' | '4k';

/** `qwen_image_text_encoder.quantization`. */
export type QwenImageEncoderQuantization = 'none' | 'int8' | 'nf4';

export interface GenerateWidgetValues extends GenerateSettings {
  model: GenerateModelConfig;
}

export interface CompiledGenerateGraph {
  backendGraph: BackendGraphContract;
  graph: GraphContract;
  negativePromptNodeId: string;
  positivePromptNodeId: string;
  seedNodeId: string;
}
