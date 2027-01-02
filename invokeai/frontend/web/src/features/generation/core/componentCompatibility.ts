import type { ModelRole } from '@features/models';

import { architectureAcceptsVae } from '@features/models/architectures';

import type { ComponentModelConfig, GenerateModelConfig, VaeModelConfig } from './types';

import { isAnimaInpaintAdapterModel } from './canvas/controlValidation';

export type GenerateComponentCandidate = {
  base: string;
  /** Which Ideogram 4 transformer branch a single file holds. Only `ideogram-4` mains carry it. */
  branch?: unknown;
  /** Anima ControlNet-LLLite only: 3 = control image, 4 = inpainting; null for installs that predate the field. */
  cond_in_channels?: number | null;
  format?: string;
  /** MOSS-Image single-file mains only: the file carries a MOSS-TARD artist engram table. */
  has_artist_engrams?: unknown;
  key?: string;
  /** VAE latent width. Only `wan` ships more than one, and its two are different decoders. */
  latent_channels?: number | null;
  /** Other types the same files serve as; the backend always sends it. */
  roles?: readonly ModelRole[];
  submodels?: Record<string, unknown> | null;
  /** Text LLMs only: whether the model reads images. */
  supports_images?: unknown;
  type: string;
  variant?: unknown;
};

export type GenerateComponentFilter = (model: GenerateComponentCandidate) => boolean;

export const KLEIN_TO_QWEN3_VARIANT: Record<string, string> = {
  klein_4b: 'qwen3_4b',
  klein_4b_base: 'qwen3_4b',
  klein_9b: 'qwen3_8b',
  klein_9b_base: 'qwen3_8b',
};

const SDNQ_PIPELINE_COMPONENTS = ['transformer', 'vae', 'text_encoder', 'tokenizer'] as const;
const SDNQ_FLUX1_COMPONENTS = [...SDNQ_PIPELINE_COMPONENTS, 'text_encoder_2', 'tokenizer_2'] as const;

const hasSubmodels = (model: GenerateComponentCandidate, required: readonly string[]): boolean => {
  if (model.format !== 'sdnq_quantized' || !model.submodels) {
    return false;
  }

  return required.every((submodel) => Boolean(model.submodels?.[submodel]));
};

export const isSelfContainedSDNQPipeline = (model: GenerateComponentCandidate): boolean =>
  hasSubmodels(model, SDNQ_PIPELINE_COMPONENTS);

const WAN_SINGLE_FILE_FORMATS: readonly (string | undefined)[] = ['gguf_quantized', 'checkpoint'];

/** Whether the Wan loader reads a low-noise expert beside `model`: a single-file A14B model, not TI2V-5B. */
export const hasWanLowNoiseSlot = (model: GenerateModelConfig): boolean =>
  model.type === 'main' &&
  model.base === 'wan' &&
  WAN_SINGLE_FILE_FORMATS.includes(model.format) &&
  model.variant !== 'ti2v_5b';

const isSameWanExpertTag = (first: unknown, second: unknown): boolean =>
  (first === 'high' || first === 'low') && first === second;

/** The probe's filename tag of a single-file Wan expert; `none` or absent when the name says nothing. */
const getWanExpertTag = (model: object): unknown => (model as { expert?: unknown }).expert;

/**
 * What `wan_model_loader` accepts as the low-noise expert of `model`: another single-file Wan model of the same
 * variant, never the main model itself, no Diffusers pipeline, and not tagged for the role `model` is tagged for.
 */
export const isWanLowNoiseExpertFor =
  (model: GenerateModelConfig): GenerateComponentFilter =>
  (candidate) =>
    hasWanLowNoiseSlot(model) &&
    candidate.type === 'main' &&
    candidate.base === 'wan' &&
    candidate.key !== (model as { key?: string }).key &&
    WAN_SINGLE_FILE_FORMATS.includes(candidate.format) &&
    (candidate.variant ?? null) === (model.variant ?? null) &&
    !isSameWanExpertTag(getWanExpertTag(model), getWanExpertTag(candidate));

/**
 * Whether the Wan loader takes the VAE from a Diffusers `source` beside `model`: TI2V-5B decodes with the 48-channel
 * VAE and the A14B variants with the 16-channel one, so both must be on the same side. The source may still supply just
 * the text encoder beside a standalone VAE.
 */
export const doesWanSourceSupplyVae = (model: GenerateModelConfig, source: GenerateComponentCandidate): boolean =>
  (model.variant === 'ti2v_5b') === (source.variant === 'ti2v_5b');

export const isSelfContainedSDNQFlux1Pipeline = (model: GenerateComponentCandidate): boolean =>
  hasSubmodels(model, SDNQ_FLUX1_COMPONENTS);

/**
 * Whether `flux_model_loader` refuses this FLUX.1 main. It runs checkpoint, GGUF, BnB NF4 and SDNQ (single-file or the
 * `sdnq_quantized` pipeline), but not a plain Diffusers folder.
 */
export const isFlux1MainUnsupportedByLoader = (model: Pick<GenerateComponentCandidate, 'base' | 'format'>): boolean =>
  model.base === 'flux' && model.format === 'diffusers';

export const isBundledMainForBase =
  (base: string): GenerateComponentFilter =>
  (model) => {
    if (model.type !== 'main' || model.base !== base) {
      return false;
    }
    if (model.format === 'diffusers') {
      return true;
    }
    if (base === 'flux') {
      return isSelfContainedSDNQFlux1Pipeline(model);
    }
    return (base === 'flux2' || base === 'z-image') && isSelfContainedSDNQPipeline(model);
  };

export const getCompatibleSelectedComponentKey = (
  value: ComponentModelConfig | null,
  filter?: GenerateComponentFilter
): string | null => (value && (!filter || filter(value)) ? value.key : null);

export const isDiffusersMainForBase =
  (base: string): GenerateComponentFilter =>
  (model) =>
    model.type === 'main' && model.base === base && model.format === 'diffusers';

export const isClipVariant =
  (variant: string): GenerateComponentFilter =>
  (model) =>
    model.type === 'clip_embed' && model.variant === variant;

/** Whether the model is a `type`, as its primary type or through a role. */
export const servesAsType = (model: GenerateComponentCandidate, type: string): boolean =>
  model.type === type || (model.roles ?? []).some((role) => role.type === type);

/** The variant the model has as a `type`: its own for the primary type, the role's for a role. */
export const roleVariantOf = (model: GenerateComponentCandidate, type: string): unknown =>
  model.type === type ? model.variant : (model.roles ?? []).find((role) => role.type === type)?.variant;

export const servesAsVariant = (model: GenerateComponentCandidate, type: string, variant: unknown): boolean =>
  roleVariantOf(model, type) === variant;

export const isAnimaQwen3Encoder: GenerateComponentFilter = (model) =>
  servesAsVariant(model, 'qwen3_encoder', 'qwen3_06b');

/** Anima-3.8B's semantic connector was trained on the Qwen3.5 4B. */
export const isAnimaQwen35Encoder: GenerateComponentFilter = (model) =>
  servesAsVariant(model, 'qwen3_5_encoder', 'qwen3_5_4b');

/** MOSS-Image conditions on the Qwen3.5 9B; the 4B's hidden size does not fit its text embedder. */
export const isMossImageQwen35Encoder: GenerateComponentFilter = (model) =>
  servesAsVariant(model, 'qwen3_5_encoder', 'qwen3_5_9b');

/** A MOSS-TARD artist engram table. It shares the `embedding` type but is no prompt `<name>` embedding. */
export const isMossImageEngramTable: GenerateComponentFilter = (model) =>
  model.type === 'embedding' && model.base === 'moss-image';

/** Where the artist engrams of a MOSS-Image generation come from: a standalone pick, else the table the main embeds. */
export const getMossImageEngramTable = (
  model: GenerateComponentCandidate,
  standalone: GenerateComponentCandidate | null
): 'embedded' | 'standalone' | null =>
  standalone && isMossImageEngramTable(standalone)
    ? 'standalone'
    : model.base === 'moss-image' && model.has_artist_engrams === true
      ? 'embedded'
      : null;

/** Z-Image's caption embedder is 2560 wide, the Qwen3 4B hidden size; the 8B encoder's 4096 cannot feed it. */
export const isZImageQwen3Encoder: GenerateComponentFilter = (model) =>
  servesAsVariant(model, 'qwen3_encoder', 'qwen3_4b');

/** The optional 4-channel ControlNet-LLLite adapter the canvas feeds during Anima inpainting and outpainting. */
export const isAnimaInpaintAdapter: GenerateComponentFilter = (model) => isAnimaInpaintAdapterModel(model);

/** The FLUX.3 prompt upsampler reads reference images, so a text-only LLM cannot serve it. */
export const isVisionTextLlm: GenerateComponentFilter = (model) =>
  model.type === 'text_llm' && model.supports_images === true;

/** Ministral and Mistral encoders require distinct variants. */
const MINISTRAL_3B_VARIANT = 'ministral3_3b';

export const isFlux2MistralEncoder: GenerateComponentFilter = (model) =>
  model.type === 'mistral_encoder' && model.variant !== MINISTRAL_3B_VARIANT;

export const isErnieImageMistralEncoder: GenerateComponentFilter = (model) =>
  model.type === 'mistral_encoder' && model.variant === MINISTRAL_3B_VARIANT;

/** Krea-2 and FLUX.3 condition on the 4B encoder; Ideogram 4 and Qwen-Image-2.1 on the 8B one. The two are not interchangeable. */
export const isQwen3Vl4bEncoder: GenerateComponentFilter = (model) =>
  model.type === 'qwen3_vl_encoder' && model.variant === 'qwen3_vl_4b';

export const isQwen3Vl8bEncoder: GenerateComponentFilter = (model) =>
  model.type === 'qwen3_vl_encoder' && model.variant === 'qwen3_vl_8b';

/** The mmproj file of a GGUF Qwen3-VL encoder; the loader accepts the tower of the encoder's own size only. */
export const isQwen3Vl8bVisionTower: GenerateComponentFilter = (model) =>
  model.type === 'qwen3_vl_vision_tower' && model.variant === 'qwen3_vl_8b';

export const isQwen3Vl4bVisionTower: GenerateComponentFilter = (model) =>
  model.type === 'qwen3_vl_vision_tower' && model.variant === 'qwen3_vl_4b';

/** MiniMax-H3-Image conditions on the 32B encoder installed with the MiniMax H3 video base. */
export const isMiniMaxH3ImageEncoder: GenerateComponentFilter = (model) =>
  model.type === 'qwen3_vl_encoder' && model.base === 'minimax-h3';

/** A Diffusers main records `submodels.text_encoder` only where its folder holds encoder weights. */
export const bundlesMiniMaxH3ImageEncoder: GenerateComponentFilter = (model) =>
  model.type === 'main' && model.base === 'minimax-h3-image' && Boolean(model.submodels?.text_encoder);

/** A components-only folder holds no transformer; it serves as a component source alone. */
export const isComponentsOnlyMain = (model: GenerateComponentCandidate): boolean =>
  model.type === 'main' && (model as { components_only?: unknown }).components_only === true;

/** A GGUF encoder keeps no vision tower (llama.cpp splits it into an mmproj file), so references need the tower model. */
export const isGgufQwen3Vl8bEncoder: GenerateComponentFilter = (model) =>
  isQwen3Vl8bEncoder(model) && model.format === 'gguf_quantized';

export const isGgufQwen3Vl4bEncoder: GenerateComponentFilter = (model) =>
  isQwen3Vl4bEncoder(model) && model.format === 'gguf_quantized';

/** Exclude only single-file unconditional branches (safetensors or GGUF); Diffusers bundles both branches. */
export const isIdeogram4UnconditionalBranch: GenerateComponentFilter = (model) =>
  model.type === 'main' &&
  model.base === 'ideogram-4' &&
  model.format !== 'diffusers' &&
  model.branch === 'unconditional';

export const isFlux2Qwen3EncoderForModel = (selectedModel: GenerateModelConfig): GenerateComponentFilter => {
  if (selectedModel.variant === 'dev') {
    return () => false;
  }

  const requiredVariant =
    typeof selectedModel.variant === 'string' ? KLEIN_TO_QWEN3_VARIANT[selectedModel.variant] : null;

  return (model) => {
    if (!servesAsType(model, 'qwen3_encoder')) {
      return false;
    }

    const variant = roleVariantOf(model, 'qwen3_encoder');

    if (variant === 'qwen3_06b') {
      return false;
    }

    return requiredVariant ? variant === requiredVariant : true;
  };
};

/**
 * The FLUX.2 pipelines whose VAE the selected model's loader takes, the selected install included.
 * `flux2_klein_model_loader` reads a Diffusers install or a self-contained SDNQ pipeline. `flux2_dev_model_loader`
 * reads only a Diffusers install: the SDNQ FLUX.2 loader builds a Qwen3 encoder, never the Mistral one [dev] runs.
 */
export const isFlux2PipelineForModel = (selectedModel: GenerateComponentCandidate): GenerateComponentFilter =>
  selectedModel.variant === 'dev' ? isDiffusersMainForBase('flux2') : isBundledMainForBase('flux2');

/** Whether a FLUX.2 main brings its own encoder and VAE to its loader. */
export const isBundledFlux2Main = (model: GenerateComponentCandidate): boolean => isFlux2PipelineForModel(model)(model);

/** The FLUX.2 pipelines that also supply the selected model's encoder: [dev] ones for [dev], same-size Klein ones for Klein. */
export const isFlux2EncoderSourceForModel = (selectedModel: GenerateModelConfig): GenerateComponentFilter => {
  const isPipeline = isFlux2PipelineForModel(selectedModel);
  const selectedVariant = typeof selectedModel.variant === 'string' ? selectedModel.variant : null;
  const requiredVariant = selectedVariant ? KLEIN_TO_QWEN3_VARIANT[selectedVariant] : null;

  return (model) => {
    if (!isPipeline(model)) {
      return false;
    }

    const sourceVariant = typeof model.variant === 'string' ? model.variant : null;

    if (selectedVariant === 'dev') {
      return sourceVariant === 'dev';
    }

    if (!requiredVariant) {
      return true;
    }

    return sourceVariant ? KLEIN_TO_QWEN3_VARIANT[sourceVariant] === requiredVariant : false;
  };
};

export const isCompatibleDiffusersComponentSourceForModel = (
  selectedModel: GenerateModelConfig,
  source: GenerateComponentCandidate
): boolean => {
  if (selectedModel.type === 'external_image_generator') {
    return false;
  }

  if (selectedModel.base === 'flux2') {
    return isFlux2EncoderSourceForModel(selectedModel)(source);
  }

  return isBundledMainForBase(selectedModel.base)(source);
};

export const getCompatibleDiffusersComponentSource = <T extends GenerateComponentCandidate>(
  selectedModel: GenerateModelConfig,
  source: T | null | undefined
): T | undefined =>
  source && isCompatibleDiffusersComponentSourceForModel(selectedModel, source) ? source : undefined;

/** Backend rows own VAE compatibility; missing rows fail closed. Related Models' VAE links ask the same question. */
const acceptsVae = (base: string, model: GenerateComponentCandidate, variant?: unknown): boolean =>
  model.type === 'vae' && architectureAcceptsVae({ base, variant }, model);

export const isVaeAcceptedByBase =
  (base: string, variant?: unknown): GenerateComponentFilter =>
  (model) =>
    acceptsVae(base, model, variant);

/** Picker, validator, and compiler share the served VAE rule. */
export const isVaeCompatibleWithGenerateModel = (model: GenerateModelConfig, vae: VaeModelConfig): boolean => {
  if (model.type === 'external_image_generator') {
    return false;
  }

  return acceptsVae(model.base, vae, model.variant);
};
