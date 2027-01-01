import type { components } from '@api/schema';

/**
 * Mirror snake_case backend model contracts with open unions so unknown architectures display generic labels without a
 * frontend release.
 */

/** Known model base architectures. Open union: new bases still render. */
export type ModelBase =
  | 'any'
  | 'sd-1'
  | 'sd-2'
  | 'sd-3'
  | 'sdxl'
  | 'sdxl-refiner'
  | 'flux'
  | 'flux2'
  | 'flux3'
  | 'cogview4'
  | 'ernie-image'
  | 'qwen-image'
  | 'qwen-image-2-1'
  | 'z-image'
  | 'ideogram-4'
  | 'krea-2'
  | 'anima'
  | 'moss-image'
  | 'minimax-h3-image'
  | 'sensenova'
  /** Wan 2.2. A video architecture, used here for image generation at `num_frames=1`. */
  | 'wan'
  /** MiniMax H3. A video architecture that generates video with synchronized audio. */
  | 'minimax-h3'
  /** LTX-2. A video architecture that generates video with synchronized audio. */
  | 'ltx-2'
  | 'external'
  | 'unknown'
  | (string & {});

/** Known model types. Open union: new types still render. */
export type ModelTaxonomyType =
  | 'main'
  | 'vae'
  | 'lora'
  | 'control_lora'
  | 'controlnet'
  | 't2i_adapter'
  | 'ip_adapter'
  | 'embedding'
  | 'clip_embed'
  | 'clip_vision'
  | 't5_encoder'
  | 'qwen3_encoder'
  | 'qwen_vl_encoder'
  | 'qwen3_vl_encoder'
  | 'qwen3_vl_vision_tower'
  | 'qwen3_5_encoder'
  | 'wan_t5_encoder'
  | 'mistral_encoder'
  | 'gemma2_encoder'
  | 'gemma4_encoder'
  | 'pid_decoder'
  | 'ltx2_duration_head'
  | 'tiny_autoencoder'
  | 'siglip'
  | 'spandrel_image_to_image'
  | 'kandinsky_image_sr'
  | 'sam3'
  | 'flux_redux'
  | 'llava_onevision'
  | 'text_llm'
  | 'external_image_generator'
  | 'onnx'
  | 'unknown'
  | (string & {});

export type ModelFileFormat =
  | 'checkpoint'
  | 'diffusers'
  | 'lycoris'
  | 'omi'
  | 'onnx'
  | 'olive'
  | 'embedding_file'
  | 'embedding_folder'
  | 'invokeai'
  | 't5_encoder'
  | 'qwen3_encoder'
  | 'qwen_vl_encoder'
  | 'qwen3_vl_encoder'
  | 'wan_t5_encoder'
  | 'gemma2_encoder'
  | 'gemma4_encoder'
  | 'bnb_quantized_int8b'
  | 'bnb_quantized_nf4b'
  | 'gguf_quantized'
  | 'sdnq_quantized'
  | 'external_api'
  | 'unknown'
  | (string & {});

export type PredictionType = 'epsilon' | 'v_prediction' | 'sample';

export type KnownWeightStorage = NonNullable<components['schemas']['MainModelDefaultSettings']['weight_storage']>;
export type WeightStorage = KnownWeightStorage | (string & {});

/** Per-model defaults that Generate can apply explicitly. */
export interface MainModelDefaultSettings {
  vae?: string | null;
  vae_precision?: 'fp16' | 'fp32' | null;
  scheduler?: string | null;
  steps?: number | null;
  cfg_scale?: number | null;
  cfg_rescale_multiplier?: number | null;
  width?: number | null;
  height?: number | null;
  guidance?: number | null;
  fp8_storage?: boolean | null;
  weight_storage?: WeightStorage | null;
  /** Default component models by slot name (`generation/core/componentSlots`), each a model key; null when none. */
  components?: Record<string, string> | null;
}

export interface LoraModelDefaultSettings {
  weight?: number | null;
  weight_min?: number | null;
  weight_max?: number | null;
}

export interface ControlAdapterDefaultSettings {
  preprocessor?: string | null;
  fp8_storage?: boolean | null;
}

/** Hosted-provider defaults (`ExternalApiModelDefaultSettings`): the size and image count the provider is asked for. */
export interface ExternalModelDefaultSettings {
  width?: number | null;
  height?: number | null;
  num_images?: number | null;
  steps?: number | null;
  guidance?: number | null;
  strength?: number | null;
}

export type AnyModelDefaultSettings = MainModelDefaultSettings &
  LoraModelDefaultSettings &
  ControlAdapterDefaultSettings &
  ExternalModelDefaultSettings;

export type ExternalGenerationMode = 'txt2img' | 'img2img' | 'inpaint';

export interface ExternalImageSize {
  width: number;
  height: number;
}

/**
 * The capability matrix of an external model (`ExternalModelCapabilities`). Fields the editor does not expose are typed
 * loosely and carried through unchanged, because a PATCH replaces the whole object.
 */
export interface ExternalModelCapabilities {
  modes?: ExternalGenerationMode[];
  supports_reference_images?: boolean;
  supports_negative_prompt?: boolean;
  supports_seed?: boolean;
  supports_guidance?: boolean;
  supports_steps?: boolean;
  supports_strength?: boolean;
  min_input_images?: number | null;
  max_images_per_request?: number | null;
  max_image_size?: ExternalImageSize | null;
  max_reference_images?: number | null;
  /** Init, reference and output images of one request together. */
  max_total_images?: number | null;
  /** Init and reference images of one request together. */
  max_input_images?: number | null;
  /** Smallest output area, width times height. */
  min_image_pixels?: number | null;
  /** Largest output aspect ratio, long side over short side. */
  max_aspect_ratio?: number | null;
  allowed_aspect_ratios?: string[] | null;
  aspect_ratio_sizes?: Record<string, ExternalImageSize> | null;
  resolution_presets?: unknown[] | null;
  mask_format?: 'alpha' | 'binary' | 'none';
  input_image_required_for?: ExternalGenerationMode[] | null;
}

export type ExternalModelOptionValue = string | number | boolean;

/** Per-language overrides of an option's texts (`ExternalModelOption.translations`). */
export interface ExternalModelOptionTexts {
  label?: string | null;
  description?: string | null;
  value_labels?: Record<string, string> | null;
}

/** A model-specific request option declared in the external catalog (`ExternalModelOption`). */
export interface ExternalModelOption {
  key: string;
  type: 'enum' | 'boolean' | 'integer' | 'number' | 'string';
  values?: string[] | null;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  default?: ExternalModelOptionValue | null;
  /** Null means the provider decides: nothing is sent. */
  nullable?: boolean;
  requires_image_inputs?: boolean;
  label: string;
  description?: string | null;
  value_labels?: Record<string, string> | null;
  translations?: Record<string, ExternalModelOptionTexts> | null;
}

/** Another model type the same files serve as, besides the record's primary `type`. */
export type ModelRole = {
  type: ModelTaxonomyType;
  format?: string | null;
  variant?: string | null;
};

/**
 * A model config record. This is the union of fields across all backend config classes; fields not applicable to a
 * given type/format are absent.
 */
export interface ModelConfig {
  key: string;
  hash: string;
  path: string;
  file_size: number;
  name: string;
  description?: string | null;
  source: string;
  source_type: 'path' | 'url' | 'hf_repo_id' | (string & {});
  source_url?: string | null;
  source_urls?: string[];
  cover_image?: string | null;
  base: ModelBase;
  type: ModelTaxonomyType;
  format: ModelFileFormat;
  variant?: string | null;
  /** Set by the library on a registered model whose files are gone; the backend never sends it. */
  is_missing?: boolean;
  /** Other types these files serve as. The backend always sends it; older fixtures may omit it. */
  roles?: ModelRole[];
  prediction_type?: PredictionType | null;
  config_path?: string | null;
  cpu_only?: boolean | null;
  trigger_phrases?: string[] | null;
  default_settings?: AnyModelDefaultSettings | null;
  submodels?: Record<string, unknown> | null;
  generation?: string;
  components_only?: boolean;
  /** Storage choices this record offers, computed per record by the server (API 2); never stored. */
  weight_storage_options?: WeightStorage[] | null;
  /** LTX-2 folders map each component role to its weight file. */
  components?: Record<string, string>;
  /** Diffusers-format repos: precision sub-folder variant; '' = default. */
  repo_variant?: string | null;
  /** InvokeAI-format IP adapters: the paired image encoder's model id. */
  image_encoder_model_id?: string;
  /** VAEs: latent width. Only `wan` ships more than one, and its two are different decoders. */
  latent_channels?: number | null;
  /** Anima ControlNet-LLLite: 3 = control image, 4 = inpainting; null when installed before it was recorded. */
  cond_in_channels?: number | null;
  /** Qwen-Image ControlNets: `fun_union` also conditions on an inpainted region, `instantx_union` does not. */
  control_architecture?: 'fun_union' | 'instantx_union';
  /** Spandrel upscalers: native scale (1 = same size); null when installed before it was recorded. */
  scale?: number | null;
  /** External API models: ranges of the numeric generation controls (steps, guidance, strength). */
  panel_schema?: components['schemas']['ExternalModelPanelSchema'] | null;
  /** External API models. */
  provider_id?: string;
  provider_model_id?: string;
  capabilities?: ExternalModelCapabilities | null;
  /** Catalog-declared request options. Null or absent when the model has no catalog definition: they are unknown. */
  options?: ExternalModelOption[] | null;
  /** No catalog entry defines this model: it is locked and cannot generate. */
  definition_missing?: boolean;
  /** Why the entry failed to load, when it did. */
  definition_error?: string | null;
  /** The catalog file whose definition replaces the official one. */
  overridden_by?: string | null;
  /** The Invoke version the model's entry needs when this Invoke is older: the model is locked. */
  locked_version?: string | null;
  [key: string]: unknown;
}

/** Body for PATCH `/api/v2/models/i/{key}` — all fields optional. */
export interface ModelRecordChanges {
  name?: string;
  path?: string;
  description?: string | null;
  source_url?: string | null;
  source_urls?: string[];
  base?: ModelBase;
  type?: ModelTaxonomyType;
  format?: ModelFileFormat;
  variant?: string | null;
  prediction_type?: PredictionType | null;
  config_path?: string | null;
  cpu_only?: boolean | null;
  trigger_phrases?: string[] | null;
  default_settings?: AnyModelDefaultSettings | null;
  /** External API models; `capabilities` replaces the stored matrix wholesale. */
  provider_id?: string;
  provider_model_id?: string;
  capabilities?: ExternalModelCapabilities | null;
}

export type ModelInstallStatus =
  | 'waiting'
  | 'downloading'
  | 'downloads_done'
  | 'running'
  | 'paused'
  | 'completed'
  | 'error'
  | 'cancelled';

export type ModelInstallOperation = NonNullable<components['schemas']['ModelInstallJob']['operation']>;

export type ModelInstallStage = NonNullable<components['schemas']['ModelInstallJob']['stage']>;

export interface ModelInstallDownloadPart {
  source?: string;
  local_path?: string;
  bytes: number;
  total_bytes: number;
  status?: string;
  /** Server refused to resume this part; it must be restarted from scratch. */
  resume_required?: boolean;
  /** Why a resume was refused, when known. */
  resume_message?: string | null;
  /** The part was silently restarted from the beginning after a failed resume. */
  resume_from_scratch?: boolean;
  /** Exception class and message of an errored part, e.g. `HTTPError(503 Server Error)`. */
  error_type?: string | null;
  /** Full traceback of an errored part. */
  error?: string | null;
}

/** A model install job as returned by `/api/v2/models/install`. */
export interface ModelInstallJob {
  id: number;
  status: ModelInstallStatus;
  operation?: ModelInstallOperation;
  stage?: components['schemas']['ModelInstallJob']['stage'];
  progress?: components['schemas']['ModelInstallJob']['progress'];
  source_model_key?: components['schemas']['ModelInstallJob']['source_model_key'];
  quantized_copy_weight_storage?: components['schemas']['ModelInstallJob']['quantized_copy_weight_storage'];
  /** Local path, URL, or HF repo id — may be a string or a structured source. */
  source:
    | string
    | {
        repo_id?: string;
        url?: string;
        path?: string;
        type?: string;
        variant?: string | null;
        subfolder?: string | null;
        provider_id?: string;
        provider_model_id?: string;
        [key: string]: unknown;
      };
  error?: string | null;
  error_reason?: string | null;
  error_traceback?: string | null;
  bytes?: number;
  total_bytes?: number;
  local_path?: string | null;
  inplace?: boolean;
  config_in?: ModelRecordChanges | null;
  config_out?: ModelConfig | null;
  weight_storage_if_supported?: boolean;
  skipped_weight_storage?: string | null;
  download_parts?: ModelInstallDownloadPart[];
  [key: string]: unknown;
}

/** A model file found by `/api/v2/models/scan_folder`. */
export interface FoundModel {
  path: string;
  is_installed: boolean;
}

/** Result of `/api/v2/models/hugging_face` metadata lookup. */
export interface HuggingFaceModels {
  urls: string[] | null;
  is_diffusers: boolean;
}

export interface StarterModel {
  source_urls?: string[];
  name: string;
  description: string;
  source: string;
  base: ModelBase;
  type: ModelTaxonomyType;
  format?: ModelFileFormat | null;
  variant?: string | null;
  is_installed: boolean;
  dependencies?: Omit<StarterModel, 'dependencies'>[] | null;
  previous_names?: string[];
  /** Other bases this model also serves, e.g. a preview decoder's bases sharing its latent space. */
  compatible_bases?: ModelBase[];
  previous_sources?: string[];
}

export interface StarterModelBundle {
  name: string;
  models: StarterModel[];
}

export interface StarterModelResponse {
  starter_models: StarterModel[];
  starter_bundles: Record<string, StarterModelBundle>;
}

export type HFTokenStatus = 'valid' | 'invalid' | 'unknown';

/** A model directory on disk with no matching database record. */
export interface OrphanedModelInfo {
  path: string;
  absolute_path: string;
  files: string[];
  size_bytes: number;
}

export interface BulkDeleteModelsResponse {
  deleted: string[];
  failed: { key: string; error: string }[];
}

export interface BulkReidentifyModelsResponse {
  succeeded: string[];
  failed: { key: string; error: string }[];
}

export type EmptyModelCacheResponse = components['schemas']['EmptyModelCacheResponse'];

export interface DeleteOrphanedModelsResponse {
  deleted: string[];
  errors: Record<string, string>;
}

/** What re-identifying a model would do, previewed without writing anything. */
export interface ModelIdentification {
  /** Whether the proposal differs from the stored record in type, format, base or variant. */
  changed: boolean;
  /** The record re-identification would write; null when the files were not identified as any model. */
  proposed: ModelConfig | null;
  /** Why a model class that recognised the files rejected them as unusable; null when none did. */
  refusal: string | null;
}

/** One key of a bulk identification: the preview, or why none could be produced. */
export type ModelIdentificationOutcome =
  | { identification: ModelIdentification; key: string; status: 'identified' }
  | { error: string; key: string; status: 'failed' };
