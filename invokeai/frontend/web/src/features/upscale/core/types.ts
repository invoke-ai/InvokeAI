import type {
  CompiledGenerateGraph,
  ComponentModelConfig,
  GenerateLora,
  ImageWithDims,
  MainModelConfig,
  ModelIdentifierConfig,
  VaeModelConfig,
  VaePrecision,
} from '@features/generation/contracts';
import type { SeedMode } from '@platform/core/seed';

export type SpandrelModelConfig = ModelIdentifierConfig & {
  type: 'spandrel_image_to_image';
  /** The installed record's native scale; null or absent when it was installed before the probe recorded it. */
  scale?: number | null;
};
export type TileControlNetModelConfig = ModelIdentifierConfig & { type: 'controlnet' };
/** A Diffusers folder brings its own FLUX.1 VAE; a GGUF or INT8 ConvRot checkpoint holds only the transformer. */
export type SrModelConfig = ModelIdentifierConfig & { type: 'kandinsky_image_sr' };

/**
 * Refine runs the upscaler and then a detail pass with a main model; Model only runs the upscaler alone; SR model runs
 * a super-resolution diffusion model alone. Values saved before modes existed are Refine.
 */
export type UpscaleMode = 'refine' | 'model-only' | 'sr-model';

/** Project-persisted settings owned by the Upscale widget. */
export interface UpscaleWidgetValues {
  mode: UpscaleMode;
  inputImage: ImageWithDims | null;
  upscaleModel: SpandrelModelConfig | null;
  scale: number;
  creativity: number;
  structure: number;

  model: MainModelConfig | null;
  positivePrompt: string;
  positivePromptHeightPx: number;
  negativePrompt: string;
  negativePromptEnabled: boolean;
  negativePromptHeightPx: number;
  loras: GenerateLora[];
  steps: number;
  cfgScale: number;
  scheduler: string;
  batchCount: number;
  seed: number;
  seedMode: SeedMode;
  cfgRescaleMultiplier: number;
  clipSkip: number;
  vae: VaeModelConfig | null;
  vaePrecision: VaePrecision;
  /** Set only where the main model's architecture asks for it (`upscaleComponentsFor`); null elsewhere. */
  t5EncoderModel: ComponentModelConfig | null;
  clipEmbedModel: ComponentModelConfig | null;
  qwen3EncoderModel: ComponentModelConfig | null;
  qwen35EncoderModel: ComponentModelConfig | null;
  qwen3VlEncoderModel: ComponentModelConfig | null;
  qwenVlEncoderModel: ComponentModelConfig | null;
  mistralEncoderModel: ComponentModelConfig | null;

  tileControlnetModel: TileControlNetModelConfig | null;
  tileSize: number;
  tileOverlap: number;

  srModel: SrModelConfig | null;
  /** Read only for an SR model without its own VAE; kept otherwise, so switching back keeps the pick. */
  srVae: VaeModelConfig | null;
  /** 1, 2 or 4; 1 enhances the image at its own size. */
  srFactor: number;
  /** 0 to 8, a whole number. */
  srCreativity: number;
}

export interface CompiledUpscaleGraph extends CompiledGenerateGraph {
  outputNodeId: 'upscale_output';
}
