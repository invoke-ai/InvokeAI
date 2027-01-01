import type { ExternalModelOption } from '@features/models';

import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type {
  ComponentModelConfig,
  ExternalImageGeneratorModelConfig,
  GenerateModelConfig,
  GenerateReferenceImage,
  GenerateReferenceImageAsset,
  GenerateSettings,
  LoraModelConfig,
  MainModelConfig,
  VaeModelConfig,
} from './types';

import { getDefaultGenerateSettings, type SupportedGenerateBase } from './baseGenerationPolicies';
import { externalModelWithOptions, GEMINI_IMAGE_OPTIONS, GPT_IMAGE_OPTIONS } from './externalOptions.testing';
import {
  buildImageToImagePipeline,
  compileGenerateGraph,
  getFamilyGraphBuilder,
  GRAPH_BUILDERS,
  type ImageToImagePipelineBase,
  resolveGenerateSeed,
} from './graph';
import {
  fullyFilledSettingsFor,
  generateGraphCases,
  satisfiedSettingsFor,
  tunedSettingsFor,
} from './graphCoverage.testing';
import { isPidDecodeNodeType } from './pidGraph';
import { getReferenceImagePromptTags } from './referenceImage';
import { REFINER_DENOISE_NODE_ID } from './sdxlRefinerGraph';
const sd1Model: MainModelConfig = { base: 'sd-1', key: 'sd1-model', name: 'SD 1.5', type: 'main' };
const sdxlModel: MainModelConfig = { base: 'sdxl', key: 'sdxl-model', name: 'SDXL', type: 'main' };
const sd3Model: MainModelConfig = { base: 'sd-3', format: 'diffusers', key: 'sd3-model', name: 'SD3', type: 'main' };
const fluxModel: MainModelConfig = { base: 'flux', key: 'flux-model', name: 'FLUX dev', type: 'main' };
const flux2Model: MainModelConfig = {
  base: 'flux2',
  format: 'diffusers',
  key: 'flux2-model',
  name: 'FLUX.2',
  type: 'main',
};
const flux2Klein9bModel: MainModelConfig = {
  base: 'flux2',
  format: 'gguf_quantized',
  key: 'flux2-klein-9b',
  name: 'FLUX.2 Klein 9B',
  type: 'main',
  variant: 'klein_9b',
};
const completeSdnqPipeline = { text_encoder: {}, tokenizer: {}, transformer: {}, vae: {} };
const completeFlux1SdnqPipeline = { ...completeSdnqPipeline, text_encoder_2: {}, tokenizer_2: {} };
const flux2DevModel: MainModelConfig = {
  base: 'flux2',
  format: 'diffusers',
  key: 'flux2-dev',
  name: 'FLUX.2 [dev]',
  type: 'main',
  variant: 'dev',
};
const flux2DevGgufModel: MainModelConfig = {
  ...flux2DevModel,
  format: 'gguf_quantized',
  key: 'flux2-dev-gguf',
};
const fluxKontextModel: MainModelConfig = {
  base: 'flux',
  format: 'checkpoint',
  key: 'flux-kontext',
  name: 'FLUX Kontext dev',
  type: 'main',
};
const cogView4Model: MainModelConfig = { base: 'cogview4', key: 'cog-model', name: 'CogView4', type: 'main' };
const qwenImageModel: MainModelConfig = {
  base: 'qwen-image',
  format: 'diffusers',
  key: 'qwen-model',
  name: 'Qwen Image',
  type: 'main',
};
const zImageModel: MainModelConfig = {
  base: 'z-image',
  format: 'diffusers',
  key: 'z-model',
  name: 'Z-Image',
  type: 'main',
};
const animaModel: MainModelConfig = { base: 'anima', key: 'anima-model', name: 'Anima', type: 'main' };
const externalModel: GenerateModelConfig = {
  base: 'external',
  capabilities: { modes: ['txt2img'], supports_seed: true },
  format: 'external_api',
  key: 'external-model',
  name: 'OpenAI Image',
  provider_id: 'openai',
  type: 'external_image_generator',
};
const sd1Lora: LoraModelConfig = { base: 'sd-1', key: 'sd1-lora', name: 'SD 1.5 LoRA', type: 'lora' };
const sd2Lora: LoraModelConfig = { base: 'sd-2', key: 'sd2-lora', name: 'SD 2 LoRA', type: 'lora' };
const sdxlLora: LoraModelConfig = { base: 'sdxl', key: 'sdxl-lora', name: 'SDXL LoRA', type: 'lora' };
const fluxLora: LoraModelConfig = { base: 'flux', key: 'flux-lora', name: 'FLUX LoRA', type: 'lora' };
const flux2DevLora: LoraModelConfig = {
  base: 'flux2',
  key: 'flux2-dev-lora',
  name: 'FLUX.2 [dev] LoRA',
  type: 'lora',
  variant: 'dev',
};
const sd1IpAdapter: ComponentModelConfig = {
  base: 'sd-1',
  key: 'sd1-ip-adapter',
  name: 'SD 1 IP Adapter',
  type: 'ip_adapter',
};
const fluxRedux: ComponentModelConfig = {
  base: 'flux',
  key: 'flux-redux',
  name: 'FLUX Redux',
  type: 'flux_redux',
};
const vae: VaeModelConfig = { base: 'sd-1', key: 'vae-model', name: 'Custom VAE', type: 'vae' };
const fluxVae: VaeModelConfig = { base: 'flux', key: 'flux-vae', name: 'FLUX VAE', type: 'vae' };
const flux2Vae: VaeModelConfig = { base: 'flux2', key: 'flux2-vae', name: 'FLUX.2 VAE', type: 'vae' };
const qwenImageVae: VaeModelConfig = { base: 'qwen-image', key: 'qwen-vae', name: 'Qwen VAE', type: 'vae' };
const t5Encoder: ComponentModelConfig = { base: 'any', key: 't5', name: 'T5 Encoder', type: 't5_encoder' };
const clipEmbed: ComponentModelConfig = {
  base: 'any',
  key: 'clip',
  name: 'CLIP Embed',
  type: 'clip_embed',
  variant: 'large',
};
const mistralEncoder: ComponentModelConfig = {
  base: 'any',
  key: 'mistral',
  name: 'Mistral Encoder',
  type: 'mistral_encoder',
};
const qwen3Encoder: ComponentModelConfig = {
  base: 'any',
  key: 'qwen3',
  name: 'Qwen3 Encoder',
  type: 'qwen3_encoder',
  variant: 'qwen3_06b',
};

const createSettings = (model: GenerateModelConfig, overrides: Partial<GenerateSettings> = {}): GenerateSettings => ({
  ...getDefaultGenerateSettings(model),
  seed: 1,
  seedMode: 'fixed',
  ...overrides,
});

const refImage = {
  original: { image: { height: 768, image_name: 'reference.png', width: 512 } },
};

const compile = (model: GenerateModelConfig, overrides: Partial<GenerateSettings> = {}) =>
  compileGenerateGraph(createSettings(model, overrides), model, 'gallery', {
    useCpuNoise: true,
    useNsfwChecker: false,
    useWatermark: false,
  }).backendGraph;

const getEdge = (graph: ReturnType<typeof compile>, targetNodeId: string, targetField: string) =>
  graph.edges.find((edge) => edge.destination.node_id === targetNodeId && edge.destination.field === targetField);

const getNodeByType = (graph: ReturnType<typeof compile>, type: string) =>
  Object.values(graph.nodes).find((node) => node.type === type);

afterEach(() => {
  vi.restoreAllMocks();
});

seedArchitectureCapabilities();

describe('compileGenerateGraph', () => {
  it('builds a plain txt2img graph without optional nodes', () => {
    const graph = compile(sd1Model);

    expect(graph.nodes.seamless).toBeUndefined();
    expect(graph.nodes.vae_loader).toBeUndefined();
    expect(getEdge(graph, 'denoise_latents', 'unet')?.source.node_id).toBe('model_loader');
    expect(getEdge(graph, 'canvas_output', 'vae')?.source.node_id).toBe('model_loader');
    expect(graph.nodes.canvas_output?.fp32).toBe(true);
    expect(graph.nodes.canvas_output).not.toHaveProperty('color_compensation');
  });

  it('coerces invalid SD schedulers before graph submission', () => {
    const graph = compile(sd1Model, { scheduler: 'not-a-scheduler' });
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(graph.nodes.denoise_latents?.scheduler).toBe('euler_a');
    expect(metadata?.scheduler).toBe('euler_a');
  });

  it.each([sd1Model, sdxlModel])('passes enabled HiDiffusion settings to $base denoise and metadata', (model) => {
    const graph = compile(model, {
      hiDiffusionEnabled: true,
      hiDiffusionRauNetEnabled: false,
      hiDiffusionT1Ratio: 0.35,
      hiDiffusionT2Ratio: 0.15,
      hiDiffusionWindowAttentionEnabled: true,
    });
    const denoise = graph.nodes.denoise_latents;
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(denoise).toMatchObject({
      hidiffusion: true,
      hidiffusion_raunet: false,
      hidiffusion_t1_ratio: 0.35,
      hidiffusion_t2_ratio: 0.15,
      hidiffusion_window_attn: true,
    });
    expect(metadata).toMatchObject({
      hidiffusion: true,
      hidiffusion_raunet: false,
      hidiffusion_t1_ratio: 0.35,
      hidiffusion_t2_ratio: 0.15,
      hidiffusion_window_attn: true,
    });
  });

  it('routes the UNet and VAE through the seamless node when tiling is enabled', () => {
    const graph = compile(sd1Model, { seamlessXAxis: true, vae });

    expect(graph.nodes.seamless?.seamless_x).toBe(true);
    expect(graph.nodes.seamless?.seamless_y).toBe(false);
    expect(graph.nodes.vae_loader?.vae_model).toEqual(vae);
    expect(getEdge(graph, 'seamless', 'unet')?.source.node_id).toBe('model_loader');
    expect(getEdge(graph, 'seamless', 'vae')?.source.node_id).toBe('vae_loader');
    expect(getEdge(graph, 'denoise_latents', 'unet')?.source.node_id).toBe('seamless');
    expect(getEdge(graph, 'canvas_output', 'vae')?.source.node_id).toBe('seamless');
  });

  it('uses a VAE override only when it matches the model base', () => {
    const matching = compile(sd1Model, { vae, vaePrecision: 'fp16' });

    expect(getEdge(matching, 'canvas_output', 'vae')?.source.node_id).toBe('vae_loader');
    expect(matching.nodes.canvas_output?.fp32).toBe(false);

    const mismatched = compile(sdxlModel, { vae });

    expect(mismatched.nodes.vae_loader).toBeUndefined();
    expect(getEdge(mismatched, 'canvas_output', 'vae')?.source.node_id).toBe('model_loader');
  });

  it('routes SD LoRAs through the UNet and CLIP conditioning chain', () => {
    const graph = compile(sd1Model, {
      loras: [{ isEnabled: true, model: sd1Lora, weight: 0.5 }],
    });
    const loraLoader = getNodeByType(graph, 'lora_collection_loader');
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(loraLoader).toBeDefined();
    expect(getEdge(graph, 'denoise_latents', 'unet')?.source.node_id).toBe(loraLoader?.id);
    expect(getEdge(graph, 'pos_cond', 'clip')?.source.node_id).toBe(loraLoader?.id);
    expect(getEdge(graph, 'neg_cond', 'clip')?.source.node_id).toBe(loraLoader?.id);
    expect(metadata?.loras).toEqual([
      { model: { base: 'sd-1', key: 'sd1-lora', name: 'SD 1.5 LoRA', type: 'lora' }, weight: 0.5 },
    ]);
  });

  it('routes SDXL LoRAs through both CLIP encoders', () => {
    const graph = compile(sdxlModel, {
      loras: [{ isEnabled: true, model: sdxlLora, weight: 0.65 }],
    });
    const loraLoader = getNodeByType(graph, 'sdxl_lora_collection_loader');

    expect(loraLoader).toBeDefined();
    expect(getEdge(graph, 'denoise_latents', 'unet')?.source.node_id).toBe(loraLoader?.id);
    expect(getEdge(graph, 'pos_cond', 'clip')?.source.node_id).toBe(loraLoader?.id);
    expect(getEdge(graph, 'pos_cond', 'clip2')?.source.node_id).toBe(loraLoader?.id);
    expect(getEdge(graph, 'neg_cond', 'clip2')?.source.node_id).toBe(loraLoader?.id);
  });

  it('ignores disabled and incompatible LoRAs', () => {
    const graph = compile(sd1Model, {
      loras: [
        { isEnabled: true, model: sd2Lora, weight: 1 },
        { isEnabled: false, model: sd1Lora, weight: 1 },
      ],
    });
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(getNodeByType(graph, 'lora_collection_loader')).toBeUndefined();
    expect(getEdge(graph, 'denoise_latents', 'unet')?.source.node_id).toBe('model_loader');
    expect(metadata?.loras).toBeUndefined();
  });

  it('builds a FLUX graph with required components and FLUX LoRAs', () => {
    const graph = compile(fluxModel, {
      clipEmbedModel: clipEmbed,
      loras: [{ isEnabled: true, model: fluxLora, weight: 0.8 }],
      t5EncoderModel: t5Encoder,
      vae: fluxVae,
    });
    const loraLoader = getNodeByType(graph, 'flux_lora_collection_loader');

    expect(graph.nodes.model_loader?.type).toBe('flux_model_loader');
    expect(graph.nodes.model_loader?.t5_encoder_model).toEqual(t5Encoder);
    expect(graph.nodes.model_loader?.clip_embed_model).toEqual(clipEmbed);
    expect(graph.nodes.denoise_latents?.type).toBe('flux_denoise');
    expect(graph.nodes.canvas_output?.type).toBe('flux_vae_decode');
    expect(loraLoader).toBeDefined();
    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loraLoader?.id);
  });

  it('fails early when required FLUX components are missing', () => {
    expect(() => compile(fluxModel)).toThrow('Generate needs a T5 Encoder for FLUX models.');
  });

  it('routes the SD3 transformer and both CLIP encoders through SD3 LoRAs, and T5 around them', () => {
    const sd3Lora: LoraModelConfig = { base: 'sd-3', key: 'sd3-lora', name: 'SD3 LoRA', type: 'lora' };
    const qwenLora: LoraModelConfig = { base: 'qwen-image', key: 'qwen-lora', name: 'Qwen LoRA', type: 'lora' };

    const graph = compile(sd3Model, {
      loras: [
        { isEnabled: true, model: sd3Lora, weight: 0.6 },
        { isEnabled: true, model: qwenLora, weight: 1 },
      ],
    });
    const loraLoader = getNodeByType(graph, 'sd3_lora_collection_loader');

    expect(loraLoader).toBeDefined();
    for (const field of ['transformer', 'clip_l', 'clip_g']) {
      expect(getEdge(graph, loraLoader?.id ?? '', field)?.source.node_id).toBe('model_loader');
    }
    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loraLoader?.id);
    for (const cond of ['pos_cond', 'neg_cond']) {
      expect(getEdge(graph, cond, 'clip_l')?.source.node_id).toBe(loraLoader?.id);
      expect(getEdge(graph, cond, 'clip_g')?.source.node_id).toBe(loraLoader?.id);
      expect(getEdge(graph, cond, 't5_encoder')?.source.node_id).toBe('model_loader');
    }
    expect(getNodeByType(graph, 'core_metadata')?.loras).toEqual([
      { model: { base: 'sd-3', key: 'sd3-lora', name: 'SD3 LoRA', type: 'lora' }, weight: 0.6 },
    ]);
  });

  it('builds modern Diffusers-family graphs without separate component overrides', () => {
    expect(compile(sd3Model).nodes.model_loader?.type).toBe('sd3_model_loader');
    expect(compile(flux2Model).nodes.model_loader?.type).toBe('flux2_klein_model_loader');
    expect(compile(flux2DevModel).nodes.model_loader?.type).toBe('flux2_dev_model_loader');
    expect(compile(cogView4Model).nodes.model_loader?.type).toBe('cogview4_model_loader');
    expect(compile(qwenImageModel).nodes.model_loader?.type).toBe('qwen_image_model_loader');
    expect(compile(zImageModel).nodes.model_loader?.type).toBe('z_image_model_loader');
  });

  it('builds complete SDNQ pipeline graphs without standalone component overrides', () => {
    const flux = compile({
      ...fluxModel,
      format: 'sdnq_quantized',
      submodels: completeFlux1SdnqPipeline,
    });
    const flux2 = compile({
      ...flux2Klein9bModel,
      format: 'sdnq_quantized',
      submodels: completeSdnqPipeline,
    });
    const zImage = compile({
      ...zImageModel,
      format: 'sdnq_quantized',
      submodels: completeSdnqPipeline,
    });

    expect(flux.nodes.model_loader).toMatchObject({
      clip_embed_model: undefined,
      t5_encoder_model: undefined,
      vae_model: undefined,
    });
    expect(flux2.nodes.model_loader).toMatchObject({ qwen3_encoder_model: undefined, vae_model: undefined });
    expect(zImage.nodes.model_loader).toMatchObject({ qwen3_encoder_model: undefined, vae_model: undefined });
  });

  it('sends a standalone Z-Image transformer a Qwen3 4B Text LLM as its stored config', () => {
    const zImageGguf: MainModelConfig = { ...zImageModel, format: 'gguf_quantized' };
    const textLlm: ComponentModelConfig = {
      base: 'any',
      format: 'diffusers',
      key: 'llm-4b',
      name: 'Qwen3 4B',
      roles: [{ type: 'qwen3_encoder', variant: 'qwen3_4b' }],
      type: 'text_llm',
    };
    const graph = compile(zImageGguf, { qwen3EncoderModel: textLlm, vae: fluxVae });

    expect(graph.nodes.model_loader?.qwen3_encoder_model).toEqual(textLlm);
  });

  it('sends a standalone Z-Image transformer the Qwen3 4B encoder and refuses the 8B one', () => {
    const zImageGguf: MainModelConfig = { ...zImageModel, format: 'gguf_quantized' };
    const qwen3_4b: ComponentModelConfig = { ...qwen3Encoder, key: 'qwen3-4b', variant: 'qwen3_4b' };
    const qwen3_8b: ComponentModelConfig = { ...qwen3Encoder, key: 'qwen3-8b', variant: 'qwen3_8b' };
    const graph = compile(zImageGguf, { qwen3EncoderModel: qwen3_4b, vae: fluxVae });

    expect(graph.nodes.model_loader).toMatchObject({
      qwen3_encoder_model: qwen3_4b,
      type: 'z_image_model_loader',
      vae_model: fluxVae,
    });
    expect(() => compile(zImageGguf, { qwen3EncoderModel: qwen3_8b, vae: fluxVae })).toThrow(
      'The selected Qwen3 Encoder is not the 4B one Z-Image conditions on.'
    );
  });

  it('builds FLUX.2 [dev] graphs with standalone components and dev LoRAs', () => {
    const graph = compile(flux2DevGgufModel, {
      loras: [{ isEnabled: true, model: flux2DevLora, weight: 0.75 }],
      mistralEncoderModel: mistralEncoder,
      vae: flux2Vae,
    });
    const loraLoader = getNodeByType(graph, 'flux2_dev_lora_collection_loader');
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(graph.nodes.model_loader).toMatchObject({
      mistral_encoder_model: mistralEncoder,
      type: 'flux2_dev_model_loader',
      vae_model: flux2Vae,
    });
    expect(graph.nodes.pos_cond?.type).toBe('flux2_dev_text_encoder');
    expect(loraLoader).toBeDefined();
    expect(getEdge(graph, 'pos_cond', 'mistral_encoder')?.source.node_id).toBe(loraLoader?.id);
    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loraLoader?.id);
    expect(metadata?.mistral_encoder).toEqual(mistralEncoder);
  });

  describe('FLUX.2 [dev] component sources', () => {
    const sdnqKleinSource: MainModelConfig = {
      ...flux2Klein9bModel,
      format: 'sdnq_quantized',
      key: 'flux2-klein-9b-sdnq-source',
      submodels: completeSdnqPipeline,
    };
    it('never sends an SDNQ pipeline as the Mistral source', () => {
      expect(() =>
        compile(flux2DevGgufModel, { componentSourceModel: sdnqKleinSource, mistralEncoderModel: mistralEncoder })
      ).toThrow('Generate needs a FLUX.2 VAE or a FLUX.2 Diffusers pipeline for this FLUX.2 [dev] model.');

      const graph = compile(flux2DevGgufModel, {
        componentSourceModel: sdnqKleinSource,
        mistralEncoderModel: mistralEncoder,
        vae: flux2Vae,
      });

      expect(graph.nodes.model_loader).toMatchObject({
        mistral_encoder_model: mistralEncoder,
        mistral_source_model: undefined,
        vae_model: flux2Vae,
      });
    });
  });

  it('rejects dimensions that are not on the selected model family grid', () => {
    expect(() => compile(flux2Model, { height: 888 })).toThrow('Height must be a multiple of 16.');
  });

  it('builds an Anima graph with required components', () => {
    expect(() => compile(animaModel)).toThrow('Generate needs a Qwen3 Encoder for Anima models.');

    const graph = compile(animaModel, { qwen3EncoderModel: qwen3Encoder, vae: qwenImageVae });

    expect(graph.nodes.model_loader?.type).toBe('anima_model_loader');
    expect(graph.nodes.model_loader?.qwen3_encoder_model).toEqual(qwen3Encoder);
    expect(graph.nodes.model_loader?.vae_model).toEqual(qwenImageVae);
    expect(graph.nodes.canvas_output?.type).toBe('anima_l2i');
  });

  describe('Anima IP-Adapter', () => {
    const animaQwen3Model: MainModelConfig = { ...animaModel, format: 'checkpoint', variant: 'anima_qwen3' };
    const animaIpAdapter: ComponentModelConfig = {
      base: 'anima',
      key: 'anima-ip-adapter',
      name: 'Anima IP-Adapter',
      type: 'ip_adapter',
    };
    const animaReference = (overrides: { isEnabled?: boolean; weight?: number } = {}) => ({
      config: {
        beginEndStepPct: [0.2, 0.9] as [number, number],
        clipVisionModel: 'ViT-H' as const,
        image: refImage,
        method: 'style' as const,
        model: animaIpAdapter,
        type: 'ip_adapter' as const,
        weight: overrides.weight ?? 1.5,
      },
      id: 'anima-ref',
      isEnabled: overrides.isEnabled ?? true,
    });
    const compileAnima = (model: MainModelConfig, referenceImages: GenerateSettings['referenceImages']) =>
      compile(model, { qwen3EncoderModel: qwen3Encoder, referenceImages, vae: qwenImageVae });

    it('sends the reference through anima_ip_adapter with a strength and no encoder or method', () => {
      const graph = compileAnima(animaQwen3Model, [animaReference()]);
      const adapter = getNodeByType(graph, 'anima_ip_adapter');

      expect(adapter).toEqual({
        begin_step_percent: 0.2,
        end_step_percent: 0.9,
        id: adapter?.id,
        image: { image_name: 'reference.png' },
        ip_adapter_model: animaIpAdapter,
        is_intermediate: true,
        strength: 1.5,
        type: 'anima_ip_adapter',
        use_cache: true,
      });
      expect(getNodeByType(graph, 'ip_adapter')).toBeUndefined();

      const collector = getEdge(graph, 'denoise_latents', 'ip_adapter')?.source.node_id;
      expect(graph.nodes[collector!]?.type).toBe('collect');
      expect(getEdge(graph, collector!, 'item')?.source).toEqual({ field: 'ip_adapter', node_id: adapter?.id });
      expect(getNodeByType(graph, 'core_metadata')?.ref_images).toMatchObject([
        { config: { model: animaIpAdapter, type: 'ip_adapter', weight: 1.5 }, id: 'anima-ref' },
      ]);
    });
  });

  it('builds an external provider graph', () => {
    const graph = compile(externalModel);

    expect(graph.nodes.canvas_output?.type).toBe('external_image_generation');
    expect(graph.nodes.canvas_output?.model).toEqual(externalModel);
    expect(getEdge(graph, 'canvas_output', 'prompt')?.source.node_id).toBe('positive_prompt');
    expect(getEdge(graph, 'canvas_output', 'seed')?.source.node_id).toBe('seed');
  });

  describe('external sampling fields', () => {
    const samplingModel: GenerateModelConfig = {
      ...externalModel,
      capabilities: {
        modes: ['txt2img'],
        supports_guidance: true,
        supports_negative_prompt: true,
        supports_seed: false,
        supports_steps: true,
      },
      default_settings: { guidance: 3.5, steps: 28 },
      panel_schema: {
        generation: [
          { name: 'steps', number_input_max: 50, number_input_min: 1 },
          { name: 'guidance', number_input_max: 20, number_input_min: 1 },
        ],
      },
    };

    it('wires the negative prompt, steps and guidance of a model that supports them, and records them', () => {
      const graph = compile(samplingModel, { negativePrompt: 'blurry', steps: 30, cfgScale: 4 });

      expect(getEdge(graph, 'canvas_output', 'negative_prompt')?.source.node_id).toBe('negative_prompt');
      expect(graph.nodes.canvas_output).toMatchObject({ guidance: 4, steps: 30 });
      expect(graph.nodes.canvas_output).not.toHaveProperty('strength');
      expect(getEdge(graph, 'canvas_output', 'seed')).toBeUndefined();
      expect(getNodeByType(graph, 'core_metadata')).toMatchObject({ cfg_scale: 4, steps: 30 });
      expect(getEdge(graph, getNodeByType(graph, 'core_metadata')!.id, 'negative_prompt')?.source.node_id).toBe(
        'negative_prompt'
      );
    });

    it('starts from the model defaults', () => {
      expect(getDefaultGenerateSettings(samplingModel)).toMatchObject({ cfgScale: 3.5, steps: 28 });
      expect(compile(samplingModel).nodes.canvas_output).toMatchObject({ guidance: 3.5, steps: 28 });
    });

    it('sends and records nothing the model does not support, or an empty or disabled negative prompt', () => {
      const plain = compile(externalModel, { cfgScale: 4, negativePrompt: 'blurry', steps: 30 });

      expect(plain.nodes.canvas_output).not.toHaveProperty('steps');
      expect(plain.nodes.canvas_output).not.toHaveProperty('guidance');
      expect(getEdge(plain, 'canvas_output', 'negative_prompt')).toBeUndefined();
      expect(getNodeByType(plain, 'core_metadata')?.steps).toBeUndefined();
      expect(getNodeByType(plain, 'core_metadata')?.cfg_scale).toBeUndefined();
      expect(
        getEdge(compile(samplingModel, { negativePrompt: '  ' }), 'canvas_output', 'negative_prompt')
      ).toBeUndefined();
      expect(
        getEdge(
          compile(samplingModel, { negativePrompt: 'blurry', negativePromptEnabled: false }),
          'canvas_output',
          'negative_prompt'
        )
      ).toBeUndefined();
    });
  });

  describe('MiniMax H3-Image', () => {
    const model: GenerateModelConfig = {
      ...externalModel,
      capabilities: {
        max_aspect_ratio: 3,
        max_image_size: { height: 4096, width: 4096 },
        max_input_images: 16,
        max_reference_images: 16,
        min_image_pixels: 655_360,
        modes: ['txt2img', 'img2img'],
        supports_negative_prompt: false,
        supports_reference_images: true,
        supports_seed: false,
      },
      key: 'minimax-h3-image',
      name: 'MiniMax H3-Image',
      provider_id: 'minimax',
      provider_model_id: 'MiniMax-H3-Image',
    };

    it('compiles Generate requests with exact dimensions and optional references', () => {
      const settings: Partial<GenerateSettings> = { height: 512, width: 1280 };
      const graph = compile(model, settings);

      expect(graph.nodes.canvas_output).toMatchObject({
        height: 512,
        mode: 'txt2img',
        num_images: 1,
        type: 'external_image_generation',
        width: 1280,
      });
      expect(graph.nodes.canvas_output).not.toHaveProperty('reference_images');
      expect(getEdge(graph, 'canvas_output', 'prompt')?.source.node_id).toBe('positive_prompt');
      expect(getEdge(graph, 'canvas_output', 'negative_prompt')).toBeUndefined();
      expect(getEdge(graph, 'canvas_output', 'seed')).toBeUndefined();

      const withReference = compile(model, {
        ...settings,
        referenceImages: [
          { config: { image: refImage, type: 'external_reference_image' }, id: 'ref-1', isEnabled: true },
        ],
      });

      expect(withReference.nodes.canvas_output?.reference_images).toEqual([{ image_name: 'reference.png' }]);
    });

    it('rejects a provider-incompatible aspect ratio or image area before submission', () => {
      expect(() => compile(model, { height: 600, width: 2000 })).toThrow('aspect ratio of at most 3:1');
      expect(() => compile(model, { height: 800, width: 800 })).toThrow('image area of at least 655,360');
    });
  });

  describe('external provider options', () => {
    const providerModel = (
      providerId: string,
      options: ExternalModelOption[],
      capabilities: ExternalImageGeneratorModelConfig['capabilities']
    ): GenerateModelConfig => ({
      ...externalModelWithOptions(providerId, options, capabilities),
      key: externalModel.key,
    });

    it('compiles the effective option values into provider_options and records them in metadata', () => {
      const model = providerModel('openai', GPT_IMAGE_OPTIONS, { modes: ['txt2img', 'img2img'] });
      const graph = compile(model, {
        externalOptions: { background: 'transparent', input_fidelity: 'high', quality: 'low', temperature: 0.4 },
      });

      // input_fidelity needs an image input, and an undeclared key never reaches the node.
      expect(graph.nodes.canvas_output?.provider_options).toEqual({ background: 'transparent', quality: 'low' });
      expect(getNodeByType(graph, 'core_metadata')).toMatchObject({
        external_options: { background: 'transparent', quality: 'low' },
      });
    });

    it('sends a nullable option set to the provider default as null and leaves it out of the metadata', () => {
      const model = providerModel('gemini', GEMINI_IMAGE_OPTIONS, { modes: ['txt2img'] });
      const graph = compile(model, { externalOptions: { temperature: 0.4 } });

      expect(graph.nodes.canvas_output?.provider_options).toEqual({ temperature: 0.4, thinking_level: null });
      expect(getNodeByType(graph, 'core_metadata')?.external_options).toEqual({ temperature: 0.4 });
    });

    it('sends no options for a model that declares none', () => {
      const graph = compile(providerModel('openai', [], { modes: ['txt2img'] }));

      expect(graph.nodes.canvas_output?.provider_options).toEqual({});
      expect(getNodeByType(graph, 'core_metadata')).not.toHaveProperty('external_options');
    });
  });

  it('records an empty reference list when generating without references', () => {
    const graph = compile(sd1Model, { referenceImages: [] });

    expect(getNodeByType(graph, 'core_metadata')?.ref_images).toEqual([]);
  });

  it('wires SD IP Adapter reference images into denoise', () => {
    const graph = compile(sd1Model, {
      referenceImages: [
        {
          id: 'ref-1',
          isEnabled: true,
          config: {
            beginEndStepPct: [0.1, 0.8],
            clipVisionModel: 'ViT-H',
            image: refImage,
            method: 'style',
            model: sd1IpAdapter,
            type: 'ip_adapter',
            weight: 0.6,
          },
        },
      ],
    });
    const adapter = getNodeByType(graph, 'ip_adapter');

    expect(adapter).toMatchObject({
      begin_step_percent: 0.1,
      clip_vision_model: 'ViT-H',
      end_step_percent: 0.8,
      image: { image_name: 'reference.png' },
      ip_adapter_model: sd1IpAdapter,
      method: 'style',
      weight: 0.6,
    });
    expect(getEdge(graph, 'denoise_latents', 'ip_adapter')?.source.node_id).toContain('ip_adapter_collector');
  });

  it('records a reference model by identifier without its local path, and still sends the adapter node the full config', () => {
    const installed = {
      ...sd1IpAdapter,
      format: 'invokeai',
      hash: 'blake3:ip',
      path: '/models/ip',
      source: '/models/ip',
    };
    const graph = compile(sd1Model, {
      referenceImages: [
        {
          id: 'ref-1',
          isEnabled: true,
          config: {
            beginEndStepPct: [0, 1],
            clipVisionModel: 'ViT-H',
            image: refImage,
            method: 'full',
            model: installed,
            type: 'ip_adapter',
            weight: 1,
          },
        },
      ],
    });
    const [recorded] = getNodeByType(graph, 'core_metadata')!.ref_images as { config: { model: unknown } }[];

    expect(getNodeByType(graph, 'ip_adapter')?.ip_adapter_model).toEqual(installed);
    expect(recorded?.config.model).toEqual({
      base: 'sd-1',
      hash: 'blake3:ip',
      key: 'sd1-ip-adapter',
      name: 'SD 1 IP Adapter',
      type: 'ip_adapter',
    });
  });

  it('generates from the crop while serializing complete original and crop metadata, with the name', () => {
    const croppedReferenceImage = {
      crop: {
        box: { height: 256, width: 320, x: 40, y: 50 },
        image: { height: 256, image_name: 'reference-crop.png', width: 320 },
        ratio: null,
      },
      original: { image: { height: 768, image_name: 'reference-original.png', width: 512 } },
    };
    const graph = compile(sd1Model, {
      referenceImages: [
        {
          config: {
            beginEndStepPct: [0, 1],
            clipVisionModel: 'ViT-H',
            image: croppedReferenceImage,
            method: 'full',
            model: sd1IpAdapter,
            type: 'ip_adapter',
            weight: 1,
          },
          id: 'cropped-ref',
          isEnabled: true,
          name: 'Hero pose',
        },
      ],
    });
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(getNodeByType(graph, 'ip_adapter')?.image).toEqual({ image_name: 'reference-crop.png' });
    expect(metadata?.ref_images).toMatchObject([
      {
        config: { image: croppedReferenceImage },
        id: 'cropped-ref',
        isEnabled: true,
        name: 'Hero pose',
      },
    ]);
  });

  it('wires FLUX Redux reference images into denoise', () => {
    const graph = compile(fluxModel, {
      clipEmbedModel: clipEmbed,
      referenceImages: [
        {
          id: 'ref-redux',
          isEnabled: true,
          config: { image: refImage, imageInfluence: 'medium', model: fluxRedux, type: 'flux_redux' },
        },
      ],
      t5EncoderModel: t5Encoder,
      vae: fluxVae,
    });
    const redux = getNodeByType(graph, 'flux_redux');

    expect(redux).toMatchObject({ image: { image_name: 'reference.png' }, redux_model: fluxRedux });
    expect(getEdge(graph, 'denoise_latents', 'redux_conditioning')?.source.node_id).toContain('flux_redux_collector');
  });

  it('wires FLUX Kontext reference images into denoise', () => {
    const secondImage = { original: { image: { height: 512, image_name: 'reference-2.png', width: 768 } } };
    const graph = compile(fluxKontextModel, {
      clipEmbedModel: clipEmbed,
      referenceImages: [
        {
          id: 'ref-kontext',
          isEnabled: true,
          config: { image: refImage, model: fluxKontextModel, type: 'flux_kontext_reference_image' },
        },
        {
          id: 'ref-kontext-2',
          isEnabled: true,
          config: { image: secondImage, model: fluxKontextModel, type: 'flux_kontext_reference_image' },
        },
      ],
      t5EncoderModel: t5Encoder,
      vae: fluxVae,
    });

    expect(getEdge(graph, 'denoise_latents', 'kontext_conditioning')?.source.node_id).toContain('flux_kontext_collect');
    const kontexts = Object.values(graph.nodes).filter((node) => node.type === 'flux_kontext');
    const preps = kontexts.map(({ id }) => graph.nodes[getEdge(graph, id, 'image')?.source.node_id ?? '']);
    expect(preps).toMatchObject([
      { images: [{ image_name: 'reference.png' }], type: 'flux_kontext_image_prep' },
      { images: [{ image_name: 'reference-2.png' }], type: 'flux_kontext_image_prep' },
    ]);
  });

  it('wires FLUX.2 built-in reference images into denoise', () => {
    const graph = compile(flux2Model, {
      referenceImages: [
        { id: 'ref-flux2', isEnabled: true, config: { image: refImage, type: 'flux2_reference_image' } },
      ],
    });

    expect(getNodeByType(graph, 'flux_kontext')).toBeDefined();
    expect(getEdge(graph, 'denoise_latents', 'kontext_conditioning')?.source.node_id).toContain(
      'flux2_kontext_collect'
    );
  });

  it('wires Qwen Image Edit reference images into text encoder and denoise latents', () => {
    const graph = compile(
      { ...qwenImageModel, variant: 'edit' },
      {
        referenceImages: [
          { id: 'ref-qwen', isEnabled: true, config: { image: refImage, type: 'qwen_image_reference_image' } },
        ],
      }
    );

    expect(getEdge(graph, 'pos_cond', 'reference_images')).toBeDefined();
    expect(getEdge(graph, 'denoise_latents', 'reference_latents')).toBeDefined();
  });

  it('encodes a Qwen Image Edit reference at about one megapixel, whatever the size of the photo', () => {
    const getEncodeNode = (image: GenerateReferenceImageAsset) => {
      const graph = compile(
        { ...qwenImageModel, variant: 'edit' },
        {
          referenceImages: [{ config: { image, type: 'qwen_image_reference_image' }, id: 'ref-qwen', isEnabled: true }],
        }
      );

      return graph.nodes[getEdge(graph, 'denoise_latents', 'reference_latents')?.source.node_id ?? ''];
    };
    const photo = { original: { image: { height: 3024, image_name: 'photo.jpg', width: 4032 } } };
    const portraitCrop = {
      box: { height: 2688, width: 2016, x: 1008, y: 168 },
      image: { height: 2688, image_name: 'photo-crop.png', width: 2016 },
      ratio: null,
    };

    expect(getEncodeNode(photo)).toMatchObject({ height: 896, type: 'qwen_image_i2l', width: 1184 });
    expect(getEncodeNode({ ...photo, crop: portraitCrop })).toMatchObject({ height: 1184, width: 896 });
  });

  describe('Qwen-Image-2.1 reference images', () => {
    const qwenImage21Model: MainModelConfig = {
      base: 'qwen-image-2-1',
      format: 'diffusers',
      key: 'qwen21',
      name: 'Qwen-Image-2.1',
      type: 'main',
    };
    const references = (...names: string[]): GenerateReferenceImage[] =>
      names.map((name) => ({
        config: {
          image: { original: { image: { height: 768, image_name: name, width: 512 } } },
          type: 'qwen_image_2_1_reference_image',
        },
        id: name,
        isEnabled: true,
      }));

    it('reads each reference in both prompts and, in the same order, as latents in denoise', () => {
      const graph = compile(qwenImage21Model, { cfgScale: 4, referenceImages: references('a.png', 'b.png') });

      const nameOf = (imageNode: string) =>
        (graph.nodes[imageNode]?.image as { image_name: string } | undefined)?.image_name;
      const chain = (lastCollect: string) => [
        getEdge(graph, lastCollect, 'collection')?.source.node_id ?? '',
        lastCollect,
      ];

      const imagesInto = getEdge(graph, 'pos_cond', 'reference_images')?.source.node_id ?? '';
      expect(getEdge(graph, 'neg_cond', 'reference_images')?.source.node_id).toBe(imagesInto);
      expect(chain(imagesInto).map((collect) => nameOf(getEdge(graph, collect, 'item')?.source.node_id ?? ''))).toEqual(
        ['a.png', 'b.png']
      );

      const latentsInto = getEdge(graph, 'denoise_latents', 'reference_latents')?.source.node_id ?? '';
      const latentImages = chain(latentsInto).map((collect) => {
        const i2l = getEdge(graph, collect, 'item')?.source.node_id ?? '';
        expect(graph.nodes[i2l]).toMatchObject({ reference: true, type: 'qwen_image_2_1_i2l' });
        return nameOf(getEdge(graph, i2l, 'image')?.source.node_id ?? '');
      });
      expect(latentImages).toEqual(['a.png', 'b.png']);
    });
  });
});

describe('getFamilyGraphBuilder', () => {
  it('returns builders for supported bases only, never Object.prototype members', () => {
    expect(getFamilyGraphBuilder('sdxl')).toBeTypeOf('function');
    expect(getFamilyGraphBuilder('constructor')).toBeNull();
    expect(getFamilyGraphBuilder('toString')).toBeNull();
    expect(getFamilyGraphBuilder('__proto__')).toBeNull();
  });
});

describe('buildImageToImagePipeline', () => {
  // What only another feature asks for: a partial pass, its own output node, tiled VAE ends and SD's tiled denoise.
  it.each([
    ['sd-1', 'tiled_multi_diffusion_denoise_latents', true],
    ['sdxl', 'tiled_multi_diffusion_denoise_latents', true],
    ['flux', 'flux_denoise', true],
    ['flux2', 'flux2_denoise', true],
    ['z-image', 'z_image_denoise', true],
    // `anima_l2i` has no tiling switch: it tiles on its own.
    ['anima', 'anima_denoise', false],
    ['krea-2', 'krea2_denoise', true],
    ['qwen-image', 'qwen_image_denoise', true],
    ['moss-image', 'moss_image_denoise', true],
  ] as const satisfies readonly (readonly [ImageToImagePipelineBase, string, boolean])[])(
    'builds the %s pass the input asks for',
    (base, denoiseType, decodeTiles) => {
      const { shape } = generateGraphCases.find((testCase) => testCase.base === base)!;
      const { model, settings } = satisfiedSettingsFor(base, shape);
      const sd = base === 'sd-1' || base === 'sdxl';
      const pipeline = buildImageToImagePipeline({
        denoiseSize: { height: 768, width: 1024 },
        denoisingStart: 0.4,
        model,
        multiDiffusion: sd ? { tileOverlap: 64, tileSize: 512 } : null,
        output: { id: 'pass_output', isIntermediate: true },
        settings,
        useCpuNoise: true,
        vaeTileSize: 640,
      });
      const { nodes } = pipeline.graph;

      expect(pipeline.output).toBe(nodes.pass_output);
      expect(nodes.canvas_output).toBeUndefined();
      expect(nodes.pass_output).toMatchObject({ is_intermediate: true, use_cache: false });
      expect(pipeline.denoise).toMatchObject({ denoising_end: 1, denoising_start: 0.4, type: denoiseType });
      if (decodeTiles) {
        expect(nodes.pass_output).toMatchObject({ tile_size: 640, tiled: true });
      } else {
        expect(nodes.pass_output).not.toHaveProperty('tiled');
      }
      if (sd) {
        expect(pipeline.denoise).toMatchObject({ tile_height: 512, tile_overlap: 64, tile_width: 512 });
        // The tiled denoise takes one conditioning per side, so there are no collectors to graft onto.
        expect(pipeline.conditioning).toBeNull();
      }
    }
  );

  it('refuses a family without an image-to-image pipeline', () => {
    const { shape } = generateGraphCases.find((testCase) => testCase.base === 'wan')!;
    const { model, settings } = satisfiedSettingsFor('wan', shape);

    expect(() =>
      buildImageToImagePipeline({
        denoiseSize: { height: 768, width: 1024 },
        denoisingStart: 0,
        model,
        multiDiffusion: null,
        output: { id: 'pass_output', isIntermediate: false },
        settings,
        useCpuNoise: false,
        vaeTileSize: null,
      })
    ).toThrow(/no image-to-image pipeline/);
  });
});

describe('family graph facts', () => {
  const projectSettings = { useCpuNoise: true, useNsfwChecker: false, useWatermark: false };
  const build = (model: MainModelConfig, settings: GenerateSettings) =>
    GRAPH_BUILDERS[model.base as SupportedGenerateBase](settings, model, false, projectSettings);
  const recipes = { filled: fullyFilledSettingsFor, required: satisfiedSettingsFor, tuned: tunedSettingsFor };
  const familyCases = generateGraphCases.flatMap((testCase) =>
    (Object.keys(recipes) as (keyof typeof recipes)[]).map((recipe) => ({
      ...testCase,
      label: `${testCase.label} / ${recipe}`,
      recipe,
    }))
  );

  it.each(familyCases)('$label hands out the facts its emitted graph carries', ({ base, recipe, shape }) => {
    const { model, settings } = recipes[recipe](base, shape);
    const { conditioning, denoise, denoiseSize, graph, latents, layoutPrompt } = build(model, settings);
    const sourceOf = (nodeId: string, field: string) => {
      const edge = getEdge(graph, nodeId, field);
      return edge ? { field: edge.source.field, nodeId: edge.source.node_id } : undefined;
    };
    const named = (output: { node: { id: string }; field: string } | undefined) =>
      output ? { field: output.field, nodeId: output.node.id } : undefined;
    const reaches = (fromId: string, toId: string): boolean => {
      const seen = new Set([fromId]);
      const queue = [fromId];
      for (let id = queue.shift(); id !== undefined; id = queue.shift()) {
        if (id === toId) {
          return true;
        }
        for (const edge of graph.edges) {
          if (edge.source.node_id === id && !seen.has(edge.destination.node_id)) {
            seen.add(edge.destination.node_id);
            queue.push(edge.destination.node_id);
          }
        }
      }
      return false;
    };
    const decode =
      Object.values(graph.nodes).find((node) => isPidDecodeNodeType(node.type)) ?? graph.nodes.canvas_output!;

    const decodeLatents = sourceOf(decode.id, 'latents');
    expect(
      decodeLatents?.nodeId === REFINER_DENOISE_NODE_ID
        ? sourceOf(REFINER_DENOISE_NODE_ID, 'latents')?.nodeId
        : decodeLatents?.nodeId
    ).toBe(denoise.id);
    expect(denoise).toBe(graph.nodes[denoise.id]);

    const { height, width } = graph.nodes.noise ?? denoise;
    expect(denoiseSize).toEqual({ height, width });

    expect(latents === null).toBe(['ernie-image', 'ideogram-4', 'sensenova'].includes(base));
    if (latents) {
      expect(named(latents.vae)).toEqual(sourceOf(decode.id, 'vae') ?? { field: 'vae', nodeId: 'model_loader' });
      expect(named(latents.unet)).toEqual(sourceOf(denoise.id, 'unet'));
    }

    expect(conditioning === null).toBe(
      !['sd-1', 'sd-2', 'sdxl', 'flux', 'flux2', 'krea-2', 'z-image', 'anima'].includes(base)
    );
    if (conditioning) {
      expect(reaches(conditioning.positive.id, conditioning.positiveCollector.id)).toBe(true);
      expect(
        graph.edges.some(
          (edge) => edge.source.node_id === conditioning.positiveCollector.id && edge.destination.node_id === denoise.id
        )
      ).toBe(true);
      if (conditioning.negative) {
        expect(reaches(conditioning.negative.node.id, conditioning.negative.collector.id)).toBe(true);
        expect(sourceOf(denoise.id, 'negative_conditioning')?.nodeId).toBe(conditioning.negative.collector.id);
      }
    }

    expect(layoutPrompt === null).toBe(!['flux3', 'ideogram-4', 'moss-image'].includes(base));
    if (layoutPrompt) {
      expect(sourceOf(layoutPrompt.id, 'prompt')?.nodeId).toBe('positive_prompt');
    }
  });
});

describe('generate seeds', () => {
  it('keeps the entered seed in every mode but random', () => {
    expect(resolveGenerateSeed(createSettings(sdxlModel, { seed: 123, seedMode: 'fixed' }))).toBe(123);
    expect(resolveGenerateSeed(createSettings(sdxlModel, { seed: 123, seedMode: 'increment' }))).toBe(123);
    expect(resolveGenerateSeed(createSettings(sdxlModel, { seed: 123, seedMode: 'decrement' }))).toBe(123);
  });

  it('draws a fresh seed in random mode', () => {
    vi.spyOn(Math, 'random').mockReturnValue(0.5);

    const settings = createSettings(sdxlModel, { seed: 123, seedMode: 'random' });

    expect(resolveGenerateSeed(settings)).toBe(2147483647);
  });
});

describe('Krea-2, Ideogram 4 and Wan graphs', () => {
  const krea2Diffusers: MainModelConfig = {
    base: 'krea-2',
    format: 'diffusers',
    key: 'krea2-diffusers',
    name: 'Krea-2 Turbo',
    type: 'main',
    variant: 'krea2_turbo',
  };
  const ideogram4Model: MainModelConfig = {
    base: 'ideogram-4',
    format: 'diffusers',
    key: 'ideogram4',
    name: 'Ideogram 4',
    type: 'main',
  };
  const wanDiffusers: MainModelConfig = {
    base: 'wan',
    format: 'diffusers',
    key: 'wan-diffusers',
    name: 'Wan 2.2 TI2V 5B',
    type: 'main',
    variant: 'ti2v_5b',
  };
  it('decodes Krea-2 with the Qwen-Image VAE node it shares', () => {
    const graph = compile(krea2Diffusers);

    expect(graph.nodes.model_loader?.type).toBe('krea2_model_loader');
    expect(graph.nodes.canvas_output?.type).toBe('qwen_image_l2i');
    expect(graph.nodes.denoise_latents?.type).toBe('krea2_denoise');
  });

  it('chains rebalance then seed variance between the Krea-2 encoder and denoise', () => {
    const graph = compile(krea2Diffusers, {
      krea2RebalanceEnabled: true,
      krea2SeedVarianceEnabled: true,
      krea2SeedVarianceStrength: 0.2,
    });

    expect(getEdge(graph, 'krea2_rebalance', 'conditioning')?.source.node_id).toBe('pos_cond');
    expect(getEdge(graph, 'krea2_seed_variance', 'conditioning')?.source.node_id).toBe('krea2_rebalance');
    expect(getEdge(graph, 'pos_cond_collect', 'item')?.source.node_id).toBe('krea2_seed_variance');
    expect(getEdge(graph, 'denoise_latents', 'positive_conditioning')?.source.node_id).toBe('pos_cond_collect');
    expect(getEdge(graph, 'krea2_seed_variance', 'variance_seed')?.source.node_id).toBe('seed');
  });

  it('routes the Ideogram 4 prompt through the caption builder and omits negative conditioning', () => {
    const graph = compile(ideogram4Model);

    expect(getEdge(graph, 'caption_builder', 'prompt')?.source.node_id).toBe('positive_prompt');
    expect(getEdge(graph, 'pos_cond', 'prompt')?.source.node_id).toBe('caption_builder');
    const metadata = getNodeByType(graph, 'core_metadata')!;
    expect(getEdge(graph, metadata.id, 'ideogram4_caption')?.source).toEqual({
      field: 'value',
      node_id: 'caption_builder',
    });
    expect(getEdge(graph, metadata.id, 'positive_prompt')?.source.node_id).toBe('positive_prompt');
    expect(graph.nodes.neg_cond).toBeUndefined();
    expect(getEdge(graph, 'denoise_latents', 'negative_conditioning')).toBeUndefined();
  });

  it.each([
    ['V4_QUALITY_48', 48],
    ['V4_DEFAULT_20', 20],
    ['V4_TURBO_12', 12],
  ] as const)('records Ideogram 4 preset %s without sending unset overrides', (preset, steps) => {
    const graph = compile(ideogram4Model, { cfgScale: 0, ideogram4SamplerPreset: preset, steps: 99 });

    expect(graph.nodes.denoise_latents).toMatchObject({ sampler_preset: preset });
    expect(graph.nodes.denoise_latents).not.toHaveProperty('steps');
    expect(graph.nodes.denoise_latents).not.toHaveProperty('guidance_scale');
    expect(graph.nodes.denoise_latents).not.toHaveProperty('mu');
    expect(getNodeByType(graph, 'core_metadata')).toMatchObject({
      cfg_scale: 7,
      ideogram4_guidance_scale: null,
      ideogram4_sampler_preset: preset,
      ideogram4_steps: null,
      steps,
    });
  });

  it.each([null, 0])('records no Ideogram 4 mu for an unset or zero mu (%s)', (ideogram4Mu) => {
    // The backend reads 0 as the preset mu, so a recorded 0 would recall as an override that was never applied.
    const graph = compile(ideogram4Model, { ideogram4Mu });

    expect(getNodeByType(graph, 'core_metadata')).not.toHaveProperty('ideogram4_mu');
  });

  it('sends and records explicit Ideogram 4 overrides', () => {
    const graph = compile(ideogram4Model, {
      ideogram4GuidanceScale: 6,
      ideogram4Mu: 1.5,
      ideogram4SamplerPreset: 'V4_TURBO_12',
      ideogram4Steps: 18,
    });

    expect(graph.nodes.denoise_latents).toMatchObject({
      guidance_scale: 6,
      mu: 1.5,
      sampler_preset: 'V4_TURBO_12',
      steps: 18,
    });
    expect(getNodeByType(graph, 'core_metadata')).toMatchObject({
      cfg_scale: 6,
      ideogram4_guidance_scale: 6,
      ideogram4_mu: 1.5,
      ideogram4_steps: 18,
      steps: 18,
    });
  });

  it('emits a single-frame image output for Wan, not a video', () => {
    const graph = compile(wanDiffusers);

    expect(graph.nodes.model_loader?.type).toBe('wan_model_loader');
    expect(graph.nodes.canvas_output?.type).toBe('wan_l2i');
    expect(getNodeByType(graph, 'wan_l2v')).toBeUndefined();
  });

  it('passes the optional Wan low-noise expert to a single-file A14B model, and to no other', () => {
    const wanHigh: MainModelConfig = {
      base: 'wan',
      format: 'gguf_quantized',
      key: 'wan-high',
      name: 'Wan high noise',
      type: 'main',
      variant: 't2v_a14b',
    };
    const wanLow: MainModelConfig = { ...wanHigh, key: 'wan-low-gguf', name: 'Wan low noise' };
    // The loader takes the VAE of a component source only beside the same variant family.
    const source = {
      componentSourceModel: { ...wanDiffusers, key: 'wan-a14b-diffusers', variant: 't2v_a14b' } as const,
    };

    // Omit undefined optional fields instead of serializing null.
    expect(compile(wanHigh, source).nodes.model_loader?.transformer_low_noise_model).toBeUndefined();
    expect(compile(wanHigh, { ...source, wanLowNoiseModel: wanLow }).nodes.model_loader).toMatchObject({
      transformer_low_noise_model: wanLow,
    });
    // The loader ignores it for a Diffusers or TI2V-5B model, so a stale pick never reaches the graph.
    const wanLowNoise: MainModelConfig = {
      ...wanDiffusers,
      key: 'wan-low',
      name: 'Wan low noise',
      variant: 'i2v_a14b',
    };
    const stale = compile(wanDiffusers, { wanLowNoiseModel: wanLowNoise });

    expect(stale.nodes.model_loader?.transformer_low_noise_model).toBeUndefined();
    // A project saved before the picker listed single-file experts only can hold a Diffusers pipeline for an A14B
    // model: Generate names it instead of sending what the loader rejects.
    expect(() => compile(wanHigh, { ...source, wanLowNoiseModel: wanLowNoise })).toThrow(/low-noise expert/);
    expect(JSON.stringify(stale)).not.toContain('wan_transformer_low_noise');
  });

  it('routes Wan LoRAs through the transformer only, leaving the text encoder unpatched', () => {
    const a14bLora: LoraModelConfig = {
      base: 'wan',
      key: 'wan-lora',
      name: '5B LoRA',
      type: 'lora',
      variant: '5b',
    };
    const graph = compile(wanDiffusers, { loras: [{ isEnabled: true, model: a14bLora, weight: 1 }] });
    const loader = getNodeByType(graph, 'wan_lora_collection_loader');

    expect(loader).toBeDefined();
    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loader?.id);
    expect(getEdge(graph, 'pos_cond', 'wan_t5_encoder')?.source.node_id).toBe('model_loader');
  });

  it('chains wan_lora_loader nodes for targeted Wan A14B LoRAs and records target and low_noise_weight in metadata', () => {
    const wanA14b: MainModelConfig = {
      base: 'wan',
      format: 'diffusers',
      key: 'wan-a14b',
      name: 'Wan 2.2 A14B',
      type: 'main',
      variant: 't2v_a14b',
    };
    const highLora: LoraModelConfig = { base: 'wan', key: 'wan-high', name: 'High', type: 'lora', variant: 'a14b' };
    const dualLora: LoraModelConfig = { base: 'wan', key: 'wan-dual', name: 'Dual', type: 'lora', variant: 'a14b' };
    const graph = compile(wanA14b, {
      loras: [
        { isEnabled: true, model: highLora, target: 'high', weight: 0.9 },
        { isEnabled: true, lowNoiseWeight: 0.4, model: dualLora, target: 'both', weight: 0.8 },
      ],
    });

    expect(getNodeByType(graph, 'wan_lora_collection_loader')).toBeUndefined();
    const loaders = Object.values(graph.nodes).filter((node) => node.type === 'wan_lora_loader');
    expect(loaders).toHaveLength(3);
    expect(
      loaders.map((node) => ({ key: (node.lora as { key: string }).key, target: node.target, weight: node.weight }))
    ).toEqual([
      { key: 'wan-high', target: 'high', weight: 0.9 },
      { key: 'wan-dual', target: 'high', weight: 0.8 },
      { key: 'wan-dual', target: 'low', weight: 0.4 },
    ]);
    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loaders[2]?.id);
    expect(getNodeByType(graph, 'core_metadata')?.loras).toEqual([
      { model: expect.objectContaining({ key: 'wan-high' }), target: 'high', weight: 0.9 },
      { low_noise_weight: 0.4, model: expect.objectContaining({ key: 'wan-dual' }), target: 'both', weight: 0.8 },
    ]);

    const equalLowNoiseGraph = compile(wanA14b, {
      loras: [{ isEnabled: true, lowNoiseWeight: 0.8, model: dualLora, target: 'both', weight: 0.8 }],
    });
    const equalLoaders = Object.values(equalLowNoiseGraph.nodes).filter((node) => node.type === 'wan_lora_loader');
    expect(equalLoaders).toHaveLength(1);
    expect(equalLoaders[0]).toMatchObject({ target: 'both', weight: 0.8 });
    expect(getNodeByType(equalLowNoiseGraph, 'core_metadata')?.loras).toEqual([
      { model: expect.objectContaining({ key: 'wan-dual' }), target: 'both', weight: 0.8 },
    ]);
  });

  it('emits a single wan_lora_loader node and omits low_noise_weight on single-transformer TI2V-5B even with lowNoiseWeight set', () => {
    const dualLora5b: LoraModelConfig = {
      base: 'wan',
      key: 'wan-5b-dual',
      name: 'Dual 5B',
      type: 'lora',
      variant: '5b',
    };
    const graph = compile(wanDiffusers, {
      loras: [{ isEnabled: true, lowNoiseWeight: 0.4, model: dualLora5b, target: 'both', weight: 0.8 }],
    });
    const loaders = Object.values(graph.nodes).filter((node) => node.type === 'wan_lora_loader');

    expect(getNodeByType(graph, 'wan_lora_collection_loader')).toBeUndefined();
    expect(loaders).toHaveLength(1);
    expect(loaders[0]).toMatchObject({
      lora: expect.objectContaining({ key: 'wan-5b-dual' }),
      target: 'both',
      weight: 0.8,
    });
    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loaders[0]?.id);
    expect(getNodeByType(graph, 'core_metadata')?.loras).toEqual([
      { model: expect.objectContaining({ key: 'wan-5b-dual' }), target: 'both', weight: 0.8 },
    ]);
  });
});

describe('Qwen-Image-2.1 graphs', () => {
  const qwen21Diffusers: MainModelConfig = {
    base: 'qwen-image-2-1',
    format: 'diffusers',
    key: 'qwen21-diffusers',
    name: 'Qwen-Image-2.1',
    type: 'main',
    variant: 'qwen_image_21_base',
  };
  const qwen21Gguf: MainModelConfig = {
    base: 'qwen-image-2-1',
    format: 'gguf_quantized',
    key: 'qwen21-gguf',
    name: 'Qwen-Image-2.1 Q4_K_M',
    type: 'main',
    variant: 'qwen_image_21_base',
  };
  const qwen21Vae: VaeModelConfig = {
    base: 'qwen-image-2-1',
    key: 'qwen21-vae',
    name: 'Qwen-Image-2.1 VAE',
    type: 'vae',
  };
  const qwen3Vl8bEncoder: ComponentModelConfig = {
    base: 'any',
    key: 'qwen3-vl-8b',
    name: 'Qwen3-VL 8B',
    type: 'qwen3_vl_encoder',
    variant: 'qwen3_vl_8b',
  };

  it('runs the negative prompt only with CFG above 1, wired through its own encoder', () => {
    const withoutCfg = compile(qwen21Diffusers, { cfgScale: 1 });

    expect(withoutCfg.nodes.neg_cond).toBeUndefined();
    expect(getEdge(withoutCfg, 'denoise_latents', 'negative_conditioning')).toBeUndefined();

    const withCfg = compile(qwen21Diffusers, { cfgScale: 4 });

    expect(withCfg.nodes.neg_cond?.type).toBe('qwen_image_2_1_text_encoder');
    expect(getEdge(withCfg, 'denoise_latents', 'negative_conditioning')?.source.node_id).toBe('neg_cond');
    expect(getEdge(withCfg, 'neg_cond', 'prompt')?.source.node_id).toBe('negative_prompt');
    expect(getEdge(withCfg, 'neg_cond', 'qwen3_vl_encoder')?.source).toEqual({
      field: 'qwen3_vl_encoder',
      node_id: 'model_loader',
    });
    expect(withCfg.nodes.denoise_latents).toMatchObject({ cfg_scale: 4 });
  });

  describe('Vision Tower', () => {
    const ggufEncoder: ComponentModelConfig = { ...qwen3Vl8bEncoder, format: 'gguf_quantized' };
    const tower = (variant: string): ComponentModelConfig => ({
      base: 'any',
      format: 'gguf_quantized',
      key: `mmproj-${variant}`,
      name: 'mmproj',
      type: 'qwen3_vl_vision_tower',
      variant,
    });
    const referenceImages: GenerateReferenceImage[] = [
      {
        config: {
          image: { original: { image: { height: 512, image_name: 'a.png', width: 512 } } },
          type: 'qwen_image_2_1_reference_image',
        },
        id: 'a.png',
        isEnabled: true,
      },
    ];

    it('sends the tower with a GGUF 8B encoder, and the references ride on the unchanged encoder edge', () => {
      const graph = compile(qwen21Gguf, {
        qwen3VLEncoderModel: ggufEncoder,
        qwen3VLVisionTowerModel: tower('qwen3_vl_8b'),
        referenceImages,
        vae: qwen21Vae,
      });

      expect(graph.nodes.model_loader).toMatchObject({ qwen3_vl_vision_tower_model: { key: 'mmproj-qwen3_vl_8b' } });
      expect(getEdge(graph, 'pos_cond', 'reference_images')).toBeDefined();
      expect(getEdge(graph, 'pos_cond', 'qwen3_vl_encoder')?.source.node_id).toBe('model_loader');
      expect(getNodeByType(graph, 'core_metadata')).toMatchObject({
        qwen3_vl_vision_tower: { key: 'mmproj-qwen3_vl_8b' },
      });
    });
  });
});

describe('MiniMax-H3-Image graphs', () => {
  const diffusers: MainModelConfig = {
    base: 'minimax-h3-image',
    format: 'diffusers',
    key: 'h3-image-diffusers',
    name: 'MiniMax-H3-Image',
    submodels: { text_encoder: {} },
    type: 'main',
  };
  const diffusersWithoutEncoder: MainModelConfig = { ...diffusers, key: 'h3-image-no-encoder', submodels: {} };
  const singleFile: MainModelConfig = {
    ...diffusers,
    format: 'checkpoint',
    key: 'h3-image-int8',
    submodels: undefined,
  };
  const componentSource: MainModelConfig = { ...diffusersWithoutEncoder, key: 'h3-image-components' };
  const h3Encoder: ComponentModelConfig = {
    base: 'minimax-h3',
    key: 'h3-encoder',
    name: 'MiniMax H3 Text Encoder',
    type: 'qwen3_vl_encoder',
  };
  const ideogramEncoder: ComponentModelConfig = {
    base: 'any',
    key: 'qwen3-vl-8b',
    name: 'Qwen3-VL 8B',
    type: 'qwen3_vl_encoder',
    variant: 'qwen3_vl_8b',
  };
  const references = (count: number): GenerateReferenceImage[] =>
    Array.from({ length: count }, (_, index) => ({
      config: {
        image: { original: { image: { height: 512, image_name: `ref-${index}.png`, width: 512 } } },
        type: 'minimax_h3_image_reference_image',
      },
      id: `ref-${index}`,
      isEnabled: true,
    }));

  it('wires a positive-only, fixed-schedule txt2img graph at the requested size', () => {
    const graph = compile(diffusers);

    expect(graph.nodes.denoise_latents).toMatchObject({ height: 2048, type: 'minimax_h3_image_denoise', width: 2048 });
    for (const field of ['steps', 'cfg_scale', 'guidance_scale', 'scheduler', 'negative_conditioning']) {
      expect(graph.nodes.denoise_latents?.[field]).toBeUndefined();
    }
    expect(getEdge(graph, 'denoise_latents', 'seed')?.source.node_id).toBe('seed');
    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe('model_loader');
    expect(getEdge(graph, 'pos_cond', 'text_encoder')?.source).toEqual({
      field: 'text_encoder',
      node_id: 'model_loader',
    });
    expect(getEdge(graph, 'canvas_output', 'vae')?.source.node_id).toBe('model_loader');
    // Without references the VAE stays out of the denoise, which would otherwise load it for nothing.
    expect(getEdge(graph, 'denoise_latents', 'vae')).toBeUndefined();
    expect(graph.nodes.canvas_output?.type).toBe('minimax_h3_image_l2i');
    expect(getEdge(graph, 'canvas_output', 'metadata')?.source.node_id).toBe('denoise_latents');
    expect(graph.nodes.negative_prompt && getEdge(graph, 'negative_prompt', 'value')).toBeFalsy();
  });

  it('records six steps and the mode, and no scheduler or CFG left over from another model', () => {
    const metadata = getNodeByType(
      compile(diffusers, { cfgScale: 7, scheduler: 'dpmpp_2m', steps: 40 }),
      'core_metadata'
    );

    expect(metadata).toMatchObject({ generation_mode: 'minimax_h3_image_txt2img', steps: 6 });
    expect(metadata?.scheduler).toBeUndefined();
    expect(metadata?.cfg_scale).toBeUndefined();
  });

  it('denoises a request below the minimum area on a larger canvas and resizes it back', () => {
    const graph = compile(diffusers, { height: 1024, width: 768 });

    expect(graph.nodes.denoise_latents).toMatchObject({ height: 2368, width: 1760 });
    expect(graph.nodes.minimax_h3_image_l2i).toMatchObject({ is_intermediate: true, type: 'minimax_h3_image_l2i' });
    expect(graph.nodes.canvas_output).toMatchObject({
      height: 1024,
      is_intermediate: false,
      resample_mode: 'lanczos',
      type: 'img_resize',
      width: 768,
    });
    expect(getEdge(graph, 'canvas_output', 'image')?.source.node_id).toBe('minimax_h3_image_l2i');
    expect(getEdge(graph, 'canvas_output', 'metadata')?.source.node_id).toBe('denoise_latents');
    expect(getNodeByType(graph, 'core_metadata')).toMatchObject({ height: 1024, width: 768 });
  });

  it('keeps a large request as asked, up to the model maximum', () => {
    const graph = compile(diffusers, { height: 6272, width: 3072 });

    expect(graph.nodes.denoise_latents).toMatchObject({ height: 6272, width: 3072 });
    expect(graph.nodes.canvas_output?.type).toBe('minimax_h3_image_l2i');
  });

  it.each([1, 16])(
    'sends %i reference images to the encoder and wires the VAE the denoise encodes them with',
    (count) => {
      const graph = compile(diffusers, { referenceImages: references(count) });

      expect(graph.nodes.pos_cond?.reference_images).toEqual(
        Array.from({ length: count }, (_, index) => ({ image_name: `ref-${index}.png` }))
      );
      expect(getEdge(graph, 'denoise_latents', 'vae')?.source).toEqual({ field: 'vae', node_id: 'model_loader' });
      expect(getNodeByType(graph, 'core_metadata')?.ref_images).toHaveLength(count);
    }
  );

  it('leaves disabled references out', () => {
    const [kept, off] = references(2);
    const graph = compile(diffusers, { referenceImages: [kept!, { ...off!, isEnabled: false }] });

    expect(graph.nodes.pos_cond?.reference_images).toEqual([{ image_name: 'ref-0.png' }]);
  });

  describe('encoder and component source', () => {
    it('asks the loader for nothing when the folder bundles its encoder', () => {
      expect(compile(diffusers).nodes.model_loader).toMatchObject({ model: { key: 'h3-image-diffusers' } });
      expect(compile(diffusers).nodes.model_loader?.qwen3_vl_encoder_model).toBeUndefined();
      expect(compile(diffusers).nodes.model_loader?.component_source).toBeUndefined();
    });

    it('sends the explicit MiniMax H3 encoder and the source of a single-file model', () => {
      const graph = compile(singleFile, { componentSourceModel: componentSource, qwen3VLEncoderModel: h3Encoder });

      expect(graph.nodes.model_loader).toMatchObject({
        component_source: { key: 'h3-image-components' },
        qwen3_vl_encoder_model: { key: 'h3-encoder' },
        type: 'minimax_h3_image_model_loader',
      });
      expect(getNodeByType(graph, 'core_metadata')).toMatchObject({
        minimax_h3_image_component_source: { key: 'h3-image-components' },
        qwen3_vl_encoder: { key: 'h3-encoder' },
      });
    });

    it('takes the encoder from a source that bundles one', () => {
      const bundling = { ...componentSource, submodels: { text_encoder: {} } };
      const graph = compile(singleFile, { componentSourceModel: bundling });

      expect(graph.nodes.model_loader?.qwen3_vl_encoder_model).toBeUndefined();
      expect(graph.nodes.model_loader).toMatchObject({ component_source: { key: 'h3-image-components' } });
    });

    it('never sends the model as its own source, or an encoder of another family', () => {
      const graph = compile(diffusers, { componentSourceModel: diffusers, qwen3VLEncoderModel: ideogramEncoder });

      expect(graph.nodes.model_loader?.component_source).toBeUndefined();
      expect(graph.nodes.model_loader?.qwen3_vl_encoder_model).toBeUndefined();
    });

    it('refuses a model with no encoder anywhere, and a single-file model with no source', () => {
      expect(() => compile(diffusersWithoutEncoder)).toThrow(/Qwen3-VL Encoder/);
      expect(() => compile(singleFile, { qwen3VLEncoderModel: h3Encoder })).toThrow(/component source/);
    });
  });

  it('loads LoRAs onto the transformer', () => {
    const lora: LoraModelConfig = { base: 'minimax-h3-image', key: 'h3-lora', name: 'H3 LoRA', type: 'lora' };
    const graph = compile(diffusers, { loras: [{ isEnabled: true, model: lora, weight: 0.5 }] });
    const loader = getNodeByType(graph, 'minimax_h3_image_lora_collection_loader');

    expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loader?.id);
    expect(getEdge(graph, loader!.id, 'transformer')?.source.node_id).toBe('model_loader');
  });
});

describe('FLUX.3 graphs', () => {
  const kleinModel: MainModelConfig = {
    base: 'flux3',
    format: 'diffusers',
    key: 'flux3-klein',
    name: 'FLUX.3 Klein',
    type: 'main',
    variant: 'flux3_klein',
  };
  const reference = (id: string, isEnabled = true): GenerateReferenceImage => ({
    config: {
      image: { original: { image: { height: 512, image_name: `${id}.png`, width: 512 } } },
      type: 'flux2_reference_image',
    },
    id,
    isEnabled,
  });

  const denoiserReferenceOrder = (graph: ReturnType<typeof compile>): string[] => {
    const names: string[] = [];
    let collect = getEdge(graph, 'denoise_latents', 'kontext_conditioning')?.source.node_id;
    while (collect) {
      const kontextId = getEdge(graph, collect, 'item')?.source.node_id;
      const kontext = kontextId ? graph.nodes[kontextId] : undefined;
      names.unshift((kontext as { image?: { image_name: string } } | undefined)?.image?.image_name ?? '?');
      collect = getEdge(graph, collect, 'collection')?.source.node_id;
    }
    return names;
  };

  it('hands the denoiser the references in the order their prompt tags number them', () => {
    const referenceImages = [reference('a'), reference('off', false), reference('b')];

    const graph = compile(kleinModel, { referenceImages });

    expect(denoiserReferenceOrder(graph)).toEqual(['a.png', 'b.png']);
    expect([...getReferenceImagePromptTags('flux3', referenceImages)]).toEqual([
      ['a', '<ref_image_0>'],
      ['b', '<ref_image_1>'],
    ]);
  });

  it('sends the prompt through the layout node, whose boxes become edit targets once references are wired', () => {
    const plain = compile(kleinModel);
    const withReference = compile(kleinModel, { referenceImages: [reference('a')] });
    const withDisabledReference = compile(kleinModel, { referenceImages: [reference('off', false)] });

    expect(getEdge(plain, 'layout_prompt', 'prompt')?.source.node_id).toBe('positive_prompt');
    expect(getEdge(plain, 'pos_cond', 'prompt')?.source).toEqual({ field: 'value', node_id: 'layout_prompt' });
    expect(plain.nodes.layout_prompt).toMatchObject({ type: 'flux3_layout_prompt' });
    expect(plain.nodes.layout_prompt).not.toHaveProperty('regions');
    expect(getEdge(plain, getNodeByType(plain, 'core_metadata')!.id, 'flux3_caption')).toBeUndefined();
    expect(plain.nodes.layout_prompt).not.toHaveProperty('edit_targets');
    expect(withReference.nodes.layout_prompt?.edit_targets).toBe(true);
    expect(getEdge(withDisabledReference, 'denoise_latents', 'kontext_conditioning')).toBeUndefined();
    expect(withDisabledReference.nodes.layout_prompt).not.toHaveProperty('edit_targets');
  });

  describe('with the prompt upsampler on', () => {
    const upsampler = {
      base: 'any',
      key: 'pup',
      name: 'FLUX.3 Prompt Upsampler',
      supports_images: true,
      type: 'text_llm',
    };
    const upsample = (model: MainModelConfig, overrides: Partial<GenerateSettings> = {}) =>
      compile(model, { flux3PromptUpsamplerEnabled: true, flux3PromptUpsamplerModel: upsampler, ...overrides });

    it('replaces the layout node and sends the typed prompt through the upsampler to the encoder', () => {
      const graph = upsample(kleinModel);
      const metadata = getNodeByType(graph, 'core_metadata')!;

      expect(graph.nodes.layout_prompt).toBeUndefined();
      expect(graph.nodes.prompt_upsampler).toMatchObject({
        type: 'flux3_prompt_upsampler',
        upsampler_model: { key: 'pup', name: 'FLUX.3 Prompt Upsampler', type: 'text_llm' },
      });
      expect(graph.nodes.prompt_upsampler).not.toHaveProperty('edit_targets');
      expect(graph.nodes.prompt_upsampler).not.toHaveProperty('max_new_tokens');
      expect(getEdge(graph, 'prompt_upsampler', 'prompt')?.source).toEqual({
        field: 'value',
        node_id: 'positive_prompt',
      });
      expect(getEdge(graph, 'pos_cond', 'prompt')?.source).toEqual({ field: 'value', node_id: 'prompt_upsampler' });
      expect(getEdge(graph, metadata.id, 'flux3_caption')?.source).toEqual({
        field: 'value',
        node_id: 'prompt_upsampler',
      });
      expect(getEdge(graph, metadata.id, 'positive_prompt')?.source.node_id).toBe('positive_prompt');
      expect(metadata.flux3_prompt_upsampler).toMatchObject({ key: 'pup' });
      expect(getEdge(graph, 'prompt_upsampler', 'reference_images')).toBeUndefined();
    });
  });
});

describe('ERNIE-Image graphs', () => {
  const ernieModel: MainModelConfig = {
    base: 'ernie-image',
    format: 'diffusers',
    key: 'ernie-image',
    name: 'ERNIE-Image',
    type: 'main',
  };

  it('encodes the negative prompt only while CFG is on', () => {
    const withCfg = compile(ernieModel, { cfgScale: 4 });

    expect(withCfg.nodes.neg_cond?.type).toBe('ernie_image_text_encoder');
    expect(getEdge(withCfg, 'neg_cond', 'text_encoder')?.source.node_id).toBe('model_loader');
    expect(getEdge(withCfg, 'neg_cond', 'prompt')?.source.node_id).toBe('negative_prompt');
    expect(getEdge(withCfg, 'denoise_latents', 'negative_conditioning')?.source.node_id).toBe('neg_cond');
    expect(withCfg.nodes.denoise_latents?.guidance_scale).toBe(4);

    const withoutCfg = compile(ernieModel, { cfgScale: 1 });

    expect(withoutCfg.nodes.neg_cond).toBeUndefined();
    expect(getEdge(withoutCfg, 'denoise_latents', 'negative_conditioning')).toBeUndefined();
    expect(withoutCfg.nodes.denoise_latents?.guidance_scale).toBe(1);
  });
});

describe('ERNIE-Image loader components', () => {
  const ernie = (format: string): MainModelConfig =>
    ({ base: 'ernie-image', format, key: `ernie-${format}`, name: 'ERNIE-Image', type: 'main' }) as MainModelConfig;
  const picks = {
    mistralEncoderModel: {
      base: 'any',
      key: 'ministral',
      name: 'Ministral 3B',
      type: 'mistral_encoder',
      variant: 'ministral3_3b',
    },
    vae: { base: 'flux2', key: 'flux2-vae', name: 'FLUX.2 VAE', type: 'vae' },
  } as unknown as Partial<GenerateSettings>;
  const coreMetadata = (graph: ReturnType<typeof compile>) => getNodeByType(graph, 'core_metadata');

  // `ErnieImageModelLoaderInvocation` takes both from the pipeline of a Diffusers main and ignores the fields, so the
  // graph and the image record must not name models that did not run.
  it('sends and records no standalone encoder or VAE for a Diffusers main', () => {
    const graph = compile(ernie('diffusers'), picks);

    expect(graph.nodes.model_loader?.text_encoder_model).toBeUndefined();
    expect(graph.nodes.model_loader?.vae_model).toBeUndefined();
    expect(coreMetadata(graph)).not.toHaveProperty('mistral_encoder');
    expect(coreMetadata(graph)).not.toHaveProperty('vae');
  });

  it('sends and records the standalone encoder and VAE a single-file main loads', () => {
    const graph = compile(ernie('checkpoint'), picks);

    expect(graph.nodes.model_loader).toMatchObject({
      text_encoder_model: picks.mistralEncoderModel,
      vae_model: picks.vae,
    });
    expect(coreMetadata(graph)).toMatchObject({ mistral_encoder: { key: 'ministral' }, vae: { key: 'flux2-vae' } });
  });
});

describe('SenseNova graphs', () => {
  it('records the timestep shift without unsupported sampling parameters', () => {
    const model: MainModelConfig = {
      base: 'sensenova',
      format: 'diffusers',
      key: 'sensenova',
      name: 'SenseNova',
      type: 'main',
    };
    const graph = compile(model, { clipSkip: 2, negativePrompt: 'unused negative prompt' });
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(graph.nodes.negative_prompt).toMatchObject({ type: 'string' });
    expect(
      graph.edges.some(
        (edge) => edge.source.node_id === 'negative_prompt' || edge.destination.node_id === 'negative_prompt'
      )
    ).toBe(false);
    const record = JSON.parse(JSON.stringify(metadata));

    expect(record).toMatchObject({
      generation_mode: 'sensenova_txt2img',
      sensenova_timestep_shift: 3,
    });

    const tunedGraph = compile(model, { sensenovaTimestepShift: 4.5 });

    expect(getNodeByType(tunedGraph, 'sensenova_denoise')).toMatchObject({
      timestep_shift: 4.5,
    });
    expect(getNodeByType(tunedGraph, 'core_metadata')).toMatchObject({
      sensenova_timestep_shift: 4.5,
    });
    expect(record).not.toHaveProperty('clip_skip');
    expect(record).not.toHaveProperty('negative_prompt');
    expect(record).not.toHaveProperty('rand_device');
    expect(record).not.toHaveProperty('scheduler');
    expect(record).not.toHaveProperty('cfg_rescale_multiplier');
    expect(record).not.toHaveProperty('seamless_x');
    expect(record).not.toHaveProperty('seamless_y');
  });
});

describe('MOSS-Image graphs', () => {
  const mossDiffusers: MainModelConfig = {
    base: 'moss-image',
    format: 'diffusers',
    key: 'moss-diffusers',
    name: 'MOSS-Image Base',
    type: 'main',
  };
  it('builds a Diffusers pipeline graph that conditions without a collector and decodes as FLUX.2', () => {
    const graph = compile(mossDiffusers);

    expect(graph.nodes.model_loader).toMatchObject({ type: 'moss_image_model_loader' });
    expect(graph.nodes.model_loader?.qwen3_5_encoder_model).toBeUndefined();
    expect(graph.nodes.model_loader?.vae_model).toBeUndefined();
    expect(graph.nodes.denoise_latents).toMatchObject({
      cfg_scale: 3,
      height: 1024,
      steps: 50,
      type: 'moss_image_denoise',
      width: 1024,
    });
    expect(getNodeByType(graph, 'collect')).toBeUndefined();
    expect(getEdge(graph, 'denoise_latents', 'positive_conditioning')?.source).toEqual({
      field: 'conditioning',
      node_id: 'pos_cond',
    });
    expect(getEdge(graph, 'pos_cond', 'qwen3_5_encoder')?.source).toEqual({
      field: 'qwen3_5_encoder',
      node_id: 'model_loader',
    });
    expect(graph.nodes.canvas_output?.type).toBe('flux2_vae_decode');
    expect(getEdge(graph, 'canvas_output', 'vae')?.source).toEqual({ field: 'vae', node_id: 'model_loader' });
    expect(getEdge(graph, 'denoise_latents', 'vae')?.source).toEqual({ field: 'vae', node_id: 'model_loader' });
    expect(getNodeByType(graph, 'core_metadata')?.generation_mode).toBe('moss_image_txt2img');
  });
});

describe('PiD decode', () => {
  const pidDecoder = (base: string): ComponentModelConfig => ({
    base,
    key: `pid-${base}`,
    name: `PiD ${base}`,
    type: 'pid_decoder',
  });
  const gemma2: ComponentModelConfig = { base: 'any', key: 'gemma2', name: 'Gemma 2 2B', type: 'gemma2_encoder' };

  const pidSettings = (base: string, overrides: Partial<GenerateSettings> = {}): Partial<GenerateSettings> => ({
    gemma2EncoderModel: gemma2,
    pidDecoderModel: pidDecoder(base),
    pidMode: 'fit',
    ...overrides,
  });

  it('replaces the VAE decode with a PiD decode and downscales in fit mode', () => {
    const graph = compile(fluxModel, {
      clipEmbedModel: clipEmbed,
      t5EncoderModel: t5Encoder,
      vae: fluxVae,
      ...pidSettings('flux'),
      height: 1024,
      width: 1024,
    });

    expect(getNodeByType(graph, 'flux_vae_decode')).toBeUndefined();
    const decode = getNodeByType(graph, 'flux_pid_decode');
    expect(decode).toBeDefined();
    const output = graph.nodes.canvas_output;
    expect(output?.type).toBe('img_resize');
    expect(output).toMatchObject({ height: 1024, width: 1024 });
    expect(getEdge(graph, 'canvas_output', 'image')?.source.node_id).toBe(decode?.id);
  });

  it('generates at a quarter size in native mode and makes the decode the output', () => {
    const graph = compile(fluxModel, {
      clipEmbedModel: clipEmbed,
      t5EncoderModel: t5Encoder,
      vae: fluxVae,
      ...pidSettings('flux', { pidMode: 'native' }),
      height: 2048,
      width: 2048,
    });

    expect(graph.nodes.denoise_latents).toMatchObject({ height: 512, width: 512 });
    expect(graph.nodes.canvas_output?.type).toBe('flux_pid_decode');
    expect(getNodeByType(graph, 'img_resize')).toBeUndefined();
  });

  it('records the PiD settings in metadata', () => {
    const graph = compile(fluxModel, {
      clipEmbedModel: clipEmbed,
      t5EncoderModel: t5Encoder,
      vae: fluxVae,
      ...pidSettings('flux'),
    });
    const metadata = getNodeByType(graph, 'core_metadata');

    expect(metadata).toMatchObject({ pid_mode: 'fit', pid_steps: 4 });
  });

  it('refuses to compile PiD on an unsupported base rather than silently ignoring it', () => {
    expect(() => compile(cogView4Model, { pidMode: 'fit' })).toThrow(/does not support PiD/);
  });
});

describe('SDXL Refiner', () => {
  const refinerModel: MainModelConfig = {
    base: 'sdxl-refiner',
    hash: 'blake3:refiner',
    key: 'sdxl-refiner-model',
    name: 'SDXL Refiner',
    type: 'main',
  };
  const refinerSettings: Partial<GenerateSettings> = {
    refinerCfgScale: 5,
    refinerModel,
    refinerNegativeAestheticScore: 2,
    refinerPositiveAestheticScore: 7,
    refinerScheduler: 'dpmpp_2m',
    refinerStart: 0.7,
    refinerSteps: 12,
  };

  it('hands the base latents to a refiner stage that feeds the decode', () => {
    const graph = compile(sdxlModel, refinerSettings);
    const refinerDenoise = graph.nodes.refiner_denoise_latents;

    expect(graph.nodes.denoise_latents).toMatchObject({ denoising_end: 0.7, denoising_start: 0 });
    expect(graph.nodes.refiner_model_loader).toMatchObject({
      model: { base: 'sdxl-refiner', hash: 'blake3:refiner', key: 'sdxl-refiner-model', type: 'main' },
      type: 'sdxl_refiner_model_loader',
    });
    expect(refinerDenoise).toMatchObject({
      cfg_scale: 5,
      denoising_end: 1,
      denoising_start: 0.7,
      scheduler: 'dpmpp_2m',
      steps: 12,
      type: 'denoise_latents',
    });
    expect(graph.nodes.refiner_pos_cond).toMatchObject({ aesthetic_score: 7, type: 'sdxl_refiner_compel_prompt' });
    expect(graph.nodes.refiner_neg_cond).toMatchObject({ aesthetic_score: 2, type: 'sdxl_refiner_compel_prompt' });

    expect(getEdge(graph, 'refiner_denoise_latents', 'unet')?.source).toEqual({
      field: 'unet',
      node_id: 'refiner_model_loader',
    });
    expect(getEdge(graph, 'refiner_pos_cond', 'clip2')?.source.node_id).toBe('refiner_model_loader');
    expect(getEdge(graph, 'refiner_neg_cond', 'clip2')?.source.node_id).toBe('refiner_model_loader');
    expect(getEdge(graph, 'refiner_pos_cond', 'style')?.source.node_id).toBe('positive_prompt');
    expect(getEdge(graph, 'refiner_neg_cond', 'style')?.source.node_id).toBe('negative_prompt');
    expect(getEdge(graph, 'refiner_denoise_latents', 'positive_conditioning')?.source.node_id).toBe('refiner_pos_cond');
    expect(getEdge(graph, 'refiner_denoise_latents', 'negative_conditioning')?.source.node_id).toBe('refiner_neg_cond');
    expect(getEdge(graph, 'refiner_denoise_latents', 'latents')?.source.node_id).toBe('denoise_latents');
    expect(getEdge(graph, 'canvas_output', 'latents')?.source.node_id).toBe('refiner_denoise_latents');
    expect(getEdge(graph, 'canvas_output', 'vae')?.source.node_id).toBe('model_loader');
  });

  it('records the refiner and its tuning in metadata', () => {
    const graph = compile(sdxlModel, refinerSettings);

    expect(getNodeByType(graph, 'core_metadata')).toMatchObject({
      refiner_cfg_scale: 5,
      refiner_model: { base: 'sdxl-refiner', hash: 'blake3:refiner', key: 'sdxl-refiner-model', type: 'main' },
      refiner_negative_aesthetic_score: 2,
      refiner_positive_aesthetic_score: 7,
      refiner_scheduler: 'dpmpp_2m',
      refiner_start: 0.7,
      refiner_steps: 12,
    });
  });
});

describe('model-family tuning', () => {
  const fluxComponents: Partial<GenerateSettings> = {
    clipEmbedModel: clipEmbed,
    t5EncoderModel: t5Encoder,
    vae: fluxVae,
  };
  const krea2Model: MainModelConfig = {
    base: 'krea-2',
    format: 'diffusers',
    key: 'krea2-tuning',
    name: 'Krea-2 Turbo',
    type: 'main',
    variant: 'krea2_turbo',
  };
  const styleReference = (styleStrength: number, isEnabled = true, id = 'style-ref') => ({
    config: { image: refImage, styleStrength, type: 'krea2_reference_image' as const },
    id,
    isEnabled,
  });

  it('sends only the DyPE preset for the derived presets, and scale and exponent under manual', () => {
    const auto = compile(fluxModel, { ...fluxComponents, fluxDypePreset: 'auto', fluxDypeScale: 3 });
    const manual = compile(fluxModel, {
      ...fluxComponents,
      fluxDypeExponent: 0.5,
      fluxDypePreset: 'manual',
      fluxDypeScale: 3,
    });

    expect(auto.nodes.denoise_latents).toMatchObject({ dype_preset: 'auto' });
    expect(auto.nodes.denoise_latents).not.toHaveProperty('dype_scale');
    expect(manual.nodes.denoise_latents).toMatchObject({ dype_exponent: 0.5, dype_preset: 'manual', dype_scale: 3 });
    expect(getNodeByType(manual, 'core_metadata')).toMatchObject({
      dype_exponent: 0.5,
      dype_preset: 'manual',
      dype_scale: 3,
    });
  });

  it('inserts the Z-Image seed variance enhancer between the encoder and the collector, fed by the seed', () => {
    const graph = compile(zImageModel, {
      zImageSeedVarianceEnabled: true,
      zImageSeedVarianceRandomizePercent: 25,
      zImageSeedVarianceStrength: 0.3,
    });
    const enhancer = getNodeByType(graph, 'z_image_seed_variance_enhancer');

    expect(enhancer).toMatchObject({ randomize_percent: 25, strength: 0.3 });
    expect(getEdge(graph, enhancer!.id, 'conditioning')?.source.node_id).toBe('pos_cond');
    expect(getEdge(graph, enhancer!.id, 'seed')?.source.node_id).toBe('seed');
    expect(getEdge(graph, 'pos_cond_collect', 'item')?.source.node_id).toBe(enhancer!.id);
    expect(getNodeByType(graph, 'core_metadata')).toMatchObject({
      z_image_seed_variance_enabled: true,
      z_image_seed_variance_randomize_percent: 25,
      z_image_seed_variance_strength: 0.3,
    });
  });

  describe('Qwen-Image LoRAs', () => {
    const qwenLora: LoraModelConfig = { base: 'qwen-image', key: 'qwen-lora', name: 'A LoRA', type: 'lora' };
    const loras = [{ isEnabled: true, model: qwenLora, weight: 0.7 }];

    it('routes the Qwen2.5-VL encoder to both prompts through the LoRA collection loader', () => {
      const graph = compile(qwenImageModel, { cfgScale: 4, loras });
      const loader = getNodeByType(graph, 'qwen_image_lora_collection_loader');

      expect(loader).toBeDefined();
      expect(getEdge(graph, loader?.id ?? '', 'qwen_vl_encoder')?.source.node_id).toBe('model_loader');
      expect(getEdge(graph, 'pos_cond', 'qwen_vl_encoder')?.source.node_id).toBe(loader?.id);
      expect(getEdge(graph, 'neg_cond', 'qwen_vl_encoder')?.source.node_id).toBe(loader?.id);
      expect(getEdge(graph, 'denoise_latents', 'transformer')?.source.node_id).toBe(loader?.id);
    });
  });

  it('encodes the enabled Krea-2 style reference at the denoise size and feeds it to the denoise node', () => {
    const graph = compile(krea2Model, {
      height: 768,
      referenceImages: [styleReference(1.5, false, 'disabled'), styleReference(0.8, true, 'used')],
      width: 1280,
    });
    const styleNodes = Object.values(graph.nodes).filter((node) => node.type === 'krea2_style_reference');

    expect(styleNodes).toHaveLength(1);
    expect(styleNodes[0]).toMatchObject({
      height: 768,
      image: { image_name: 'reference.png' },
      style_strength: 0.8,
      width: 1280,
    });
    expect(getEdge(graph, styleNodes[0]!.id, 'vae')?.source.node_id).toBe('model_loader');
    expect(getEdge(graph, 'denoise_latents', 'style_reference')?.source.node_id).toBe(styleNodes[0]!.id);
    expect(getNodeByType(graph, 'core_metadata')?.krea2_style_strength).toBe(0.8);
    expect((getNodeByType(graph, 'core_metadata')!.ref_images as { id: string }[]).map((entry) => entry.id)).toEqual([
      'used',
    ]);
  });
  const editReference = (imageName: string, isEnabled = true) => ({
    config: {
      image: { original: { image: { height: 640, image_name: imageName, width: 480 } } },
      type: 'krea2_edit_reference_image' as const,
    },
    id: imageName,
    isEnabled,
  });

  const getReferenceLatentEncoders = (graph: ReturnType<typeof compile>) => {
    const encoders: Array<ReturnType<typeof compile>['nodes'][string] | undefined> = [];
    let collectId = getEdge(graph, 'denoise_latents', 'reference_latents')?.source.node_id;

    while (collectId) {
      const encoderId = getEdge(graph, collectId, 'item')?.source.node_id;

      encoders.unshift(encoderId ? graph.nodes[encoderId] : undefined);
      collectId = getEdge(graph, collectId, 'collection')?.source.node_id;
    }

    return encoders;
  };

  it('reads the enabled Krea-2 edit references, in list order, into the prompt and the denoise', () => {
    const cropped = {
      config: {
        image: {
          crop: {
            box: { height: 256, width: 256, x: 0, y: 0 },
            image: { height: 256, image_name: 'pose-crop.png', width: 256 },
            ratio: 1,
          },
          original: { image: { height: 1024, image_name: 'pose.png', width: 1024 } },
        },
        type: 'krea2_edit_reference_image' as const,
      },
      id: 'pose',
      isEnabled: true,
    };
    const graph = compile(krea2Model, {
      referenceImages: [
        editReference('depth.png'),
        editReference('off.png', false),
        cropped,
        editReference('room.png'),
      ],
    });
    const expectedImages = [{ image_name: 'depth.png' }, { image_name: 'pose-crop.png' }, { image_name: 'room.png' }];
    const encoders = getReferenceLatentEncoders(graph);

    expect(graph.nodes.pos_cond?.reference_images).toEqual(expectedImages);
    expect(graph.nodes.neg_cond).toBeUndefined();
    expect(encoders.map((encoder) => encoder?.image)).toEqual(expectedImages);
    for (const encoder of encoders) {
      expect(encoder).toMatchObject({ reference: true, type: 'qwen_image_i2l' });
      expect(encoder).not.toHaveProperty('width');
      expect(encoder).not.toHaveProperty('height');
      expect(getEdge(graph, encoder!.id, 'vae')?.source).toEqual({ field: 'vae', node_id: 'model_loader' });
    }
    expect(graph.nodes.denoise_latents).not.toHaveProperty('reference_kv_cache');
    expect(getNodeByType(graph, 'krea2_style_reference')).toBeUndefined();

    const metadata = getNodeByType(graph, 'core_metadata')!;

    expect(metadata).not.toHaveProperty('krea2_reference_kv_cache');
    expect((metadata.ref_images as { id: string }[]).map((entry) => entry.id)).toEqual([
      'depth.png',
      'pose',
      'room.png',
    ]);
  });
});

describe('output filters', () => {
  it.each(generateGraphCases)('$label chains the checker and watermark after its decode', ({ base, shape }) => {
    const { model, settings } = satisfiedSettingsFor(base, shape);
    const plain = compileGenerateGraph(settings, model, 'gallery', {
      useCpuNoise: true,
      useNsfwChecker: false,
      useWatermark: false,
    }).backendGraph;
    const graph = compileGenerateGraph(settings, model, 'canvas', {
      useCpuNoise: true,
      useNsfwChecker: true,
      useWatermark: true,
    }).backendGraph;

    expect(Object.values(plain.nodes).some((node) => node.type === 'img_nsfw' || node.type === 'img_watermark')).toBe(
      false
    );
    expect(graph.nodes.canvas_unfiltered_output?.type).toBe(plain.nodes.canvas_output?.type);
    expect(graph.nodes.canvas_unfiltered_output?.is_intermediate).toBe(true);
    expect(graph.nodes.canvas_img_nsfw).toMatchObject({ is_intermediate: true, type: 'img_nsfw', use_cache: false });
    expect(graph.nodes.canvas_output).toMatchObject({ is_intermediate: true, type: 'img_watermark', use_cache: false });
    expect(getEdge(graph, 'canvas_img_nsfw', 'image')?.source).toEqual({
      field: 'image',
      node_id: 'canvas_unfiltered_output',
    });
    expect(getEdge(graph, 'canvas_output', 'image')?.source).toEqual({ field: 'image', node_id: 'canvas_img_nsfw' });
    const metadataSource =
      base === 'qwen-image-2-1' || base === 'minimax-h3-image'
        ? 'denoise_latents'
        : (getNodeByType(graph, 'core_metadata')?.id ?? '');
    expect(getEdge(graph, 'canvas_output', 'metadata')?.source).toEqual({ field: 'metadata', node_id: metadataSource });
    expect(getEdge(graph, 'canvas_unfiltered_output', 'metadata')).toBeUndefined();
  });

  it('does not filter an external provider, which returns finished images', () => {
    const graph = compileGenerateGraph(createSettings(externalModel), externalModel, 'gallery', {
      useCpuNoise: true,
      useNsfwChecker: true,
      useWatermark: true,
    }).backendGraph;

    expect(getNodeByType(graph, 'img_nsfw')).toBeUndefined();
    expect(getNodeByType(graph, 'img_watermark')).toBeUndefined();
  });
});
