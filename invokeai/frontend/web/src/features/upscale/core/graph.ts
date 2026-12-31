import type {
  BackendGraphContract,
  BackendInvocationContract,
  GenerationProjectSettings,
  ImageWithDims,
  MainModelConfig,
  ResultDestination,
} from '@features/generation/contracts';
import type { FamilyPipelineSettings } from '@features/generation/graph';
import type { StepClipping } from '@features/generation/settings';

import {
  addEdge,
  addNode,
  buildImageToImagePipeline,
  getLoadedLoras,
  getRecordedComponents,
  getRecordedVaePrecision,
  RECORDED_COMPONENT_KEYS,
  toGraphContract,
  toMetadataReferenceImage,
  toModelIdentifier,
} from '@features/generation/graph';
import { getDenoisingStartClipping } from '@features/generation/settings';

import type { UpscaleTileControlNet } from './settings';
import type { CompiledUpscaleGraph, SpandrelModelConfig, SrModelConfig, UpscaleWidgetValues } from './types';

import {
  activeUpscaleComponents,
  coerceUpscaleScheduler,
  effectiveUpscaleCfgRescale,
  getSpandrelNativeScale,
  getUpscaleValidationReasons,
  srModelNeedsVae,
  upscaleArchitectureFor,
  upscaleDenoiseDimension,
  upscaleDenoiseGrid,
  upscaleNegativePromptUsage,
  upscaleShowsCfgRescale,
  wiresUpscaleNegativePrompt,
} from './settings';

/** The legacy formula: creativity -10..10 to a value-clipped start of 0.998..0. */
export const getUpscaleDenoisingStart = (creativity: number): number => ((creativity * -1 + 10) * 4.99) / 100;

/**
 * Creativity is defined by FLUX's value clipping; index-clipping nodes would enter far noisier at the same start.
 * Floor nodes aim mid-step so float error cannot drop a step; rounding nodes take the step itself.
 * Obsolete once those nodes clip by value; `test_upscale_index_clipped_starts.py` fails when they do.
 */
export const getIndexClippedDenoisingStart = (
  valueStart: number,
  sigmas: readonly number[],
  rounding: StepClipping['rounding']
): number => {
  const target = 1 - valueStart;
  let entryIndex = 0;
  let entryDistance = Number.POSITIVE_INFINITY;

  for (const [index, sigma] of sigmas.entries()) {
    const distance = Math.abs(sigma - target);

    if (distance < entryDistance) {
      entryIndex = index;
      entryDistance = distance;
    }
  }

  if (entryIndex === 0) {
    return 0;
  }

  return rounding === 'floor' ? (entryIndex + 0.5) / sigmas.length : entryIndex / sigmas.length;
};

export const getUpscaleControlNetValues = (structure: number) => {
  const splitPoint = (structure + 10) * 0.025 + 0.3;

  return {
    first: {
      beginStepPercent: 0,
      controlWeight: (structure + 10) * 0.0325 + 0.3,
      endStepPercent: splitPoint,
    },
    second: {
      beginStepPercent: splitPoint,
      controlWeight: ((structure + 10) * 0.0325 + 0.15) * 0.45,
      endStepPercent: 0.85,
    },
  };
};

/** Structure 0 sits at the adapter's recommended 0.65 and releases the last quarter; 1 holds the pass at 1.0. */
export const getZImageTileControlValues = (structure: number) => ({
  beginStepPercent: 0,
  controlContextScale: 0.65 + structure * 0.035,
  endStepPercent: 0.75 + structure * 0.025,
});

/** Upscale runs no output filters, so only the noise device reaches its graph. */
type UpscaleProjectSettings = Pick<GenerationProjectSettings, 'useCpuNoise'>;

const addUpscaleMetadata = (
  graph: BackendGraphContract,
  {
    frame,
    output,
  }: {
    /** The image the pass encoded, which the result matches in size, so Recall restores the real one. */
    frame: BackendInvocationContract;
    output: BackendInvocationContract;
  },
  settings: UpscaleWidgetValues,
  randDevice: string
): void => {
  if (!settings.model || !settings.upscaleModel || !settings.inputImage) {
    return;
  }

  const tileControlKind = upscaleArchitectureFor(settings.model)?.tileControlNet?.kind;
  const tileControlModel = Object.values(graph.nodes).find((node) => node.type === tileControlKind)?.control_model;
  // FLUX calls this guidance, not CFG.
  const guidanceField =
    upscaleNegativePromptUsage(settings.model) === 'never'
      ? { guidance: settings.cfgScale }
      : { cfg_scale: settings.cfgScale };
  const metadata = addNode(graph, {
    ...guidanceField,
    ...(upscaleShowsCfgRescale(settings.model) ? { cfg_rescale_multiplier: settings.cfgRescaleMultiplier } : {}),
    // The loaders hold the encoders and the VAE, under the keys Generate records them with.
    ...getRecordedComponents(graph),
    ...getRecordedVaePrecision(graph),
    creativity: settings.creativity,
    id: 'core_metadata',
    // Runs after the pipeline, so the graph already holds the LoRAs this architecture loads.
    loras: getLoadedLoras(graph),
    model: toModelIdentifier(settings.model),
    rand_device: randDevice,
    scheduler: coerceUpscaleScheduler(settings.model, settings.scheduler),
    steps: settings.steps,
    structure: settings.structure,
    // The model of the tile ControlNet node this architecture's path added, when it takes one.
    ...(tileControlModel ? { tile_controlnet: tileControlModel } : {}),
    tile_overlap: settings.tileOverlap,
    tile_size: settings.tileSize,
    type: 'core_metadata',
    upscale_initial_image: {
      height: settings.inputImage.height,
      image_name: settings.inputImage.image_name,
      width: settings.inputImage.width,
    },
    upscale_model: toModelIdentifier(settings.upscaleModel),
    upscale_scale: settings.scale,
  });

  addEdge(graph, graph.nodes.positive_prompt, 'value', metadata, 'positive_prompt');
  if (wiresUpscaleNegativePrompt(settings.model, settings.cfgScale)) {
    addEdge(graph, graph.nodes.negative_prompt, 'value', metadata, 'negative_prompt');
  }
  addEdge(graph, graph.nodes.seed, 'value', metadata, 'seed');
  addEdge(graph, frame, 'width', metadata, 'width');
  addEdge(graph, frame, 'height', metadata, 'height');
  addEdge(graph, metadata, 'metadata', output, 'metadata');
};

/** Spandrel ignores scale for 1x models and rounds to 8 where nodes need 16; a mismatch fails after upscaling. */
const fitFrameToDenoiseSize = (
  graph: BackendGraphContract,
  frame: BackendInvocationContract,
  denoiseSize: { width: number; height: number }
): BackendInvocationContract => {
  const fitted = addNode(graph, {
    height: denoiseSize.height,
    id: 'fit_to_grid',
    resample_mode: 'bicubic',
    type: 'img_resize',
    width: denoiseSize.width,
  });

  addEdge(graph, frame, 'image', fitted, 'image');

  return fitted;
};

/** The widget's values in the pipeline's terms. Upscale has no component source. */
const toPipelineSettings = (settings: UpscaleWidgetValues, model: MainModelConfig): FamilyPipelineSettings => {
  const components = activeUpscaleComponents(settings);

  return {
    cfgRescaleMultiplier: effectiveUpscaleCfgRescale(settings),
    cfgScale: settings.cfgScale,
    clipEmbedModel: components.clipEmbedModel,
    clipSkip: settings.clipSkip,
    componentSourceModel: null,
    loras: settings.loras,
    mistralEncoderModel: components.mistralEncoderModel,
    qwen35EncoderModel: components.qwen35EncoderModel,
    qwen3EncoderModel: components.qwen3EncoderModel,
    qwen3VLEncoderModel: components.qwen3VlEncoderModel,
    qwenVLEncoderModel: components.qwenVlEncoderModel,
    scheduler: coerceUpscaleScheduler(model, settings.scheduler),
    steps: settings.steps,
    t5EncoderModel: components.t5EncoderModel,
    vae: settings.vae,
    vaePrecision: settings.vaePrecision,
  };
};

/** Creativity's start, translated into the node's terms where it clips by step. */
const getUpscaleEntry = (
  model: MainModelConfig,
  denoiseSize: { width: number; height: number },
  { creativity, steps }: Pick<UpscaleWidgetValues, 'creativity' | 'steps'>
): number => {
  const valueStart = getUpscaleDenoisingStart(creativity);
  const clipping = getDenoisingStartClipping(model);

  return clipping?.kind === 'step'
    ? getIndexClippedDenoisingStart(valueStart, clipping.sigmas(model, denoiseSize, steps), clipping.rounding)
    : valueStart;
};

/** Structure's tile ControlNet: SD's two split across the schedule, or Z-Image's one, tiled like `i2l`. */
const addTileControl = (
  graph: BackendGraphContract,
  settings: UpscaleWidgetValues,
  kind: UpscaleTileControlNet['kind'],
  { denoise, frame }: { denoise: BackendInvocationContract; frame: BackendInvocationContract }
): void => {
  const { tileControlnetModel } = settings;

  if (!tileControlnetModel) {
    return;
  }

  if (kind === 'z_image_control') {
    const control = getZImageTileControlValues(settings.structure);
    const tileControl = addNode(graph, {
      begin_step_percent: control.beginStepPercent,
      control_context_scale: control.controlContextScale,
      control_model: toModelIdentifier(tileControlnetModel),
      end_step_percent: control.endStepPercent,
      id: 'tile_control',
      tile_size: settings.tileSize,
      tiled: true,
      type: 'z_image_control',
    });

    addEdge(graph, frame, 'image', tileControl, 'image');
    addEdge(graph, tileControl, 'control', denoise, 'control');

    return;
  }

  const control = getUpscaleControlNetValues(settings.structure);
  const collector = addNode(graph, { id: 'controlnet_collector', type: 'collect' });

  for (const [id, values] of [
    ['controlnet_1', control.first],
    ['controlnet_2', control.second],
  ] as const) {
    const controlNet = addNode(graph, {
      begin_step_percent: values.beginStepPercent,
      control_mode: 'balanced',
      control_model: toModelIdentifier(tileControlnetModel),
      control_weight: values.controlWeight,
      end_step_percent: values.endStepPercent,
      id,
      resize_mode: 'just_resize',
      type: 'controlnet',
    });

    addEdge(graph, frame, 'image', controlNet, 'image');
    addEdge(graph, controlNet, 'control', collector, 'item');
  }
  addEdge(graph, collector, 'collection', denoise, 'control');
};

export interface ModelOnlyUpscaleRequest {
  image: ImageWithDims;
  upscaleModel: SpandrelModelConfig;
  /** `'native'` runs the model once at its own scale. */
  scale: number | 'native';
  destination: ResultDestination;
  sourceMetadata: Record<string, unknown> | null;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isModelConfigWithPath = (value: unknown): value is Parameters<typeof toModelIdentifier>[0] =>
  isRecord(value) && ['base', 'key', 'name', 'path', 'type'].every((field) => typeof value[field] === 'string');

type RecordedReferenceImage = Parameters<typeof toMetadataReferenceImage>[0];

const withReferenceModelIdentifier = (reference: unknown): unknown =>
  isModelConfigWithPath((reference as { config?: { model?: unknown } | null } | null)?.config?.model)
    ? toMetadataReferenceImage(reference as RecordedReferenceImage)
    : reference;

const withRegionModelIdentifiers = (node: unknown): unknown => {
  if (!isRecord(node)) {
    return node;
  }
  if (node.type === 'group' && Array.isArray(node.children)) {
    return { ...node, children: node.children.map(withRegionModelIdentifiers) };
  }

  return node.type === 'regional_guidance' && Array.isArray(node.referenceImages)
    ? { ...node, referenceImages: node.referenceImages.map(withReferenceModelIdentifier) }
    : node;
};

/** Of the models a Canvas record names, only a regional reference's was ever recorded as a full config. */
const withCanvasModelIdentifiers = (canvas: unknown): unknown => {
  if (!isRecord(canvas) || !isRecord(canvas.document) || !isRecord(canvas.document.stacks)) {
    return canvas;
  }
  const { stacks } = canvas.document;

  return Array.isArray(stacks.regional_guidance)
    ? {
        ...canvas,
        document: {
          ...canvas.document,
          stacks: { ...stacks, regional_guidance: stacks.regional_guidance.map(withRegionModelIdentifiers) },
        },
      }
    : canvas;
};

// Older builds could record a model as its full config, local path included. A workflow can write its own data in the
// same shape under any other key, so only the keys the app records component and reference models under are reduced.
const withRecordedModelIdentifiers = (record: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries(
    Object.entries(record).map(([field, value]) => {
      if (field === 'ref_images' && Array.isArray(value)) {
        return [field, value.map(withReferenceModelIdentifier)];
      }
      if (field === 'canvas_v3_metadata') {
        return [field, withCanvasModelIdentifiers(value)];
      }

      return [
        field,
        RECORDED_COMPONENT_KEYS.has(field) && isModelConfigWithPath(value) ? toModelIdentifier(value) : value,
      ];
    })
  );

/**
 * A graph of one upscale node. The queue's generate submission writes the batch's prompts and seed into the string and
 * integer nodes; nothing in the graph reads them.
 */
const createOneModelUpscaleGraph = (): BackendGraphContract => {
  const graph: BackendGraphContract = { edges: [], id: 'upscale-graph', nodes: {} };

  addNode(graph, { id: 'positive_prompt', type: 'string' });
  addNode(graph, { id: 'negative_prompt', type: 'string' });
  addNode(graph, { id: 'seed', type: 'integer' });

  return graph;
};

/**
 * The source's metadata with this upscale's keys. It sits on the output node as a literal: a `core_metadata` node
 * would validate old keys against today's fields and overwrite the source's `metadata_version`. The `upscale_` keys
 * name the upscale that made an image, so a source's own go, whichever mode wrote them; keys of the source's
 * generation stay, a Refine record's `creativity` included. `rand_device` goes too: it marks a record whose writer
 * named every loader selection, and the copy embeds no workflow, so it cannot tell a workflow run (whose loader took
 * picks the record never names) from the plain graph run that mark vouches for, and recall would clear picks the
 * source used.
 */
const recordUpscaleOnSourceMetadata = (
  sourceMetadata: Record<string, unknown> | null,
  image: ImageWithDims,
  upscale: Record<`upscale_${string}`, unknown>
): Record<string, unknown> => ({
  ...withRecordedModelIdentifiers(
    Object.fromEntries(
      Object.entries(sourceMetadata ?? {}).filter(([key]) => key !== 'rand_device' && !key.startsWith('upscale_'))
    )
  ),
  upscale_initial_image: { height: image.height, image_name: image.image_name, width: image.width },
  ...upscale,
});

const toCompiledOneModelUpscale = (graph: BackendGraphContract, modelName: string): CompiledUpscaleGraph => ({
  backendGraph: graph,
  graph: toGraphContract(graph, `${modelName} upscale`),
  negativePromptNodeId: 'negative_prompt',
  outputNodeId: 'upscale_output',
  positivePromptNodeId: 'positive_prompt',
  seedNodeId: 'seed',
});

/** The upscaler alone. */
export const compileModelOnlyUpscaleGraph = ({
  destination,
  image,
  scale,
  sourceMetadata,
  upscaleModel,
}: ModelOnlyUpscaleRequest): CompiledUpscaleGraph => {
  const graph = createOneModelUpscaleGraph();
  const upscaleScale = scale === 'native' ? getSpandrelNativeScale(upscaleModel) : scale;
  addNode(graph, {
    id: 'upscale_output',
    image: { image_name: image.image_name },
    image_to_image_model: toModelIdentifier(upscaleModel),
    is_intermediate: destination === 'canvas',
    metadata: recordUpscaleOnSourceMetadata(sourceMetadata, image, {
      upscale_model: toModelIdentifier(upscaleModel),
      ...(upscaleScale === null ? {} : { upscale_scale: upscaleScale }),
    }),
    // Matches the Refine graph's first pass; only an upscaler of unknown native scale runs a plain pass.
    ...(upscaleScale === null
      ? { type: 'spandrel_image_to_image' }
      : { fit_to_multiple_of_8: true, scale: upscaleScale, type: 'spandrel_image_to_image_autoscale' }),
    // A cached output would hand back the earlier result's image instead of a new one.
    use_cache: false,
  });

  return toCompiledOneModelUpscale(graph, upscaleModel.name);
};

/** The SR model alone. A transformer-only build decodes with the VAE; a Diffusers folder with its own. */
const compileSrModelUpscaleGraph = (
  {
    inputImage,
    srCreativity,
    srFactor,
    srModel,
    srVae,
  }: Pick<UpscaleWidgetValues, 'srCreativity' | 'srFactor' | 'srVae'> & {
    inputImage: ImageWithDims;
    srModel: SrModelConfig;
  },
  destination: ResultDestination,
  sourceMetadata: Record<string, unknown> | null
): CompiledUpscaleGraph => {
  const graph = createOneModelUpscaleGraph();
  const vae = srModelNeedsVae(srModel) ? srVae : null;
  const output = addNode(graph, {
    creativity: srCreativity,
    id: 'upscale_output',
    image: { image_name: inputImage.image_name },
    is_intermediate: destination === 'canvas',
    // Not `creativity` or `vae`: Refine's Creativity has another scale, and Generate recall reads `vae`.
    metadata: recordUpscaleOnSourceMetadata(sourceMetadata, inputImage, {
      upscale_creativity: srCreativity,
      upscale_model: toModelIdentifier(srModel),
      upscale_scale: srFactor,
      // A Diffusers folder decodes with its own VAE, which `upscale_model` names.
      ...(vae ? { upscale_vae: toModelIdentifier(vae) } : {}),
    }),
    model: toModelIdentifier(srModel),
    type: 'kandinsky_image_sr_upscale',
    upscale_factor: srFactor,
    use_cache: false,
  });

  if (vae) {
    const vaeLoader = addNode(graph, { id: 'sr_vae_loader', type: 'vae_loader', vae_model: toModelIdentifier(vae) });

    addEdge(graph, vaeLoader, 'vae', output, 'vae');
  }

  return toCompiledOneModelUpscale(graph, srModel.name);
};

/** `sourceMetadata` is read only in Model only and SR model modes. */
export const compileUpscaleGraph = (
  settings: UpscaleWidgetValues,
  destination: ResultDestination,
  projectSettings: UpscaleProjectSettings,
  randDevice = projectSettings.useCpuNoise ? 'cpu' : 'cuda',
  sourceMetadata: Record<string, unknown> | null = null
): CompiledUpscaleGraph => {
  const reasons = getUpscaleValidationReasons(settings);

  if (reasons.length > 0) {
    throw new Error(reasons[0]);
  }

  if (settings.mode === 'model-only') {
    if (!settings.inputImage || !settings.upscaleModel) {
      throw new Error('Upscale settings are incomplete.');
    }

    return compileModelOnlyUpscaleGraph({
      destination,
      image: settings.inputImage,
      scale: settings.scale,
      sourceMetadata,
      upscaleModel: settings.upscaleModel,
    });
  }

  if (settings.mode === 'sr-model') {
    const { inputImage, srModel } = settings;

    if (!inputImage || !srModel) {
      throw new Error('Upscale settings are incomplete.');
    }

    return compileSrModelUpscaleGraph({ ...settings, inputImage, srModel }, destination, sourceMetadata);
  }

  const { inputImage, model, upscaleModel } = settings;
  const architecture = upscaleArchitectureFor(model);

  if (!inputImage || !model || !upscaleModel || !architecture) {
    throw new Error('Upscale settings are incomplete.');
  }

  const grid = upscaleDenoiseGrid(model);
  const denoiseSize = {
    height: upscaleDenoiseDimension(inputImage.height, settings.scale, grid),
    width: upscaleDenoiseDimension(inputImage.width, settings.scale, grid),
  };
  const { denoise, graph, latents, output } = buildImageToImagePipeline({
    denoiseSize,
    denoisingStart: getUpscaleEntry(model, denoiseSize, settings),
    model,
    multiDiffusion: architecture.multiDiffusion
      ? { tileOverlap: settings.tileOverlap, tileSize: settings.tileSize }
      : null,
    output: { id: 'upscale_output', isIntermediate: destination === 'canvas' },
    settings: toPipelineSettings(settings, model),
    useCpuNoise: projectSettings.useCpuNoise,
    vaeTileSize: settings.tileSize,
  });

  if (!latents) {
    throw new Error(`Upscale cannot encode an image for ${model.name}.`);
  }

  const spandrelAutoscale = addNode(graph, {
    fit_to_multiple_of_8: true,
    id: 'spandrel_autoscale',
    image: { image_name: inputImage.image_name },
    image_to_image_model: toModelIdentifier(upscaleModel),
    scale: settings.scale,
    type: 'spandrel_image_to_image_autoscale',
  });
  const unsharpMask = addNode(graph, { id: 'unsharp_2', radius: 2, strength: 60, type: 'unsharp_mask' });

  addEdge(graph, spandrelAutoscale, 'image', unsharpMask, 'image');

  const frame = fitFrameToDenoiseSize(graph, unsharpMask, denoiseSize);
  // An untiled encode of the full frame does not fit consumer VRAM; the pipeline tiles the decode.
  const encode = addNode(graph, {
    ...(latents.fp32 === undefined ? {} : { fp32: latents.fp32 }),
    id: 'i2l',
    tile_size: settings.tileSize,
    tiled: true,
    type: latents.encodeType,
  });

  addEdge(graph, frame, 'image', encode, 'image');
  addEdge(graph, latents.vae.node, latents.vae.field, encode, 'vae');
  addEdge(graph, encode, 'latents', denoise, 'latents');
  if (architecture.tileControlNet) {
    addTileControl(graph, settings, architecture.tileControlNet.kind, { denoise, frame });
  }
  addUpscaleMetadata(graph, { frame, output }, settings, randDevice);

  return {
    backendGraph: graph,
    // Names the pass in the queue, so "multi-diffusion" is not claimed where none runs.
    graph: toGraphContract(
      graph,
      architecture.multiDiffusion ? `${model.name} multi-diffusion upscale` : `${model.name} upscale`
    ),
    negativePromptNodeId: 'negative_prompt',
    outputNodeId: 'upscale_output',
    positivePromptNodeId: 'positive_prompt',
    seedNodeId: 'seed',
  };
};
