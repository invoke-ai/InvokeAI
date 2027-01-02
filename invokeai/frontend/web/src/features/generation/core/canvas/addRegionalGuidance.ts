import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/core/contracts';
import type { FamilyConditioning } from '@features/generation/core/familyGraph';
import type { PromptTemplateSnapshot } from '@features/generation/core/promptTemplates';

import { getArchitectureGenerationConfig } from '@features/generation/core/architectureGenerationConfig';
import { addEdge, addNode } from '@features/generation/core/graphBuilder';
import { COMPEL_PROMPT_NODE_TYPES } from '@features/generation/core/prompt/compel';
import { getEffectivePositivePrompt, unwrapPromptFence } from '@features/generation/core/promptTemplates';
import { getArchitectureFeatures } from '@features/models/architectures';

import type { Rect } from './types';

/** The bases whose text encoder accepts a region mask and whose denoiser accepts a conditioning list. */
export type MaskRegionalGuidanceBase = 'sd-1' | 'sd-2' | 'sdxl' | 'flux' | 'flux2' | 'krea-2' | 'z-image' | 'anima';
/** The bases that read regions as boxes of a structured layout prompt; a mask contributes only its bounds. */
export type LayoutRegionalGuidanceBase = 'moss-image' | 'ideogram-4' | 'flux3';
export type RegionalGuidanceBase = MaskRegionalGuidanceBase | LayoutRegionalGuidanceBase;

export type RegionalGuidanceMode = 'masks' | 'layout';

export type RegionalReferenceImageKind = 'ip_adapter' | 'flux_redux';

/** What the backend honours per region for one base, beyond the masked positive prompt. */
export interface RegionalGuidanceSupport {
  label: string;
  mode: RegionalGuidanceMode;
  /** Masked regional negative prompts reach the negative collector. */
  negativePrompt: boolean;
  /** The positive prompt can be re-encoded over the inverted mask as a negative. */
  autoNegative: boolean;
  /** Backend `negative_prompt.usage` is `cfg-gated`, so regional negatives apply only above CFG 1. */
  negativesNeedCfg: boolean;
  /** Mask-scoped reference images, or `null` when the denoiser has no regional image path. */
  referenceImages: RegionalReferenceImageKind | null;
  /** The roles a layout prompt distinguishes; empty for mask bases. */
  layoutKinds: readonly RegionalLayoutKind[];
}

/** The node that applies one LoRA inside a region's mask, and the fields it passes through. */
export interface RegionalLoraLoader {
  nodeType: string;
  /** Named the same on the loader's input, its output and the denoise. */
  modelField: 'unet' | 'transformer';
  encoderFields: readonly string[];
}

type MaskSupportRow = Pick<RegionalGuidanceSupport, 'label' | 'referenceImages'> & {
  mode: 'masks';
  loraLoader: RegionalLoraLoader | null;
};
type LayoutSupportRow = Pick<RegionalGuidanceSupport, 'label' | 'layoutKinds'> & {
  mode: 'layout';
  referenceImages: null;
};

/** Graph code owns node mapping and modes; the backend owns negative support and CFG gating. */
const REGIONAL_GUIDANCE_SUPPORT: Record<MaskRegionalGuidanceBase, MaskSupportRow> &
  Record<LayoutRegionalGuidanceBase, LayoutSupportRow> = {
  'sd-1': { label: 'SD 1.x', loraLoader: null, mode: 'masks', referenceImages: 'ip_adapter' },
  'sd-2': { label: 'SD 2.x', loraLoader: null, mode: 'masks', referenceImages: 'ip_adapter' },
  sdxl: {
    label: 'SDXL',
    loraLoader: { encoderFields: ['clip', 'clip2'], modelField: 'unet', nodeType: 'sdxl_regional_lora_loader' },
    mode: 'masks',
    referenceImages: 'ip_adapter',
  },
  flux: {
    label: 'FLUX',
    loraLoader: {
      encoderFields: ['clip', 't5_encoder'],
      modelField: 'transformer',
      nodeType: 'flux_regional_lora_loader',
    },
    mode: 'masks',
    referenceImages: 'flux_redux',
  },
  // Klein only; `getRegionalLoraLoader` refuses [dev].
  flux2: {
    label: 'FLUX.2',
    loraLoader: {
      encoderFields: ['qwen3_encoder'],
      modelField: 'transformer',
      nodeType: 'flux2_klein_regional_lora_loader',
    },
    mode: 'masks',
    referenceImages: null,
  },
  'krea-2': {
    label: 'Krea-2',
    loraLoader: {
      encoderFields: ['qwen3_vl_encoder'],
      modelField: 'transformer',
      nodeType: 'krea2_regional_lora_loader',
    },
    mode: 'masks',
    referenceImages: null,
  },
  'z-image': {
    label: 'Z-Image',
    loraLoader: {
      encoderFields: ['qwen3_encoder'],
      modelField: 'transformer',
      nodeType: 'z_image_regional_lora_loader',
    },
    mode: 'masks',
    referenceImages: null,
  },
  anima: {
    label: 'Anima',
    loraLoader: {
      encoderFields: ['qwen3_encoder'],
      modelField: 'transformer',
      nodeType: 'anima_regional_lora_loader',
    },
    mode: 'masks',
    referenceImages: null,
  },
  'moss-image': {
    label: 'MOSS-Image',
    layoutKinds: ['object', 'character', 'text'],
    mode: 'layout',
    referenceImages: null,
  },
  // The structured caption has only `obj` elements.
  'ideogram-4': { label: 'Ideogram 4', layoutKinds: ['object'], mode: 'layout', referenceImages: null },
  // Regions become rows of the box table, one kind per graph: objects, or targets of an edit with reference images.
  flux3: { label: 'FLUX.3', layoutKinds: ['object'], mode: 'layout', referenceImages: null },
};

/** Frontend graph keys are narrower than backend capability answers. */
export const isRegionalGuidanceSupportedForBase = (base: string): base is RegionalGuidanceBase =>
  (getArchitectureFeatures(base)?.supports_regional_guidance ?? false) && base in REGIONAL_GUIDANCE_SUPPORT;

export const isLayoutRegionalGuidanceBase = (base: RegionalGuidanceBase): base is LayoutRegionalGuidanceBase =>
  REGIONAL_GUIDANCE_SUPPORT[base].mode === 'layout';

/** Null where a region's LoRAs cannot be applied; they stay on the layer and are ignored. */
export const getRegionalLoraLoader = (base: string, variant: string | null | undefined): RegionalLoraLoader | null => {
  const row = (REGIONAL_GUIDANCE_SUPPORT as Partial<Record<string, MaskSupportRow | LayoutSupportRow>>)[base];
  return row?.mode === 'masks' && !(base === 'flux2' && variant === 'dev') ? row.loraLoader : null;
};

export const DEFAULT_REGIONAL_LORA_BORDER = { separation: 1, transition: 0.1 } as const;

/** Auto-negative requires negative-mask support; a layout prompt has no negative side. */
export const getRegionalGuidanceSupport = (base: string | null): RegionalGuidanceSupport | null => {
  if (base === null || !isRegionalGuidanceSupportedForBase(base)) {
    return null;
  }

  const row = REGIONAL_GUIDANCE_SUPPORT[base];
  if (row.mode === 'layout') {
    return { ...row, autoNegative: false, negativePrompt: false, negativesNeedCfg: false };
  }
  const { loraLoader: _loraLoader, ...maskRow } = row;
  const negative = getArchitectureFeatures(base)?.regional_negative ?? false;

  const negativesNeedCfg = getArchitectureGenerationConfig(base)?.negativePrompt.usage === 'cfg-gated';

  return { ...maskRow, autoNegative: negative, layoutKinds: [], negativePrompt: negative, negativesNeedCfg };
};

export const areRegionalNegativesActive = (
  support: Pick<RegionalGuidanceSupport, 'negativePrompt' | 'negativesNeedCfg'>,
  cfgScale: number
): boolean => support.negativePrompt && (!support.negativesNeedCfg || cfgScale > 1);

/** A region's role in a layout prompt; the canvas persists a subset of these and Canvas checks it does. */
export type RegionalLayoutKind = 'object' | 'character' | 'text';

export interface RegionalLayout {
  kind: RegionalLayoutKind;
  /** The exact text a `text` region renders; the other kinds ignore it. */
  text?: string;
}

/** The stored role stays on the layer, so switching back to a base that has it restores it. */
export const getEffectiveLayoutKind = (
  layoutKinds: readonly RegionalLayoutKind[],
  layout: RegionalLayout | undefined
): RegionalLayoutKind => (layout && layoutKinds.includes(layout.kind) ? layout.kind : 'object');

export type LayoutRegionIssue = 'missing_prompt' | 'missing_text';

/** Every layout element needs a caption, and a text element its text; whitespace counts as missing. */
export const getLayoutRegionIssue = (
  region: { positivePrompt: string | null; layout?: RegionalLayout },
  layoutKinds: readonly RegionalLayoutKind[]
): LayoutRegionIssue | null => {
  if (!region.positivePrompt?.trim()) {
    return 'missing_prompt';
  }
  if (getEffectiveLayoutKind(layoutKinds, region.layout) === 'text' && !region.layout?.text?.trim()) {
    return 'missing_text';
  }
  return null;
};

/** The layout is built around the submitted global prompt; readiness asks before upload, the compiler after. */
export const getLayoutPromptRejectionReason = (params: {
  base: string;
  prompt: string;
  regions: readonly { positivePrompt: string | null; layout?: RegionalLayout }[];
}): string | null => {
  const support = getRegionalGuidanceSupport(params.base);
  if (
    support?.mode !== 'layout' ||
    params.prompt.trim().length > 0 ||
    !params.regions.some((region) => getLayoutRegionIssue(region, support.layoutKinds) === null)
  ) {
    return null;
  }
  return `${support.label} needs a prompt to place regional guidance in its layout. Enter a prompt or disable the regional guidance layers.`;
};

const LOOKS_LIKE_LAYOUT_DRAFT = /"bbox_coord_space"\s*:\s*"abs"/;
const LAYOUT_DRAFT_FIX = 'Run Expand Prompt again or fix it.';

const getDraftRejectionReason = (prompt: string): string | null => {
  const body = unwrapPromptFence(prompt);
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return body.trimStart().startsWith('{') && LOOKS_LIKE_LAYOUT_DRAFT.test(body)
      ? `The prompt looks like a MOSS-Image layout draft but is not valid JSON. ${LAYOUT_DRAFT_FIX}`
      : null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    return null;
  }
  const draft = parsed as Record<string, unknown>;
  if (draft.bbox_coord_space !== 'abs') {
    return null;
  }
  if (draft.bbox_format !== 'xyxy') {
    return `The MOSS-Image layout draft in the prompt uses a bbox_format other than xyxy. ${LAYOUT_DRAFT_FIX}`;
  }
  const summary =
    typeof draft.summary === 'object' && draft.summary !== null ? (draft.summary as Record<string, unknown>) : null;
  if (
    typeof summary?.caption !== 'string' ||
    !summary.caption.trim() ||
    !Array.isArray(draft.items) ||
    draft.items.length === 0 ||
    typeof draft.width !== 'number' ||
    typeof draft.height !== 'number'
  ) {
    return `The MOSS-Image layout draft in the prompt needs a summary with a caption, at least one item, and a numeric width and height. ${LAYOUT_DRAFT_FIX}`;
  }
  return null;
};

/**
 * Checks only the draft shape the layout node needs (`bbox_coord_space: "abs"`); the backend validates boxes.
 * Both authored and templated prompts are checked, since either can hide or break the other.
 */
export const getLayoutDraftRejectionReason = (params: {
  base: string;
  positivePrompt: string;
  promptTemplate?: PromptTemplateSnapshot | null;
}): string | null => {
  // Only MOSS-Image compiles drafts; other layout bases (Ideogram 4) take `{` prompts verbatim.
  if (params.base !== 'moss-image') {
    return null;
  }
  const effectivePrompt = getEffectivePositivePrompt(params.positivePrompt, params.promptTemplate ?? null);
  return (
    getDraftRejectionReason(params.positivePrompt) ??
    (effectivePrompt === params.positivePrompt ? null : getDraftRejectionReason(effectivePrompt))
  );
};

export interface RegionalReferenceModel {
  key: string;
  hash?: string;
  name: string;
  base: string;
  type: string;
}

export interface RegionalIPAdapterInput {
  type: 'ip_adapter';
  id: string;
  imageName: string;
  model: RegionalReferenceModel;
  weight: number;
  method: string;
  clipVisionModel: string;
  beginEndStepPct: [number, number];
}

export interface RegionalFluxReduxInput {
  type: 'flux_redux';
  id: string;
  imageName: string;
  model: RegionalReferenceModel;
  /** Backend redux knobs (downsampling_factor + weight), resolved from imageInfluence upstream. */
  settings: { downsampling_factor: number; weight: number };
}

export type RegionalReferenceImageInput = RegionalIPAdapterInput | RegionalFluxReduxInput;

/** An enabled LoRA the main model can load. */
export interface RegionalLoraInput {
  model: RegionalReferenceModel;
  weight: number;
}

/** One fully-resolved region's graph contribution (invalid regions filtered out first). */
export interface RegionalGuidanceInput {
  id: string;
  /** The uploaded per-region mask image name (alpha = region coverage). */
  maskImageName: string;
  positivePrompt: string | null;
  negativePrompt: string | null;
  autoNegative: boolean;
  referenceImages: readonly RegionalReferenceImageInput[];
  /** Absent means none. */
  loras?: readonly RegionalLoraInput[];
  /** Absent means the defaults; only Z-Image reads it. */
  loraBorder?: { transition: number; separation: number };
  /** The mask's alpha bounds in bbox pixels, origin at the bbox corner; layout bases place the region by them. */
  maskBounds: Rect;
  /** Absent means an object region; only layout bases read it. */
  layout?: RegionalLayout;
}

export interface AddRegionalGuidanceOptions {
  base: MaskRegionalGuidanceBase;
  /** The family's global conditioning the regions copy encoders from and join. */
  conditioning: FamilyConditioning;
  denoise: BackendInvocationContract;
  modelVariant?: string | null;
  regions: readonly RegionalGuidanceInput[];
  transformRegionalPositiveConditioning?: (
    conditioning: BackendInvocationContract,
    regionId: string
  ) => BackendInvocationContract;
}

const conditioningNodeType = (base: MaskRegionalGuidanceBase, modelVariant?: string | null): string => {
  switch (base) {
    case 'sd-1':
    case 'sd-2':
    case 'sdxl':
      return COMPEL_PROMPT_NODE_TYPES[base];
    case 'flux':
      return 'flux_text_encoder';
    case 'flux2':
      return modelVariant === 'dev' ? 'flux2_dev_text_encoder' : 'flux2_klein_text_encoder';
    case 'krea-2':
      return 'krea2_text_encoder';
    case 'z-image':
      return 'z_image_text_encoder';
    case 'anima':
      return 'anima_text_encoder';
  }
};

/** The prompt input fields to set on a regional conditioning node (SDXL mirrors prompt→style). */
const promptFields = (base: MaskRegionalGuidanceBase): readonly string[] =>
  base === 'sdxl' ? ['prompt', 'style'] : ['prompt'];

/** Copy global encoder fields; wire masks separately. */
const copyEncoderFields = (base: MaskRegionalGuidanceBase, modelVariant?: string | null): readonly string[] => {
  switch (base) {
    case 'sdxl':
      return ['clip', 'clip2'];
    case 'flux':
      return ['clip', 't5_encoder', 't5_max_seq_len'];
    case 'flux2':
      return modelVariant === 'dev' ? ['mistral_encoder', 'max_seq_len'] : ['qwen3_encoder', 'max_seq_len'];
    case 'krea-2':
      return ['qwen3_vl_encoder'];
    case 'z-image':
      return ['qwen3_encoder'];
    case 'anima':
      // Copied only where the global prompt has it: Anima-3.8B's second encoder.
      return ['qwen3_encoder', 'qwen3_5_encoder'];
    case 'sd-1':
    case 'sd-2':
      return ['clip'];
  }
};

const copyEncoderEdges = (
  graph: BackendGraphContract,
  sourceNodeId: string,
  target: BackendInvocationContract,
  fields: readonly string[]
): void => {
  const fieldSet = new Set(fields);
  for (const edge of graph.edges) {
    if (edge.destination.node_id !== sourceNodeId || !fieldSet.has(edge.destination.field)) {
      continue;
    }
    graph.edges.push({
      destination: { field: edge.destination.field, node_id: target.id },
      source: { field: edge.source.field, node_id: edge.source.node_id },
    });
  }
};

/** Creates a collector feeding `denoise.<field>`, for when the builder wired none. */
const addDenoiseCollector = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract,
  denoiseField: string,
  id: string
): BackendInvocationContract => {
  const collector = addNode(graph, { id, type: 'collect' });
  addEdge(graph, collector, 'collection', denoise, denoiseField);
  return collector;
};

/** Encoder inputs a region's LoRA loaders replace, by field. */
type EncoderSources = ReadonlyMap<string, BackendGraphContract['edges'][number]['source']>;

/** A null prompt borrows the prompt inputs of `copyFrom`, edges included, so batches still reach it. */
const addRegionalConditioning = (
  graph: BackendGraphContract,
  base: MaskRegionalGuidanceBase,
  modelVariant: string | null | undefined,
  nodeId: string,
  prompt: string | null,
  copyFrom: string,
  loraEncoders: EncoderSources
): BackendInvocationContract => {
  const node = addNode(graph, { id: nodeId, type: conditioningNodeType(base, modelVariant) });
  const source = graph.nodes[copyFrom] as Record<string, unknown>;
  for (const field of promptFields(base)) {
    const value = prompt ?? source[field];
    if (value !== undefined) {
      (node as Record<string, unknown>)[field] = value;
    }
  }
  copyEncoderEdges(graph, copyFrom, node, [
    ...copyEncoderFields(base, modelVariant).filter((field) => !loraEncoders.has(field)),
    ...(prompt === null ? promptFields(base) : []),
  ]);
  for (const [field, edgeSource] of loraEncoders) {
    graph.edges.push({ destination: { field, node_id: node.id }, source: { ...edgeSource } });
  }
  return node;
};

const findInputEdge = (graph: BackendGraphContract, nodeId: string, field: string) =>
  graph.edges.find((edge) => edge.destination.node_id === nodeId && edge.destination.field === field);

/**
 * One loader per LoRA. The model side joins the single chain in front of the denoise; the encoder side starts at the
 * global prompt's encoders and stays within this region. Returns what the region's prompt nodes read instead of them.
 */
const addRegionalLoras = (
  graph: BackendGraphContract,
  args: {
    base: MaskRegionalGuidanceBase;
    denoise: BackendInvocationContract;
    loader: RegionalLoraLoader;
    maskToTensor: BackendInvocationContract;
    positive: BackendInvocationContract;
    region: RegionalGuidanceInput;
  }
): EncoderSources => {
  const { base, denoise, loader, maskToTensor, positive, region } = args;
  const { encoderFields, modelField, nodeType } = loader;
  const encoders = new Map<string, BackendGraphContract['edges'][number]['source']>();
  // The backend refuses a LoRA twice on an encoder, so a globally applied one only joins the model chain.
  const globalLoraKeys = new Set(
    Object.values(graph.nodes)
      .filter((node) => node.type === 'lora_selector')
      .map((node) => (node.lora as RegionalReferenceModel).key)
  );

  for (const [index, lora] of (region.loras ?? []).entries()) {
    const denoiseEdge = findInputEdge(graph, denoise.id, modelField);
    if (!denoiseEdge) {
      throw new Error(`Regional LoRAs need a ${modelField} feeding the denoise.`);
    }
    const node = addNode(graph, {
      id: `rg_lora_${region.id}_${index}`,
      lora: lora.model,
      type: nodeType,
      weight: lora.weight,
      ...(base === 'z-image' ? (region.loraBorder ?? DEFAULT_REGIONAL_LORA_BORDER) : {}),
    });
    addEdge(graph, maskToTensor, 'mask', node, 'mask');
    graph.edges.push({ destination: { field: modelField, node_id: node.id }, source: denoiseEdge.source });
    denoiseEdge.source = { field: modelField, node_id: node.id };

    if (globalLoraKeys.has(lora.model.key)) {
      continue;
    }
    for (const field of encoderFields) {
      const source = encoders.get(field) ?? findInputEdge(graph, positive.id, field)?.source;
      if (source) {
        graph.edges.push({ destination: { field, node_id: node.id }, source: { ...source } });
        encoders.set(field, { field, node_id: node.id });
      }
    }
  }

  return encoders;
};

/** Masked conditioning for mask bases. Inputs must be prevalidated and gated by regional support. */
export const addRegionalGuidance = (graph: BackendGraphContract, options: AddRegionalGuidanceOptions): void => {
  const { base, conditioning, denoise, modelVariant, regions, transformRegionalPositiveConditioning } = options;
  const { negative, positive, positiveCollector } = conditioning;
  const support = getRegionalGuidanceSupport(base);
  if (!support) {
    throw new Error(`addRegionalGuidance: ${base} has no regional guidance path.`);
  }

  let { fluxReduxCollector, ipAdapterCollector } = conditioning;
  const loraLoader = getRegionalLoraLoader(base, modelVariant);

  for (const region of regions) {
    const maskToTensor = addNode(graph, {
      id: `rg_mask_to_tensor_${region.id}`,
      image: { image_name: region.maskImageName },
      type: 'alpha_mask_to_tensor',
    });

    const hasLoras = loraLoader !== null && Boolean(region.loras?.length);
    const loraEncoders: EncoderSources = hasLoras
      ? addRegionalLoras(graph, { base, denoise, loader: loraLoader, maskToTensor, positive, region })
      : new Map();

    // Most families hardly apply a LoRA without a prompt in its region, so such a region borrows the main one.
    if (region.positivePrompt || hasLoras) {
      const posCond = addRegionalConditioning(
        graph,
        base,
        modelVariant,
        `rg_pos_cond_${region.id}`,
        region.positivePrompt || null,
        positive.id,
        loraEncoders
      );
      addEdge(graph, maskToTensor, 'mask', posCond, 'mask');
      const conditioningSource = transformRegionalPositiveConditioning?.(posCond, region.id) ?? posCond;
      addEdge(graph, conditioningSource, 'conditioning', positiveCollector, 'item');
    }

    if (region.negativePrompt && support.negativePrompt && negative) {
      const negCond = addRegionalConditioning(
        graph,
        base,
        modelVariant,
        `rg_neg_cond_${region.id}`,
        region.negativePrompt,
        negative.node.id,
        loraEncoders
      );
      addEdge(graph, maskToTensor, 'mask', negCond, 'mask');
      addEdge(graph, negCond, 'conditioning', negative.collector, 'item');
    }

    if (region.autoNegative && region.positivePrompt && support.autoNegative && negative) {
      const invert = addNode(graph, { id: `rg_invert_mask_${region.id}`, type: 'invert_tensor_mask' });
      addEdge(graph, maskToTensor, 'mask', invert, 'mask');
      const inverted = addRegionalConditioning(
        graph,
        base,
        modelVariant,
        `rg_pos_cond_inverted_${region.id}`,
        region.positivePrompt,
        positive.id,
        new Map()
      );
      addEdge(graph, invert, 'mask', inverted, 'mask');
      addEdge(graph, inverted, 'conditioning', negative.collector, 'item');
    }

    for (const ref of region.referenceImages) {
      if (ref.type === 'ip_adapter' && support.referenceImages === 'ip_adapter') {
        ipAdapterCollector ??= addDenoiseCollector(graph, denoise, 'ip_adapter', 'regional_ip_adapter_collector');
        const node = addNode(graph, {
          begin_step_percent: ref.beginEndStepPct[0],
          clip_vision_model: ref.clipVisionModel,
          end_step_percent: ref.beginEndStepPct[1],
          id: `ip_adapter_${ref.id}`,
          image: { image_name: ref.imageName },
          ip_adapter_model: ref.model,
          method: ref.method,
          type: 'ip_adapter',
          weight: ref.weight,
        });
        addEdge(graph, maskToTensor, 'mask', node, 'mask');
        addEdge(graph, node, 'ip_adapter', ipAdapterCollector, 'item');
      } else if (ref.type === 'flux_redux' && support.referenceImages === 'flux_redux') {
        fluxReduxCollector ??= addDenoiseCollector(
          graph,
          denoise,
          'redux_conditioning',
          'regional_flux_redux_collector'
        );
        const node = addNode(graph, {
          downsampling_factor: ref.settings.downsampling_factor,
          id: `flux_redux_${ref.id}`,
          image: { image_name: ref.imageName },
          redux_model: ref.model,
          type: 'flux_redux',
          weight: ref.settings.weight,
        });
        addEdge(graph, maskToTensor, 'mask', node, 'mask');
        addEdge(graph, node, 'redux_cond', fluxReduxCollector, 'item');
      }
    }
  }
};

/** Omits unsupported content without erasing stored values. */
export const getRegionalGuidanceRejectionReason = (params: {
  layerName: string;
  mainBase: string;
  cfgScale: number;
  hasContent: boolean;
  positivePrompt: string | null;
  negativePrompt: string | null;
  referenceImageCount: number;
  loraCount?: number;
  modelVariant?: string | null;
  layout?: RegionalLayout;
}): string | null => {
  const { cfgScale, hasContent, layerName, mainBase, negativePrompt, positivePrompt, referenceImageCount } = params;

  const support = getRegionalGuidanceSupport(mainBase);
  if (!support) {
    return `Regional guidance "${layerName}" is not supported for the selected base model.`;
  }
  if (!hasContent) {
    return `Regional guidance "${layerName}" has no masked region.`;
  }
  if (support.mode === 'layout') {
    switch (getLayoutRegionIssue(params, support.layoutKinds)) {
      case 'missing_prompt':
        return `Regional guidance "${layerName}" has no prompt to place in the ${support.label} layout.`;
      case 'missing_text':
        return `Regional guidance "${layerName}" is a text region without visible text.`;
      case null:
        return null;
    }
  }
  const contributes =
    Boolean(positivePrompt) ||
    (Boolean(negativePrompt) && areRegionalNegativesActive(support, cfgScale)) ||
    (referenceImageCount > 0 && support.referenceImages !== null) ||
    ((params.loraCount ?? 0) > 0 && getRegionalLoraLoader(mainBase, params.modelVariant) !== null);
  if (!contributes) {
    return `Regional guidance "${layerName}" has no prompt, concept or reference image ${support.label} can use.`;
  }
  return null;
};
