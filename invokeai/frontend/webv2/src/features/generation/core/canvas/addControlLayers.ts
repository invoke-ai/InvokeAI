/** Graft separately composited controls into the graph in place. */

import type { SupportedGenerateBase } from '@features/generation/core/baseGenerationPolicies';
import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/core/contracts';
import type { FamilyGraph, FamilyLatentSpace } from '@features/generation/core/familyGraph';
import type { ModelConfig } from '@features/models';

import { addEdge, addNode } from '@features/generation/core/graphBuilder';

import type { ControlAdapterKind } from './controlValidation';

import { createControlValidationSequence } from './controlValidation';

const LLLITE_COLLECTOR_NODE_ID = 'control_lllite_collector';

export type { ControlAdapterKind } from './controlValidation';

/** A resolved control-adapter model identifier (the backend model field shape). */
export interface ControlModelIdentifier {
  key: string;
  hash?: string;
  name: string;
  base: string;
  type: string;
}

/** One control layer's fully-resolved graph contribution (invalid layers filtered out first). */
export interface ControlLayerGraphInput {
  /** The document layer id (used to mint deterministic node ids). */
  id: string;
  /** The uploaded per-layer composite image name. */
  imageName: string;
  kind: ControlAdapterKind;
  /** The resolved control-adapter model identifier (never null here). */
  model: ControlModelIdentifier;
  weight: number;
  beginEndStepPct: [number, number];
  controlMode: 'balanced' | 'more_prompt' | 'more_control' | 'unbalanced' | null;
  /** The resolved model's `cond_in_channels`; required to validate an Anima ControlNet-LLLite layer. */
  modelCondInChannels?: number | null;
  /**
   * The resolved model's `control_architecture` (Qwen-Image ControlNets). `instantx_union` takes the control image
   * only; a Fun union, or a record written before the field existed, also takes the inpainted region.
   */
  modelControlArchitecture?: ModelConfig['control_architecture'] | null;
  /** FLUX InstantX Union only: the mode for the layer's control type; other models and bases ignore it. */
  instantxControlMode?: number | null;
}

/** Kind support is separate from control-mode/model compatibility. */
export { isControlKindSupportedForBase } from './controlValidation';

/** A node feeding an image input through an edge, or a fixed image field when no node produces it. */
export type ImageSource = { node: BackendInvocationContract; field: string } | { image_name: string };

/**
 * What the canvas inpaint and outpaint graphs regenerate: the image the denoise encodes, at processing size, and the
 * canvas mask as uploaded (white = keep). Adapters that condition on the region read both.
 */
export interface CanvasInpaintSources {
  image: ImageSource;
  mask: ImageSource;
}

/** Feeds `field` of `node` from `source`: an edge from the producing node, or the fixed image field. */
const feedImage = (
  graph: BackendGraphContract,
  node: BackendInvocationContract,
  field: string,
  source: ImageSource
): void => {
  if ('node' in source) {
    addEdge(graph, source.node, source.field, node, field);
  } else {
    node[field] = source;
  }
};

export interface AddControlLayersOptions {
  /** The main model base — selects the adapter nodes and support. */
  base: SupportedGenerateBase;
  /** The family's base denoise, which every control adapter feeds. */
  denoise: BackendInvocationContract;
  /**
   * The main model variant (a FLUX `dev_fill` blocks Control LoRA; a Qwen-Image `edit` blocks its control; FLUX.2's
   * control needs `dev`).
   */
  modelVariant?: string;
  /** The valid, resolved control layers to graft (in document order). */
  layers: readonly ControlLayerGraphInput[];
  /**
   * Present when the canvas compiles in inpaint or outpaint mode. The Qwen-Image and FLUX.2 control nodes also
   * condition on the inpainted region and take them, except an InstantX Qwen-Image union; the other kinds ignore them.
   */
  inpaint?: CanvasInpaintSources;
  /** The family's latent space and denoise size; a Krea-2 Control LoRA encodes its control image with them. */
  latents: FamilyLatentSpace | null;
  denoiseSize: FamilyGraph['denoiseSize'];
  /** The prompt encoders a MOSS-Image edit LoRA's reference also feeds (see `FamilyGraph.referenceEncoders`). */
  referenceEncoders?: FamilyGraph['referenceEncoders'];
}

/**
 * The Fun-ControlNet-Union nodes (`qwen_image_control`, `flux2_control`): the control image, plus the region being
 * regenerated when the canvas inpaints or outpaints (not for an InstantX Qwen-Image union, which conditions on the
 * control image alone), wired straight to the denoise's single `control` field. Validation admits one per generation,
 * so there is no collector.
 */
const addFunUnionControl = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract,
  layer: ControlLayerGraphInput,
  type: 'qwen_image_control' | 'flux2_control',
  inpaint: CanvasInpaintSources | undefined
): void => {
  const node = addNode(graph, {
    begin_step_percent: layer.beginEndStepPct[0],
    control_context_scale: layer.weight,
    control_model: layer.model,
    end_step_percent: layer.beginEndStepPct[1],
    id: `${type}_${layer.id}`,
    image: { image_name: layer.imageName },
    type,
  });
  if (inpaint && layer.modelControlArchitecture !== 'instantx_union') {
    // The Fun union's inpainting condition; InstantX's Qwen-Image union has no input for one. The canvas mask is
    // white = keep and the node wants white = regenerate, so `img_lerp` 255 → 0 inverts it first, as the Anima
    // inpaint adapter does.
    const invertMask = addNode(graph, {
      id: `${type}_mask_${layer.id}`,
      max: 0,
      min: 255,
      type: 'img_lerp',
    });
    feedImage(graph, invertMask, 'image', inpaint.mask);
    feedImage(graph, node, 'inpaint_image', inpaint.image);
    addEdge(graph, invertMask, 'image', node, 'inpaint_mask');
  }
  addEdge(graph, node, 'control', denoise, 'control');
};

/**
 * Krea-2's Control LoRA conditions on the control image's latents, encoded with the graph's VAE at exactly the denoise
 * size (the denoise refuses any other), so the encode resizes the image to it.
 */
const addKrea2ControlLora = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract,
  layer: ControlLayerGraphInput,
  latents: FamilyLatentSpace | null,
  size: FamilyGraph['denoiseSize']
): void => {
  // `krea2_denoise` turns a weight-0 Control LoRA off, so its encode would be wasted work.
  if (layer.weight === 0) {
    return;
  }
  if (!latents) {
    throw new Error('A Krea-2 Control LoRA needs the graph VAE to encode its control image.');
  }
  const encode = addNode(graph, {
    height: size.height,
    id: `control_lora_i2l_${layer.id}`,
    image: { image_name: layer.imageName },
    type: latents.encodeType,
    width: size.width,
  });
  addEdge(graph, latents.vae.node, latents.vae.field, encode, 'vae');
  const node = addNode(graph, {
    id: `control_lora_${layer.id}`,
    lora: layer.model,
    type: 'krea2_control_lora',
    weight: layer.weight,
  });
  addEdge(graph, encode, 'latents', node, 'control_latents');
  addEdge(graph, node, 'control_lora', denoise, 'control_lora');
};

/**
 * A MOSS-Image edit LoRA reads its reference twice: as latents beside the image, encoded at exactly the denoise size
 * (a smaller reference leaves the image's edges uncontrolled), and as a picture every prompt encoder reads.
 */
const addMossImageEditLora = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract,
  layer: ControlLayerGraphInput,
  latents: FamilyLatentSpace | null,
  size: FamilyGraph['denoiseSize'],
  referenceEncoders: FamilyGraph['referenceEncoders']
): void => {
  // `moss_image_denoise` turns a weight-0 edit LoRA off, so encoding and reading the reference would be wasted work.
  if (layer.weight === 0) {
    return;
  }
  if (!latents || !referenceEncoders?.length) {
    throw new Error('A MOSS-Image edit LoRA needs the graph VAE and prompt encoders to read its reference.');
  }
  const referenceImages = [{ image_name: layer.imageName }];
  const node = addNode(graph, {
    begin_step_percent: layer.beginEndStepPct[0],
    end_step_percent: layer.beginEndStepPct[1],
    height: size.height,
    id: `moss_image_edit_lora_${layer.id}`,
    lora: layer.model,
    reference_images: referenceImages,
    type: 'moss_image_edit_lora',
    weight: layer.weight,
    width: size.width,
  });
  addEdge(graph, latents.vae.node, latents.vae.field, node, 'vae');
  addEdge(graph, node, 'edit_lora', denoise, 'edit_lora');
  for (const encoder of referenceEncoders) {
    encoder.reference_images = referenceImages;
  }
};

/**
 * The one collector every Anima ControlNet-LLLite adapter joins. `anima_denoise.control_lllite` takes one field or a
 * list, and the denoiser applies each model once, so control layers and the canvas inpaint adapter share it.
 */
export const getOrAddLliteCollector = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract
): BackendInvocationContract => {
  const existing = graph.nodes[LLLITE_COLLECTOR_NODE_ID];
  if (existing) {
    return existing;
  }
  const collector = addNode(graph, { id: LLLITE_COLLECTOR_NODE_ID, type: 'collect' });
  addEdge(graph, collector, 'collection', denoise, 'control_lllite');
  return collector;
};

const controlNetNodeType = (base: string): string => (base === 'flux' ? 'flux_controlnet' : 'controlnet');

/** Validate defensively through the shared policy before graph wiring. */
export const addControlLayers = (graph: BackendGraphContract, options: AddControlLayersOptions): void => {
  const { base, denoise, denoiseSize, inpaint, latents, layers, modelVariant, referenceEncoders } = options;

  let controlNetCollector: BackendInvocationContract | null = null;
  let t2iAdapterCollector: BackendInvocationContract | null = null;
  const validate = createControlValidationSequence({ base, variant: modelVariant });

  const ensureControlNetCollector = (): BackendInvocationContract => {
    if (!controlNetCollector) {
      controlNetCollector = addNode(graph, { id: 'control_net_collector', type: 'collect' });
      addEdge(graph, controlNetCollector, 'collection', denoise, 'control');
    }
    return controlNetCollector;
  };

  const ensureT2iAdapterCollector = (): BackendInvocationContract => {
    if (!t2iAdapterCollector) {
      t2iAdapterCollector = addNode(graph, { id: 't2i_adapter_collector', type: 'collect' });
      addEdge(graph, t2iAdapterCollector, 'collection', denoise, 't2i_adapter');
    }
    return t2iAdapterCollector;
  };

  for (const layer of layers) {
    const reason = validate({
      adapterModel: { ...layer.model, cond_in_channels: layer.modelCondInChannels },
      beginEndStepPct: layer.beginEndStepPct,
      kind: layer.kind,
      weight: layer.weight,
    });
    if (reason) {
      throw new Error(`Invalid control layer: ${reason}`);
    }

    if (layer.kind === 'controlnet') {
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        control_model: layer.model,
        control_weight: layer.weight,
        end_step_percent: layer.beginEndStepPct[1],
        id: `control_net_${layer.id}`,
        image: { image_name: layer.imageName },
        resize_mode: 'just_resize',
        type: controlNetNodeType(base),
        // FLUX ControlNet has no control_mode; SD-family carries it. A FLUX union model takes its InstantX mode.
        ...(base === 'flux'
          ? typeof layer.instantxControlMode === 'number'
            ? { instantx_control_mode: layer.instantxControlMode }
            : {}
          : { control_mode: layer.controlMode ?? 'balanced' }),
      });
      addEdge(graph, node, 'control', ensureControlNetCollector(), 'item');
    } else if (layer.kind === 't2i_adapter') {
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        end_step_percent: layer.beginEndStepPct[1],
        id: `t2i_adapter_${layer.id}`,
        image: { image_name: layer.imageName },
        resize_mode: 'just_resize',
        t2i_adapter_model: layer.model,
        type: 't2i_adapter',
        weight: layer.weight,
      });
      addEdge(graph, node, 't2i_adapter', ensureT2iAdapterCollector(), 'item');
    } else if (layer.kind === 'control_lora' && base === 'krea-2') {
      addKrea2ControlLora(graph, denoise, layer, latents, denoiseSize);
    } else if (layer.kind === 'control_lora') {
      const node = addNode(graph, {
        id: `control_lora_${layer.id}`,
        image: { image_name: layer.imageName },
        lora: layer.model,
        type: 'flux_control_lora_loader',
        weight: layer.weight,
      });
      addEdge(graph, node, 'control_lora', denoise, 'control_lora');
    } else if (layer.kind === 'anima_lllite') {
      // No mask: a control layer supplies a control image, and validation admits only 3-channel adapters.
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        control_model: layer.model,
        end_step_percent: layer.beginEndStepPct[1],
        id: `anima_lllite_${layer.id}`,
        image: { image_name: layer.imageName },
        type: 'anima_lllite',
        weight: layer.weight,
      });
      addEdge(graph, node, 'control', getOrAddLliteCollector(graph, denoise), 'item');
    } else if (layer.kind === 'qwen_image_control' || layer.kind === 'flux2_control') {
      addFunUnionControl(graph, denoise, layer, layer.kind, inpaint);
    } else if (layer.kind === 'moss_image_edit_lora') {
      addMossImageEditLora(graph, denoise, layer, latents, denoiseSize, referenceEncoders);
    } else {
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        control_context_scale: layer.weight,
        control_model: layer.model,
        end_step_percent: layer.beginEndStepPct[1],
        id: `z_image_control_${layer.id}`,
        image: { image_name: layer.imageName },
        type: 'z_image_control',
      });
      addEdge(graph, node, 'control', denoise, 'control');
    }
  }
};
