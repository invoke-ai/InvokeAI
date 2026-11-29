/**
 * The masked-regeneration tail Canvas inpaint and masked Edit steps share. Masks follow the backend's convention: an
 * opaque grayscale image, white = keep, black = regenerate (`create_gradient_mask` reads it in mode L, so alpha is lost).
 */

import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/core/contracts';
import type { FamilyLatentSpace, GraphOutput } from '@features/generation/core/familyGraph';

import { addEdge, addNode, replaceCanvasOutput } from '@features/generation/core/graphBuilder';

/** A node output feeding an image input, or a fixed image. */
export type MaskImageSource = GraphOutput | { image_name: string };

export interface MaskCoherence {
  coherenceMode: 'Gaussian Blur' | 'Box Blur' | 'Staged';
  coherenceEdgeSize: number;
  coherenceMinDenoise: number;
}

/**
 * Pins `denoise` to the encoded image outside the mask: the gradient mask's denoise mask, with the coherence band around
 * the mask's edge. Returns the gradient mask node; its `expanded_mask_area` is the mask the paste-back reads.
 */
export const addGradientDenoiseMask = (
  graph: BackendGraphContract,
  args: {
    coherence: MaskCoherence;
    denoise: BackendInvocationContract;
    image: MaskImageSource;
    latents: FamilyLatentSpace;
    mask: MaskImageSource;
  }
): BackendInvocationContract => {
  const { coherence, denoise, image, latents, mask } = args;
  const gradientMask = addNode(graph, {
    coherence_mode: coherence.coherenceMode,
    edge_radius: coherence.coherenceEdgeSize,
    ...(latents.fp32 === undefined ? {} : { fp32: latents.fp32 }),
    id: 'create_gradient_mask',
    ...('node' in image ? {} : { image }),
    minimum_denoise: coherence.coherenceMinDenoise,
    type: 'create_gradient_mask',
    ...('node' in mask ? {} : { mask }),
  });

  if ('node' in mask) {
    addEdge(graph, mask.node, mask.field, gradientMask, 'mask');
  }
  if ('node' in image) {
    addEdge(graph, image.node, image.field, gradientMask, 'image');
  }
  addEdge(graph, latents.vae.node, latents.vae.field, gradientMask, 'vae');
  // The optional UNet edge only applies to SD-family models (legacy `isMainModelWithoutUnet`).
  if (latents.unet) {
    addEdge(graph, latents.unet.node, latents.unet.field, gradientMask, 'unet');
  }
  addEdge(graph, gradientMask, 'denoise_mask', denoise, 'denoise_mask');

  return gradientMask;
};

/**
 * Fades the regenerated area and composites the graph's current `canvas_output` over `base` through it, the composite
 * taking over `canvas_output`. `mask` is black where the model generated. The generated image and the faded mask are
 * resized to `resizeGeneratedTo` and `resizeMaskTo` first where given, so both match `base`.
 */
export const addMaskPasteBack = (
  graph: BackendGraphContract,
  args: {
    base: MaskImageSource;
    fadeSizePx: number;
    isIntermediate: boolean;
    mask: MaskImageSource;
    /** Leaves the kept area transparent instead of compositing over `base`. */
    outputOnlyMaskedRegions: boolean;
    resizeGeneratedTo?: { width: number; height: number };
    resizeMaskTo?: { width: number; height: number };
  }
): BackendInvocationContract => {
  const { base, fadeSizePx, isIntermediate, mask, outputOnlyMaskedRegions, resizeGeneratedTo, resizeMaskTo } = args;
  const decoded = graph.nodes.canvas_output;

  if (!decoded) {
    throw new Error('The masked composite could not find the graph output.');
  }

  const expandMask = addNode(graph, {
    fade_size_px: fadeSizePx,
    id: 'expand_mask',
    ...('node' in mask ? {} : { mask }),
    type: 'expand_mask_with_fade',
  });
  if ('node' in mask) {
    addEdge(graph, mask.node, mask.field, expandMask, 'mask');
  }

  let generated: BackendInvocationContract = decoded;
  let outputMask: BackendInvocationContract = expandMask;

  if (resizeGeneratedTo) {
    generated = addNode(graph, {
      height: resizeGeneratedTo.height,
      id: 'canvas_resize_generated_to_bbox',
      is_intermediate: true,
      type: 'img_resize',
      width: resizeGeneratedTo.width,
    });
    addEdge(graph, decoded, 'image', generated, 'image');
  }
  if (resizeMaskTo) {
    outputMask = addNode(graph, {
      height: resizeMaskTo.height,
      id: 'canvas_resize_output_mask_to_bbox',
      is_intermediate: true,
      type: 'img_resize',
      width: resizeMaskTo.width,
    });
    addEdge(graph, expandMask, 'image', outputMask, 'image');
  }

  const { output } = replaceCanvasOutput(
    graph,
    'canvas_l2i',
    outputOnlyMaskedRegions
      ? { invert_mask: true, is_intermediate: isIntermediate, type: 'apply_mask_to_image', use_cache: false }
      : {
          is_intermediate: isIntermediate,
          ...('node' in base ? {} : { layer_base: base }),
          type: 'invokeai_img_blend',
          use_cache: false,
        }
  );
  addEdge(graph, generated, 'image', output, outputOnlyMaskedRegions ? 'image' : 'layer_upper');
  addEdge(graph, outputMask, 'image', output, 'mask');
  if (!outputOnlyMaskedRegions && 'node' in base) {
    addEdge(graph, base.node, base.field, output, 'layer_base');
  }

  return output;
};
