/** How an inpaint denoise starts and blends: shared by the Canvas and by Generate's redraw of found objects. */

import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/core/contracts';
import type { FamilyLatentSpace } from '@features/generation/core/familyGraph';
import type { GenerateModelConfig } from '@features/generation/core/types';

import { getDenoisingStartClipping } from '@features/generation/core/baseGenerationPolicies';
import { addEdge, addNode } from '@features/generation/core/graphBuilder';
import { isFluxFillModel } from '@features/models/architectures';

import type { CanvasCompositingSettings } from './types';

type CoherenceSettings = Pick<CanvasCompositingSettings, 'coherenceEdgeSize' | 'coherenceMinDenoise' | 'coherenceMode'>;

export const DEFAULT_CANVAS_COHERENCE = {
  coherenceEdgeSize: 16,
  coherenceMinDenoise: 0,
  coherenceMode: 'Gaussian Blur',
} as const satisfies CoherenceSettings;

/** Sigma-clipping families start at 1 - strength^0.2; FLUX Fill at 0; others at 1 - strength. */
export const canvasDenoisingStart = (model: GenerateModelConfig, strength: number): number => {
  if (isFluxFillModel(model)) {
    return 0;
  }
  const clipping = getDenoisingStartClipping(model);
  if (clipping?.kind === 'sigma') {
    return 1 - strength ** 0.2;
  }
  return Math.min(1 - strength, clipping?.maxStart ?? 1);
};

type NodeOutput = { node: BackendInvocationContract; field: string };

/** Gives the denoise its gradient mask. Image and mask each come from a node output or are named literally. */
export const addDenoiseMask = (
  graph: BackendGraphContract,
  {
    coherence,
    denoise,
    id,
    image,
    latents,
    mask,
  }: {
    coherence: CoherenceSettings;
    denoise: BackendInvocationContract;
    id: string;
    image: NodeOutput | { image_name: string };
    latents: FamilyLatentSpace;
    mask: NodeOutput | { image_name: string } | undefined;
  }
): BackendInvocationContract => {
  const gradientMask = addNode(graph, {
    coherence_mode: coherence.coherenceMode,
    edge_radius: coherence.coherenceEdgeSize,
    ...(latents.fp32 === undefined ? {} : { fp32: latents.fp32 }),
    id,
    ...('node' in image ? {} : { image }),
    minimum_denoise: coherence.coherenceMinDenoise,
    type: 'create_gradient_mask',
    ...(mask && !('node' in mask) ? { mask } : {}),
  });

  if (mask && 'node' in mask) {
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
