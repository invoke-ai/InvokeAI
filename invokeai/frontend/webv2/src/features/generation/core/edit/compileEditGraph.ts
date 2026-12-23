import type {
  BackendGraphContract,
  BackendInvocationContract,
  GenerationProjectSettings,
} from '@features/generation/core/contracts';
import type { FamilyLatentSpace, FamilyPipelineInput, GraphOutput } from '@features/generation/core/familyGraph';
import type { CompiledGenerateGraph, ImageWithDims, MainModelConfig } from '@features/generation/core/types';

import {
  type EditBase,
  getGenerationDimensions,
  getInstructionEditSupport,
} from '@features/generation/core/baseGenerationPolicies';
import {
  addFluxKontextImages,
  addFlux3ReferenceImages,
  addQwenImage21ReferenceImages,
  buildFlux2Pipeline,
  buildFlux3Pipeline,
  buildMiniMaxH3ImagePipeline,
  MINIMAX_H3_IMAGE_RECORD,
  buildQwenImage21Pipeline,
  buildQwenImagePipeline,
} from '@features/generation/core/graph';
import {
  addEdge,
  addMetadata,
  addNode,
  addOutputPostprocessors,
  toGraphContract,
} from '@features/generation/core/graphBuilder';
import { addGradientDenoiseMask, addMaskPasteBack } from '@features/generation/core/maskCompositing';
import { getMiniMaxH3ImageCanvasSize } from '@features/generation/core/minimaxH3ImageCanvas';

import { type EditBox, toEditBoxRows } from './editBoxes';
import {
  EDIT_FAMILY_INFO,
  EDIT_MASK_COMPOSITING,
  type EditGraphSettings,
  getEditReferenceImages,
  getEditValidationIssues,
  pickEditSettings,
} from './editContract';
import { addQwenImageEditReferences } from './qwenImageEditReferences';

export { type EditGraphSettings } from './editContract';

export interface EditGraphInput {
  model: MainModelConfig;
  settings: EditGraphSettings;
  /** The image being edited; the model reads it as reference image 1. */
  source: ImageWithDims;
  /** Further references in order, after the source. */
  referenceImages: readonly ImageWithDims[];
  /**
   * Limits the step to an area of the source: an opaque grayscale image at the source's size, white = keep, black =
   * change. The rest of the result is the source, pasted back over the decode.
   */
  mask?: ImageWithDims | null;
  /** FLUX.3 only: elements placed with boxes, which the submission writes into the prompt (`composeEditBoxPrompt`). */
  boxes?: readonly EditBox[];
  /** The size of the result, on the model's grid. */
  size: { width: number; height: number };
  projectSettings: GenerationProjectSettings;
  randDevice?: string;
}

interface EditFamilyInput {
  model: MainModelConfig;
  settings: EditGraphSettings;
  size: { width: number; height: number };
  /** The source first, then the references, as the model reads them. */
  images: readonly ImageWithDims[];
  /** A mask limits the step (`addEditMask` adds it after the family's graph). */
  masked: boolean;
  useCpuNoise: boolean;
}

/** A family's graph before its metadata record is added. */
interface EditFamilyGraph {
  graph: BackendGraphContract;
  /** The decode node whose image is the result. */
  output: BackendInvocationContract;
  /** The denoise a mask pins and the latent space the source is encoded into for it. */
  denoise: BackendInvocationContract;
  latents: FamilyLatentSpace;
  /** The size the denoise runs at where it is not the result's: the decode is resized to the result's size. */
  denoiseSize?: { width: number; height: number };
  /** `output`, or an upstream node that passes the record on to it (Qwen-Image 2.1's denoise adds its own keys). */
  metadataNode: BackendInvocationContract;
  /** The family's keys of the metadata record. */
  metadata: Record<string, unknown>;
  /** What the submission sends the negative prompt node, which the record keeps (Edit has no negative prompt field). */
  negativePrompt?: string;
}

interface EditFamily {
  /** The family's text-to-image pipeline with the references added, started from noise. */
  build: (input: EditFamilyInput) => EditFamilyGraph;
}

const toPipelineInput = ({ model, settings, size, useCpuNoise }: EditFamilyInput): FamilyPipelineInput => ({
  denoiseSize: size,
  denoisingStart: 0,
  model,
  multiDiffusion: null,
  output: { id: 'canvas_output', isIntermediate: false },
  settings,
  useCpuNoise,
  vaeTileSize: null,
});

/** An entry per base in `EDIT_BASES`; a base added there fails to compile until it has its family here. */
const EDIT_FAMILIES: Record<EditBase, EditFamily> = {
  flux2: {
    build: (input) => {
      // With a denoise mask the FLUX.2 denoise steps manual Euler whatever scheduler it is given; the graph and the
      // record state the Euler it runs rather than a scheduler it ignores.
      const pipeline = buildFlux2Pipeline(
        toPipelineInput(input.masked ? { ...input, settings: { ...input.settings, scheduler: 'euler' } } : input)
      );

      addFluxKontextImages(
        pipeline.graph,
        input.images.map((image) => image.image_name),
        pipeline.denoise,
        'flux2_reference_image'
      );

      return {
        denoise: pipeline.denoise,
        graph: pipeline.graph,
        latents: pipeline.latents,
        metadata: input.masked ? { scheduler: 'euler' } : {},
        metadataNode: pipeline.output,
        output: pipeline.output,
      };
    },
  },
  flux3: {
    build: (input) => {
      const pipeline = buildFlux3Pipeline(toPipelineInput(input));
      const { denoise, graph, latents, output } = pipeline;

      addFlux3ReferenceImages(
        graph,
        { ...pipeline, upsamplerModel: null },
        input.images.map((image) => image.image_name)
      );

      return {
        denoise,
        graph,
        latents,
        metadata: {
          // FLUX.3 offers no scheduler: its denoise node always runs the reference Euler sampler.
          scheduler: 'euler',
        },
        metadataNode: output,
        output,
      };
    },
  },
  'minimax-h3-image': {
    build: (input) => {
      // As in Generate: a size below the model's minimum area is denoised on a larger canvas at its aspect and the
      // decode is resized back, so the result keeps the size the user sees.
      const { grid, max } = getGenerationDimensions(input.model);
      const denoiseSize = getMiniMaxH3ImageCanvasSize(input.size, grid, max);
      const pipeline = buildMiniMaxH3ImagePipeline(
        { ...toPipelineInput(input), denoiseSize },
        {
          // The source is Picture 1.
          referenceImages: input.images.map((image) => ({ image_name: image.image_name })),
          resultSize: input.size,
        }
      );
      const { denoise, graph, latents, output } = pipeline;

      return {
        denoise,
        denoiseSize,
        graph,
        latents,
        metadata: MINIMAX_H3_IMAGE_RECORD,
        // The denoise records its own mode, steps and LoRAs on top of this record, so metadata passes through it.
        metadataNode: denoise,
        output,
      };
    },
  },
  'qwen-image': {
    build: (input) => {
      const { settings } = input;
      // The result takes the source's aspect at the model's ideal area on its 16 grid (`size`). diffusers' Edit Plus
      // pipeline derives its default size from the last image instead; Edit deliberately follows the source.
      const pipeline = buildQwenImagePipeline(toPipelineInput(input), {
        // The Lightning LoRAs run at a fixed shift; null keeps the node's size-derived one.
        denoiseFields: settings.qwenImageShift === null ? {} : { shift: settings.qwenImageShift },
        encoderFields: {
          // The multi-image Edit Plus path: "Picture N" labels, each image at the 384-pixel condition size.
          reference_template: 'edit_plus',
          ...(settings.qwenImageEncoderQuantization === 'none'
            ? {}
            : { quantization: settings.qwenImageEncoderQuantization }),
        },
      });
      const { denoise, graph, latents, modelLoader, negativeEncoder, output, positiveEncoder } = pipeline;

      addQwenImageEditReferences(graph, { denoise, modelLoader, negativeEncoder, positiveEncoder }, input.images);

      return {
        denoise,
        graph,
        latents,
        // Edit has no negative prompt; like diffusers' examples the negative side is a single space.
        negativePrompt: ' ',
        metadata: {
          qwen_image_quantization: settings.qwenImageEncoderQuantization,
          qwen_image_shift: settings.qwenImageShift ?? 'auto',
          scheduler: undefined,
        },
        metadataNode: output,
        output,
      };
    },
  },
  'qwen-image-2-1': {
    build: (input) => {
      const pipeline = buildQwenImage21Pipeline(toPipelineInput(input), {
        visionTower: input.settings.qwen3VLVisionTowerModel,
      });
      const { conditionings, denoise, graph, latents, modelLoader, output } = pipeline;

      addQwenImage21ReferenceImages(
        graph,
        { conditionings, denoise, modelLoader },
        input.images.map((image) => ({ image_name: image.image_name }))
      );

      return {
        denoise,
        graph,
        latents,
        metadata: {},
        // The denoise adds its prefix-cache mode to the record, so metadata passes through it.
        metadataNode: denoise,
        output,
      };
    },
  },
};

/** The image at `size`, through a resize where it is another size. */
const atSize = (
  graph: BackendGraphContract,
  id: string,
  image: ImageWithDims,
  size: { width: number; height: number }
): GraphOutput | { image_name: string } =>
  image.width === size.width && image.height === size.height
    ? { image_name: image.image_name }
    : {
        field: 'image',
        node: addNode(graph, {
          height: size.height,
          id,
          image: { image_name: image.image_name },
          type: 'img_resize',
          width: size.width,
        }),
      };

/**
 * Limits the step to the mask: the source, at the denoise's size, is encoded as its start latents, the mask pins them
 * outside the painted area while the denoise still starts from noise inside it, and the decode is pasted back over the
 * source with a faded edge, so the kept area stays the source's pixels. Where the denoise runs on a larger canvas than
 * the result, the paste-back works at the result's size.
 */
const addEditMask = (
  graph: BackendGraphContract,
  { denoise, latents }: Pick<EditFamilyGraph, 'denoise' | 'latents'>,
  {
    denoiseSize,
    mask,
    size,
    source,
  }: {
    denoiseSize: { width: number; height: number };
    mask: ImageWithDims;
    size: { width: number; height: number };
    source: ImageWithDims;
  }
): void => {
  const sourceAtDenoise = atSize(graph, 'edit_resize_source', source, denoiseSize);
  const maskAtDenoise = atSize(graph, 'edit_resize_mask', mask, denoiseSize);
  const isCanvas = denoiseSize.width !== size.width || denoiseSize.height !== size.height;
  const encode = addNode(graph, {
    id: 'edit_i2l',
    ...('node' in sourceAtDenoise ? {} : { image: sourceAtDenoise }),
    type: latents.encodeType,
    ...(latents.fp32 === undefined ? {} : { fp32: latents.fp32 }),
  });

  if ('node' in sourceAtDenoise) {
    addEdge(graph, sourceAtDenoise.node, sourceAtDenoise.field, encode, 'image');
  }
  addEdge(graph, latents.vae.node, latents.vae.field, encode, 'vae');
  addEdge(graph, encode, 'latents', denoise, 'latents');

  const gradientMask = addGradientDenoiseMask(graph, {
    coherence: EDIT_MASK_COMPOSITING,
    denoise,
    image: sourceAtDenoise,
    latents,
    mask: maskAtDenoise,
  });

  addMaskPasteBack(graph, {
    base: isCanvas ? atSize(graph, 'edit_resize_base', source, size) : sourceAtDenoise,
    fadeSizePx: EDIT_MASK_COMPOSITING.maskBlur,
    isIntermediate: false,
    mask: { field: 'expanded_mask_area', node: gradientMask },
    outputOnlyMaskedRegions: false,
    // The faded mask is made at the denoise's size; the decode is already the result's.
    ...(isCanvas ? { resizeMaskTo: size } : {}),
  });
};

/**
 * The instruction-edit graph: the family's text-to-image pipeline with the source and references as the family's
 * reference conditioning, started from noise. The variants of one step are submission batches over this single graph.
 * Results are saved images (never intermediates), which the edit tree refers to by name; the board is the queue item's.
 */
export const compileEditGraph = ({
  boxes = [],
  mask = null,
  model,
  projectSettings,
  randDevice = projectSettings.useCpuNoise ? 'cpu' : 'cuda',
  referenceImages,
  settings: given,
  size,
  source,
}: EditGraphInput): CompiledGenerateGraph => {
  const support = getInstructionEditSupport(model);

  if (!support) {
    throw new Error(`${model.name} cannot edit images from instructions.`);
  }

  if (support.img2imgStart) {
    throw new Error(`${model.name} starts editing from the source latent, which Edit does not support yet.`);
  }

  const family = EDIT_FAMILIES[model.base as EditBase];
  const { mode } = EDIT_FAMILY_INFO[model.base as EditBase];
  const settings = pickEditSettings(given);
  const images = [source, ...referenceImages];
  const [invalid] = getEditValidationIssues({ boxes, images, mask, model, settings, size });

  if (invalid) {
    throw new Error(invalid.message);
  }

  const runtimeProjectSettings = { ...projectSettings, randDevice };
  const { denoise, denoiseSize, graph, latents, metadata, metadataNode, negativePrompt, output } = family.build({
    images,
    masked: mask !== null,
    model,
    settings,
    size,
    useCpuNoise: projectSettings.useCpuNoise,
  });

  addMetadata(
    graph,
    metadataNode,
    { ...settings, ...size, seamlessXAxis: false, seamlessYAxis: false },
    model,
    mode,
    runtimeProjectSettings,
    {
      ...metadata,
      edit_source_image_name: source.image_name,
      ...(mask ? { edit_mask_image_name: mask.image_name } : {}),
      // The table the prompt ends with, so recall into Edit restores the boxes and the instruction without it.
      ...(boxes.length ? { edit_boxes: toEditBoxRows(boxes) } : {}),
      // The source first, as the model reads it. Generate recalls the run from these, exactly for the families whose
      // Generate graph reads references the way Edit does; for `qwen_image_edit` only approximately, since Generate's
      // Qwen-Edit graph uses the older single-reference layout.
      ref_images: getEditReferenceImages(model.base as EditBase, images),
    }
  );

  if (metadataNode !== output) {
    addEdge(graph, metadataNode, 'metadata', output, 'metadata');
  }

  // After the record reaches the decode, so the composite that takes over the output takes the record with it.
  if (mask) {
    addEditMask(graph, { denoise, latents }, { denoiseSize: denoiseSize ?? size, mask, size, source });
  }

  addOutputPostprocessors(graph, runtimeProjectSettings, false);

  return {
    backendGraph: graph,
    graph: toGraphContract(graph, `${model.name} edit`),
    ...(negativePrompt === undefined ? {} : { negativePrompt }),
    negativePromptNodeId: 'negative_prompt',
    positivePromptNodeId: 'positive_prompt',
    seedNodeId: 'seed',
  };
};

export { fitToOptimalArea } from './editContract';
