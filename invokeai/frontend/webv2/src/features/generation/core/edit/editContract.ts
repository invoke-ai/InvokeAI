import type { FamilyPipelineSettings } from '@features/generation/core/familyGraph';
import type { GenerationIssue } from '@features/generation/core/generationIssues';
import type {
  GenerateReferenceImage,
  GenerateReferenceImageConfig,
  GenerateSettings,
  ImageWithDims,
  MainModelConfig,
} from '@features/generation/core/types';

import {
  createReferenceImageId,
  type EditBase,
  getDefaultGenerateSettings,
  getGenerationDimensions,
  getGenerationValidationIssues,
  getInstructionEditSupport,
  isEditBase,
} from '@features/generation/core/baseGenerationPolicies';
import { calculateNewSize } from '@features/generation/core/settings';

import type { EditBox } from './editBoxes';

/**
 * What Edit knows of a family without building its graph. Eager, so the panel can validate and label before the lazy
 * graph chunk loads; `compileEditGraph` adds each family's builder.
 */
interface EditFamilyInfo {
  /** The `generation_mode` the result's metadata records. */
  mode: string;
  /** The reference type Generate records for this family, which a recall restores into Generate's list. */
  refType: GenerateReferenceImageConfig['type'];
  /** What the model calls the image in an instruction, where that is not Edit's "Image N" (one-based). */
  referenceTag?: (imageNumber: number) => string;
}

/** An entry per base in `EDIT_BASES`; a base added there fails to compile until it is described here. */
export const EDIT_FAMILY_INFO: Record<EditBase, EditFamilyInfo> = {
  flux2: { mode: 'flux2_edit', refType: 'flux2_reference_image' },
  // FLUX.3 reads `<ref_image_0>`, `<ref_image_1>`, ... in the order the references are connected.
  flux3: {
    mode: 'flux3_edit',
    refType: 'flux2_reference_image',
    referenceTag: (imageNumber) => `<ref_image_${imageNumber - 1}>`,
  },
  // The reference pipeline names the images `<Picture 1>`, `<Picture 2>`, ... in the order they are passed; the encoder
  // prepends the same "Picture i: " label to each.
  'minimax-h3-image': {
    mode: 'minimax_h3_image_edit',
    refType: 'minimax_h3_image_reference_image',
    referenceTag: (imageNumber) => `<Picture ${imageNumber}>`,
  },
  // Only the edit variant (`requires_variant`); Generate records the same reference type for its own Qwen-Edit graph.
  'qwen-image': { mode: 'qwen_image_edit', refType: 'qwen_image_reference_image' },
  'qwen-image-2-1': { mode: 'qwen_image_2_1_edit', refType: 'qwen_image_2_1_reference_image' },
};

/** The settings an edit step reads; prompt and seed enter at submission through the graph's `positive_prompt` and `seed` nodes. */
export type EditGraphSettings = FamilyPipelineSettings &
  Pick<GenerateSettings, 'qwen3VLVisionTowerModel' | 'qwenImageEncoderQuantization' | 'qwenImageShift'>;

/** Every field the edit graph reads; the record type fails to compile until a new pipeline setting is placed here. */
export const EDIT_SETTINGS = {
  cfgRescaleMultiplier: true,
  cfgScale: true,
  clipEmbedModel: true,
  clipSkip: true,
  componentSourceModel: true,
  loras: true,
  mistralEncoderModel: true,
  qwen35EncoderModel: true,
  qwen3EncoderModel: true,
  qwen3VLEncoderModel: true,
  qwen3VLVisionTowerModel: true,
  qwenImageEncoderQuantization: true,
  qwenImageShift: true,
  qwenVLEncoderModel: true,
  scheduler: true,
  steps: true,
  t5EncoderModel: true,
  vae: true,
  vaePrecision: true,
} as const satisfies Record<keyof EditGraphSettings, true>;

/** Only what the edit graph reads, so a wider object (Generate's settings) never reaches the validator or the graph. */
export const pickEditSettings = (settings: EditGraphSettings): EditGraphSettings =>
  Object.fromEntries(
    Object.keys(EDIT_SETTINGS).map((key) => [key, settings[key as keyof EditGraphSettings]])
  ) as unknown as EditGraphSettings;

/** The source and its references as the family's reference images, the source first. */
export const getEditReferenceImages = (base: EditBase, images: readonly ImageWithDims[]): GenerateReferenceImage[] =>
  images.map((image) => ({
    config: { image: { original: { image } }, type: EDIT_FAMILY_INFO[base].refType } as GenerateReferenceImageConfig,
    id: createReferenceImageId(),
    isEnabled: true,
  }));

/** Generate's wording of a refusal, reworded for Edit: its own name, and its images counted with the one being edited. */
export const toEditMessage = (message: string): string =>
  message
    .replace(/^Generate /, 'Edit ')
    .replace(
      /^(.+) supports at most (\d+) reference images?\. Turn off or remove the extra ones\.$/,
      '$1 takes at most $2 reference images, the image you edit counted as one. Remove the extra references.'
    );

/**
 * What Generate would refuse for this step: the size, the references and the components the loader needs. One check
 * for the panel before Send and for the compiler, so what Send allows is what compiles. Empty for a model Edit cannot
 * run (the callers name that themselves).
 */
export const getEditValidationIssues = ({
  boxes,
  images,
  mask,
  model,
  settings,
  size,
}: {
  model: MainModelConfig;
  settings: EditGraphSettings;
  /** The source first, then the references. */
  images: readonly ImageWithDims[];
  /** The area the step may change, painted over the source. */
  mask?: { width: number; height: number } | null;
  /** Elements placed with boxes on the source (FLUX.3 only). */
  boxes?: readonly EditBox[] | null;
  /** Without it the model's default size, which is on its grid. */
  size?: { width: number; height: number };
}): GenerationIssue[] => {
  if (!getInstructionEditSupport(model) || !isEditBase(model.base)) {
    return [];
  }

  const defaults = getDefaultGenerateSettings(model);
  const issues = getGenerationValidationIssues(model, {
    ...defaults,
    ...pickEditSettings(settings),
    ...(size ?? { height: defaults.height, width: defaults.width }),
    referenceImages: getEditReferenceImages(model.base, images),
  }).map((issue) => ({ ...issue, message: toEditMessage(issue.message) }));
  const source = images[0];

  // The mask is scaled with the source to the result's size, so it must cover the source pixel for pixel.
  if (mask && source && (mask.width !== source.width || mask.height !== source.height)) {
    issues.push({
      id: 'edit-mask-size',
      message: 'The painted area does not match the image being edited. Paint it again.',
      target: { section: 'model' },
    });
  }

  const hasBoxes = Boolean(boxes?.length);

  if (hasBoxes && model.base !== 'flux3') {
    issues.push({
      id: 'edit-boxes-model',
      message: 'Only FLUX.3 Klein places elements with boxes. Remove the boxes or pick a FLUX.3 Klein model.',
      target: { section: 'model' },
    });
  }

  const undescribed = boxes?.find((box) => !box.description.trim());

  if (undescribed) {
    issues.push({
      id: 'edit-boxes-description',
      message: `Describe ${undescribed.id} in the boxes.`,
      target: { section: 'model' },
    });
  }

  const unplaced = boxes?.find((box) => box.action === 'move' && !box.target);

  if (unplaced) {
    issues.push({
      id: 'edit-boxes-target',
      message: `Draw where ${unplaced.id} moves to.`,
      target: { section: 'model' },
    });
  }

  // The kept area is the source scaled to the result, so another shape would stretch it; boxes sit on a grid that
  // stretches with the image. Only the grid rounding of the automatic size may change the shape: each side is off by at
  // most one grid step.
  if ((mask || hasBoxes) && source && size) {
    const { grid } = getGenerationDimensions(model);
    const drift = Math.abs(size.width * source.height - size.height * source.width) / (source.width * size.height);

    if (drift > grid / size.width + grid / size.height) {
      issues.push(
        mask
          ? {
              id: 'edit-mask-aspect',
              message:
                'With a painted area the result keeps the shape of the image being edited. Set the output size to automatic or to the same aspect ratio.',
              target: { section: 'dimensions' },
            }
          : {
              id: 'edit-boxes-aspect',
              message:
                'With boxes the result keeps the shape of the image being edited. Set the output size to automatic or to the same aspect ratio.',
              target: { section: 'dimensions' },
            }
      );
    }
  }

  return issues;
};

/**
 * How a masked step blends into the kept area: the Canvas compositing defaults (coherence band and paste-back fade),
 * which Edit does not expose.
 */
export const EDIT_MASK_COMPOSITING = {
  coherenceEdgeSize: 16,
  coherenceMinDenoise: 0,
  coherenceMode: 'Gaussian Blur',
  maskBlur: 16,
} as const;

/**
 * The size an edit result takes from a source image: its aspect ratio at the model's ideal area on the model's grid,
 * whether the source is larger or smaller.
 */
export const fitToOptimalArea = (
  source: { width: number; height: number },
  model: Pick<MainModelConfig, 'base' | 'type' | 'variant'>
): { width: number; height: number } => {
  const { grid, max, optimal } = getGenerationDimensions(model);

  return calculateNewSize(source.width / source.height, optimal * optimal, grid, max);
};
