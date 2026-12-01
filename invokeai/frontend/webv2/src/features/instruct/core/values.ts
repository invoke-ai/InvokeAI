import type { GenerateLora, ImageWithDims, MainModelConfig } from '@features/generation/contracts';
import type { EditGraphSettings } from '@features/generation/editGraph';
import type { EditBox, GenerateModelSwitchChange } from '@features/generation/settings';

import {
  EDIT_FAMILY_INFO,
  EDIT_SETTINGS,
  getEditValidationIssues,
  getDefaultGenerateSettings,
  getGenerateModelSelectionResult,
  getInstructionEditSupport,
  isEditBase,
  isMainModelConfig,
  normalizeGenerateSettings,
  parseEditBoxes,
} from '@features/generation/settings';
import { isSeedMode, SEED_MAX } from '@platform/core/seed';

import type { InstructBoxesDraft, InstructMaskDraft, InstructModelCatalogItem, InstructWidgetValues } from './types';

import { addInstructReferences } from './references';

/** A model Edit can run: its base has an edit family, and it edits from instructions starting from noise. */
export const isInstructEditModel = (model: InstructModelCatalogItem | null | undefined): model is MainModelConfig => {
  if (!isMainModelConfig(model)) {
    return false;
  }

  const support = getInstructionEditSupport(model);

  return support !== null && !support.img2imgStart;
};

/**
 * What a model that names its references by a tag is told in an instruction, for Edit's one-based "Image N":
 * FLUX.3 reads `<ref_image_0>`, `<ref_image_1>`, ... in the order the references are connected. Null for the others,
 * which read the instruction as written.
 */
export const getInstructReferenceTag = (model: MainModelConfig | null, imageNumber: number): string | undefined =>
  model && isEditBase(model.base) ? EDIT_FAMILY_INFO[model.base].referenceTag?.(imageNumber) : undefined;

export const getInstructMaxReferenceImages = (model: MainModelConfig | null): number =>
  (model && getInstructionEditSupport(model)?.maxReferenceImages) || 1;

export const INSTRUCT_PIPELINE_KEYS = Object.keys(EDIT_SETTINGS) as (keyof EditGraphSettings)[];

export const MAX_INSTRUCT_VARIANTS = 4;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const pickPipeline = (settings: unknown): EditGraphSettings =>
  Object.fromEntries(
    INSTRUCT_PIPELINE_KEYS.map((key) => [key, (settings as Record<string, unknown>)[key]])
  ) as unknown as EditGraphSettings;

/** The pipeline settings Generate would start the model with. */
export const getDefaultInstructPipeline = (model: MainModelConfig): EditGraphSettings =>
  pickPipeline(getDefaultGenerateSettings(model));

const isImageWithDims = (value: unknown): value is ImageWithDims =>
  isRecord(value) &&
  typeof value.image_name === 'string' &&
  value.image_name.length > 0 &&
  typeof value.width === 'number' &&
  typeof value.height === 'number';

const getBoundedInteger = (value: unknown, fallback: number, min: number, max: number): number =>
  typeof value === 'number' && Number.isFinite(value) ? Math.min(max, Math.max(min, Math.round(value))) : fallback;

const readMaskDraft = (value: unknown): InstructMaskDraft | null =>
  isImageWithDims(value) &&
  isRecord(value) &&
  typeof value.sourceImageName === 'string' &&
  value.sourceImageName.length > 0
    ? { height: value.height, image_name: value.image_name, sourceImageName: value.sourceImageName, width: value.width }
    : null;

const readBoxesDraft = (value: unknown): InstructBoxesDraft | null => {
  if (!isRecord(value) || typeof value.sourceImageName !== 'string' || !value.sourceImageName) {
    return null;
  }

  const boxes = parseEditBoxes(value.boxes);

  return boxes?.length ? { boxes, sourceImageName: value.sourceImageName } : null;
};

export const createDefaultInstructValues = (models: readonly InstructModelCatalogItem[] = []): InstructWidgetValues => {
  const candidates = models.filter(isInstructEditModel);
  const model = candidates.find((candidate) => !candidate.is_missing) ?? candidates[0] ?? null;
  const defaults = model ? getDefaultGenerateSettings(model) : null;

  return {
    boxes: null,
    continueFromNodeId: null,
    height: defaults?.height ?? 1024,
    instruction: '',
    mask: null,
    model,
    references: [],
    seed: 0,
    seedMode: 'random',
    settings: model ? getDefaultInstructPipeline(model) : null,
    sizeMode: 'auto',
    variants: 1,
    width: defaults?.width ?? 1024,
  };
};

/** Reads stored widget values; whatever is missing or malformed takes its default. */
export const normalizeInstructValues = (raw: Record<string, unknown>): InstructWidgetValues => {
  const model = isMainModelConfig(raw.model) ? raw.model : null;
  const defaults = model ? getDefaultGenerateSettings(model) : null;
  const stored = isRecord(raw.settings) ? raw.settings : null;
  // Generate's own reader repairs malformed pipeline values and fills what the stored object lacks.
  const read =
    model && defaults ? normalizeGenerateSettings({ ...defaults, ...stored, model, modelKey: model.key }) : null;

  return {
    boxes: readBoxesDraft(raw.boxes),
    continueFromNodeId:
      typeof raw.continueFromNodeId === 'string' && raw.continueFromNodeId ? raw.continueFromNodeId : null,
    height: getBoundedInteger(raw.height, defaults?.height ?? 1024, 64, 8192),
    instruction: typeof raw.instruction === 'string' ? raw.instruction : '',
    mask: readMaskDraft(raw.mask),
    model,
    references: Array.isArray(raw.references) ? raw.references.filter(isImageWithDims) : [],
    seed: getBoundedInteger(raw.seed, 0, 0, SEED_MAX),
    seedMode: isSeedMode(raw.seedMode) ? raw.seedMode : 'random',
    settings: read ? pickPipeline(read) : null,
    sizeMode: raw.sizeMode === 'manual' ? 'manual' : 'auto',
    variants: getBoundedInteger(raw.variants, 1, 1, MAX_INSTRUCT_VARIANTS),
    width: getBoundedInteger(raw.width, defaults?.width ?? 1024, 64, 8192),
  };
};

export interface InstructModelSwitch {
  values: InstructWidgetValues;
  /** What the switch sets aside, removes or resets, as Generate reports a switch; references dropped included. */
  changes: readonly GenerateModelSwitchChange[];
}

/**
 * The values after choosing `model` and what that changes: its defaults for the pipeline, the user's LoRAs kept where
 * they still fit.
 */
export const planInstructModelSwitch = (
  values: InstructWidgetValues,
  model: MainModelConfig,
  models: readonly InstructModelCatalogItem[]
): InstructModelSwitch => {
  // The previous model's key makes this a switch, so the new model's default components fill empty slots as in Generate.
  const { changes, settings } = getGenerateModelSelectionResult({
    currentValues: {
      ...getDefaultGenerateSettings(model),
      ...values.settings,
      model,
      modelKey: values.model?.key,
    },
    model,
    models,
  });

  // A value still at the previous model's default is the new model's default; one the user changed carries over.
  const previous = values.model ? getDefaultGenerateSettings(values.model) : null;
  const fresh = getDefaultGenerateSettings(model);
  const carried = pickPipeline(settings);

  for (const key of ['cfgScale', 'scheduler', 'steps'] as const) {
    if (previous && values.settings && Object.is(values.settings[key], previous[key])) {
      (carried as unknown as Record<string, unknown>)[key] = fresh[key];
    }
  }

  const references = addInstructReferences([], values.references, {
    maxReferenceImages: getInstructMaxReferenceImages(model),
    sourceImageName: null,
  });
  const dropped = values.references.length - references.length;

  return {
    changes: dropped > 0 ? [...changes, { count: dropped, kind: 'removed', subject: 'referenceImages' }] : changes,
    values: { ...values, model, references, settings: carried },
  };
};

/** The values after choosing `model`; see `planInstructModelSwitch`. */
export const selectInstructModel = (
  values: InstructWidgetValues,
  model: MainModelConfig,
  models: readonly InstructModelCatalogItem[]
): InstructWidgetValues => planInstructModelSwitch(values, model, models).values;

/**
 * Follows the installed catalog: an uninstalled or unsuitable model gives way to the first installed edit model, and
 * stored LoRAs and components that are gone or no longer fit are dropped. Same object when nothing changes.
 */
export const syncInstructValuesWithModels = (
  values: InstructWidgetValues,
  models: readonly InstructModelCatalogItem[]
): InstructWidgetValues => {
  const installed = values.model ? models.find((candidate) => candidate.key === values.model?.key) : undefined;
  const model = isInstructEditModel(installed) ? installed : null;

  if (!model) {
    const fallback = createDefaultInstructValues(models).model;

    return fallback ? selectInstructModel(values, fallback, models) : values;
  }

  if (!values.settings) {
    return selectInstructModel(values, model, models);
  }

  const { settings } = getGenerateModelSelectionResult({
    currentValues: { ...getDefaultGenerateSettings(model), ...values.settings, model, modelKey: model.key },
    model,
    models,
  });
  const next = pickPipeline(settings);
  const isSame = INSTRUCT_PIPELINE_KEYS.every((key) => Object.is(next[key], values.settings?.[key]));

  return isSame && Object.is(model, values.model)
    ? values
    : { ...values, model, settings: isSame ? values.settings : next };
};

/**
 * A function-form patch computed against the values the panel shows: stored values followed to the installed models
 * (a fresh project stores no model yet, and its settings would otherwise be missing from the patch's input).
 */
export const resolveInstructPatch = (
  stored: Record<string, unknown>,
  patch: (current: InstructWidgetValues) => Partial<InstructWidgetValues>,
  models: readonly InstructModelCatalogItem[] | undefined
): Partial<InstructWidgetValues> => {
  const values = normalizeInstructValues(stored);
  const shown = models ? syncInstructValuesWithModels(values, models) : values;
  const result = patch(shown);

  // The stored values read back as the shown ones only with the shown model stored: without a model, stored settings are
  // not read, and the defaults of the model the panel falls back to would replace what the patch set.
  return shown.model && shown.model.key !== values.model?.key
    ? { model: shown.model, settings: shown.settings, ...result }
    : result;
};

/** The mask the next step takes: the painted one, while the step still continues from the image it was painted over. */
export const getInstructStepMask = (
  values: Pick<InstructWidgetValues, 'mask'>,
  sourceImageName: string | null
): InstructMaskDraft | null =>
  values.mask && sourceImageName !== null && values.mask.sourceImageName === sourceImageName ? values.mask : null;

/** The boxes the next step takes: the drawn ones, while the step still continues from the image they were drawn on. */
export const getInstructStepBoxes = (
  values: Pick<InstructWidgetValues, 'boxes'>,
  sourceImageName: string | null
): EditBox[] =>
  values.boxes && sourceImageName !== null && values.boxes.sourceImageName === sourceImageName
    ? values.boxes.boxes
    : [];

/** Tags of Edit's own boxes; other tags (`<ref_image_0>`) name images. */
const BOX_TAG = /<(box_[1-9]\d*)>/g;

/**
 * FLUX.3 was trained on instructions that cite every row of the table exactly once by its tag, and no other id: a box
 * the instruction does not name, one it names twice, or a tag of a box that is gone (deleted, or drawn on another image)
 * keeps the step from being sent.
 */
const getBoxCitationReasons = (instruction: string, boxes: readonly EditBox[]): string[] => {
  const cited = [...instruction.matchAll(BOX_TAG)].map((match) => match[1]!);
  const ids = new Set(boxes.map((box) => box.id));
  const uncited = boxes.find((box) => !cited.includes(box.id));
  const twice = boxes.find((box) => cited.indexOf(box.id) !== cited.lastIndexOf(box.id));
  const unknown = cited.find((id) => !ids.has(id));

  return [
    ...(uncited ? [`Name <${uncited.id}> in the instruction, where it says what happens to it.`] : []),
    ...(twice ? [`Name <${twice.id}> only once in the instruction.`] : []),
    ...(unknown ? [`There is no box <${unknown}>. Remove it from the instruction or draw the box.`] : []),
  ];
};

/** The image the shown source stands for before the tree's tip is known: validation reads only its count and kind. */
export const PLACEHOLDER_SOURCE: ImageWithDims = { height: 1, image_name: 'source', width: 1 };

/**
 * Why a step cannot be queued. The graph checks come from the validator `compileEditGraph` runs, on the same inputs
 * (the picked settings, the source and references as the family's reference images, the resolved `size`), so what
 * this lets through compiles. Without `size` the model's default size is checked.
 */
export const getInstructValidationReasons = (
  values: InstructWidgetValues,
  models: readonly InstructModelCatalogItem[] | undefined,
  size?: { width: number; height: number },
  /** The image the step continues from; with it, a mask painted or boxes drawn over it are checked against it. */
  source?: { image_name: string; width: number; height: number }
): string[] => {
  const reasons: string[] = [];
  const installed = values.model ? models?.find((candidate) => candidate.key === values.model?.key) : values.model;

  if (!values.model || !values.settings || (models && !isInstructEditModel(installed))) {
    reasons.push('Choose an edit model.');
  } else if (installed?.is_missing) {
    reasons.push(`${values.model.name} is not installed.`);
  }

  if (values.model && values.settings && isInstructEditModel(values.model)) {
    // Worded for this surface; one message per problem, as the Components section and Generate's panel show them.
    const messages = getEditValidationIssues({
      images: [source ? { ...source } : PLACEHOLDER_SOURCE, ...values.references],
      mask: source ? getInstructStepMask(values, source.image_name) : null,
      boxes: source ? getInstructStepBoxes(values, source.image_name) : null,
      model: values.model,
      settings: { ...getDefaultGenerateSettings(values.model), ...values.settings } as EditGraphSettings,
      size,
    }).map(({ message }) => message);

    reasons.push(...new Set(messages));
  }

  if (values.instruction.trim().length === 0) {
    reasons.push('Write an instruction.');
  } else if (source && (values.model?.base === 'flux3' || values.boxes)) {
    reasons.push(...getBoxCitationReasons(values.instruction, getInstructStepBoxes(values, source.image_name)));
  }

  return reasons;
};

const toIdentifier = (value: unknown): unknown =>
  isRecord(value) ? { base: value.base, hash: value.hash, key: value.key, name: value.name, type: value.type } : value;

/**
 * What a node's snapshot keeps: only the fields an edit step reads, models by identifier, so the tree stays small (a
 * full Generate snapshot is about four times the size).
 */
export const getInstructStepSettings = (values: InstructWidgetValues): Record<string, unknown> => {
  const settings = values.settings;
  const kept: Record<string, unknown> = { model: toIdentifier(values.model) };

  for (const key of INSTRUCT_PIPELINE_KEYS) {
    const value = settings?.[key];

    if (value !== null && value !== undefined) {
      kept[key] =
        key === 'loras'
          ? (value as GenerateLora[]).map((lora) => ({ ...lora, model: toIdentifier(lora.model) }))
          : toIdentifier(value);
    }
  }

  return JSON.parse(JSON.stringify(kept)) as Record<string, unknown>;
};
