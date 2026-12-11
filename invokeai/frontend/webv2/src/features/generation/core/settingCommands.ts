/** Typed Generate setting commands (`steps 30`, `size 16:9`): structured state and validated patches, no wording. */

import type { SeedMode } from '@platform/core/seed';

import { SEED_MAX } from '@platform/core/seed';

import type { GenerationModelCatalogItem } from './contracts';
import type { GuidanceLabel } from './generationConfig';
import type { AspectRatioId, GenerateSettings, GenerateWidgetValues, LoraModelConfig } from './types';

import { getAspectRatioSettingsForSize, getAspectRatioSizePatch } from './aspectRatioPresets';
import {
  getGenerateInvocationIssues,
  getGenerationDimensions,
  getGenerationUiPolicy,
  getGuidanceInputMax,
  addConcept,
  getSchedulerOptions,
  isAddableConcept,
  isLoraSupported,
  type SchedulerOption,
} from './baseGenerationPolicies';
import {
  type ExternalFixedSize,
  getExternalFixedSizePatch,
  getExternalFixedSizes,
  pickNearestExternalSize,
} from './externalProvider';
import { type GenerationIssue, getGenerationIssueFixPatch } from './generationIssues';
import { resolveGenerateWidgetValues } from './resolveGenerateWidgetValues';
import {
  calculateNewSize,
  clampDimension,
  getEffectiveIdeogram4Sampling,
  IDEOGRAM4_GUIDANCE_MAX,
  IDEOGRAM4_GUIDANCE_MIN,
  IDEOGRAM4_STEPS_MAX,
  IDEOGRAM4_STEPS_MIN,
  isAspectRatioLocked,
  MAX_STEPS,
} from './settings';

const GENERATE_SETTING_COMMAND_IDS = ['steps', 'guidance', 'size', 'seed', 'scheduler'] as const;

export type GenerateSettingCommandId = (typeof GENERATE_SETTING_COMMAND_IDS)[number];

export interface GenerateSettingCommandContext {
  /** The project's stored Generate values, read after `flushGenerateDrafts()`. */
  currentValues: unknown;
  /** The width and height are the Canvas frame (a Canvas source), which the Canvas sync resizes to follow. */
  isCanvasFrame: boolean;
  /** The model catalog; empty while unread. */
  models: readonly GenerationModelCatalogItem[];
}

export type GenerateSettingCommandUnavailableReason =
  /** Model capabilities or a supported model are not loaded yet, so the form cannot resolve its values either. */
  | 'notReady'
  /** The selected model does not read the setting: a hosted provider's steps, a scheduler its graph ignores. */
  | 'notUsedByModel';

/** Inclusive. */
export interface NumberRange {
  max: number;
  min: number;
}

/** How the form names guidance for the model: CFG, Guidance, or Ideogram 4's own guidance scale. */
export type GenerateGuidanceCommandLabel = GuidanceLabel | 'ideogram4GuidanceScale';

export interface GenerateSizeCommandValue {
  aspectRatioId: AspectRatioId;
  /** The hosted provider's named size (Gemini's `2K`), when the size is one. */
  externalImageSize: string | null;
  height: number;
  isAspectRatioLocked: boolean;
  width: number;
}

export type GenerateSizeConstraints =
  | { grid: number; kind: 'grid'; max: number; min: number }
  /** A hosted provider that only takes the sizes it lists; a typed size moves to the nearest. */
  | { kind: 'fixed'; sizes: readonly ExternalFixedSize[] };

export interface GenerateSeedCommandValue {
  seed: number;
  seedMode: SeedMode;
}

/** The structured value of each command, as described now and as a ready command sets it. */
export interface GenerateSettingCommandValues {
  guidance: number;
  scheduler: SchedulerOption;
  seed: GenerateSeedCommandValue;
  size: GenerateSizeCommandValue;
  steps: number;
}

type Unavailable<Id extends GenerateSettingCommandId> = {
  id: Id;
  reason: GenerateSettingCommandUnavailableReason;
  status: 'unavailable';
};

export type GenerateSettingCommandState =
  | { id: 'guidance'; label: GenerateGuidanceCommandLabel; range: NumberRange; status: 'available'; value: number }
  /** `value` is the stored id, which may name a scheduler the model no longer offers. */
  | { id: 'scheduler'; options: readonly SchedulerOption[]; status: 'available'; value: string }
  | { id: 'seed'; range: NumberRange; status: 'available'; value: GenerateSeedCommandValue }
  | { constraints: GenerateSizeConstraints; id: 'size'; status: 'available'; value: GenerateSizeCommandValue }
  | { id: 'steps'; range: NumberRange; status: 'available'; value: number }
  | Unavailable<GenerateSettingCommandId>;

export type GenerateSettingCommandInvalid =
  | { reason: 'missingValue' | 'notANumber' | 'notWholeNumber' | 'unrecognizedSize' }
  /** Only the seed refuses a value out of range; steps and guidance clamp to theirs. */
  | { range: NumberRange; reason: 'outOfRange' }
  | { options: readonly SchedulerOption[]; reason: 'unknownScheduler' }
  /** Writing it would add Generate issues no one-step fix resolves (FLUX.3 Klein refusing CFG above 1). */
  | { issues: readonly GenerationIssue[]; reason: 'createsIssue' };

export type GenerateSettingCommandResolution<Id extends GenerateSettingCommandId = GenerateSettingCommandId> = {
  [Key in Id]:
    | {
        /** The value was clamped, snapped to the grid, or moved to a provider size. */
        adjusted: boolean;
        id: Key;
        patch: Partial<GenerateSettings>;
        status: 'ready';
        value: GenerateSettingCommandValues[Key];
      }
    | ({ id: Key; status: 'invalid' } & GenerateSettingCommandInvalid)
    | Unavailable<Key>;
}[Id];

type CommandOutcome<Id extends GenerateSettingCommandId> =
  | { adjusted: boolean; patch: Partial<GenerateSettings>; value: GenerateSettingCommandValues[Id] }
  | GenerateSettingCommandInvalid;

const SEED_RANGE: NumberRange = { max: SEED_MAX, min: 0 };

/** The values as the Generate form shows them; null while it could not show any. */
const readCommandValues = ({ currentValues, models }: GenerateSettingCommandContext): GenerateWidgetValues | null =>
  resolveGenerateWidgetValues({ models, storedValues: currentValues })?.values ?? null;

const isExternal = (values: GenerateWidgetValues): boolean => values.model.type === 'external_image_generator';

const isIdeogram4 = (values: GenerateWidgetValues): boolean =>
  values.model.type === 'main' && values.model.base === 'ideogram-4';

const getStepsRange = (values: GenerateWidgetValues): NumberRange =>
  isIdeogram4(values) ? { max: IDEOGRAM4_STEPS_MAX, min: IDEOGRAM4_STEPS_MIN } : { max: MAX_STEPS, min: 1 };

/** The form's typed bounds: the model's floor, and its ceiling or the input's. */
const getGuidanceRange = (values: GenerateWidgetValues): NumberRange => {
  if (isIdeogram4(values)) {
    return { max: IDEOGRAM4_GUIDANCE_MAX, min: IDEOGRAM4_GUIDANCE_MIN };
  }

  const { guidanceMax, guidanceMin } = getGenerationUiPolicy(values.model);

  return { max: getGuidanceInputMax(guidanceMax), min: guidanceMin };
};

/** Validation's grid, which PiD native widens; a multiple of the model grid, so the Canvas sync keeps it. */
const getSizeConstraints = (values: GenerateWidgetValues): GenerateSizeConstraints => {
  const sizes = getExternalFixedSizes(values.model);

  if (sizes.length > 0) {
    return { kind: 'fixed', sizes };
  }

  const { grid, max, min } = getGenerationDimensions(values.model, values.pidMode);

  return { grid, kind: 'grid', max, min };
};

const getSizeValue = (settings: GenerateSettings): GenerateSizeCommandValue => ({
  aspectRatioId: settings.aspectRatioId,
  externalImageSize: settings.externalImageSize,
  height: settings.height,
  isAspectRatioLocked: isAspectRatioLocked(settings),
  width: settings.width,
});

const describeCommand = (id: GenerateSettingCommandId, values: GenerateWidgetValues): GenerateSettingCommandState => {
  const policy = getGenerationUiPolicy(values.model);
  const unavailable: GenerateSettingCommandState = { id, reason: 'notUsedByModel', status: 'unavailable' };

  switch (id) {
    case 'steps':
      return isExternal(values)
        ? unavailable
        : {
            id,
            range: getStepsRange(values),
            status: 'available',
            value: isIdeogram4(values) ? getEffectiveIdeogram4Sampling(values).steps : values.steps,
          };
    case 'guidance':
      return isExternal(values)
        ? unavailable
        : isIdeogram4(values)
          ? {
              id,
              label: 'ideogram4GuidanceScale',
              range: getGuidanceRange(values),
              status: 'available',
              value: getEffectiveIdeogram4Sampling(values).guidanceScale,
            }
          : {
              id,
              label: policy.guidanceLabel,
              range: getGuidanceRange(values),
              status: 'available',
              value: values.cfgScale,
            };
    case 'size':
      return { constraints: getSizeConstraints(values), id, status: 'available', value: getSizeValue(values) };
    case 'seed':
      return policy.seedVisible
        ? { id, range: SEED_RANGE, status: 'available', value: { seed: values.seed, seedMode: values.seedMode } }
        : unavailable;
    case 'scheduler':
      return policy.schedulerVisible
        ? { id, options: getSchedulerOptions(values.model), status: 'available', value: values.scheduler }
        : unavailable;
  }
};

/** Each command's state for the active project's model, in `GENERATE_SETTING_COMMAND_IDS` order. */
export const describeGenerateSettingCommands = (
  context: GenerateSettingCommandContext
): readonly GenerateSettingCommandState[] => {
  const values = readCommandValues(context);

  return GENERATE_SETTING_COMMAND_IDS.map((id) =>
    values ? describeCommand(id, values) : { id, reason: 'notReady', status: 'unavailable' }
  );
};

const clampToRange = (value: number, { max, min }: NumberRange): number => Math.max(min, Math.min(max, value));

/** Plain decimals only: no hex, exponent, or stray characters. A sign is kept so a negative reads as out of range. */
const DECIMAL_PATTERN = /^-?(?:\d+(?:\.\d+)?|\.\d+)$/;

/** A number, or why the text is not one. */
const parseNumber = (argument: string, wholeNumber: boolean): number | GenerateSettingCommandInvalid => {
  const text = argument.trim();

  if (text === '') {
    return { reason: 'missingValue' };
  }

  if (!DECIMAL_PATTERN.test(text)) {
    return { reason: 'notANumber' };
  }

  const value = Number(text);

  return wholeNumber && !Number.isInteger(value) ? { reason: 'notWholeNumber' } : value;
};

const resolveSteps = (argument: string, values: GenerateWidgetValues): CommandOutcome<'steps'> => {
  const parsed = parseNumber(argument, true);

  if (typeof parsed !== 'number') {
    return parsed;
  }

  const steps = clampToRange(parsed, getStepsRange(values));

  return {
    adjusted: steps !== parsed,
    patch: isIdeogram4(values) ? { ideogram4Steps: steps } : { steps },
    value: steps,
  };
};

const resolveGuidance = (argument: string, values: GenerateWidgetValues): CommandOutcome<'guidance'> => {
  const parsed = parseNumber(argument, false);

  if (typeof parsed !== 'number') {
    return parsed;
  }

  const guidance = clampToRange(parsed, getGuidanceRange(values));

  return {
    adjusted: guidance !== parsed,
    patch: isIdeogram4(values) ? { ideogram4GuidanceScale: guidance } : { cfgScale: guidance },
    value: guidance,
  };
};

const resolveSeed = (argument: string, values: GenerateWidgetValues): CommandOutcome<'seed'> => {
  if (argument.trim().toLowerCase() === 'random') {
    return { adjusted: false, patch: { seedMode: 'random' }, value: { seed: values.seed, seedMode: 'random' } };
  }

  const seed = parseNumber(argument, true);

  if (typeof seed !== 'number') {
    return seed;
  }

  // Picking a seed fixes it, as clicking a recent seed does.
  return seed < SEED_RANGE.min || seed > SEED_MAX
    ? { range: SEED_RANGE, reason: 'outOfRange' }
    : { adjusted: false, patch: { seed, seedMode: 'fixed' }, value: { seed, seedMode: 'fixed' } };
};

const resolveScheduler = (argument: string, values: GenerateWidgetValues): CommandOutcome<'scheduler'> => {
  const query = argument.trim().toLowerCase();
  const options = getSchedulerOptions(values.model);

  if (query === '') {
    return { reason: 'missingValue' };
  }

  const option = options.find(({ label, value }) => value.toLowerCase() === query || label.toLowerCase() === query);

  return option
    ? { adjusted: false, patch: { scheduler: option.value }, value: option }
    : { options, reason: 'unknownScheduler' };
};

type SizeRequest = { height: number; kind: 'size'; width: number } | { kind: 'ratio'; ratio: number };

const SIZE_PATTERN = /^(\d+)\s*(?:[x×*,]\s*|\s+)(\d+)$/i;
const RATIO_PATTERN = /^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)$/;

/** `1216x832`, `1216×832`, `1216*832`, `1216 832`, `1216, 832`, or a ratio such as `16:9`. */
const parseSizeRequest = (text: string): SizeRequest | null => {
  const size = SIZE_PATTERN.exec(text);

  if (size) {
    const width = Number(size[1]);
    const height = Number(size[2]);

    return width > 0 && height > 0 ? { height, kind: 'size', width } : null;
  }

  const ratio = RATIO_PATTERN.exec(text);
  const value = ratio ? Number(ratio[1]) / Number(ratio[2]) : Number.NaN;

  return Number.isFinite(value) && value > 0 ? { kind: 'ratio', ratio: value } : null;
};

/** Within this relative distance a provider size still counts as the ratio asked for. */
const RATIO_MATCH_TOLERANCE = 0.01;

const resolveSize = (argument: string, values: GenerateWidgetValues): CommandOutcome<'size'> => {
  const text = argument.trim();

  if (text === '') {
    return { reason: 'missingValue' };
  }

  const request = parseSizeRequest(text);

  if (!request) {
    return { reason: 'unrecognizedSize' };
  }

  const constraints = getSizeConstraints(values);
  const toOutcome = (patch: Partial<GenerateSettings>, adjusted: boolean): CommandOutcome<'size'> => ({
    adjusted,
    patch,
    value: getSizeValue({ ...values, ...patch }),
  });

  if (constraints.kind === 'fixed') {
    const target =
      request.kind === 'size'
        ? request
        : calculateNewSize(request.ratio, values.width * values.height, getGenerationDimensions(values.model).grid);
    const size = pickNearestExternalSize(constraints.sizes, target)!;
    const isAsked =
      request.kind === 'size'
        ? size.width === request.width && size.height === request.height
        : Math.abs(size.width / size.height - request.ratio) / request.ratio <= RATIO_MATCH_TOLERANCE;

    return toOutcome(getExternalFixedSizePatch(size), !isAsked);
  }

  if (request.kind === 'ratio') {
    return toOutcome(getAspectRatioSizePatch(request.ratio, values, constraints.grid), false);
  }

  const width = clampDimension(request.width, constraints.grid);
  const height = clampDimension(request.height, constraints.grid);

  return toOutcome(
    { ...getAspectRatioSettingsForSize(values, { height, width }), height, width },
    width !== request.width || height !== request.height
  );
};

const RESOLVERS: {
  [Id in GenerateSettingCommandId]: (argument: string, values: GenerateWidgetValues) => CommandOutcome<Id>;
} = {
  guidance: resolveGuidance,
  scheduler: resolveScheduler,
  seed: resolveSeed,
  size: resolveSize,
  steps: resolveSteps,
};

/**
 * Folds in the one-step fixes of the issues `patch` would add (a provider's size limit), and refuses it when an added
 * issue has none. Issues the values already had are not this command's to solve.
 */
const guardNewIssues = (
  values: GenerateWidgetValues,
  patch: Partial<GenerateSettings>,
  { isCanvasFrame, models }: GenerateSettingCommandContext
): { patch: Partial<GenerateSettings>; wasFixed: boolean } | { issues: readonly GenerationIssue[] } => {
  // As the form checks: on a Canvas source the size is the frame, and an unread catalog would miss every model.
  const getIssues = (settings: GenerateWidgetValues) =>
    getGenerateInvocationIssues(settings, {
      ...(isCanvasFrame ? { canvasFrame: { height: settings.height, width: settings.width } } : {}),
      ...(models.length > 0 ? { models } : {}),
    });
  const existing = new Set(getIssues(values).map((issue) => issue.id));
  const getAddedIssues = (next: Partial<GenerateSettings>) =>
    getIssues({ ...values, ...next }).filter((issue) => !existing.has(issue.id));
  const added = getAddedIssues(patch);

  if (added.length === 0) {
    return { patch, wasFixed: false };
  }

  if (added.some((issue) => !issue.fix)) {
    return { issues: added };
  }

  const fixed = added.reduce<Partial<GenerateSettings>>(
    (next, issue) => ({ ...next, ...getGenerationIssueFixPatch({ ...values, ...next }, issue.fix!) }),
    patch
  );
  const remaining = getAddedIssues(fixed);

  return remaining.length === 0 ? { patch: fixed, wasFixed: true } : { issues: remaining };
};

/**
 * Turns a command's typed argument into a patch for the active project's Generate values. A ready patch is valid for
 * the model, keeps the aspect-ratio fields consistent with the size, and adds no invocation issue.
 */
export const resolveGenerateSettingCommand = <Id extends GenerateSettingCommandId>(
  id: Id,
  argument: string,
  context: GenerateSettingCommandContext
): GenerateSettingCommandResolution<Id> => {
  type Resolution = GenerateSettingCommandResolution<Id>;
  const values = readCommandValues(context);

  if (!values) {
    return { id, reason: 'notReady', status: 'unavailable' } as Resolution;
  }

  const state = describeCommand(id, values);

  if (state.status === 'unavailable') {
    return { id, reason: state.reason, status: 'unavailable' } as Resolution;
  }

  const outcome = (RESOLVERS[id] as (argument: string, values: GenerateWidgetValues) => CommandOutcome<Id>)(
    argument,
    values
  );

  if (!('patch' in outcome)) {
    return { ...outcome, id, status: 'invalid' } as Resolution;
  }

  const guarded = guardNewIssues(values, outcome.patch, context);

  if ('issues' in guarded) {
    return { id, issues: guarded.issues, reason: 'createsIssue', status: 'invalid' } as Resolution;
  }

  return {
    adjusted: outcome.adjusted || guarded.wasFixed,
    id,
    patch: guarded.patch,
    status: 'ready',
    // A folded-in fix can move the size.
    value: id === 'size' ? getSizeValue({ ...values, ...guarded.patch }) : outcome.value,
  } as Resolution;
};

export type GenerateConceptCommandResolution =
  | { patch: Pick<GenerateSettings, 'loras'>; status: 'ready'; value: LoraModelConfig }
  | { reason: 'alreadyAdded' | 'incompatible' | 'unknownConcept'; status: 'invalid' }
  | { reason: GenerateSettingCommandUnavailableReason; status: 'unavailable' };

/** The values a concept command reads, or why there are none. */
const readConceptValues = (
  context: Pick<GenerateSettingCommandContext, 'currentValues' | 'models'>
): GenerateWidgetValues | GenerateSettingCommandUnavailableReason => {
  const values = readCommandValues({ ...context, isCanvasFrame: false });

  return !values ? 'notReady' : isLoraSupported(values.model) ? values : 'notUsedByModel';
};

/** The LoRAs Generate can add for the active project's model now, in catalog order; empty when it takes none. */
export const getAddableConcepts = (
  context: Pick<GenerateSettingCommandContext, 'currentValues' | 'models'>
): LoraModelConfig[] => {
  const values = readConceptValues(context);

  return typeof values === 'string'
    ? []
    : context.models.filter((model): model is GenerationModelCatalogItem & LoraModelConfig =>
        isAddableConcept(model, values.model, values.loras)
      );
};

/** The patch that adds the LoRA `modelKey` at its default weight, as the concept picker adds one. */
export const resolveAddConceptCommand = (
  modelKey: string,
  context: Pick<GenerateSettingCommandContext, 'currentValues' | 'models'>
): GenerateConceptCommandResolution => {
  const values = readConceptValues(context);

  if (typeof values === 'string') {
    return { reason: values, status: 'unavailable' };
  }

  const model = context.models.find((candidate) => candidate.key === modelKey && candidate.type === 'lora');

  if (!model) {
    return { reason: 'unknownConcept', status: 'invalid' };
  }

  if (values.loras.some((lora) => lora.model.key === modelKey)) {
    return { reason: 'alreadyAdded', status: 'invalid' };
  }

  return isAddableConcept(model, values.model, values.loras)
    ? { patch: { loras: addConcept(values.loras, model, values.model) }, status: 'ready', value: model }
    : { reason: 'incompatible', status: 'invalid' };
};
