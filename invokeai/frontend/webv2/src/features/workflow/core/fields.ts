import { SEED_MAX } from '@platform/core/seed';

import type { FieldInputTemplate, FieldType, WorkflowFieldInstance } from './types';

import {
  getWorkflowGeneratorInvalidReason,
  isWorkflowGeneratorFieldTypeName,
  parseWorkflowGeneratorValue,
} from './batch';

export const getEffectiveWorkflowFieldDescription = (
  instance: WorkflowFieldInstance | undefined,
  template: FieldInputTemplate | undefined
): string =>
  instance?.descriptionOverride === true
    ? (instance.description ?? '')
    : instance?.description || template?.description || '';

/** Field types with a direct-input widget. Everything else is connection-only. */
const STATEFUL_FIELD_TYPE_NAMES = new Set([
  'BoardField',
  'BooleanField',
  'ColorField',
  'EnumField',
  'FileField',
  'FloatField',
  'FloatGeneratorField',
  'ImageField',
  'ImageGeneratorField',
  'IntegerField',
  'IntegerGeneratorField',
  // Collection loaders accept scalar or list LoRA fields; edit lists inline without extra selector/collector nodes.
  'LoRAField',
  'ModelIdentifierField',
  'SchedulerField',
  'SavedWorkflowField',
  'StringField',
  'StringGeneratorField',
  'StylePresetField',
  'SystemPromptField',
  'VideoField',
]);

export const isStatefulFieldType = (type: FieldType): boolean => STATEFUL_FIELD_TYPE_NAMES.has(type.name);

const MODEL_FIELD_TYPE_NAMES = new Set([
  'CLIPField',
  'ControlLoRAField',
  'ModelIdentifierField',
  'T5EncoderField',
  'TransformerField',
  'UNetField',
  'VAEField',
]);

export const isModelFieldType = (type: FieldType): boolean => MODEL_FIELD_TYPE_NAMES.has(type.name);

const DIRECT_COLLECTION_FIELD_TYPE_NAMES = new Set(['FloatField', 'ImageField', 'IntegerField', 'StringField']);

export const isEditableCollectionFieldType = (type: FieldType): boolean =>
  type.cardinality === 'COLLECTION' && DIRECT_COLLECTION_FIELD_TYPE_NAMES.has(type.name);

export const isDirectInputField = (template: FieldInputTemplate): boolean =>
  template.input !== 'connection' &&
  isStatefulFieldType(template.type) &&
  (template.type.cardinality !== 'COLLECTION' || isEditableCollectionFieldType(template.type));

export const isExposableField = (template: FieldInputTemplate): boolean => isDirectInputField(template);

/** Direct numeric fields whose bounds admit at least one value; shuffling any other would write an invalid one. */
export const isShuffleableField = (template: FieldInputTemplate): boolean =>
  (template.type.name === 'IntegerField' || template.type.name === 'FloatField') &&
  template.type.cardinality !== 'COLLECTION' &&
  isDirectInputField(template) &&
  admitsWorkflowFieldStepValue(template);

/** Digits after the point in `value`'s shortest form, counting those its exponent implies: 1.5e-7 has eight. */
const countDecimals = (value: number): number => {
  const [mantissa = '', exponent = '0'] = String(value).split('e');
  const [, fraction = ''] = mantissa.split('.');

  // `toFixed` accepts at most 100 digits.
  return Math.min(100, Math.max(0, fraction.length - Number(exponent)));
};

const finiteNumberOrNull = (value: number | null | undefined): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

/** The integer `value / step` is a multiple at, or null when it is not a multiple. Validation and bounds share it. */
const exactStepIndex = (value: number, step: number): number | null => {
  const quotient = value / step;
  const nearest = Math.round(quotient);
  // Relative tolerance: 0.3 / 0.1 is 2.9999…, still a multiple. Not at module scope: a top-level global member access
  // marks the module side-effectful, which stops barrel tree-shaking and pulls workflow chunks into the Launchpad.
  const tolerance = Number.EPSILON * 100 * Math.max(1, Math.abs(quotient));

  return Math.abs(quotient - nearest) <= tolerance ? nearest : null;
};

export const isWorkflowFieldStepMultiple = (value: number, step: number): boolean =>
  exactStepIndex(value, step) !== null;

const stepIndex = (value: number, step: number, round: (quotient: number) => number): number =>
  exactStepIndex(value, step) ?? round(value / step);

export interface WorkflowFieldNumericBounds {
  /** Null while the upper end is open. */
  highest: number | null;
  isHighestExcluded: boolean;
  isLowestExcluded: boolean;
  /** Null while the lower end is open. */
  lowest: number | null;
}

/** The tighter bound at each end; a template can declare both kinds, and the exclusive one wins a tie. */
export const getWorkflowFieldNumericBounds = (
  template: Pick<FieldInputTemplate, 'exclusiveMaximum' | 'exclusiveMinimum' | 'maximum' | 'minimum'>
): WorkflowFieldNumericBounds => {
  const exclusiveMaximum = finiteNumberOrNull(template.exclusiveMaximum);
  const exclusiveMinimum = finiteNumberOrNull(template.exclusiveMinimum);
  const maximum = finiteNumberOrNull(template.maximum);
  const minimum = finiteNumberOrNull(template.minimum);
  const isHighestExcluded = exclusiveMaximum !== null && (maximum === null || exclusiveMaximum <= maximum);
  const isLowestExcluded = exclusiveMinimum !== null && (minimum === null || exclusiveMinimum >= minimum);

  return {
    highest: isHighestExcluded ? exclusiveMaximum : maximum,
    isHighestExcluded,
    isLowestExcluded,
    lowest: isLowestExcluded ? exclusiveMinimum : minimum,
  };
};

/** The step every value must be a multiple of: the declared one, else 1 for an integer; null when any value goes. */
export const getWorkflowFieldStep = (template: Pick<FieldInputTemplate, 'multipleOf' | 'type'>): number | null => {
  const multipleOf = finiteNumberOrNull(template.multipleOf);

  return multipleOf !== null && multipleOf > 0 ? multipleOf : template.type.name === 'IntegerField' ? 1 : null;
};

export interface WorkflowFieldStepIndexBounds {
  /** Index of the first multiple of the step the bounds admit; null while the lower end is open. */
  first: number | null;
  /** Index of the last multiple of the step the bounds admit; null while the upper end is open. */
  last: number | null;
}

/** First and last step multiples (counted from zero) inside the bounds; `first` exceeds `last` when none fit. */
export const getWorkflowFieldStepIndexBounds = (
  template: Parameters<typeof getWorkflowFieldNumericBounds>[0],
  step: number
): WorkflowFieldStepIndexBounds => {
  const { highest, isHighestExcluded, isLowestExcluded, lowest } = getWorkflowFieldNumericBounds(template);

  return {
    first:
      lowest === null
        ? null
        : isLowestExcluded
          ? stepIndex(lowest, step, Math.floor) + 1
          : stepIndex(lowest, step, Math.ceil),
    last:
      highest === null
        ? null
        : isHighestExcluded
          ? stepIndex(highest, step, Math.ceil) - 1
          : stepIndex(highest, step, Math.floor),
  };
};

/** False when the bounds cross, or admit no multiple of the step (every integer for an integer field without one). */
export const admitsWorkflowFieldStepValue = (template: FieldInputTemplate): boolean => {
  const step = getWorkflowFieldStep(template);

  if (step === null) {
    const { highest, isHighestExcluded, isLowestExcluded, lowest } = getWorkflowFieldNumericBounds(template);

    return (
      lowest === null ||
      highest === null ||
      lowest < highest ||
      (lowest === highest && !isLowestExcluded && !isHighestExcluded)
    );
  }

  const { first, last } = getWorkflowFieldStepIndexBounds(template, step);

  return first === null || last === null || first <= last;
};

/** The multiple of `step` at `index`, written at the step's own precision so three tenths reads 0.3. */
export const toWorkflowFieldStepMultiple = (index: number, step: number): number =>
  Number((index * step).toFixed(countDecimals(step)));

/** Open ends default to 0…`span`, moved past a bound that leaves no room there (a maximum of -2, say). */
const closeOpenEnds = (low: number | null, high: number | null, span: number): [low: number, high: number] => [
  low ?? (high !== null && high <= 0 ? high - span : 0),
  high ?? (low !== null && low >= span ? low + span : span),
];

/** A random value the template admits, on its step; meaningful only while `isShuffleableField` holds. */
export const getRandomWorkflowFieldValue = (template: FieldInputTemplate, random = Math.random): number => {
  const step = getWorkflowFieldStep(template);

  if (step === null) {
    const { highest, isHighestExcluded, isLowestExcluded, lowest } = getWorkflowFieldNumericBounds(template);
    const [low, high] = closeOpenEnds(lowest, highest, SEED_MAX);
    const value = Math.min(high, low + random() * (high - low));
    const isExcluded = (isLowestExcluded && value === lowest) || (isHighestExcluded && value === highest);

    return isExcluded ? low + (high - low) / 2 : value;
  }

  const bounds = getWorkflowFieldStepIndexBounds(template, step);
  const [first, last] = closeOpenEnds(bounds.first, bounds.last, Math.floor(SEED_MAX / step));
  const index = first + Math.floor(random() * (last - first + 1));

  return toWorkflowFieldStepMultiple(Math.min(last, index), step);
};

export const cloneWorkflowFieldDefault = (template: FieldInputTemplate): unknown =>
  template.default === undefined ? undefined : structuredClone(template.default);

export const isWorkflowFieldValueDefault = (template: FieldInputTemplate, value: unknown): boolean => {
  if (value === template.default) {
    return true;
  }

  if (value === undefined || template.default === undefined) {
    return false;
  }

  try {
    return JSON.stringify(value) === JSON.stringify(template.default);
  } catch {
    return false;
  }
};

const isNonEmptyString = (value: unknown): value is string => typeof value === 'string' && value.trim().length > 0;

const hasNonEmptyStringProp = (value: unknown, prop: string): boolean =>
  typeof value === 'object' && value !== null && isNonEmptyString((value as Record<string, unknown>)[prop]);

export const getFieldRecordId = (value: unknown, prop: string): string | null =>
  hasNonEmptyStringProp(value, prop) ? ((value as Record<string, string>)[prop] as string) : null;

/** A LoRA model identifier paired with its weight — one entry of a LoRA collection field. `null` is a cleared weight. */
export interface LoraFieldCollectionEntry {
  lora: { base: string; hash: string; key: string; name: string; type: string };
  weight: number | null;
}

/**
 * Restates Generate's LoRA weight bounds: importing `@features/generation/settings` would pull it into the workflow
 * boot graph. A core test pins the two together.
 */
export const LORA_FIELD_WEIGHT_RANGE = { max: 10, min: -10 } as const;

export const isLoraFieldWeightValid = (weight: unknown): weight is number =>
  typeof weight === 'number' &&
  Number.isFinite(weight) &&
  weight >= LORA_FIELD_WEIGHT_RANGE.min &&
  weight <= LORA_FIELD_WEIGHT_RANGE.max;

/** Require complete backend model identifiers; key-only entries cannot render meaningfully or enqueue successfully. */
export const isLoraFieldCollectionEntry = (value: unknown): value is LoraFieldCollectionEntry => {
  if (typeof value !== 'object' || value === null) {
    return false;
  }

  const entry = value as { lora?: unknown; weight?: unknown };

  return (
    ['base', 'hash', 'key', 'name', 'type'].every((prop) => hasNonEmptyStringProp(entry.lora, prop)) &&
    (entry.weight === null || (typeof entry.weight === 'number' && Number.isFinite(entry.weight)))
  );
};

const getLoraCollectionInvalidReason = (items: readonly unknown[]): string | null => {
  for (const [index, item] of items.entries()) {
    if (!isLoraFieldCollectionEntry(item)) {
      return `Item ${index + 1} is not a readable LoRA.`;
    }

    if (item.weight === null) {
      return `Item ${index + 1} has no weight.`;
    }

    if (!isLoraFieldWeightValid(item.weight)) {
      return `Item ${index + 1} needs a weight from ${LORA_FIELD_WEIGHT_RANGE.min} to ${LORA_FIELD_WEIGHT_RANGE.max}.`;
    }
  }

  return null;
};

/** Normalizes to a list without discarding unreadable entries, which later edits must preserve. */
export const toLoraFieldCollectionList = (value: unknown): unknown[] => {
  if (Array.isArray(value)) {
    return value;
  }

  return value === undefined || value === null ? [] : [value];
};

const isNumberFieldValueValid = (template: FieldInputTemplate, value: unknown): boolean => {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return false;
  }

  if (template.type.name === 'IntegerField' && !Number.isInteger(value)) {
    return false;
  }

  const minimum = finiteNumberOrNull(template.minimum);
  const maximum = finiteNumberOrNull(template.maximum);
  const exclusiveMinimum = finiteNumberOrNull(template.exclusiveMinimum);
  const exclusiveMaximum = finiteNumberOrNull(template.exclusiveMaximum);

  if (minimum !== null && value < minimum) {
    return false;
  }

  if (maximum !== null && value > maximum) {
    return false;
  }

  if (exclusiveMinimum !== null && value <= exclusiveMinimum) {
    return false;
  }

  if (exclusiveMaximum !== null && value >= exclusiveMaximum) {
    return false;
  }

  const multipleOf = finiteNumberOrNull(template.multipleOf);

  return multipleOf === null || multipleOf <= 0 || isWorkflowFieldStepMultiple(value, multipleOf);
};

const isStringFieldValueValid = (template: FieldInputTemplate, value: unknown): boolean => {
  if (typeof value !== 'string') {
    return false;
  }

  const minLength = finiteNumberOrNull(template.minLength);
  const maxLength = finiteNumberOrNull(template.maxLength);

  return (minLength === null || value.length >= minLength) && (maxLength === null || value.length <= maxLength);
};

export const isWorkflowCollectionItemValid = (template: FieldInputTemplate, item: unknown): boolean => {
  switch (template.type.name) {
    case 'StringField':
      return isStringFieldValueValid(template, item);
    case 'IntegerField':
    case 'FloatField':
      return isNumberFieldValueValid(template, item);
    case 'ImageField':
      return hasNonEmptyStringProp(item, 'image_name');
    default:
      return item !== undefined && item !== null;
  }
};

/** Count rules first, then the first bad entry, so the message names one thing to fix. */
export const getWorkflowCollectionInvalidReason = (
  template: FieldInputTemplate,
  items: readonly unknown[]
): string | null => {
  const minItems = finiteNumberOrNull(template.minItems);
  const maxItems = finiteNumberOrNull(template.maxItems);

  if (minItems !== null && minItems > 0 && items.length === 0) {
    return 'Collection is empty.';
  }

  if (minItems !== null && items.length < minItems) {
    return `Needs at least ${minItems} items.`;
  }

  if (maxItems !== null && items.length > maxItems) {
    return `Allows at most ${maxItems} items.`;
  }

  const badIndex = items.findIndex((item) => !isWorkflowCollectionItemValid(template, item));

  if (badIndex === -1) {
    return null;
  }

  return items[badIndex] === null || items[badIndex] === undefined
    ? `Item ${badIndex + 1} is empty.`
    : `Item ${badIndex + 1} is invalid.`;
};

const isColorValueValid = (value: unknown): boolean => {
  if (typeof value !== 'object' || value === null) {
    return false;
  }

  const channels = value as Record<string, unknown>;

  return ['r', 'g', 'b', 'a'].every((channel) => {
    const channelValue = channels[channel];

    return typeof channelValue === 'number' && channelValue >= 0 && channelValue <= 255;
  });
};

export const isWorkflowFieldValueValid = (template: FieldInputTemplate, value: unknown): boolean => {
  if (isWorkflowGeneratorFieldTypeName(template.type.name)) {
    const generator = parseWorkflowGeneratorValue(template.type.name, value);

    return generator !== null && getWorkflowGeneratorInvalidReason(generator) === null;
  }

  if (
    template.type.cardinality === 'COLLECTION' &&
    (template.type.name === 'StringField' ||
      template.type.name === 'IntegerField' ||
      template.type.name === 'FloatField' ||
      template.type.name === 'ImageField')
  ) {
    return Array.isArray(value) && getWorkflowCollectionInvalidReason(template, value) === null;
  }

  switch (template.type.name) {
    case 'SavedWorkflowField':
      return typeof value === 'string';
    case 'StringField':
      // An empty string is a legitimate string value (e.g. a blank negative prompt).
      return isStringFieldValueValid(template, value);
    case 'IntegerField':
    case 'FloatField':
      return isNumberFieldValueValid(template, value);
    case 'BooleanField':
      return typeof value === 'boolean';
    case 'EnumField':
      if (value === undefined || value === null) {
        return !template.required;
      }

      return (
        (isNonEmptyString(value) ||
          (typeof value === 'number' && Number.isFinite(value)) ||
          typeof value === 'boolean') &&
        (template.options === null || template.options.includes(value))
      );
    case 'ModelIdentifierField':
      return hasNonEmptyStringProp(value, 'key');
    case 'LoRAField':
      // An empty list is a legitimate value: a collection loader with no LoRAs passes its models through untouched.
      return (
        (Array.isArray(value) || isLoraFieldCollectionEntry(value)) &&
        getLoraCollectionInvalidReason(toLoraFieldCollectionList(value)) === null
      );
    case 'SchedulerField':
      return isNonEmptyString(value);
    case 'StylePresetField':
      return hasNonEmptyStringProp(value, 'style_preset_id');
    case 'SystemPromptField':
      return hasNonEmptyStringProp(value, 'system_prompt_id');
    case 'BoardField':
      return (
        value === undefined ||
        value === null ||
        value === 'auto' ||
        value === 'none' ||
        hasNonEmptyStringProp(value, 'board_id')
      );
    case 'FileField':
      return hasNonEmptyStringProp(value, 'file_id');
    case 'ImageField':
      return hasNonEmptyStringProp(value, 'image_name');
    case 'VideoField':
      // No widget authors COLLECTION video values; the generic non-null check keeps imported ones valid.
      if (template.type.cardinality === 'COLLECTION') {
        return value !== undefined && value !== null;
      }

      return hasNonEmptyStringProp(value, 'video_name');
    case 'ColorField':
      return isColorValueValid(value);
    default:
      return value !== undefined && value !== null;
  }
};

const isEmptyOptionalValue = (value: unknown): boolean => value === undefined || value === null || value === '';

export type WorkflowFieldIssueKind = 'invalidValue' | 'missingConnection' | 'missingValue';

/** Reasons the UI translates by code; `reason` stays their English fallback. */
export type WorkflowFieldIssueCode = 'outsideFormLimits' | 'savedWorkflowUnavailable';

export interface WorkflowFieldIssue {
  code?: WorkflowFieldIssueCode;
  kind: WorkflowFieldIssueKind;
  reason: string;
}

const MISSING_CONNECTION: WorkflowFieldIssue = { kind: 'missingConnection', reason: 'Required connection.' };
export const WORKFLOW_FIELD_MISSING_VALUE: WorkflowFieldIssue = { kind: 'missingValue', reason: 'Required value.' };

const toInvalidValueIssue = (reason: string | null): WorkflowFieldIssue | null =>
  reason === null ? null : { kind: 'invalidValue', reason };

export interface WorkflowFieldContext {
  /** Auto board fields land on a named board; false while they save to Uncategorized, which no graph can name. */
  hasAutoBoard: boolean;
}

/** Whether automatic results have a board a graph can name; Uncategorized has no id. */
export const isNamedAutoBoard = (autoBoardId: string | null | undefined): autoBoardId is string =>
  !!autoBoardId && autoBoardId !== 'none';

/** A field whose issue depends on {@link WorkflowFieldContext}: Auto supplies a required board only when it names one. */
export const isRequiredBoardField = (template: FieldInputTemplate): boolean =>
  template.required && template.type.name === 'BoardField';

export const getWorkflowFieldIssue = ({
  hasAutoBoard,
  isConnected,
  template,
  value,
}: WorkflowFieldContext & {
  isConnected: boolean;
  template: FieldInputTemplate;
  value: unknown;
}): WorkflowFieldIssue | null => {
  if (isConnected) {
    return null;
  }

  if (!template.required && isEmptyOptionalValue(value)) {
    return null;
  }

  // An editable list reports which count or entry rule it breaks; the generic reasons cannot say.
  if (template.type.cardinality === 'COLLECTION' && Array.isArray(value) && isDirectInputField(template)) {
    return toInvalidValueIssue(getWorkflowCollectionInvalidReason(template, value));
  }

  if (template.type.name === 'LoRAField' && isDirectInputField(template) && !isEmptyOptionalValue(value)) {
    return toInvalidValueIssue(getLoraCollectionInvalidReason(toLoraFieldCollectionList(value)));
  }

  if (
    isWorkflowGeneratorFieldTypeName(template.type.name) &&
    isDirectInputField(template) &&
    !isEmptyOptionalValue(value)
  ) {
    const generator = parseWorkflowGeneratorValue(template.type.name, value);

    return toInvalidValueIssue(generator === null ? 'Invalid value.' : getWorkflowGeneratorInvalidReason(generator));
  }

  if (!template.required) {
    return isDirectInputField(template) && !isWorkflowFieldValueValid(template, value)
      ? toInvalidValueIssue('Invalid value.')
      : null;
  }

  if (template.input === 'connection') {
    return MISSING_CONNECTION;
  }

  // An unset board compiles as Auto; None never names a board.
  if (
    isRequiredBoardField(template) &&
    (value === 'none' || (!hasAutoBoard && (value === 'auto' || isEmptyOptionalValue(value))))
  ) {
    return WORKFLOW_FIELD_MISSING_VALUE;
  }

  if (isWorkflowFieldValueValid(template, value)) {
    return null;
  }

  if (!isDirectInputField(template)) {
    return MISSING_CONNECTION;
  }

  return isEmptyOptionalValue(value) ? WORKFLOW_FIELD_MISSING_VALUE : toInvalidValueIssue('Invalid value.');
};

// Raw hex (not Chakra tokens) because xyflow handles are styled inline.
const FIELD_TYPE_COLORS: Record<string, string> = {
  AnyField: '#9ca3af',
  BoardField: '#a78bfa',
  BooleanField: '#4ade80',
  CLIPField: '#2dd4bf',
  ColorField: '#f472b6',
  ConditioningField: '#22d3ee',
  ControlField: '#5eead4',
  DenoiseMaskField: '#93c5fd',
  EnumField: '#60a5fa',
  FileField: '#22d3ee',
  FloatField: '#fb923c',
  ImageField: '#c4b5fd',
  IntegerField: '#f87171',
  LatentsField: '#f9a8d4',
  LoRAField: '#e879f9',
  ModelIdentifierField: '#14b8a6',
  SchedulerField: '#3b82f6',
  SavedWorkflowField: '#818cf8',
  StringField: '#facc15',
  UNetField: '#fca5a5',
  VAEField: '#2563eb',
};

const FALLBACK_COLORS = ['#06b6d4', '#a855f7', '#22c55e', '#f97316', '#ec4899', '#0d9488'];

export const getFieldTypeColor = (type: FieldType): string => {
  const known = FIELD_TYPE_COLORS[type.name];

  if (known) {
    return known;
  }

  let hash = 0;

  for (const char of type.name) {
    hash = (hash * 31 + char.charCodeAt(0)) % FALLBACK_COLORS.length;
  }

  return FALLBACK_COLORS[hash] as string;
};

export const getFieldTypeLabel = (type: FieldType): string => {
  const base = type.name.replace(/Field$/, '');

  if (type.cardinality === 'COLLECTION') {
    return `${base} Collection`;
  }

  if (type.cardinality === 'SINGLE_OR_COLLECTION') {
    return `${base} (single or collection)`;
  }

  return base;
};

export const isHiDiffusionNode = (type: string): boolean =>
  type === 'denoise_latents' || type === 'denoise_latents_meta';

/** Translate legacy nullable ratios before fresh template defaults can hide their manual intent. */
export const normalizeHiDiffusionInputs = (
  inputs: Record<string, WorkflowFieldInstance>,
  original: Record<string, Pick<WorkflowFieldInstance, 'value'>> = inputs,
  connectedFields: ReadonlySet<string> = new Set()
): void => {
  const automatic = original.hidiffusion_auto_ratios?.value;
  const auto =
    typeof automatic === 'boolean'
      ? automatic
      : original.hidiffusion_t1_ratio?.value === null &&
        original.hidiffusion_t2_ratio?.value === null &&
        !connectedFields.has('hidiffusion_t1_ratio') &&
        !connectedFields.has('hidiffusion_t2_ratio');
  inputs.hidiffusion_auto_ratios = { ...inputs.hidiffusion_auto_ratios, name: 'hidiffusion_auto_ratios', value: auto };
  for (const name of ['hidiffusion_t1_ratio', 'hidiffusion_t2_ratio']) {
    const value = original[name]?.value;
    inputs[name] = {
      ...inputs[name],
      name,
      value: value === null ? 0 : (value ?? inputs[name]?.value ?? (name === 'hidiffusion_t1_ratio' ? 0.4 : 0)),
    };
  }
};

export const isHiDiffusionRatioField = (name: string): boolean =>
  name === 'hidiffusion_t1_ratio' || name === 'hidiffusion_t2_ratio';
