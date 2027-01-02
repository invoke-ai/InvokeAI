/** Auto inpaint's rules: which models run them, how stored rules read, what each redraws with and what blocks a run. */

import type { ObjectDetectorModel, ObjectDetectorRef } from '@features/models/objectDetectors';

import { isFluxFillModel } from '@features/models/architectures';
import {
  DETECT_MAX_OBJECTS,
  isObjectDetectorModel,
  parseDetectPhrases,
  pickDefaultObjectDetector,
} from '@features/models/objectDetectors';

import type { GenerationIssue } from './generationIssues';
import type { AutoInpaintRule, GenerateModelConfig, GenerateSettings } from './types';

/** The families with an image-to-image pipeline, which `buildImageToImagePipeline` builds one for each. */
export const IMAGE_TO_IMAGE_PIPELINE_BASES = [
  'anima',
  'flux',
  'flux2',
  'krea-2',
  'moss-image',
  'qwen-image',
  'sd-1',
  'sdxl',
  'z-image',
] as const;

export type ImageToImagePipelineBase = (typeof IMAGE_TO_IMAGE_PIPELINE_BASES)[number];

/** FLUX Fill is conditioned on its own mask inputs and cannot take a redraw of a found object. */
export const supportsAutoInpaint = (model: GenerateModelConfig | undefined): boolean =>
  model?.type === 'main' &&
  (IMAGE_TO_IMAGE_PIPELINE_BASES as readonly string[]).includes(model.base) &&
  !isFluxFillModel(model);

export const MAX_AUTO_INPAINT_RULES = 4;
export const DEFAULT_AUTO_INPAINT_STRENGTH = 0.4;
export const MIN_AUTO_INPAINT_STRENGTH = 0.05;
export const MAX_AUTO_INPAINT_STRENGTH = 1;
export const DEFAULT_AUTO_INPAINT_SCORE = 0.4;
export const MIN_AUTO_INPAINT_SCORE = 0.05;
export const MAX_AUTO_INPAINT_SCORE = 0.95;
export const DEFAULT_AUTO_INPAINT_MAX_OBJECTS = 8;
export const MIN_AUTO_INPAINT_MAX_OBJECTS = 1;
export const MAX_AUTO_INPAINT_MAX_OBJECTS = DETECT_MAX_OBJECTS;

const PREFERRED_CLASS = 'face';

/** A new rule on the default detector, looking for faces where it knows them and for its first class otherwise. */
export const createAutoInpaintRule = (models: readonly ObjectDetectorModel[]): AutoInpaintRule => {
  const detector = pickDefaultObjectDetector(models);
  const label =
    detector?.labels?.find((candidate) => candidate.toLowerCase() === PREFERRED_CLASS) ?? detector?.labels?.[0];

  return {
    detector,
    id: `auto_inpaint_rule_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`,
    labels: label === undefined ? [] : [label],
    maxObjects: DEFAULT_AUTO_INPAINT_MAX_OBJECTS,
    outline: false,
    prompt: '',
    scoreThreshold: DEFAULT_AUTO_INPAINT_SCORE,
    strength: DEFAULT_AUTO_INPAINT_STRENGTH,
    text: '',
    useMainPrompt: false,
  };
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value);

const getStrings = (value: unknown): string[] =>
  Array.isArray(value) ? [...new Set(value.filter((entry): entry is string => typeof entry === 'string'))] : [];

const normalizeDetector = (value: unknown): ObjectDetectorRef | null => {
  if (
    !isRecord(value) ||
    typeof value.key !== 'string' ||
    typeof value.hash !== 'string' ||
    typeof value.name !== 'string' ||
    typeof value.base !== 'string' ||
    (value.type !== 'object_detector' && value.type !== 'sam3')
  ) {
    return null;
  }

  return {
    base: value.base,
    hash: value.hash,
    key: value.key,
    labels: Array.isArray(value.labels) ? getStrings(value.labels) : null,
    name: value.name,
    type: value.type,
  };
};

const clampOr = (value: unknown, min: number, max: number, fallback: number): number =>
  typeof value === 'number' && Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;

/** Stored rules read field by field; what is not a rule is dropped, and so is everything past the rule limit. */
export const normalizeAutoInpaintRules = (value: unknown): AutoInpaintRule[] => {
  if (!Array.isArray(value)) {
    return [];
  }

  const ids = new Set<string>();

  return value
    .filter(isRecord)
    .slice(0, MAX_AUTO_INPAINT_RULES)
    .map((rule, index) => {
      let id = typeof rule.id === 'string' && rule.id !== '' ? rule.id : `auto_inpaint_rule_${index}`;

      while (ids.has(id)) {
        id = `${id}_${index}`;
      }
      ids.add(id);

      return {
        detector: normalizeDetector(rule.detector),
        id,
        labels: getStrings(rule.labels),
        maxObjects: Math.round(
          clampOr(
            rule.maxObjects,
            MIN_AUTO_INPAINT_MAX_OBJECTS,
            MAX_AUTO_INPAINT_MAX_OBJECTS,
            DEFAULT_AUTO_INPAINT_MAX_OBJECTS
          )
        ),
        outline: rule.outline === true,
        prompt: typeof rule.prompt === 'string' ? rule.prompt : '',
        scoreThreshold: clampOr(
          rule.scoreThreshold,
          MIN_AUTO_INPAINT_SCORE,
          MAX_AUTO_INPAINT_SCORE,
          DEFAULT_AUTO_INPAINT_SCORE
        ),
        strength: clampOr(
          rule.strength,
          MIN_AUTO_INPAINT_STRENGTH,
          MAX_AUTO_INPAINT_STRENGTH,
          DEFAULT_AUTO_INPAINT_STRENGTH
        ),
        text: typeof rule.text === 'string' ? rule.text : '',
        useMainPrompt: rule.useMainPrompt === true,
      };
    });
};

export const cloneAutoInpaintRules = (rules: readonly AutoInpaintRule[] = []): AutoInpaintRule[] =>
  rules.map((rule) => ({
    ...rule,
    detector: rule.detector
      ? { ...rule.detector, labels: rule.detector.labels ? [...rule.detector.labels] : null }
      : null,
    labels: [...rule.labels],
  }));

/** The classes or phrases a rule looks for, as its detector reads them. */
export const getAutoInpaintRuleTargets = (rule: AutoInpaintRule): string[] =>
  rule.detector && rule.detector.labels === null ? parseDetectPhrases(rule.text) : rule.labels;

/**
 * What a rule's objects are redrawn with: its own prompt; else the main prompt where it asks for it; else the class
 * name, which is a constant for a single class and otherwise each object's own. Classes are never joined.
 */
export type AutoInpaintPrompt =
  | { source: 'own'; text: string }
  | { source: 'main' }
  | { source: 'class'; text: string }
  | { source: 'hitClass' };

export const getAutoInpaintRulePrompt = (rule: AutoInpaintRule): AutoInpaintPrompt => {
  const own = rule.prompt.trim();

  if (own !== '') {
    return { source: 'own', text: own };
  }

  if (rule.useMainPrompt) {
    return { source: 'main' };
  }

  const targets = getAutoInpaintRuleTargets(rule);

  return targets.length === 1 ? { source: 'class', text: targets[0]! } : { source: 'hitClass' };
};

const ISSUE_KEY = 'widgets.generate.issues';

const isWithin = (value: number, min: number, max: number): boolean => value >= min && value <= max;

/**
 * Why Auto inpaint cannot run, each naming its rule; `models` adds the installed-detector check. Nothing is reported
 * while it is off or the model cannot run it. Callers leave it out for Canvas runs, which never run it.
 */
export const getAutoInpaintIssues = (
  model: GenerateModelConfig,
  settings: Pick<GenerateSettings, 'autoInpaintEnabled' | 'autoInpaintRules'>,
  models?: readonly Pick<ObjectDetectorModel, 'is_missing' | 'key' | 'type'>[]
): GenerationIssue[] => {
  if (!settings.autoInpaintEnabled || !supportsAutoInpaint(model)) {
    return [];
  }

  const issues: GenerationIssue[] = [];

  if (settings.autoInpaintRules.length === 0) {
    issues.push({
      id: 'autoInpaint:noRule',
      message: 'Add a rule to Auto inpaint, or turn it off.',
      messageKey: `${ISSUE_KEY}.autoInpaintNoRule`,
      target: { section: 'refiner' },
    });
  }

  settings.autoInpaintRules.forEach((rule, index) => {
    const number = index + 1;
    const report = (key: string, message: string, values: Record<string, number | string> = {}) => {
      issues.push({
        id: `autoInpaint:${key}:${rule.id}`,
        message: `Auto inpaint rule ${number}: ${message}`,
        messageKey: `${ISSUE_KEY}.${key}`,
        messageValues: { rule: number, ...values },
        target: { autoInpaintRuleId: rule.id, section: 'refiner' },
      });
    };
    const { detector } = rule;

    if (!detector) {
      report('autoInpaintNoDetector', 'choose a detector.');
    } else {
      const isInstalled = models?.some(
        (entry) => entry.key === detector.key && !entry.is_missing && isObjectDetectorModel(entry)
      );

      if (isInstalled === false) {
        report('autoInpaintDetectorNotInstalled', `detector "${detector.name}" is not installed.`, {
          name: detector.name,
        });
      }

      if (detector.labels === null) {
        if (parseDetectPhrases(rule.text).length === 0) {
          report('autoInpaintNoText', 'describe what to look for.');
        }
      } else if (rule.labels.length === 0) {
        report('autoInpaintNoClass', 'pick at least one class.');
      } else {
        const known = new Set(detector.labels.map((label) => label.toLowerCase()));
        const unknown = rule.labels.find((label) => !known.has(label.toLowerCase()));

        if (unknown !== undefined) {
          report('autoInpaintUnknownClass', `${detector.name} has no class "${unknown}".`, {
            label: unknown,
            name: detector.name,
          });
        }
      }
    }

    if (!isWithin(rule.strength, MIN_AUTO_INPAINT_STRENGTH, MAX_AUTO_INPAINT_STRENGTH)) {
      report(
        'autoInpaintStrength',
        `strength must be between ${MIN_AUTO_INPAINT_STRENGTH} and ${MAX_AUTO_INPAINT_STRENGTH}.`,
        { max: MAX_AUTO_INPAINT_STRENGTH, min: MIN_AUTO_INPAINT_STRENGTH }
      );
    }

    if (!isWithin(rule.scoreThreshold, MIN_AUTO_INPAINT_SCORE, MAX_AUTO_INPAINT_SCORE)) {
      report(
        'autoInpaintScore',
        `minimum score must be between ${MIN_AUTO_INPAINT_SCORE} and ${MAX_AUTO_INPAINT_SCORE}.`,
        { max: MAX_AUTO_INPAINT_SCORE, min: MIN_AUTO_INPAINT_SCORE }
      );
    }

    if (
      !Number.isInteger(rule.maxObjects) ||
      !isWithin(rule.maxObjects, MIN_AUTO_INPAINT_MAX_OBJECTS, MAX_AUTO_INPAINT_MAX_OBJECTS)
    ) {
      report(
        'autoInpaintMaxObjects',
        `max objects must be between ${MIN_AUTO_INPAINT_MAX_OBJECTS} and ${MAX_AUTO_INPAINT_MAX_OBJECTS}.`,
        { max: MAX_AUTO_INPAINT_MAX_OBJECTS, min: MIN_AUTO_INPAINT_MAX_OBJECTS }
      );
    }
  });

  return issues;
};
