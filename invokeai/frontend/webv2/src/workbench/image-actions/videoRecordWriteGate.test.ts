/**
 * The video record write gate, the twin of `imageRecordWriteGate.test.ts`: a setting that changes the compiled video
 * graph must change the record, or recall cannot restore it.
 *
 * Every video setting is varied, one at a time, from each case of the video coverage matrix (auto duration included)
 * and through supplier switches (a single-file main's component source against another, or against its own
 * components). Whenever the varied graph differs from the baseline in what the run reads, the record must differ too.
 * A setting that never reaches the graph passes without a trace, so a second test holds every setting to changing some
 * case's graph unless it is listed as graph-inert.
 */

import type {
  GenerateLora,
  GenerationModelCatalogItem as ModelConfig,
  MainModelConfig,
} from '@features/generation/contracts';
import type { SupportedVideoBase, VideoSettings } from '@features/video';
import type { Case } from '@features/video/core/videoGraphCoverage.testing';

import {
  compileVideoGraph,
  getVideoComponentSectionPolicy,
  getVideoModelPolicy,
  getVideoValidationReasons,
  SUPPORTED_VIDEO_BASES,
} from '@features/video';
import {
  AUTO_DURATION_CASES,
  cases,
  DURATION_HEAD,
  satisfiedSettingsForCase,
  satisfyRequiredComponents,
} from '@features/video/core/videoGraphCoverage.testing';
import { areJsonValuesStructurallyEqual } from '@platform/core/json';
import { describe, expect, it } from 'vitest';

import { recordOf } from './recallContract.testing';
import { graphHint, type NormalizedGraph, normalizeGraph, show } from './recordWriteGate.testing';
import { componentCandidates } from './videoRecordCases.testing';

type Setting = keyof VideoSettings;

interface GateCase {
  label: string;
  model: MainModelConfig;
  settings: VideoSettings;
}

interface VariationContext {
  model: MainModelConfig;
  settings: VideoSettings;
}

/** Candidate values for one setting, each different from the current one; validation may refuse some of them. */
type Variation = (context: VariationContext) => unknown[];

interface Compiled {
  graph: NormalizedGraph;
  record: Record<string, unknown>;
}

/** A compile that validation accepted but the builder still threw on: policy and builder disagree. */
interface Drift {
  drift: string;
}

/** Null where validation refused the settings; a `Drift` where it did not. */
const compileCase = (model: MainModelConfig, settings: VideoSettings): Compiled | Drift | null => {
  try {
    const compiled = compileVideoGraph(settings, model);

    return { graph: normalizeGraph(compiled.backendGraph), record: recordOf(compiled, settings) };
  } catch (error) {
    return getVideoValidationReasons(model, settings).length > 0
      ? null
      : { drift: error instanceof Error ? error.message : String(error) };
  }
};

const isDrift = (result: Compiled | Drift | null): result is Drift => result !== null && 'drift' in result;

// ---------------------------------------------------------------------------------------------------------------
// Variation table

const others = <T>(current: T, all: readonly T[]): T[] => all.filter((value) => value !== current);

const stepped =
  (delta: number, min = Number.NEGATIVE_INFINITY, max = Number.POSITIVE_INFINITY) =>
  (current: number): number[] =>
    [current + delta, current - delta].filter((value) => value >= min && value <= max && value !== current);

const nullableNumber =
  (...values: number[]) =>
  (current: number | null): Array<number | null> =>
    current === null ? values : [null, ...values.filter((value) => value !== current).slice(0, 1)];

const flip = (current: boolean): boolean[] => [!current];

const GATE_IMAGE = { height: 704, image_name: 'gate-frame.png', width: 1248 };
const GATE_CLIP = {
  endFrame: 47,
  fps: 24,
  height: 704,
  numFrames: 48,
  startFrame: 0,
  video_name: 'gate-clip.mp4',
  width: 1248,
};
const { endFrame: _end, startFrame: _start, ...GATE_CLIP_REF } = GATE_CLIP;

/** A media slot: another medium where one is set, and cleared; the medium where none is. */
const media =
  <T>(added: T, other: (current: T) => T) =>
  (current: T | null): Array<T | null> =>
    current === null ? [added] : [null, other(current)];

const acceptedCandidates = (model: MainModelConfig, settings: VideoSettings, key: Setting): ModelConfig[] => {
  const slot = getVideoComponentSectionPolicy(model, settings).slots.find((candidate) => candidate.key === key);

  if (!slot) {
    return [];
  }

  const context = { model, selectedComponents: settings, settings };

  return componentCandidates(slot).filter((candidate) => !slot.filter || slot.filter(candidate, context));
};

/** Another candidate the slot accepts (up to two), and null when a component is selected. */
const componentVariation =
  (key: Setting): Variation =>
  ({ model, settings }) => {
    const current = settings[key] as { key: string } | null;
    const picks = acceptedCandidates(model, settings, key)
      .filter((candidate) => candidate.key !== current?.key)
      .slice(0, 2);

    return current ? [null, ...picks] : picks;
  };

const VARIATIONS = {
  // Prompts and the batch.
  batchCount: ({ settings }) => stepped(1, 1)(settings.batchCount),
  dynamicPromptsCombinatorial: ({ settings }) => flip(settings.dynamicPromptsCombinatorial),
  dynamicPromptsEnabled: ({ settings }) => flip(settings.dynamicPromptsEnabled),
  dynamicPromptsMaxPrompts: ({ settings }) => stepped(3, 1)(settings.dynamicPromptsMaxPrompts),
  dynamicPromptsResample: ({ settings }) => flip(settings.dynamicPromptsResample),
  dynamicPromptsSampleSeed: ({ settings }) => stepped(7, 0)(settings.dynamicPromptsSampleSeed),
  dynamicPromptsSeedBehaviour: ({ settings }) =>
    others(settings.dynamicPromptsSeedBehaviour, ['per-iteration', 'per-image']),
  negativePrompt: ({ settings }) => [`${settings.negativePrompt} gate`],
  negativePromptEnabled: ({ settings }) => flip(settings.negativePromptEnabled),
  negativePromptHeightPx: ({ settings }) => stepped(20, 56, 240)(settings.negativePromptHeightPx),
  positivePrompt: ({ settings }) => [`${settings.positivePrompt} gate`],
  positivePromptHeightPx: ({ settings }) => stepped(20, 96, 360)(settings.positivePromptHeightPx),
  seed: ({ settings }) => [settings.seed + 1],
  seedMode: ({ settings }) => others(settings.seedMode, ['random', 'fixed', 'increment', 'decrement']),

  // Identity: the model key is read by the project, the model by the graph.
  modelKey: ({ settings }) => [`${settings.modelKey}-gate`],

  // Conditioning media. A medium that switches the mode to one the model lacks is refused.
  conditioningClip: ({ settings }) => {
    const current = settings.conditioningClip;
    // One frame short of the whole clip at the start: the snapped length, and so `num_frames`, can stay the same.
    const trim = current && { endFrame: current.clip.numFrames - 1, startFrame: 1 };

    return [
      ...media<NonNullable<VideoSettings['conditioningClip']>>(
        { clip: GATE_CLIP_REF, fpsKnown: true, role: 'audio' },
        (clip) => ({ ...clip, role: clip.role === 'audio' ? 'video' : 'audio' })
      )(current),
      ...(current && trim ? [{ ...current, trim }] : []),
    ];
  },
  firstFrameImage: ({ settings }) =>
    media(GATE_IMAGE, (current) => ({ ...current, image_name: `${current.image_name}-gate` }))(
      settings.firstFrameImage
    ),
  lastFrameImage: ({ settings }) =>
    media(GATE_IMAGE, (current) => ({ ...current, image_name: `${current.image_name}-gate` }))(settings.lastFrameImage),
  references: ({ settings }) => {
    const added = { detail: 'max' as const, image: GATE_IMAGE, kind: 'image' as const };
    const [first, ...rest] = settings.references;

    return first
      ? [
          [],
          [...settings.references, { ...added, image: { ...GATE_IMAGE, image_name: 'gate-reference-2.png' } }],
          ...(first.kind === 'image'
            ? [[{ ...first, detail: first.detail === 'max' ? 'match' : 'max' }, ...rest]]
            : []),
        ]
      : [[added]];
  },
  sourceVideo: ({ settings }) =>
    media(GATE_CLIP, (current) => ({ ...current, startFrame: current.startFrame + 4 }))(settings.sourceVideo),

  // Size and length.
  aspectRatioId: ({ settings }) => others(settings.aspectRatioId, ['16:9', '1:1', '9:16']),
  fps: ({ settings }) => stepped(1, 1, 120)(settings.fps),
  numFrames: ({ model, settings }) => {
    const { frames } = getVideoModelPolicy(model, settings);

    return frames.kind === 'grid'
      ? stepped(frames.step, frames.min, frames.max)(settings.numFrames)
      : others(settings.numFrames, frames.choices).slice(0, 2);
  },
  targetResolution: ({ model, settings }) =>
    others(
      settings.targetResolution,
      getVideoModelPolicy(model, settings).targetResolutions.map((option) => option.id)
    ).slice(0, 3),

  // Sampling.
  acceleratorEnabled: ({ settings }) => flip(settings.acceleratorEnabled),
  acceleratorLoraKeys: ({ settings }) => (settings.acceleratorLoraKeys.length > 0 ? [[]] : [['gate-accelerator']]),
  audioCfgScale: ({ settings }) => nullableNumber(2, 5)(settings.audioCfgScale),
  cfgScale: ({ settings }) => stepped(0.5, 1, 20)(settings.cfgScale),
  cfgScaleLowNoise: ({ settings }) => nullableNumber(2, 4)(settings.cfgScaleLowNoise),
  ltx2ExtendContextFrames: ({ settings }) => stepped(8, 1, 257)(settings.ltx2ExtendContextFrames),
  modalityScale: ({ settings }) => nullableNumber(1.5, 3)(settings.modalityScale),
  stgScale: ({ settings }) => nullableNumber(0.5, 1.5)(settings.stgScale),
  steps: ({ settings }) => stepped(3, 1)(settings.steps),

  // Components.
  autoDuration: ({ settings }) => flip(settings.autoDuration),
  componentSourceModel: componentVariation('componentSourceModel'),
  h3HybridBaseModel: componentVariation('h3HybridBaseModel'),
  h3HybridStartBlock: ({ settings }) => stepped(5, 0, 49)(settings.h3HybridStartBlock),
  h3TaskOverride: ({ settings }) => others(settings.h3TaskOverride, [undefined, 'fl2va', 'ref2va'] as const),
  h3TextEncoderModel: componentVariation('h3TextEncoderModel'),
  h3TransformerModel: ({ model, settings }) =>
    settings.h3TransformerModel ? [null] : [{ ...model, key: `${model.key}-gate-legacy-transformer` }],
  ltx2DurationHeadModel: ({ settings }) =>
    settings.ltx2DurationHeadModel
      ? [null, { ...DURATION_HEAD, key: 'ltx2-duration-head-gate', name: 'Gate duration head' }]
      : [DURATION_HEAD],
  ltx2TextEncoderModel: componentVariation('ltx2TextEncoderModel'),
  vae: componentVariation('vae'),
  wanLowNoiseModel: componentVariation('wanLowNoiseModel'),
  wanT5EncoderModel: componentVariation('wanT5EncoderModel'),

  // Adapters.
  loras: ({ model, settings }) => {
    const added: GenerateLora = {
      isEnabled: true,
      model: { base: model.base, key: `${model.base}-gate-lora`, name: 'Gate LoRA', type: 'lora' },
      weight: 0.8,
    };
    const [first, ...rest] = settings.loras;

    return first
      ? [
          [...settings.loras, added],
          [],
          [{ ...first, weight: first.weight + 0.2 }, ...rest],
          [{ ...first, isEnabled: !first.isEnabled }, ...rest],
        ]
      : [[added]];
  },
} satisfies Record<Setting, Variation>;

// ---------------------------------------------------------------------------------------------------------------
// Cases

/** Every slot the model offers filled, optional ones included: the hybrid base, for one, is never required. */
const withEveryComponent = (model: MainModelConfig, settings: VideoSettings): VideoSettings => {
  let filled = settings;

  for (const slot of getVideoComponentSectionPolicy(model, settings).slots) {
    const candidate = filled[slot.key] ?? acceptedCandidates(model, filled, slot.key)[0];

    filled = { ...filled, [slot.key]: (candidate ?? null) as never };
  }

  return filled;
};

/** Each case with its required components only, and again with every slot filled where validation accepts that. */
const baselineCases = (base: SupportedVideoBase): GateCase[] =>
  [...cases, ...AUTO_DURATION_CASES]
    .filter((testCase) => testCase.base === base)
    .flatMap((testCase: Case): GateCase[] => {
      const { model, settings } = satisfiedSettingsForCase(testCase);
      const full = withEveryComponent(model, settings);

      return [
        { label: `${testCase.label} (required components)`, model, settings },
        ...(areJsonValuesStructurallyEqual(full, settings) || getVideoValidationReasons(model, full).length > 0
          ? []
          : [{ label: `${testCase.label} (every component)`, model, settings: full }]),
      ];
    });

/**
 * The supplier switch of a single-file main: its component source against another one, and against its own components
 * where the policy lets it run without a source. The source makes the slots it supplies optional; those are cleared.
 */
const supplierVariants = ({ label, model, settings }: GateCase): Array<{ label: string; settings: VideoSettings }> => {
  if (model.format === 'diffusers') {
    return [];
  }

  const sources = acceptedCandidates(model, settings, 'componentSourceModel')
    .filter((candidate) => candidate.key !== settings.componentSourceModel?.key)
    .slice(0, 2)
    .map((source) => {
      let sourced: VideoSettings = { ...settings, componentSourceModel: source as MainModelConfig };
      const { slots } = getVideoComponentSectionPolicy(model, sourced);
      const context = { model, selectedComponents: sourced, settings: sourced };

      for (const slot of slots) {
        if (slot.key !== 'componentSourceModel' && sourced[slot.key] && !slot.required?.(context)) {
          sourced = { ...sourced, [slot.key]: null };
        }
      }

      return { label: `${label} (component source ${source.key})`, settings: sourced };
    });

  if (!settings.componentSourceModel) {
    return sources;
  }

  const own = satisfyRequiredComponents(model, { ...settings, componentSourceModel: null }).settings;

  return [...sources, { label: `${label} (own components)`, settings: own }];
};

/**
 * Where a graph change is deliberately left out of the record, per base. Each entry must still be exercised, so one the
 * builders outgrow fails as stale.
 */
const RECORD_EXCEPTIONS: ReadonlyArray<{
  base: SupportedVideoBase;
  setting: Setting;
  /** The runs the exception covers; every run of the base when absent. */
  when?: (settings: VideoSettings) => boolean;
  reason: string;
}> = [
  {
    base: 'ltx-2',
    reason:
      'Under auto duration the panel count only caps the duration head (`max_num_frames`). The record carries the ' +
      'length that ran, which recall restores with Auto duration off.',
    setting: 'numFrames',
    when: (settings) => settings.autoDuration,
  },
  {
    base: 'ltx-2',
    reason:
      'The record carries the length the head chose (`num_frames`), and recall restores that length with Auto ' +
      'duration off, so no recalled run reads the head.',
    setting: 'ltx2DurationHeadModel',
  },
];

// ---------------------------------------------------------------------------------------------------------------
// Gate

describe('video record write gate', () => {
  it.each([...SUPPORTED_VIDEO_BASES])('records every setting of %s that changes the compiled graph', (base) => {
    const exceptions = RECORD_EXCEPTIONS.filter((entry) => entry.base === base);
    const unusedExceptions = new Set(exceptions);
    const failures: string[] = [];
    const settingsKeys = Object.keys(VARIATIONS) as Setting[];

    const check = (
      { label, settings }: Pick<GateCase, 'label' | 'settings'>,
      setting: Setting,
      after: unknown,
      baseline: Compiled,
      varied: Compiled
    ): boolean => {
      if (
        areJsonValuesStructurallyEqual(baseline.graph, varied.graph) ||
        !areJsonValuesStructurallyEqual(baseline.record, varied.record)
      ) {
        return true;
      }

      const before = settings[setting];
      const exception = exceptions.find((entry) => entry.setting === setting && (entry.when?.(settings) ?? true));

      if (exception) {
        unusedExceptions.delete(exception);
        return true;
      }

      failures.push(
        `\`${label}\`: ${setting} ${show(before)} -> ${show(after)} changes the graph (${graphHint(baseline.graph, varied.graph)}) but not the record`
      );

      return false;
    };

    const gateCases = baselineCases(base);
    let supplierPairs = 0;

    for (const gateCase of gateCases) {
      const { label, model, settings } = gateCase;
      const baseline = compileCase(model, settings);

      if (!baseline || isDrift(baseline)) {
        failures.push(
          `\`${label}\` does not compile${baseline ? ` although validation accepts it: ${baseline.drift}` : ' (validation refuses it)'}`
        );
        continue;
      }

      for (const setting of settingsKeys) {
        const candidates = (VARIATIONS[setting] as Variation)({ model, settings }).filter(
          (value) => !areJsonValuesStructurallyEqual(value, settings[setting])
        );

        for (const value of candidates) {
          const varied = compileCase(model, { ...settings, [setting]: value });

          if (isDrift(varied)) {
            failures.push(
              `\`${label}\`: ${setting} ${show(settings[setting])} -> ${show(value)} does not compile although validation accepts it: ${varied.drift}`
            );
            continue;
          }

          if (varied && !check(gateCase, setting, value, baseline, varied)) {
            break;
          }
        }
      }

      for (const variant of supplierVariants(gateCase)) {
        const varied = compileCase(model, variant.settings);

        if (isDrift(varied)) {
          failures.push(`\`${variant.label}\` does not compile although validation accepts it: ${varied.drift}`);
          continue;
        }

        if (varied && !areJsonValuesStructurallyEqual(baseline.graph, varied.graph)) {
          supplierPairs++;
          check(
            { label: variant.label, settings },
            'componentSourceModel',
            variant.settings.componentSourceModel,
            baseline,
            varied
          );
        }
      }
    }

    // Every family has single-file mains that take a component source.
    expect(supplierPairs, `${base}: no supplier switch reached a graph`).toBeGreaterThan(0);
    expect(failures).toEqual([]);
    expect(
      [...unusedExceptions].map(({ setting }) => setting),
      `${base}: unused record exceptions`
    ).toEqual([]);
  });
});

/**
 * Settings no compiled graph reads, so the gate has nothing to hold to the record: the queue carries them with the
 * batch, or only the UI reads them. One that does change a case's graph fails as stale.
 */
const BATCH = 'The queue fills it from the batch when the graph runs; a graph literal it feeds is overwritten.';
const UI_ONLY = 'The panel reads it; no graph builder does.';

const GRAPH_INERT: ReadonlyArray<{ setting: Setting; reason: string }> = [
  { reason: BATCH, setting: 'batchCount' },
  { reason: BATCH, setting: 'dynamicPromptsCombinatorial' },
  { reason: BATCH, setting: 'dynamicPromptsEnabled' },
  { reason: BATCH, setting: 'dynamicPromptsMaxPrompts' },
  { reason: BATCH, setting: 'dynamicPromptsResample' },
  { reason: BATCH, setting: 'dynamicPromptsSampleSeed' },
  { reason: BATCH, setting: 'dynamicPromptsSeedBehaviour' },
  { reason: BATCH, setting: 'negativePrompt' },
  { reason: BATCH, setting: 'positivePrompt' },
  { reason: BATCH, setting: 'seed' },
  { reason: BATCH, setting: 'seedMode' },
  { reason: UI_ONLY, setting: 'acceleratorLoraKeys' },
  { reason: UI_ONLY, setting: 'modelKey' },
  { reason: UI_ONLY, setting: 'negativePromptHeightPx' },
  { reason: UI_ONLY, setting: 'positivePromptHeightPx' },
  {
    setting: 'h3TransformerModel',
    reason: 'Legacy panels only: reconciliation promotes it to the main model before any graph is built.',
  },
];

/** The settings of `wanted` that change some case's graph, each searched until its first change. */
const settingsChangingAGraph = (wanted: readonly Setting[]): Set<Setting> => {
  const unresolved = new Set(wanted);
  const reaching = new Set<Setting>();

  for (const base of SUPPORTED_VIDEO_BASES) {
    for (const { model, settings } of baselineCases(base)) {
      if (unresolved.size === 0) {
        return reaching;
      }

      const baseline = compileCase(model, settings);

      if (!baseline || isDrift(baseline)) {
        continue;
      }

      for (const setting of unresolved) {
        const candidates = (VARIATIONS[setting] as Variation)({ model, settings }).filter(
          (value) => !areJsonValuesStructurallyEqual(value, settings[setting])
        );

        for (const value of candidates) {
          const varied = compileCase(model, { ...settings, [setting]: value });

          if (varied && !isDrift(varied) && !areJsonValuesStructurallyEqual(baseline.graph, varied.graph)) {
            reaching.add(setting);
            unresolved.delete(setting);
            break;
          }
        }
      }
    }
  }

  return reaching;
};

/**
 * Settings that reach the graph only together with another change, so no single-setting variation is accepted. Each
 * still has to stay unreachable alone, or it belongs in the gate.
 */
const REFUSED_ALONE: ReadonlyArray<{ setting: Setting; reason: string }> = [
  {
    setting: 'h3TaskOverride',
    reason:
      'The two H3 tasks share no mode, so overriding the task without new media is refused. The record holds the ' +
      'overridden task in `model`.',
  },
];

const ALL_SETTINGS = Object.keys(VARIATIONS) as Setting[];
const INERT_SETTINGS = [...GRAPH_INERT, ...REFUSED_ALONE].map(({ setting }) => setting);

describe('video record write gate reachability', () => {
  it('varies every setting that is not graph-inert into some case graph', () => {
    const reaching = settingsChangingAGraph(ALL_SETTINGS.filter((setting) => !INERT_SETTINGS.includes(setting)));

    expect(ALL_SETTINGS.filter((setting) => !INERT_SETTINGS.includes(setting) && !reaching.has(setting))).toEqual([]);
  });

  it('lists no graph-inert setting that changes a case graph', () => {
    const reaching = settingsChangingAGraph(INERT_SETTINGS);

    expect(
      [...GRAPH_INERT, ...REFUSED_ALONE]
        .filter(({ setting }) => reaching.has(setting))
        .map(({ setting, reason }) => `${setting} (${reason})`)
    ).toEqual([]);
  });
});
