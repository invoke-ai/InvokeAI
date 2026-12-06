/**
 * The tuned video record cases, shared by `videoRecallContract.test.ts` and the preview panel's record-key test: every
 * case of the video coverage matrix, run with every recallable value tuned away from its default and every component
 * slot filled, so each key a builder can write is written.
 */

import type {
  GenerateLora,
  GenerationModelCatalogItem as ModelConfig,
  MainModelConfig,
} from '@features/generation/contracts';
import type {
  VideoComponentSlotPolicy,
  VideoGenerationMode,
  VideoSettings,
  VideoSourceClip,
  VideoWidgetValues,
} from '@features/video';
import type { Case } from '@features/video/core/videoGraphCoverage.testing';

import {
  compileVideoGraph,
  getDefaultVideoSettings,
  getVideoComponentSectionPolicy,
  getVideoModelPolicy,
  getVideoValidationReasons,
  resolveVideoMode,
} from '@features/video';
import {
  AUTO_DURATION_CASES,
  candidatesForSlot,
  cases,
  createModel,
  DURATION_HEAD,
} from '@features/video/core/videoGraphCoverage.testing';
import { expect } from 'vitest';

import { recordOf } from './recallContract.testing';
// Distinct names per slot so a swapped slot cannot pass; a 10:7 ratio, which no preset has and no canvas keeps once
// snapped, so a media-sized canvas is never also a preset's and only the media say which resolution sized it; and trims
// inside the clips, so a trim is a recorded choice and not the clip's own bounds.
const FIRST_FRAME = { height: 700, image_name: 'first.png', width: 1000 };
const LAST_FRAME = { height: 700, image_name: 'last.png', width: 1000 };
const SOURCE_VIDEO: VideoSourceClip = {
  endFrame: 43,
  fps: 30,
  height: 700,
  numFrames: 120,
  startFrame: 4,
  video_name: 'source.mp4',
  width: 1000,
};
const CONDITIONING_VIDEO = { fps: 30, height: 700, numFrames: 120, video_name: 'conditioning.mp4', width: 1000 };

/** The conditioning each mode needs, as `MODE_INPUTS` in the coverage fixture gives it, with recallable choices made. */
export const TUNED_MEDIA: Record<VideoGenerationMode, Partial<VideoSettings>> = {
  'audio-to-video': { conditioningClip: { clip: CONDITIONING_VIDEO, fpsKnown: true, role: 'audio' } },
  extend: { sourceVideo: SOURCE_VIDEO },
  'first-frame': { firstFrameImage: FIRST_FRAME },
  'first-last': { firstFrameImage: FIRST_FRAME, lastFrameImage: LAST_FRAME },
  'last-frame': { lastFrameImage: LAST_FRAME },
  reference: {
    references: [
      {
        clip: {
          endFrame: 50,
          fps: 24,
          height: 480,
          numFrames: 96,
          startFrame: 3,
          video_name: 'reference.mp4',
          width: 832,
        },
        conditioning: 'video',
        kind: 'video',
      },
      { detail: 'match', image: { height: 600, image_name: 'reference.png', width: 800 }, kind: 'image' },
    ],
  },
  txt2vid: {},
  'video-to-audio': { conditioningClip: { clip: CONDITIONING_VIDEO, fpsKnown: true, role: 'video' } },
};

/** A concept every family loads, at a weight other than the default; named so no accelerator claims it. */
const tunedLora = (model: MainModelConfig): GenerateLora => ({
  isEnabled: true,
  model: { base: model.base, key: `tuned-lora-${model.base}`, name: 'Contract style LoRA', type: 'lora' },
  weight: 0.75,
});

/**
 * A main slot is offered both shapes: a component source takes a folder, but the low-noise expert and the hybrid base
 * take a single file, which the coverage pool -- it fills only required slots -- never needs.
 */
export const componentCandidates = (slot: VideoComponentSlotPolicy): ModelConfig[] =>
  candidatesForSlot(slot).flatMap((candidate) =>
    slot.valueKind === 'main'
      ? [candidate, { ...candidate, format: 'checkpoint', key: `${candidate.key}-single-file` }]
      : [candidate]
  );

/** Every slot the model offers, optional ones included: an empty slot leaves its metadata key unwritten. */
const fillEveryComponentSlot = (model: MainModelConfig, settings: VideoSettings, label: string): VideoSettings => {
  const { slots } = getVideoComponentSectionPolicy(model, settings);
  let filled = settings;

  for (const slot of slots) {
    const context = { model, selectedComponents: filled, settings: filled };
    const candidate =
      filled[slot.key] ?? componentCandidates(slot).find((c) => !slot.filter || slot.filter(c, context));

    filled = { ...filled, [slot.key]: (candidate ?? null) as never };
  }

  expect(
    slots.filter((slot) => !filled[slot.key]).map((slot) => slot.key),
    `${label}: no candidate fills these slots`
  ).toEqual([]);

  return filled;
};

export const tunedValuesFor = (testCase: Case, model: MainModelConfig): VideoWidgetValues => {
  const conditioned: VideoSettings = {
    ...getDefaultVideoSettings(model),
    ...TUNED_MEDIA[testCase.mode],
    ...(testCase.autoDuration ? { autoDuration: true, ltx2DurationHeadModel: DURATION_HEAD as never } : {}),
  };
  const { defaults, fps, frames, targetResolutions, ui } = getVideoModelPolicy(model, conditioned);
  const nudged = (visible: boolean, value: number | null, fallback: number | null) =>
    visible && value !== null ? value + 0.5 : fallback;
  const tuned: VideoSettings = {
    ...fillEveryComponentSlot(model, conditioned, testCase.label),
    // The panel runs 16:9.
    aspectRatioId: '9:16',
    audioCfgScale: nudged(ui.audioCfgVisible, defaults.audioCfgScale, conditioned.audioCfgScale),
    cfgScale: ui.cfgVisible ? defaults.cfgScale + 0.5 : conditioned.cfgScale,
    cfgScaleLowNoise: nudged(ui.cfgLowNoiseVisible, defaults.cfgScaleLowNoise, conditioned.cfgScaleLowNoise),
    fps: fps.editable ? fps.defaultValue + 1 : conditioned.fps,
    h3HybridStartBlock: conditioned.h3HybridStartBlock + 5,
    loras: [tunedLora(model)],
    ltx2ExtendContextFrames: ui.extendContext
      ? ui.extendContext.value + ui.extendContext.step
      : conditioned.ltx2ExtendContextFrames,
    modalityScale: nudged(ui.modalityVisible, defaults.modalityScale, conditioned.modalityScale),
    // Non-empty: an empty recorded negative prompt deliberately leaves the panel's own.
    negativePrompt: 'tuned negative',
    negativePromptEnabled: true,
    numFrames:
      frames.kind === 'grid'
        ? frames.defaultValue + frames.step
        : frames.choices[frames.choices.indexOf(frames.defaultValue) + 1]!,
    positivePrompt: 'tuned prompt',
    seed: 4242,
    seedMode: 'fixed',
    stgScale: nudged(ui.stgVisible, defaults.stgScale, conditioned.stgScale),
    steps: ui.stepsEditable ? defaults.steps + 1 : conditioned.steps,
    // The last single-stage resolution besides the default: on Wan the extrapolated 1080p, whose short side snaps off
    // the grid, so a media-sized canvas there cannot be resolved from its own shape.
    targetResolution:
      testCase.targetResolution ??
      // At this fixture's 10:7 media ratio, 544p and legacy 768 lowres both yield 768x544.
      // Dimensions alone cannot distinguish those presets; use the unambiguous 480p draft.
      (model.base === 'minimax-h3' ? '480p' : undefined) ??
      targetResolutions
        .filter((option) => option.id !== defaults.targetResolution && option.stages === undefined)
        .at(-1)!.id,
  };

  expect(resolveVideoMode(tuned), `${testCase.label}: the tuned media resolve to another mode`).toBe(testCase.mode);
  expect(getVideoValidationReasons(model, tuned), `${testCase.label}: the tuned run is not satisfiable`).toEqual([]);

  return { ...tuned, model };
};

export interface VideoRecordCase {
  label: string;
  model: MainModelConfig;
  record: Record<string, unknown>;
  tuned: VideoWidgetValues;
}

let recordCases: VideoRecordCase[] | undefined;

/** Every coverage case, auto duration included, compiled from its tuned values; built once on first use. */
export const videoRecordCases = (): VideoRecordCase[] =>
  (recordCases ??= [...cases, ...AUTO_DURATION_CASES].map((testCase) => {
    const model = createModel(testCase);
    const tuned = tunedValuesFor(testCase, model);

    return { label: testCase.label, model, record: recordOf(compileVideoGraph(tuned, model), tuned), tuned };
  }));
