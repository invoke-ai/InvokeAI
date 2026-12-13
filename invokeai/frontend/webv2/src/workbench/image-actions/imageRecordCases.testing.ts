/**
 * The compiled image cases the record gates share, as definitions: model, settings and, for the Canvas, mode and
 * compile extras. A consumer that varies a setting recompiles through the compile helpers, which hold what belongs to
 * the case rather than to its settings. Call them where the architecture table is seeded.
 */

import type {
  ComponentModelConfig,
  GenerateModelConfig,
  GenerateSettings,
  MainModelConfig,
} from '@features/generation/contracts';
import type { SupportedGenerateBase } from '@features/generation/core/baseGenerationPolicies';
import type { CanvasCompileMode } from '@features/generation/core/canvas/types';

import { canvasModesFor, compile as compileCanvas } from '@features/generation/core/canvas/compileCanvasGraph.testing';
import {
  externalRecallCases,
  flux2DevSourceRecallCase,
  flux3UpsamplerRecallCase,
  fluxReduxRecallCase,
  generateGraphCases,
  krea2EditRecallCase,
  type ModelShape,
  recallTunedSettingsFor,
  sdxlRefinerRecallCase,
} from '@features/generation/core/graphCoverage.testing';
import { compileEditGraph, type EditGraphInput } from '@features/generation/editGraph';
import { compileGenerateGraph } from '@features/generation/graph';
import { getEditValidationIssues, getInstructionEditSupport, isEditBase } from '@features/generation/settings';

export const PROJECT_SETTINGS = { useCpuNoise: true, useNsfwChecker: false, useWatermark: false };

export interface GenerateRecordCase {
  label: string;
  model: GenerateModelConfig;
  /** Installed models the case's panel lists beside its own, ahead of them. */
  otherModels?: readonly ComponentModelConfig[];
  settings: GenerateSettings;
}

type CanvasCompileExtras = Omit<NonNullable<Parameters<typeof compileCanvas>[2]>, 'bbox' | 'settings'>;

export interface CanvasRecordCase {
  /** The compile extras the case adds: control layers, regions, Canvas metadata. */
  compile?: CanvasCompileExtras;
  /** The frame the bbox covers, where it is not the settings' size. */
  frame?: { height: number; width: number };
  isCanvasFrame?: true;
  label: string;
  mode: CanvasCompileMode;
  model: GenerateModelConfig;
  /** Panel settings the recall baseline holds off the default, so a record turning one on shows. */
  panelOverrides?: Partial<GenerateSettings>;
  settings: GenerateSettings;
}

const ANIMA_INPAINT_ADAPTER: ComponentModelConfig = {
  base: 'anima',
  cond_in_channels: 4,
  key: 'anima-inpaint-adapter',
  name: 'Anima LLLite Inpainting',
  type: 'controlnet',
};

const CANVAS_REGION = {
  autoNegative: false,
  id: 'region',
  maskBounds: { height: 256, width: 192, x: 64, y: 128 },
  maskImageName: 'region-mask.png',
  negativePrompt: null,
  positivePrompt: 'a cat',
  referenceImages: [],
};

/** Every Generate shape tuned off its recall defaults, then the cases a shape alone does not reach. */
export const generateRecordCases = (): GenerateRecordCase[] => [
  ...generateGraphCases.map(({ base, shape }) => recallTunedSettingsFor(base, shape)),
  sdxlRefinerRecallCase(),
  flux2DevSourceRecallCase(),
  flux3UpsamplerRecallCase(),
  fluxReduxRecallCase(),
  krea2EditRecallCase(),
  ...externalRecallCases(),
];

/** One shape per base (the Canvas adds the same keys to every shape's record) in every mode it offers, then extras. */
export const canvasRecordCases = (): CanvasRecordCase[] => {
  const tunedShapes = generateGraphCases.map(({ base, shape }) => recallTunedSettingsFor(base, shape));
  const firstShapes = tunedShapes.filter(
    (fixture, index) => tunedShapes.findIndex((other) => other.model.base === fixture.model.base) === index
  );
  const fixtureFor = (base: string) => firstShapes.find((fixture) => fixture.model.base === base)!;
  const anima = fixtureFor('anima');
  const sdxl = fixtureFor('sdxl');
  const flux3 = fixtureFor('flux3');
  const [, gemini] = externalRecallCases();

  return [
    ...firstShapes.flatMap((fixture) =>
      canvasModesFor(fixture.model, fixture.settings).map((mode): CanvasRecordCase => {
        const { model } = fixture;
        // Give the manual Euler passes a different model default so the recall gate proves the record wins.
        const recallModel =
          model.base === 'flux2' && mode !== 'txt2img'
            ? { ...model, default_settings: { ...model.default_settings, scheduler: 'heun' } }
            : model;

        return { ...fixture, label: `${fixture.label} / canvas ${mode}`, mode, model: recallModel };
      })
    ),
    // Outpaint encodes through its own call, which carries the precision and the colour compensation.
    {
      ...sdxl,
      label: `${sdxl.label} / canvas outpaint`,
      mode: 'outpaint',
    },
    {
      ...anima,
      label: `${anima.label} with inpaint adapter / canvas inpaint`,
      mode: 'inpaint',
      // The adapter switch is on by default, so only a panel that has it off shows a record turning it on.
      panelOverrides: { animaInpaintAdapterEnabled: false },
      settings: {
        ...anima.settings,
        animaInpaintAdapterEnabled: true,
        animaInpaintAdapterModel: ANIMA_INPAINT_ADAPTER,
        animaInpaintAdapterWeight: 0.7,
      },
    },
    {
      ...sdxl,
      compile: {
        canvasMetadata: { version: 1 },
        controlLayers: [
          {
            beginEndStepPct: [0.1, 0.85],
            controlMode: 'more_control',
            id: 'control',
            imageName: 'control.png',
            kind: 'controlnet',
            model: { base: 'sdxl', key: 'sdxl-controlnet', name: 'SDXL ControlNet', type: 'controlnet' },
            weight: 0.65,
          },
          {
            beginEndStepPct: [0, 1],
            controlMode: null,
            id: 't2i',
            imageName: 't2i.png',
            kind: 't2i_adapter',
            model: { base: 'sdxl', key: 'sdxl-t2i-adapter', name: 'SDXL T2I-Adapter', type: 't2i_adapter' },
            weight: 0.8,
          },
        ],
        regionalGuidance: [CANVAS_REGION],
      },
      label: `${sdxl.label} with layers / canvas img2img`,
      mode: 'img2img',
    },
    // A layout family places regions in its caption, which the record takes from the caption node.
    {
      ...flux3,
      compile: { regionalGuidance: [CANVAS_REGION] },
      label: `${flux3.label} with a region / canvas txt2img`,
      mode: 'txt2img',
    },
    // The provider was asked for its named size nearest the frame; a Canvas route keeps the frame.
    {
      ...gemini!,
      frame: { height: 800, width: 1000 },
      isCanvasFrame: true,
      label: `${gemini!.label} / canvas txt2img`,
      mode: 'txt2img',
    },
  ];
};

export const compileGenerateRecordCase = (
  { model, settings }: GenerateRecordCase,
  withSettings: GenerateSettings = settings
) => compileGenerateGraph(withSettings, model, 'gallery', PROJECT_SETTINGS);

/** The settings a Canvas case compiles: PiD decodes only the modes that keep the whole frame. */
export const canvasSettingsOf = ({ mode, settings }: CanvasRecordCase, withSettings: GenerateSettings = settings) =>
  mode === 'txt2img' || mode === 'img2img' ? withSettings : { ...withSettings, pidMode: 'off' as const };

export const compileCanvasRecordCase = (
  testCase: CanvasRecordCase,
  withSettings: GenerateSettings = testCase.settings
) => {
  const settings = canvasSettingsOf(testCase, withSettings);
  const { height, width } = testCase.frame ?? settings;

  return compileCanvas(testCase.model, testCase.mode, {
    ...testCase.compile,
    bbox: { height, width, x: 0, y: 0 },
    settings,
  });
};

/**
 * An Edit step of one family: the family's Generate shape tuned off its recall defaults, compiled with the source at
 * the settings' size, one further reference, and a mask where `masked` (FLUX.3 also with a box).
 */
export interface EditRecordCase extends GenerateRecordCase {
  /** The shape the case's model has, to build the same family with its required components only. */
  base: SupportedGenerateBase;
  masked: boolean;
  shape: ModelShape;
}

/** Qwen-Image edits only as its `edit` variant, which no Generate shape is. */
const QWEN_EDIT_SHAPE: ModelShape = {
  label: 'diffusers-edit-variant',
  overrides: { format: 'diffusers', variant: 'edit' },
};

/** Every Generate shape whose base edits, plus Qwen-Image's `edit` variant. */
export const editRecordCases = (): EditRecordCase[] =>
  [...generateGraphCases, { base: 'qwen-image' as const, shape: QWEN_EDIT_SHAPE }].flatMap(({ base, shape }) => {
    const fixture = recallTunedSettingsFor(base, shape);

    return isEditBase(base) && getInstructionEditSupport(fixture.model) !== null
      ? [
          {
            ...fixture,
            base,
            label: `${fixture.label} / edit`,
            // Not FLUX.2: a masked FLUX.2 step records the Euler it samples with, which would leave its scheduler
            // recall untested.
            masked: base !== 'flux2',
            shape,
          },
        ]
      : [];
  });

/** The compile input of an Edit case: the source at the settings' size, and one further reference of another size. */
export const editInputsOf = (
  { masked, model, settings }: EditRecordCase,
  withSettings: GenerateSettings = settings
): EditGraphInput => {
  const size = { height: withSettings.height, width: withSettings.width };

  return {
    // FLUX.3 alone reads boxes, so its record carries their table.
    ...(model.base === 'flux3'
      ? {
          boxes: [{ action: 'change' as const, box: [100, 100, 500, 500] as const, description: 'a hat', id: 'box_1' }],
        }
      : {}),
    mask: masked ? { ...size, image_name: 'edit-mask.png' } : null,
    model: model as MainModelConfig,
    projectSettings: PROJECT_SETTINGS,
    referenceImages: [{ height: 256, image_name: 'edit-reference.png', width: 256 }],
    settings: withSettings,
    size,
    source: { ...size, image_name: 'edit-source.png' },
  };
};

export const compileEditRecordCase = (testCase: EditRecordCase, withSettings: GenerateSettings = testCase.settings) =>
  compileEditGraph(editInputsOf(testCase, withSettings));

/** What the Edit compile refuses the settings for; empty where it compiles. */
export const editIssuesOf = (testCase: EditRecordCase, withSettings: GenerateSettings = testCase.settings) => {
  const { boxes, mask, model, referenceImages, settings, size, source } = editInputsOf(testCase, withSettings);

  return getEditValidationIssues({ boxes, images: [source, ...referenceImages], mask, model, settings, size });
};
