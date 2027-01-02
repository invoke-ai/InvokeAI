import type { GenerateLora, GenerateModelConfig, LoraModelConfig } from '@features/generation/contracts';
import type { ModelConfig } from '@features/models';
import type {
  CanvasControlLayerContract,
  CanvasLayerContract,
  CanvasRegionalGuidanceLayerContract,
  RegionalGuidanceLora,
} from '@workbench/canvas-engine/api';

import {
  FLUX_REDUX_INFLUENCE,
  getLayoutPromptRejectionReason,
  getRegionalGuidanceRejectionReason,
  getRegionalGuidanceSupport,
  getRegionalLoraLoader,
  type ControlLayerGraphInput,
  type RegionalGuidanceInput,
  type RegionalLoraInput,
  type RegionalReferenceImageInput,
} from '@features/generation/graph';
import {
  describeExternalCanvasRefusal,
  isExternalTextOnlyCanvasModel,
  isLoraCompatibleWithModel,
  syncGenerateLorasWithModels,
} from '@features/generation/settings';
import { isCompositableControlLayer, isCompositableRegionalGuidanceLayer } from '@workbench/canvasLayerContent';

import type { ControlModelMemory } from './controlModelResolution';

import {
  createControlLayerCheckContext,
  createControlLayerSequence,
  describeControlLayerIssue,
  type ControlLayerIssue,
} from './controlLayerChecks';

export type HostedCanvasRefusal = Parameters<typeof describeExternalCanvasRefusal>[1];

export type CanvasInputIssue =
  | ({ kind: 'control_layer' } & ControlLayerIssue)
  | { kind: 'hosted_refusal'; modelName: string; refusal: HostedCanvasRefusal }
  | { kind: 'layout_prompt'; message: string }
  | { kind: 'region_concept_missing'; conceptName: string; layerId: string; layerName: string }
  | { kind: 'region_concepts_unchecked'; layerId: string; layerName: string };

export type ControlLayerVerdict =
  | { status: 'blocked'; issue: CanvasInputIssue }
  /** Readiness waits for the model list; an invocation refuses. */
  | { status: 'awaiting_models'; issue: CanvasInputIssue }
  | { status: 'skipped' }
  | { status: 'contributes'; input: Omit<ControlLayerGraphInput, 'imageName'> };

export type RegionalLayerVerdict =
  | { status: 'blocked'; issue: CanvasInputIssue }
  /** As for control layers. */
  | { status: 'awaiting_models'; issue: CanvasInputIssue }
  | { status: 'skipped' }
  | { status: 'contributes'; input: Omit<RegionalGuidanceInput, 'maskImageName' | 'maskBounds'> };

export interface CanvasInputJudgeParams {
  model: GenerateModelConfig;
  models: readonly ModelConfig[] | undefined;
  controlModelMemory: ControlModelMemory;
  cfgScale: number;
}

/** Call `control` in generation order on one judge per invocation: per-generation limits count passed layers. */
export interface CanvasInputJudge {
  control(layer: CanvasControlLayerContract): ControlLayerVerdict;
  /** A region outside the frame places no LoRA, so none of its LoRAs is judged. */
  regional(layer: CanvasRegionalGuidanceLayerContract, isInFrame: boolean): RegionalLayerVerdict;
}

/** Unlike Generation's `toModelIdentifier`: these graph inputs carry no `submodel_type`. */
const toModelReference = (model: { base: string; key: string; name: string; type: string; hash?: unknown }) => ({
  base: model.base,
  key: model.key,
  name: model.name,
  type: model.type,
  ...(typeof model.hash === 'string' ? { hash: model.hash } : {}),
});

const resolveRegionalReferenceImages = (
  region: CanvasRegionalGuidanceLayerContract,
  base: string
): RegionalReferenceImageInput[] => {
  const inputs: RegionalReferenceImageInput[] = [];
  const kind = getRegionalGuidanceSupport(base)?.referenceImages ?? null;
  for (const ref of region.referenceImages) {
    if (!ref.isEnabled) {
      continue;
    }
    const { config } = ref;
    if (config.type === 'ip_adapter' && kind === 'ip_adapter') {
      if (!config.image || !config.model || config.model.base !== base) {
        continue;
      }
      inputs.push({
        beginEndStepPct: config.beginEndStepPct,
        clipVisionModel: config.clipVisionModel,
        id: ref.id,
        imageName: config.image.imageName,
        method: config.method,
        model: toModelReference(config.model),
        type: 'ip_adapter',
        weight: config.weight,
      });
    } else if (config.type === 'flux_redux' && kind === 'flux_redux') {
      if (!config.image || !config.model || config.model.base !== base) {
        continue;
      }
      inputs.push({
        id: ref.id,
        imageName: config.image.imageName,
        model: toModelReference(config.model),
        settings: FLUX_REDUX_INFLUENCE[config.imageInfluence],
        type: 'flux_redux',
      });
    }
  }
  return inputs;
};

/**
 * A region's LoRAs with the installed configs, a reinstalled one found by its file hash. One that is not installed
 * keeps its stored identifier. The order is the stored one.
 */
export const resolveRegionalLoras = (
  loras: readonly RegionalGuidanceLora[],
  models: readonly unknown[]
): GenerateLora[] =>
  syncGenerateLorasWithModels(
    loras.map(({ isEnabled, model, weight }) => ({ isEnabled, model: model as LoraModelConfig, weight })),
    models
  );

/**
 * The LoRAs that take part in a generation: switched on, weighted other than 0, loadable by the model, and each once,
 * since the backend refuses a repeat.
 */
export const getContributingRegionalLoras = (
  loras: readonly GenerateLora[],
  model: Parameters<typeof isLoraCompatibleWithModel>[1]
): GenerateLora[] => {
  const seen = new Set<string>();
  return loras.filter((lora) => {
    if (!lora.isEnabled || lora.weight === 0 || !isLoraCompatibleWithModel(lora.model, model)) {
      return false;
    }
    const repeated = seen.has(lora.model.key);
    seen.add(lora.model.key);
    return !repeated;
  });
};

/** The region's LoRAs that take part, or why they cannot be sent. */
const judgeRegionalLoras = (
  layer: CanvasRegionalGuidanceLayerContract,
  model: GenerateModelConfig,
  models: readonly ModelConfig[] | undefined
): { loras: RegionalLoraInput[] } | Exclude<RegionalLayerVerdict, { status: 'contributes' | 'skipped' }> => {
  if (!layer.loras || !getRegionalLoraLoader(model.base, model.variant)) {
    return { loras: [] };
  }
  const wanted = getContributingRegionalLoras(resolveRegionalLoras(layer.loras, models ?? []), model);
  if (wanted.length === 0) {
    return { loras: [] };
  }
  const subject = { layerId: layer.id, layerName: layer.name };
  if (!models) {
    return { issue: { kind: 'region_concepts_unchecked', ...subject }, status: 'awaiting_models' };
  }
  const missing = wanted.find((lora) => !models.some((entry) => entry.type === 'lora' && entry.key === lora.model.key));
  if (missing) {
    return {
      issue: { conceptName: missing.model.name, kind: 'region_concept_missing', ...subject },
      status: 'blocked',
    };
  }
  return { loras: wanted.map((lora) => ({ model: toModelReference(lora.model), weight: lora.weight })) };
};

export const createCanvasInputJudge = ({
  cfgScale,
  controlModelMemory,
  model,
  models,
}: CanvasInputJudgeParams): CanvasInputJudge => {
  const isHosted = model.type === 'external_image_generator';
  const judgeControl = models
    ? createControlLayerSequence(model, models, createControlLayerCheckContext(model.base, controlModelMemory))
    : null;
  const controlIssue = (layer: CanvasControlLayerContract, code: ControlLayerIssue['code']): CanvasInputIssue => ({
    code,
    kind: 'control_layer',
    layerId: layer.id,
    layerName: layer.name,
  });

  return {
    control: (layer) => {
      if (isHosted) {
        return {
          issue: {
            kind: 'hosted_refusal',
            modelName: model.name,
            refusal: { kind: 'control_layer', layerName: layer.name },
          },
          status: 'blocked',
        };
      }
      if (!judgeControl) {
        return { issue: controlIssue(layer, 'models_unavailable'), status: 'awaiting_models' };
      }
      const { reason, resolution, skip } = judgeControl(layer);
      if (skip) {
        return { status: 'skipped' };
      }
      const resolved = resolution.model;
      if (reason || !resolved) {
        return { issue: controlIssue(layer, reason ?? 'missing_model'), status: 'blocked' };
      }
      const { adapter } = layer;
      return {
        input: {
          beginEndStepPct: adapter.beginEndStepPct,
          controlMode: adapter.controlMode,
          id: layer.id,
          instantxControlMode: resolution.instantxControlMode,
          kind: resolution.kind,
          model: toModelReference(resolved),
          modelCondInChannels: resolved.cond_in_channels,
          modelControlArchitecture: resolved.control_architecture,
          weight: adapter.weight,
        },
        status: 'contributes',
      };
    },
    regional: (layer, isInFrame) => {
      if (isHosted) {
        return {
          issue: {
            kind: 'hosted_refusal',
            modelName: model.name,
            refusal: { kind: 'regional_guidance', layerName: layer.name },
          },
          status: 'blocked',
        };
      }
      const referenceImages = resolveRegionalReferenceImages(layer, model.base);
      const judged = isInFrame ? judgeRegionalLoras(layer, model, models) : { loras: [] };
      if ('status' in judged) {
        return judged;
      }
      const { loras } = judged;
      const rejection = getRegionalGuidanceRejectionReason({
        cfgScale,
        hasContent: true,
        layerName: layer.name,
        layout: layer.layout,
        mainBase: model.base,
        negativePrompt: layer.negativePrompt,
        positivePrompt: layer.positivePrompt,
        referenceImageCount: referenceImages.length,
        loraCount: loras.length,
        modelVariant: model.variant,
      });
      if (rejection) {
        return { status: 'skipped' };
      }
      return {
        input: {
          autoNegative: layer.autoNegative,
          id: layer.id,
          // Typed against Generation's layout roles: a persisted role the graph cannot send fails to compile here.
          ...(layer.layout ? { layout: layer.layout } : {}),
          negativePrompt: layer.negativePrompt,
          positivePrompt: layer.positivePrompt,
          referenceImages,
          ...(loras.length > 0 ? { loras } : {}),
          ...(loras.length > 0 && layer.loraBorder ? { loraBorder: layer.loraBorder } : {}),
        },
        status: 'contributes',
      };
    },
  };
};

/** Control layers wait for the model list rather than block on its absence. */
export const getCanvasInputIssues = (
  params: CanvasInputJudgeParams & {
    layers: readonly CanvasLayerContract[];
    /** Measured only for a text-only hosted model. */
    rasterInFrame: boolean;
    regionalLayersInFrame: readonly CanvasRegionalGuidanceLayerContract[];
    prompt: string;
  }
): CanvasInputIssue[] => {
  const { layers, model, prompt, rasterInFrame, regionalLayersInFrame } = params;
  const judge = createCanvasInputJudge(params);
  const issues: CanvasInputIssue[] = [];

  if (rasterInFrame && isExternalTextOnlyCanvasModel(model)) {
    issues.push({ kind: 'hosted_refusal', modelName: model.name, refusal: { kind: 'raster_content' } });
  }
  for (const layer of layers) {
    const verdict = isCompositableControlLayer(layer)
      ? judge.control(layer)
      : isCompositableRegionalGuidanceLayer(layer)
        ? judge.regional(
            layer,
            regionalLayersInFrame.some((region) => region.id === layer.id)
          )
        : null;
    if (verdict?.status === 'blocked') {
      issues.push(verdict.issue);
    }
  }
  const layoutPromptReason = getLayoutPromptRejectionReason({
    base: model.base,
    prompt,
    regions: regionalLayersInFrame,
  });
  if (layoutPromptReason) {
    issues.push({ kind: 'layout_prompt', message: layoutPromptReason });
  }
  return issues;
};

type Translate = (key: string, options?: Record<string, unknown>) => string;

export const describeCanvasInputIssue = (t: Translate, issue: CanvasInputIssue): string => {
  switch (issue.kind) {
    case 'control_layer':
      return describeControlLayerIssue(t, issue);
    case 'hosted_refusal':
      return describeExternalCanvasRefusal({ name: issue.modelName }, issue.refusal);
    case 'layout_prompt':
      return issue.message;
    case 'region_concept_missing':
      return t('widgets.layers.regionalGuidance.conceptNotInstalled', {
        concept: issue.conceptName,
        layer: issue.layerName,
      });
    case 'region_concepts_unchecked':
      return t('widgets.layers.regionalGuidance.conceptsUnchecked', { layer: issue.layerName });
  }
};
