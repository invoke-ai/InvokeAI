import type { ModelConfig } from '@features/models';
import type { CanvasControlLayerContract } from '@workbench/canvas-engine/api';

import {
  createControlValidationSequence,
  isControlKindSupportedForBase,
  type ControlAdapterKind,
  type ControlValidationReason,
} from '@features/generation/graph';
import { hasArchitectureCapabilities } from '@features/models/architectures';
import { getControlDetectionInput, isControlMapCurrent, needsControlDetection } from '@workbench/canvas-engine/api';
import { hasControlLayerContent } from '@workbench/canvasLayerContent';

import { resolveControlModel, type ControlModelMemory, type ControlModelResolution } from './controlModelResolution';

/**
 * Everything that can hold a control layer back: a validation reason, a map detection has not caught up with, or a
 * MOSS-Image edit LoRA the generation also enables as an ordinary LoRA, which the MOSS-Image denoise refuses.
 */
export type ControlLayerIssueCode = ControlValidationReason | 'detection_pending' | 'moss_image_edit_lora_in_loras';

/** A control layer that blocks generation; the shell words it from the locale (see `controlLayerMessages`). */
export interface ControlLayerIssue {
  code: ControlLayerIssueCode;
  layerId: string;
  layerName: string;
}

/**
 * What checking needs beyond the layer: remembered picks, the kinds the main model's base runs, and the keys of the
 * LoRAs the generation enables.
 */
export interface ControlLayerCheckContext {
  remembered: ControlModelMemory;
  supportsKind: (kind: ControlAdapterKind) => boolean;
  enabledLoraKeys: ReadonlySet<string>;
}

/**
 * Before capabilities load every kind counts as supported, so resolution still finds models; validation then reports
 * `capabilities_unavailable` instead of a misleading missing model. Without a main model (`base` null) no base
 * restricts kinds either.
 */
export const createControlLayerCheckContext = (
  base: string | null,
  remembered: ControlModelMemory = {},
  enabledLoraKeys: ReadonlySet<string> = new Set()
): ControlLayerCheckContext => ({
  enabledLoraKeys,
  remembered,
  supportsKind: (kind) => base === null || !hasArchitectureCapabilities() || isControlKindSupportedForBase(base, kind),
});

export { hasControlLayerContent } from '@workbench/canvasLayerContent';

type MainModel = { base: string; variant?: string | null };

export interface ControlLayerJudgement {
  resolution: ControlModelResolution;
  reason: ControlLayerIssueCode | null;
  /** A layer with no type and no model warns but contributes nothing, so it never blocks. */
  skip: boolean;
}

/** Per-generation limits count only layers that passed earlier in generation order. */
export const createControlLayerSequence = (
  mainModel: MainModel,
  models: readonly ModelConfig[],
  context: ControlLayerCheckContext = createControlLayerCheckContext(mainModel.base)
): ((layer: CanvasControlLayerContract) => ControlLayerJudgement) => {
  const validate = createControlValidationSequence(mainModel);
  return (layer) => {
    const resolution = resolveControlModel({
      base: mainModel.base,
      layer,
      models,
      remembered: context.remembered,
      supportsKind: context.supportsKind,
    });
    // A layer with no type and no model keeps its reason for the panel but is skipped; having no model, it never
    // passes, so it never claims a per-generation slot.
    const inLoras =
      resolution.kind === 'moss_image_edit_lora' &&
      layer.adapter.weight !== 0 &&
      resolution.model !== null &&
      context.enabledLoraKeys.has(resolution.model.key);
    const reason =
      validate({
        adapterModel: resolution.model,
        beginEndStepPct: layer.adapter.beginEndStepPct,
        kind: resolution.kind,
        unresolvedModel: resolution.unresolved,
        weight: layer.adapter.weight,
      }) ??
      (inLoras ? 'moss_image_edit_lora_in_loras' : null) ??
      (needsControlDetection(layer) ? 'detection_pending' : null);
    return { reason, resolution, skip: resolution.unresolved === 'missing_type' };
  };
};

/**
 * Where a layer's control map stands. `empty`: no pixels yet. `none`: no type or no detection, so the pixels are the
 * map. `current`: the map matches its detection. `stale`: detection must run again. `no-input`: the map is all the
 * layer has, so it cannot be detected again until its image is replaced.
 */
export type ControlMapState = 'none' | 'current' | 'stale' | 'no-input' | 'empty';

const getControlMapState = (layer: CanvasControlLayerContract): ControlMapState => {
  if (!hasControlLayerContent(layer) && !layer.original) {
    return 'empty';
  }
  if (!layer.controlType || !layer.detection) {
    return 'none';
  }
  if (isControlMapCurrent(layer)) {
    return 'current';
  }
  return getControlDetectionInput(layer) ? 'stale' : 'no-input';
};

/**
 * One layer as the settings panel, the layer row and Invoke present it. With `earlier` (the contributing layers above
 * it) the reason includes per-generation limits, as Invoke judges it; without, it is the ambient warning. Without a
 * main model the layer resolves across every base and only resolution and detection give a reason.
 */
export const describeControlLayer = (
  layer: CanvasControlLayerContract,
  ctx: ControlLayerCheckContext & {
    mainModel: MainModel | null;
    models: readonly ModelConfig[];
    earlier?: readonly CanvasControlLayerContract[];
  }
): { resolution: ControlModelResolution; map: ControlMapState; reason: ControlLayerIssueCode | null } => {
  const context = { enabledLoraKeys: ctx.enabledLoraKeys, remembered: ctx.remembered, supportsKind: ctx.supportsKind };
  let judgement: { resolution: ControlModelResolution; reason: ControlLayerIssueCode | null };
  if (!ctx.mainModel) {
    const resolution = resolveControlModel({ ...context, base: null, layer, models: ctx.models });
    judgement = {
      reason: resolution.unresolved ?? (needsControlDetection(layer) ? 'detection_pending' : null),
      resolution,
    };
  } else {
    // Without `earlier` the layer comes first in a fresh sequence, so no per-generation limit can apply.
    const judge = createControlLayerSequence(ctx.mainModel, ctx.models, context);
    for (const earlier of ctx.earlier ?? []) {
      judge(earlier);
    }
    judgement = judge(layer);
  }
  return { map: getControlMapState(layer), reason: judgement.reason, resolution: judgement.resolution };
};

type Translate = (key: string, options?: Record<string, unknown>) => string;

/** The one user-facing wording of a reason, shared by the settings panel, the layer row and the Invoke tooltip. */
export const describeControlLayerReason = (t: Translate, code: ControlLayerIssueCode): string =>
  t(`widgets.layers.control.validation.${code}`);

/** A blocking issue as the Invoke tooltip and the failed-invoke notice show it. */
export const describeControlLayerIssue = (t: Translate, issue: Pick<ControlLayerIssue, 'code' | 'layerName'>): string =>
  t('widgets.layers.control.invalidLayer', {
    name: issue.layerName,
    reason: describeControlLayerReason(t, issue.code),
  });
