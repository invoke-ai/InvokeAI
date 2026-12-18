/**
 * Readies an external request's control layers before the recall commit: resolves each model as a hand-picked one,
 * judges it and its values against the main model like readiness validation, and runs a requested filter the way the
 * detection coordinator does for a layer made by hand. Any refusal leaves the canvas untouched.
 */

import type { ModelConfig } from '@features/models';
import type { AccountScope } from '@platform/state/accountLifecycle';
import type { CanvasDocumentContractV3 } from '@workbench/canvas-engine/api';
import type {
  CanvasControlAdapterContract,
  CanvasControlDetectionContract,
  ControlType,
} from '@workbench/canvas-engine/contracts';
import type { Project } from '@workbench/projectContracts';

import { galleryDurability } from '@features/gallery';
import { getControlValidationReason } from '@features/generation/controlValidation';
import { ensureModelsLoaded, getModelsSnapshot, refreshModels } from '@features/models';
import { ensureArchitectureCapabilitiesLoaded } from '@features/models/architecturesStore';
import { runUtilityGraph } from '@features/queue/utility';
import { mapWithConcurrency } from '@platform/core/concurrency';
import { assertAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { socketHub } from '@platform/transport/socketHub';
import { getDocumentLeaves } from '@workbench/canvas-engine/document/documentIndex';
import { CONTROL_ADAPTER_DEFAULTS, deriveControlKind } from '@workbench/controlAdapters';
import { CONTROL_TYPE_SPECS, controlTypeForDetector } from '@workbench/controlTypes';
import { getProjectWidgetValues } from '@workbench/widgetState';

import type { CanvasLayerRecallControl, CanvasLayerRecallPlacement } from './importGalleryImages';

import {
  CONTROL_DETECTION_MAX_CONCURRENT,
  runControlDetection,
  type ControlDetectionMap,
  type ControlDetectionRunOptions,
} from './controlDetectionRunner';
import {
  buildFilterDefaults,
  getFilterDefinition,
  isFilterConfigValid,
  isSpandrelModelIdentifier,
  type FilterParamSpec,
} from './filterGraphs';

/** A requested control layer as the event carries it; null values take the resolved kind's defaults. */
export interface CanvasRecallControlLayerInput extends CanvasLayerRecallPlacement {
  readonly scaleX: number;
  readonly scaleY: number;
  readonly modelKey: string;
  readonly weight: number | null;
  readonly beginStepPercent: number | null;
  readonly endStepPercent: number | null;
  /** `{ type, ...settings }`; null keeps the image as the control map. */
  readonly filter: Readonly<Record<string, unknown>> | null;
}

export type CanvasRecallControlRefusal =
  | 'control_model_unsuitable'
  | 'invalid_control_settings'
  | 'invalid_filter'
  | 'filter_failed';

export interface CanvasRecallControlDetectionDeps {
  runFilterGraph: ControlDetectionRunOptions['runFilterGraph'];
  /** Adopts a detected map as canvas-owned pixels. */
  makeDurable(imageName: string): Promise<void>;
}

const defaultDetectionDeps: CanvasRecallControlDetectionDeps = {
  makeDurable: (imageName) => galleryDurability.makeCanvasAsset(imageName),
  runFilterGraph: async (options) => {
    const output = await runUtilityGraph({ ...options, hub: socketHub });
    return { height: output.height, imageName: output.imageName, width: output.width };
  },
};

const isFilterParamValue = (param: FilterParamSpec, value: unknown): boolean => {
  switch (param.kind) {
    case 'number':
      return (
        typeof value === 'number' &&
        Number.isFinite(value) &&
        value >= param.min &&
        value <= param.max &&
        (!param.integer || Number.isInteger(value))
      );
    case 'boolean':
      return typeof value === 'boolean';
    case 'enum':
      return param.options.some((option) => option.value === value);
    case 'string':
      return typeof value === 'string';
    case 'model':
      return isSpandrelModelIdentifier(value);
  }
};

/**
 * The control type and detection a requested filter makes, settled as the Properties panel settles them: the detector's
 * defaults, then the caller's settings, then what the type fixes. Null when the detector, a setting, or the type is
 * unknown or invalid.
 */
const resolveDetection = (
  filter: Readonly<Record<string, unknown>>
): { controlType: ControlType; detection: CanvasControlDetectionContract } | null => {
  const { type, ...settings } = filter;
  const definition = typeof type === 'string' ? getFilterDefinition(type) : undefined;
  if (!definition) {
    return null;
  }
  for (const [key, value] of Object.entries(settings)) {
    const param = definition.params.find((candidate) => candidate.key === key);
    if (!param || !isFilterParamValue(param, value)) {
      return null;
    }
  }
  const controlType = controlTypeForDetector({ settings, type: definition.type });
  if (!controlType) {
    return null;
  }
  const fixed = CONTROL_TYPE_SPECS[controlType].detectors.find((entry) => entry.type === definition.type)?.settings;
  const detection = { settings: { ...buildFilterDefaults(definition), ...settings, ...fixed }, type: definition.type };
  return isFilterConfigValid(detection.type, detection.settings) ? { controlType, detection } : null;
};

/** The project's main model, as its generate widget names it among `models`. */
const findMainModel = (project: Project, models: readonly ModelConfig[]): ModelConfig | null => {
  const value = getProjectWidgetValues(project, 'generate').model;
  const key = value && typeof value === 'object' && 'key' in value ? value.key : null;
  return typeof key === 'string' ? (models.find((model) => model.key === key) ?? null) : null;
};

type Judged =
  | { adapter: CanvasControlAdapterContract; detection: ReturnType<typeof resolveDetection> }
  | { refused: CanvasRecallControlRefusal };

/** Validation as Invoke judges a lone layer; per-generation limits are left to readiness, as for any added layer. */
const judge = (entry: CanvasRecallControlLayerInput, model: ModelConfig | null, main: ModelConfig | null): Judged => {
  const kind = model ? deriveControlKind(model) : null;
  if (!model || !main || !kind) {
    return { refused: 'control_model_unsuitable' };
  }
  const defaults = CONTROL_ADAPTER_DEFAULTS[kind];
  const adapter: CanvasControlAdapterContract = {
    ...defaults,
    beginEndStepPct: [
      entry.beginStepPercent ?? defaults.beginEndStepPct[0],
      entry.endStepPercent ?? defaults.beginEndStepPct[1],
    ],
    model: model.key,
    weight: entry.weight ?? defaults.weight,
  };
  const reason = getControlValidationReason({
    adapterModel: model,
    beginEndStepPct: adapter.beginEndStepPct,
    controlLoraIndex: 0,
    kind,
    mainBase: main.base,
    mainVariant: main.variant ?? undefined,
    weight: adapter.weight,
  });
  if (reason !== null) {
    return { refused: reason === 'invalid_adapter_values' ? 'invalid_control_settings' : 'control_model_unsuitable' };
  }
  const detection = entry.filter ? resolveDetection(entry.filter) : null;
  if (entry.filter && !detection) {
    return { refused: 'invalid_filter' };
  }
  return { adapter, detection };
};

type Accepted = Extract<Judged, { adapter: unknown }>;

/** Judges every entry against the project's main model as it is now; the first refusal wins. */
const judgeAll = (
  entries: readonly CanvasRecallControlLayerInput[],
  project: Project | null
): Accepted[] | CanvasRecallControlRefusal => {
  const { models } = getModelsSnapshot();
  const main = project ? findMainModel(project, models) : null;
  const accepted: Accepted[] = [];
  for (const entry of entries) {
    const result = judge(entry, models.find((model) => model.key === entry.modelKey) ?? null, main);
    if ('refused' in result) {
      return result.refused;
    }
    accepted.push(result);
  }
  return accepted;
};

/**
 * Resolves and validates every entry, then runs the requested filters (a bounded few at a time); their maps stay
 * intermediate until `adoptCanvasRecallControlMaps` after the commit.
 * A model missing from the cached list refreshes it once. Entries are judged again after the filters, against the main
 * model then selected. Rejects with `signal`'s reason once it aborts; the caller revalidates its own fences.
 */
export const prepareCanvasRecallControlLayers = async (options: {
  entries: readonly CanvasRecallControlLayerInput[];
  getProject: () => Project | null;
  owner: AccountScope;
  signal: AbortSignal;
  /** A control type's display name, for the default name of a layer a filter typed. */
  typeLabel: (type: ControlType) => string;
  deps?: CanvasRecallControlDetectionDeps;
}): Promise<
  { status: 'prepared'; layers: CanvasLayerRecallControl[] } | { status: 'refused'; reason: CanvasRecallControlRefusal }
> => {
  const { entries, getProject, owner, signal, typeLabel } = options;
  const deps = options.deps ?? defaultDetectionDeps;
  await Promise.all([ensureModelsLoaded(), ensureArchitectureCapabilitiesLoaded()]);
  const known = new Set(getModelsSnapshot().models.map((model) => model.key));
  if (entries.some((entry) => !known.has(entry.modelKey))) {
    await refreshModels(owner);
  }
  signal.throwIfAborted();
  const judged = judgeAll(entries, getProject());
  if (typeof judged === 'string') {
    return { reason: judged, status: 'refused' };
  }

  // A failed filter fails the request, so it stops its siblings as well.
  const detections = new AbortController();
  const forwardAbort = (): void => detections.abort(signal.reason);
  signal.addEventListener('abort', forwardAbort, { once: true });
  let maps: (ControlDetectionMap | null)[];
  try {
    maps = await mapWithConcurrency(
      judged,
      CONTROL_DETECTION_MAX_CONCURRENT,
      ({ detection }, index) =>
        detection
          ? runControlDetection({
              detection: detection.detection,
              input: { image: { ...entries[index]!.image }, type: 'image' },
              runFilterGraph: deps.runFilterGraph,
              signal: detections.signal,
            })
          : Promise.resolve(null),
      { signal: detections.signal }
    );
  } catch {
    signal.throwIfAborted();
    detections.abort();
    return { reason: 'filter_failed', status: 'refused' };
  } finally {
    signal.removeEventListener('abort', forwardAbort);
  }
  signal.throwIfAborted();
  const rejudged = judgeAll(entries, getProject());
  if (typeof rejudged === 'string') {
    return { reason: rejudged, status: 'refused' };
  }

  return {
    layers: entries.map((entry, index) => {
      const { adapter, detection } = rejudged[index]!;
      const map = maps[index];
      return {
        adapter,
        detected: detection && map ? { ...detection, map, typeLabel: typeLabel(detection.controlType) } : null,
        image: entry.image,
        name: entry.name,
        scaleX: entry.scaleX,
        scaleY: entry.scaleY,
        x: entry.x,
        y: entry.y,
      };
    }),
    status: 'prepared',
  };
};

/**
 * Adopts the maps of a committed recall's filtered control layers, only those the canvas still shows. Call after the
 * commit: a request refused anywhere before it leaves its maps collectible. Throws when one could not be adopted; the
 * layers stay applied, and the canvas's own references keep the map until it is saved.
 */
export const adoptCanvasRecallControlMaps = async (options: {
  layers: readonly CanvasLayerRecallControl[];
  document: CanvasDocumentContractV3 | null;
  owner: AccountScope;
  deps?: CanvasRecallControlDetectionDeps;
}): Promise<void> => {
  const { document, layers, owner } = options;
  const deps = options.deps ?? defaultDetectionDeps;
  const shown = new Set(
    (document ? getDocumentLeaves(document) : []).flatMap((leaf) =>
      leaf.type === 'control' && leaf.source.type === 'paint' && leaf.source.bitmap
        ? [leaf.source.bitmap.imageName]
        : []
    )
  );
  for (const layer of layers) {
    const imageName = layer.detected?.map.image.imageName;
    if (imageName !== undefined && shown.has(imageName)) {
      assertAccountScopeCurrent(owner);
      await deps.makeDurable(imageName);
    }
  }
};
