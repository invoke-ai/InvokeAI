/**
 * Sync only for Canvas sources. Bbox edits keep the exact footprint; Generate edits resize the frame around its centre.
 * A sync resize goes through canvas undo when an engine is open. Update the expected snapshot before dispatch.
 */

import type { AspectRatioId, CanvasScaleMethod, GenerateModelConfig, PidMode } from '@features/generation/contracts';
import type { CanvasDocumentContractV3 } from '@workbench/canvas-engine/api';
import type { Project, WorkbenchState } from '@workbench/projectContracts';

import {
  clampDimension,
  deriveAspectRatioId,
  fitDimensions,
  getDimensionMax,
  getGenerationDimensions,
} from '@features/generation/settings';
import { subscribeArchitectureCapabilities } from '@features/models/architecturesStore';

import type { WorkbenchCommands } from './workbenchStore';

import { sharesGenerateFrameLock } from './autoRoutePolicy';
import { resizeBboxAroundCentre, resolveModelGrid } from './widgets/canvas/bboxGrid';
import {
  CANVAS_SCALING_KEYS,
  fitCanvasScalingToRatio,
  readCanvasScaling,
  readLockedAspectRatio,
} from './widgets/canvas/invoke/canvasScaling';
import { getProjectWidgetValues } from './widgetState';

type Bbox = CanvasDocumentContractV3['bbox'];

/** Generate's own aspect lock while the Frame tool shares it; null when the tool's lock is its own. */
export const readCanvasFrameLock = (
  project: Project,
  autoSwitch: boolean
): { aspectLocked: boolean; aspectRatio: number } | null => {
  if (!sharesGenerateFrameLock(project.invocation, autoSwitch)) {
    return null;
  }
  const values = getProjectWidgetValues(project, 'generate');
  const width = typeof values.width === 'number' ? values.width : 0;
  const height = typeof values.height === 'number' ? values.height : 0;
  const stored = typeof values.aspectRatioValue === 'number' ? values.aspectRatioValue : Number.NaN;
  return {
    aspectLocked: values.aspectRatioIsLocked === true,
    aspectRatio: Number.isFinite(stored) && stored > 0 ? stored : height > 0 ? width / height : 1,
  };
};

export interface CanvasDimsSnapshot {
  bboxWidth: number;
  bboxHeight: number;
  dimsWidth: number;
  dimsHeight: number;
  grid: number;
  max: number;
}

export interface CanvasDimsAspect {
  aspectRatioId: AspectRatioId;
  aspectRatioIsLocked: boolean;
  aspectRatioValue: number;
}

const FREE_ASPECT: CanvasDimsAspect = { aspectRatioId: 'Free', aspectRatioIsLocked: false, aspectRatioValue: 1 };

/** How far a frame's ratio may drift from the locked one (whole-pixel rounding) and still hold the lock as it is. */
const RATIO_TOLERANCE = 0.01;

export interface CanvasDimsReconcileInput {
  /** The current generation frame, or `null` when the sync should stay inert (no canvas mode). */
  bbox: Bbox | null;
  dims: { width: number; height: number };
  aspect?: CanvasDimsAspect;
  grid: number;
  /** The architecture's largest side. */
  max: number;
  prev: CanvasDimsSnapshot | null;
}

export type CanvasDimsReconcileResult =
  | { kind: 'none' }
  | ({ kind: 'patch-dims'; width: number; height: number } & Partial<CanvasDimsAspect>)
  | { kind: 'set-bbox'; bbox: Bbox };

/** Only the person's own lock holds on the canvas, never a preset label a size alone implied. */
const aspectForFrame = (aspect: CanvasDimsAspect, width: number, height: number): Partial<CanvasDimsAspect> => {
  const ratio = height > 0 ? width / height : 1;
  if (!aspect.aspectRatioIsLocked) {
    return aspect.aspectRatioId === 'Free' && aspect.aspectRatioIsLocked === false && aspect.aspectRatioValue === ratio
      ? {}
      : { ...FREE_ASPECT, aspectRatioValue: ratio };
  }
  if (
    aspect.aspectRatioValue > 0 &&
    Math.abs(ratio - aspect.aspectRatioValue) / aspect.aspectRatioValue <= RATIO_TOLERANCE
  ) {
    return {};
  }
  return { aspectRatioId: deriveAspectRatioId(width, height), aspectRatioIsLocked: true, aspectRatioValue: ratio };
};

const createSnapshot = (
  bbox: Pick<Bbox, 'width' | 'height'>,
  dims: { width: number; height: number },
  grid: number,
  max: number
): CanvasDimsSnapshot => ({
  bboxHeight: bbox.height,
  bboxWidth: bbox.width,
  dimsHeight: dims.height,
  dimsWidth: dims.width,
  grid,
  max,
});

/** The changed side wins; bbox wins on first run, simultaneous changes, or when the model's grid or maximum changes. */
export const reconcileCanvasDims = ({
  aspect = FREE_ASPECT,
  bbox,
  dims,
  grid,
  max,
  prev,
}: CanvasDimsReconcileInput): CanvasDimsReconcileResult => {
  if (!bbox) {
    return { kind: 'none' };
  }

  const bboxIsOnGrid = bbox.width % grid === 0 && bbox.height % grid === 0;
  const limitsChanged = prev && (prev.grid !== grid || prev.max !== max);

  if (bboxIsOnGrid && !limitsChanged && bbox.width === dims.width && bbox.height === dims.height) {
    return { kind: 'none' };
  }

  const bboxChanged = !prev || limitsChanged || prev.bboxWidth !== bbox.width || prev.bboxHeight !== bbox.height;

  if (bboxChanged) {
    const { height, width } = fitDimensions(bbox, grid, max);

    return { ...aspectForFrame(aspect, bbox.width, bbox.height), height, kind: 'patch-dims', width };
  }

  const dimsChanged = prev!.dimsWidth !== dims.width || prev!.dimsHeight !== dims.height;

  if (dimsChanged) {
    const width = clampDimension(dims.width, grid, max);
    const height = clampDimension(dims.height, grid, max);

    if (width === bbox.width && height === bbox.height) {
      return { kind: 'none' };
    }

    return { bbox: resizeBboxAroundCentre(bbox, { height, width }), kind: 'set-bbox' };
  }

  return { kind: 'none' };
};

export interface CanvasDimsSyncStore {
  commands: {
    canvas: Pick<WorkbenchCommands['canvas'], 'apply'>;
    generation: Pick<WorkbenchCommands['generation'], 'patchSettings'>;
    widgets: Pick<WorkbenchCommands['widgets'], 'patchValues'>;
  };
  getState(): WorkbenchState;
  subscribe(listener: () => void): () => void;
}

export interface CanvasDimsSync {
  dispose(): void;
}

export type CanvasFrameCommit = (projectId: string, from: Bbox, to: Bbox) => boolean;

const readFiniteDimension = (values: Record<string, unknown>, key: 'width' | 'height'): number | null => {
  const raw = values[key];
  return Number.isFinite(raw as number) && (raw as number) > 0 ? (raw as number) : null;
};

const readModelBase = (values: Record<string, unknown>): string | null => {
  const model = values.model;
  return model && typeof model === 'object' && typeof (model as { base?: unknown }).base === 'string'
    ? (model as { base: string }).base
    : null;
};

// Use the model variant because its grid can differ and reconciled dimensions are persisted.
const readModelVariant = (values: Record<string, unknown>): string | null => {
  const model = values.model;
  return model && typeof model === 'object' && typeof (model as { variant?: unknown }).variant === 'string'
    ? (model as { variant: string }).variant
    : null;
};

// External generators follow their own size policy, so the type selects the grid as the compiler's does.
const readModelType = (values: Record<string, unknown>): GenerateModelConfig['type'] => {
  const model = values.model;
  return model && typeof model === 'object' && (model as { type?: unknown }).type === 'external_image_generator'
    ? 'external_image_generator'
    : 'main';
};

/** An explicit Size edit still applies when the same dimensions were already stored for processing. */
export const resizeLinkedCanvasFrame = (
  store: CanvasDimsSyncStore,
  projectId: string,
  size: Pick<Bbox, 'height' | 'width'>,
  commitFrame: CanvasFrameCommit
): void => {
  const project = store.getState().projects.find((candidate) => candidate.id === projectId);
  if (!project || project.invocation.sourceId !== 'canvas') {
    return;
  }
  const values = getProjectWidgetValues(project, 'generate');
  const base = readModelBase(values);
  const variant = readModelVariant(values);
  const grid = resolveModelGrid(base, variant);
  if (grid === null) {
    return;
  }
  const max = getDimensionMax(base ?? '', variant);
  const width = clampDimension(size.width, grid, max);
  const height = clampDimension(size.height, grid, max);
  const bbox = project.canvas.document.bbox;
  if (width === bbox.width && height === bbox.height) {
    return;
  }
  const nextBbox = resizeBboxAroundCentre(bbox, { height, width });
  if (!commitFrame(projectId, bbox, nextBbox)) {
    store.commands.canvas.apply(projectId, { bbox: nextBbox, type: 'setCanvasBbox' }, 'system');
  }
};

export const createCanvasDimsSync = (
  store: CanvasDimsSyncStore,
  commitFrame: CanvasFrameCommit = () => false
): CanvasDimsSync => {
  let prev: CanvasDimsSnapshot | null = null;
  let lastProjectId: string | null = null;
  let renderPrev: {
    method: CanvasScaleMethod;
    projectId: string;
    ratio: number | null;
  } | null = null;
  let isSyncing = false;

  const syncFrame = (): void => {
    const state = store.getState();
    const project = state.projects.find((candidate) => candidate.id === state.activeProjectId);

    if (!project) {
      prev = null;
      lastProjectId = null;
      return;
    }

    if (project.id !== lastProjectId) {
      lastProjectId = project.id;
      prev = null;
    }

    if (project.invocation.sourceId !== 'canvas') {
      prev = null;
      return;
    }

    const generateValues = getProjectWidgetValues(project, 'generate');
    const width = readFiniteDimension(generateValues, 'width');
    const height = readFiniteDimension(generateValues, 'height');

    if (width === null || height === null) {
      prev = null;
      return;
    }

    const bbox = project.canvas.document.bbox;
    const grid = resolveModelGrid(readModelBase(generateValues), readModelVariant(generateValues));

    // Wait for backend capabilities before persisting dimensions; a fallback grid may be invalid for this architecture.
    if (grid === null) {
      prev = null;
      return;
    }

    const aspect: CanvasDimsAspect = {
      aspectRatioId:
        typeof generateValues.aspectRatioId === 'string' ? (generateValues.aspectRatioId as AspectRatioId) : 'Free',
      aspectRatioIsLocked: generateValues.aspectRatioIsLocked === true,
      aspectRatioValue:
        typeof generateValues.aspectRatioValue === 'number' && Number.isFinite(generateValues.aspectRatioValue)
          ? generateValues.aspectRatioValue
          : 1,
    };
    const max = getDimensionMax(readModelBase(generateValues) ?? '', readModelVariant(generateValues));
    const result = reconcileCanvasDims({
      aspect,
      bbox,
      dims: { height, width },
      grid,
      max,
      prev,
    });
    const projectId = project.id;
    // Generate's Size section shows a preset label as locked, but only the person's own lock holds the frame.
    const labelOnly = !aspect.aspectRatioIsLocked && aspect.aspectRatioId !== 'Free';

    switch (result.kind) {
      case 'none': {
        prev = createSnapshot(bbox, { height, width }, grid, max);
        if (labelOnly) {
          store.commands.generation.patchSettings(aspectForFrame(aspect, bbox.width, bbox.height), projectId, 'system');
        }
        return;
      }
      case 'patch-dims': {
        const { kind: _, ...patch } = result;
        prev = createSnapshot(bbox, result, grid, max);
        store.commands.generation.patchSettings(patch, projectId, 'system');
        return;
      }
      case 'set-bbox': {
        const nextBbox = result.bbox;
        prev = createSnapshot(nextBbox, nextBbox, grid, max);
        if (!commitFrame(projectId, bbox, nextBbox)) {
          store.commands.canvas.apply(projectId, { bbox: nextBbox, type: 'setCanvasBbox' }, 'system');
        }
        if (labelOnly || width !== nextBbox.width || height !== nextBbox.height) {
          store.commands.generation.patchSettings(
            {
              ...aspectForFrame(aspect, nextBbox.width, nextBbox.height),
              height: nextBbox.height,
              width: nextBbox.width,
            },
            projectId,
            'system'
          );
        }
        return;
      }
    }
  };

  // Acts only on a new locked ratio or on entering Custom, never on a size being typed: the Size section links those.
  const syncRenderSize = (): void => {
    const state = store.getState();
    const project = state.projects.find((candidate) => candidate.id === state.activeProjectId);

    if (!project || project.invocation.sourceId !== 'canvas') {
      renderPrev = null;
      return;
    }

    const generateValues = getProjectWidgetValues(project, 'generate');
    const base = readModelBase(generateValues);
    const variant = readModelVariant(generateValues);

    if (resolveModelGrid(base, variant) === null) {
      return;
    }

    const scaling = readCanvasScaling(getProjectWidgetValues(project, 'canvas'));
    const ratio = readLockedAspectRatio(generateValues);
    const previous = renderPrev?.projectId === project.id ? renderPrev : null;
    renderPrev = { method: scaling.method, projectId: project.id, ratio };

    if (
      !previous ||
      ratio === null ||
      scaling.method !== 'manual' ||
      (previous.ratio === ratio && previous.method === 'manual') ||
      (scaling.width === null && scaling.height === null)
    ) {
      return;
    }

    const { bbox } = project.canvas.document;
    const model = base ? { base, type: readModelType(generateValues), variant } : undefined;
    const { grid, max } = getGenerationDimensions(model, (generateValues.pidMode as PidMode | undefined) ?? 'off');
    const fitted = fitCanvasScalingToRatio(
      { height: scaling.height ?? bbox.height, width: scaling.width ?? bbox.width },
      ratio,
      grid,
      max
    );

    if (fitted) {
      store.commands.widgets.patchValues(
        'canvas',
        { [CANVAS_SCALING_KEYS.height]: fitted.height, [CANVAS_SCALING_KEYS.width]: fitted.width },
        project.id,
        'system'
      );
    }
  };

  const handleChange = (): void => {
    // Dispatch synchronously re-enters this listener; skip the nested pass to bound writes.
    if (isSyncing) {
      return;
    }

    isSyncing = true;
    try {
      // After the frame, so a ratio a bbox edit just wrote reaches the render size in the same pass.
      syncFrame();
      syncRenderSize();
    } finally {
      isSyncing = false;
    }
  };

  const unsubscribeStore = store.subscribe(handleChange);
  // Capability arrival may not change workbench state, so subscribe directly to retry the gated reconciliation.
  const unsubscribeCapabilities = subscribeArchitectureCapabilities(handleChange);

  handleChange();

  return {
    dispose: () => {
      unsubscribeStore();
      unsubscribeCapabilities();
    },
  };
};
