import type { ResolvedValues } from '@platform/core/resolvedValues';
import type { Project } from '@workbench/projectContracts';

import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector, useWidgetValuesSelector } from '@workbench/WorkbenchContext';

import { useModelGridSize } from './bboxGrid';
import { CANVAS_SNAP_TO_GRID_KEY, canvasSettingsEqual, resolveCanvasSettings } from './canvasSettings';
import { readCanvasCompositingSettings } from './invoke/canvasCompositing';

/** Reads the active generate model's base, so fit-bbox snaps to the same grid the bbox tool uses. */
const selectModelBase = (project: Project): string | null => {
  const values = getProjectWidgetValues(project, 'generate') as { model?: { base?: unknown } } | undefined;
  return typeof values?.model?.base === 'string' ? values.model.base : null;
};

const selectModelVariant = (project: Project): string | null => {
  const values = getProjectWidgetValues(project, 'generate') as { model?: { variant?: unknown } } | undefined;
  return typeof values?.model?.variant === 'string' ? values.model.variant : null;
};

/** The project's clamped compositing mask blur, which fit-to-masks clears so the feathered edge stays in frame. */
const selectMaskBlur = (values: ResolvedValues): number => readCanvasCompositingSettings(values).maskBlur;

/** What every "fit frame" action reads, wherever it is offered. */
export const useFitFrameSettings = (): { gridSize: number; maskBlur: number } => {
  const modelBase = useActiveProjectSelector(selectModelBase);
  const modelVariant = useActiveProjectSelector(selectModelVariant);
  const settings = useWidgetValuesSelector('canvas', resolveCanvasSettings, canvasSettingsEqual);
  const maskBlur = useWidgetValuesSelector('canvas', selectMaskBlur);
  const modelGrid = useModelGridSize(modelBase, modelVariant);
  // Fit-bbox honors the snap-to-grid setting: snapping off ⇒ grid 1 (a plain round).
  return { gridSize: settings[CANVAS_SNAP_TO_GRID_KEY] ? modelGrid : 1, maskBlur };
};
