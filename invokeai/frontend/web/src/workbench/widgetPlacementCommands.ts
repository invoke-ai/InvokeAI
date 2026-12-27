import type { WidgetRegion, WidgetRegionState } from '@workbench/layoutContracts';
import type { Project } from '@workbench/projectContracts';
import type {
  OpenWorkbenchWidgetOptions,
  RegisteredWidget,
  WidgetInstanceId,
  WidgetTypeId,
  WidgetWorkbenchApiResult,
} from '@workbench/widgetContracts';

import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';
import { WIDGET_REGIONS } from '@workbench/layoutContracts';

import type { FloatingWidgetPlacement } from './floatingWindows';
import type { WidgetDragEndResolution } from './widgetDnd';
import type { WidgetPlacementMeta } from './widgetRegionViewModel';
import type { WorkbenchWidgetCommands } from './workbenchStore';

import { isAwaitedCenterView } from './floatingWindows';

export interface WidgetPlacementProject {
  /** Where each floating window returns to; absent means none float, as with `Project.floatingWidgets`. */
  floatingPlacements?: Record<WidgetInstanceId, FloatingWidgetPlacement>;
  projectId?: string;
  widgetInstances: WidgetPlacementMeta;
  widgetRegions: Record<WidgetRegion, Pick<WidgetRegionState, 'activeInstanceId' | 'instanceIds'>>;
}

const DEFAULT_OPEN_REGIONS: ReadonlyArray<WidgetRegion> = ['center', 'right', 'left', 'bottom'];

export type WidgetPlacementCommandResult = WidgetWorkbenchApiResult;

export const canRenderWidgetInRegion = (widget: RegisteredWidget, region: WidgetRegion): boolean => {
  if (widget.status !== 'enabled' || !widget.manifest.allowedRegions.includes(region)) {
    return false;
  }

  if (region === 'center') {
    return widget.manifest.centerPlacement !== 'toolbar';
  }

  if (region === 'bottom') {
    return widget.manifest.bottomPanel !== 'tooltip';
  }

  return true;
};

export const getOpenableWidgetPlacement = ({
  getWidgetsForRegion,
  options = {},
  typeId,
}: {
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  typeId: WidgetTypeId;
  options?: OpenWorkbenchWidgetOptions;
}): { region: WidgetRegion; widget: RegisteredWidget } | null => {
  const preferredRegions = options.preferredRegions ?? DEFAULT_OPEN_REGIONS;
  const seenRegions = new Set<WidgetRegion>();

  for (const region of preferredRegions) {
    if (seenRegions.has(region) || (options.requireCenterView && region !== 'center')) {
      continue;
    }

    seenRegions.add(region);

    const widget = getWidgetsForRegion(region).find((candidate) => candidate.manifest.id === typeId);

    if (widget && canRenderWidgetInRegion(widget, region)) {
      widget.implementation.preload();
      return { region, widget };
    }
  }

  return null;
};

export const openWidgetPlacement = ({
  getWidgetsForRegion,
  options,
  projectId,
  typeId,
  widgets,
}: {
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  projectId?: string;
  typeId: WidgetTypeId;
  widgets: WorkbenchWidgetCommands;
  options?: OpenWorkbenchWidgetOptions;
}): WidgetPlacementCommandResult => {
  const target = getOpenableWidgetPlacement({ getWidgetsForRegion, options, typeId });

  if (!target) {
    return { ok: false, reason: 'unavailable' };
  }

  widgets.open({
    createNew: target.widget.manifest.allowMultiple ? options?.createNew : undefined,
    initialValues: target.widget.manifest.state?.createInitial(),
    projectId,
    region: target.region,
    widgetId: typeId,
  });

  return { ok: true, region: target.region };
};

export const getEnabledCenterViewCount = (
  project: WidgetPlacementProject,
  getWidgetById: (typeId: WidgetTypeId) => RegisteredWidget | undefined
): number =>
  project.widgetRegions.center.instanceIds.filter((instanceId) => {
    const instance = project.widgetInstances[instanceId];
    const widget = instance ? getWidgetById(instance.typeId) : undefined;

    return widget?.status === 'enabled' && widget.manifest.centerPlacement !== 'toolbar';
  }).length;

export const closeWidgetPlacement = ({
  getWidgetById,
  instanceId,
  project,
  region,
  widgets,
}: {
  getWidgetById: (typeId: WidgetTypeId) => RegisteredWidget | undefined;
  project: WidgetPlacementProject;
  region: WidgetRegion;
  instanceId: WidgetInstanceId;
  widgets: WorkbenchWidgetCommands;
}): WidgetPlacementCommandResult => {
  if (!project.widgetInstances[instanceId]) {
    return { ok: false, reason: 'not-found' };
  }

  if (!project.widgetRegions[region].instanceIds.includes(instanceId)) {
    return { ok: false, reason: 'unsupported' };
  }

  if (region === 'center') {
    const instance = project.widgetInstances[instanceId];
    const widget = getWidgetById(instance.typeId);
    const isCenterView = widget?.manifest.centerPlacement !== 'toolbar';

    if (isCenterView && getEnabledCenterViewCount(project, getWidgetById) === 1) {
      return { ok: false, reason: 'unsupported' };
    }
  }

  flushWorkbenchDrafts();
  widgets.toggle({ projectId: project.projectId, region, widgetId: instanceId });

  return { ok: true, region };
};

export const revealWidgetPlacement = ({
  instanceId,
  project,
  region,
  widgets,
}: {
  project: WidgetPlacementProject;
  region: WidgetRegion;
  instanceId: WidgetInstanceId;
  widgets: WorkbenchWidgetCommands;
}): WidgetPlacementCommandResult => {
  if (!project.widgetInstances[instanceId]) {
    return { ok: false, reason: 'not-found' };
  }

  if (!project.widgetRegions[region].instanceIds.includes(instanceId)) {
    return { ok: false, reason: 'unsupported' };
  }

  widgets.select({ projectId: project.projectId, region, widgetId: instanceId });

  return { ok: true, region };
};

const PANEL_OPEN_KEYS = { bottom: 'isBottomOpen', left: 'isLeftOpen', right: 'isRightOpen' } as const;

const isRegionShown = (project: Pick<Project, 'layout' | 'widgetRegions'>, region: WidgetRegion): boolean =>
  !project.widgetRegions[region].isCollapsed && (region === 'center' || project.layout.panels[PANEL_OPEN_KEYS[region]]);

type ShownWidgetProject = Pick<Project, 'floatingWidgets' | 'layout' | 'widgetInstances' | 'widgetRegions'>;

const isDockedTypeShown = (
  project: ShownWidgetProject,
  typeId: WidgetTypeId,
  regions: readonly WidgetRegion[] = WIDGET_REGIONS
): boolean =>
  regions.some((region) => {
    const instanceId = project.widgetRegions[region].activeInstanceId;

    return !!instanceId && project.widgetInstances[instanceId]?.typeId === typeId && isRegionShown(project, region);
  });

/** Whether a docked widget type is on screen, so an empty state need not offer to open it. */
export const isWidgetTypeShown = (
  project: ShownWidgetProject,
  typeId: WidgetTypeId,
  regions?: readonly WidgetRegion[]
): boolean =>
  // A maximized window covers the dock.
  !Object.values(project.floatingWidgets ?? {}).some(({ mode }) => mode === 'maximized') &&
  isDockedTypeShown(project, typeId, regions);

/** The workflow widget is the node editor in the center and bottom; at the left it is the form. */
export const isWorkflowEditorShown = (project: ShownWidgetProject): boolean =>
  isWidgetTypeShown(project, 'workflow', ['center', 'bottom']);

/** Rails before the center, so a widget docked beside the work surface is revealed there without replacing it. */
const PLACED_REVEAL_ORDER: readonly WidgetRegion[] = ['right', 'left', 'bottom', 'center'];

export type PlacedWidgetReveal =
  | { kind: 'floating'; instanceId: WidgetInstanceId }
  | { kind: 'docked'; region: WidgetRegion };

/**
 * Bring a widget type to the front where the layout already has it, never moving it: raise (and unshade) its floating
 * window; leave it alone where it already shows; otherwise select its tab, expanding the region and opening its panel,
 * in a region that already fronts it, else a rail before the center, never switching `keepFrontRegion`'s tab. Null when
 * the layout has none, for the caller's own open.
 */
export const revealPlacedWidget = ({
  keepFrontRegion,
  project,
  typeId,
  widgets,
}: {
  keepFrontRegion?: WidgetRegion;
  project: Pick<Project, 'floatingWidgets' | 'id' | 'layout' | 'widgetInstances' | 'widgetRegions'>;
  typeId: WidgetTypeId;
  widgets: Pick<WorkbenchWidgetCommands, 'open' | 'revealFloating'>;
}): PlacedWidgetReveal | null => {
  const isTarget = (instanceId: string | null | undefined) =>
    instanceId !== null && instanceId !== undefined && project.widgetInstances[instanceId]?.typeId === typeId;
  const floating = Object.keys(project.floatingWidgets ?? {}).find(isTarget);

  if (floating) {
    widgets.revealFloating(floating);
    return { instanceId: floating, kind: 'floating' };
  }

  const placed = PLACED_REVEAL_ORDER.filter((region) => project.widgetRegions[region].instanceIds.some(isTarget));
  const fronting = placed.filter((region) => isTarget(project.widgetRegions[region].activeInstanceId));
  const shown = fronting.find((region) => isRegionShown(project, region));

  if (shown) {
    return { kind: 'docked', region: shown };
  }

  const region = fronting[0] ?? placed.find((candidate) => candidate !== keepFrontRegion);

  if (!region) {
    return null;
  }

  // Opening a type its region already holds activates that instance, expands the region and opens its panel.
  widgets.open({ projectId: project.id, region, widgetId: typeId });
  return { kind: 'docked', region };
};

/**
 * Bring a widget type into view without moving focus or switching `keepFrontRegion`'s tab: raise its window, reveal it
 * where the layout docks it, or open it when the layout has none. `'shown'` when it was already in view; null when it
 * stays out of sight, the layout untouched.
 */
export const revealWidgetBeside = ({
  getWidgetsForRegion,
  keepFrontRegion,
  keepFrontWindow,
  project,
  typeId,
  widgets,
}: {
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  keepFrontRegion?: WidgetRegion;
  /** A window the key was pressed in; the target's window is not raised over it. */
  keepFrontWindow?: WidgetInstanceId;
  project: Pick<Project, 'floatingWidgets' | 'id' | 'layout' | 'widgetInstances' | 'widgetRegions'>;
  typeId: WidgetTypeId;
  widgets: WorkbenchWidgetCommands;
}): 'revealed' | 'shown' | null => {
  const isTarget = (instanceId: string) => project.widgetInstances[instanceId]?.typeId === typeId;
  const windows = Object.entries(project.floatingWidgets ?? {});
  const targetWindow = windows.find(([instanceId]) => isTarget(instanceId));

  if (targetWindow) {
    const [instanceId, { mode, stackOrder }] = targetWindow;

    if (keepFrontWindow === undefined) {
      widgets.revealFloating(instanceId);
    } else if (windows.some(([, state]) => state.mode === 'maximized' && state.stackOrder > stackOrder)) {
      return null;
    } else if (mode === 'shaded') {
      widgets.setFloatingMode(instanceId, 'windowed');
    }

    return mode === 'shaded' ? 'revealed' : 'shown';
  }

  // A maximized window covers the dock, so a docked tab cannot be brought into view under it.
  if (windows.some(([, state]) => state.mode === 'maximized')) {
    return null;
  }

  if (isDockedTypeShown(project, typeId)) {
    return 'shown';
  }

  if (revealPlacedWidget({ keepFrontRegion, project, typeId, widgets })) {
    return 'revealed';
  }

  // Docked only behind `keepFrontRegion`'s tab: opening it elsewhere would place the same instance in a second region.
  if (WIDGET_REGIONS.some((region) => project.widgetRegions[region].instanceIds.some(isTarget))) {
    return null;
  }

  const opened = openWidgetPlacement({
    getWidgetsForRegion,
    options: { preferredRegions: DEFAULT_OPEN_REGIONS.filter((region) => region !== keepFrontRegion) },
    projectId: project.id,
    typeId,
    widgets,
  });

  return opened.ok ? 'revealed' : null;
};

/** Cycle docked panel views in their displayed order, leaving windows and toolbar/popover controls alone. */
export const cycleRegionWidget = ({
  direction,
  getWidgetsForRegion,
  project,
  region,
  widgets,
}: {
  direction: -1 | 1;
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  project: WidgetPlacementProject;
  region: WidgetRegion;
  widgets: WorkbenchWidgetCommands;
}): WidgetInstanceId | null => {
  const available = new Set(
    getWidgetsForRegion(region)
      .filter(
        (widget) =>
          canRenderWidgetInRegion(widget, region) && !(region === 'bottom' && widget.manifest.bottomPanel === 'popover')
      )
      .map((widget) => widget.manifest.id)
  );
  const state = project.widgetRegions[region];
  const ids = state.instanceIds.filter((id) => available.has(project.widgetInstances[id]?.typeId));
  if (ids.length === 0) {
    return null;
  }
  const current = ids.indexOf(state.activeInstanceId);
  const next =
    ids[current < 0 ? (direction > 0 ? 0 : ids.length - 1) : (current + direction + ids.length) % ids.length];
  // Selecting the same side-panel tab toggles its collapse state.
  if (next === state.activeInstanceId) {
    return null;
  }
  revealWidgetPlacement({ instanceId: next, project, region, widgets });
  return next;
};

/**
 * Activate a rail slot. A docked tab is revealed in its region. A floating window's marker brings the window forward
 * and expands it instead: docking is the window's own control and the marker's menu.
 */
export const activateRailPlacement = ({
  instanceId,
  project,
  region,
  widgets,
}: {
  project: WidgetPlacementProject;
  region: WidgetRegion;
  instanceId: WidgetInstanceId;
  widgets: WorkbenchWidgetCommands;
}): 'tab' | 'window' | null => {
  if (project.floatingPlacements?.[instanceId]) {
    widgets.revealFloating(instanceId);

    return 'window';
  }

  return revealWidgetPlacement({ instanceId, project, region, widgets }).ok ? 'tab' : null;
};

/** Dock a floating window where it came from; returns that region, or null when the instance does not float. */
export const dockFloatingPlacement = ({
  instanceId,
  project,
  widgets,
}: {
  project: WidgetPlacementProject;
  instanceId: WidgetInstanceId;
  widgets: WorkbenchWidgetCommands;
}): WidgetRegion | null => {
  const placement = project.floatingPlacements?.[instanceId];

  if (!placement) {
    return null;
  }

  // Docking remounts the widget; registry cleanup only removes flushers.
  flushWorkbenchDrafts();
  widgets.dockFloating(instanceId);

  return placement.returnRegion;
};

/**
 * Close a floating window outright — never dock-then-toggle, which would pop its panel open and retarget the route on
 * the way. Reports where the window would have returned and whether the reducer hands an emptied center its view back,
 * so focus can go somewhere instead of dying with the window.
 */
export const removeFloatingPlacement = ({
  instanceId,
  project,
  widgets,
}: {
  project: WidgetPlacementProject;
  instanceId: WidgetInstanceId;
  widgets: WorkbenchWidgetCommands;
}): { restoresCenter: boolean; returnRegion: WidgetRegion } | null => {
  const placement = project.floatingPlacements?.[instanceId];

  if (!placement) {
    return null;
  }

  const restoresCenter = isAwaitedCenterView(project.widgetRegions.center, instanceId);

  flushWorkbenchDrafts();
  widgets.closeFloating(instanceId);

  return { restoresCenter, returnRegion: placement.returnRegion };
};

export const dispatchWidgetDragEndPlacement = ({
  resolution,
  widgets,
}: {
  resolution: WidgetDragEndResolution;
  widgets: WorkbenchWidgetCommands;
}): WidgetPlacementCommandResult => {
  if (resolution.type === 'reorder') {
    widgets.reorder({
      activeInstanceId: resolution.activeInstanceId,
      instanceIds: resolution.instanceIds,
      region: resolution.region,
    });

    if (resolution.align) {
      widgets.setAlignment({
        align: resolution.align,
        instanceId: resolution.activeInstanceId,
        region: resolution.region,
      });
    }

    return { ok: true, region: resolution.region };
  }

  widgets.move({
    fromRegion: resolution.fromRegion,
    instanceId: resolution.instanceId,
    toIndex: resolution.toIndex,
    toRegion: resolution.toRegion,
  });

  if (resolution.align) {
    widgets.setAlignment({ align: resolution.align, instanceId: resolution.instanceId, region: resolution.toRegion });
  }

  return { ok: true, region: resolution.toRegion };
};

const PREVIEW_TYPE_ID = 'preview';

/** The center view each project showed before the preview was swapped in; session-lived. */
const returnStore = createExternalStore<{ byProject: Record<string, WidgetInstanceId> }>({ byProject: {} });

registerAccountOwnedResource({
  clear: () => returnStore.setSnapshot({ byProject: {} }),
  name: 'center-preview-toggle',
});

export interface CenterPreviewToggleState {
  isPreviewActive: boolean;
  returnInstanceId: WidgetInstanceId | null;
}

export const getCenterPreviewToggleState = (project: WidgetPlacementProject): CenterPreviewToggleState => {
  const center = project.widgetRegions.center;
  const previewInstanceId =
    center.instanceIds.find((id) => project.widgetInstances[id]?.typeId === PREVIEW_TYPE_ID) ?? null;
  const isPreviewActive = previewInstanceId !== null && center.activeInstanceId === previewInstanceId;
  const remembered = project.projectId ? returnStore.getSnapshot().byProject[project.projectId] : undefined;
  const returnInstanceId =
    remembered && remembered !== previewInstanceId && center.instanceIds.includes(remembered)
      ? remembered
      : (center.instanceIds.find((id) => id !== previewInstanceId) ?? null);

  return { isPreviewActive, returnInstanceId };
};

const rememberReturnView = (project: WidgetPlacementProject): void => {
  if (!project.projectId) {
    return;
  }

  const { byProject } = returnStore.getSnapshot();

  returnStore.setSnapshot({
    byProject: { ...byProject, [project.projectId]: project.widgetRegions.center.activeInstanceId },
  });
};

/**
 * Swaps the preview into the center and back to the view it replaced. Opening it in the center hands any rail fronting
 * the same instance to its neighbour (see `openRegionWidget`).
 */
export const toggleCenterPreview = ({
  getWidgetsForRegion,
  project,
  widgets,
}: {
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  project: WidgetPlacementProject;
  widgets: WorkbenchWidgetCommands;
}): boolean => {
  const { isPreviewActive, returnInstanceId } = getCenterPreviewToggleState(project);

  if (isPreviewActive) {
    return (
      returnInstanceId !== null &&
      revealWidgetPlacement({ instanceId: returnInstanceId, project, region: 'center', widgets }).ok
    );
  }

  rememberReturnView(project);

  return openWidgetPlacement({
    getWidgetsForRegion,
    options: { preferredRegions: ['center'], requireCenterView: true },
    projectId: project.projectId,
    typeId: PREVIEW_TYPE_ID,
    widgets,
  }).ok;
};
