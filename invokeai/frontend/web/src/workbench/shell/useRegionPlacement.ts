import type { WidgetRegion, WidgetRegionState } from '@workbench/layoutContracts';
import type { Project } from '@workbench/projectContracts';
import type { WidgetPlacementProject } from '@workbench/widgetPlacementCommands';

import { resolveWidgetLabel } from '@workbench/widgetLabels';
import {
  areWidgetPlacementMetaEqual,
  getWidgetPlacementMeta,
  getWidgetPlacementProject,
} from '@workbench/widgetPlacementMeta';
import {
  createWidgetRegionViewModelFromState,
  type WidgetPlacementInstanceMeta,
  type WidgetPlacementMeta,
  type WidgetRegionViewModel,
} from '@workbench/widgetRegionViewModel';
import { getWidgetsForRegion } from '@workbench/widgetRegistry';
import { useActiveProjectSelector, useWorkbenchQueries } from '@workbench/WorkbenchContext';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { areInstanceIdListsEqual } from './useMountedInstanceIds';

interface RegionPlacement {
  floatingWidgets: NonNullable<Project['floatingWidgets']>;
  regionState: WidgetRegionState;
  widgetInstances: WidgetPlacementMeta;
}

const getRegionPlacement = (project: Project, region: WidgetRegion): RegionPlacement => {
  const regionState = project.widgetRegions[region];
  // Only a rail keeps a slot for a widget that floated out of it.
  const floatingWidgets = Object.fromEntries(
    region === 'left' || region === 'right'
      ? Object.entries(project.floatingWidgets ?? {}).filter(([, widget]) => widget.returnRegion === region)
      : []
  );

  return {
    floatingWidgets,
    regionState,
    widgetInstances: getWidgetPlacementMeta({
      floatingWidgets,
      widgetInstances: project.widgetInstances,
      widgetRegions: { [region]: regionState } as Project['widgetRegions'],
    }),
  };
};

const areRegionPlacementsEqual = (left: RegionPlacement, right: RegionPlacement): boolean =>
  areInstanceIdListsEqual(left.regionState.instanceIds, right.regionState.instanceIds) &&
  areWidgetPlacementMetaEqual(left.widgetInstances, right.widgetInstances) &&
  Object.keys(left.floatingWidgets).length === Object.keys(right.floatingWidgets).length &&
  Object.entries(left.floatingWidgets).every(
    ([instanceId, widget]) => widget.returnIndex === right.floatingWidgets[instanceId]?.returnIndex
  );

/** What a region lists, not which it shows: stable while only the shown widget or another region changes. */
export const useRegionViewModel = (
  region: WidgetRegion
): Omit<WidgetRegionViewModel<WidgetPlacementInstanceMeta>, 'activeItem'> => {
  const { t } = useTranslation();
  const placement = useActiveProjectSelector(
    (project) => getRegionPlacement(project, region),
    areRegionPlacementsEqual
  );

  return useMemo(
    () =>
      createWidgetRegionViewModelFromState({
        ...placement,
        getWidgetLabel: (manifest) => resolveWidgetLabel(manifest, t),
        region,
        widgets: getWidgetsForRegion(region),
      }),
    [placement, region, t]
  );
};

/** Placement as of the event that asks, so a handler neither goes stale nor re-renders its component. */
export const useReadPlacementProject = (): (() => WidgetPlacementProject) => {
  const queries = useWorkbenchQueries();

  return useCallback(() => getWidgetPlacementProject(queries.getSnapshot().activeProject), [queries]);
};
