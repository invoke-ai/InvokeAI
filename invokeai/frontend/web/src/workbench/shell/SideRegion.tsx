import type { WidgetRegionDropState } from '@workbench/widgetDnd';

import { useWorkbenchFocus } from '@workbench/focusRegions';
import { WidgetBar, type WidgetBarGroup, type WidgetBarItem } from '@workbench/widget-frame';
import {
  activateRailPlacement,
  closeWidgetPlacement,
  dockFloatingPlacement,
  openWidgetPlacement,
  removeFloatingPlacement,
} from '@workbench/widgetPlacementCommands';
import { getWidgetRegionItems } from '@workbench/widgetRegionViewModel';
import { getWidgetById, getWidgetsForRegion } from '@workbench/widgetRegistry';
import { useActiveProjectId, useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useMemo } from 'react';

import { WidgetPanelSlot } from './Panels';
import { useReadPlacementProject, useRegionViewModel } from './useRegionPlacement';

/** A side rail and the panel it switches. */
export const SideRegion = ({
  dropState,
  region,
}: {
  dropState: WidgetRegionDropState;
  region: WidgetBarGroup['region'];
}) => {
  const { widgets } = useWorkbenchCommands();
  const { focusFloating, focusRegion } = useWorkbenchFocus();
  const projectId = useActiveProjectId();
  const readPlacement = useReadPlacementProject();
  const activeInstanceId = useActiveProjectSelector((project) => project.widgetRegions[region].activeInstanceId);
  const isOpen = useActiveProjectSelector(
    ({ layout: { panels }, widgetRegions }) =>
      (region === 'left' ? panels.isLeftOpen : panels.isRightOpen) && !widgetRegions[region].isCollapsed
  );
  const viewModel = useRegionViewModel(region);
  const menuItems = useMemo(() => getWidgetRegionItems(viewModel), [viewModel]);
  const railItems = useMemo(() => viewModel.placedItems.filter((item) => item.status !== 'disabled'), [viewModel]);
  const isPanelShown = isOpen && railItems.some((item) => item.id === activeInstanceId);
  const groups = useMemo(
    () => [{ activeId: isOpen ? activeInstanceId : null, dropState, railItems, region }],
    [activeInstanceId, dropState, isOpen, railItems, region]
  );

  // Focus follows each of these: into the window a marker shows or the region a tab shows in, into the region a window
  // docks to, and into a center that gets its view back when the window is removed. A tab that collapses its region
  // shows nothing, and the move gives up.
  const handleSelect = useCallback(
    (_region: WidgetBarGroup['region'], instanceId: string) => {
      const project = readPlacement();
      const activated = activateRailPlacement({ instanceId, project, region, widgets });

      if (activated === 'window') {
        focusFloating(instanceId);
      } else if (activated === 'tab') {
        focusRegion(region, project.widgetInstances[instanceId]?.typeId);
      }
    },
    [focusFloating, focusRegion, readPlacement, region, widgets]
  );
  const handleDock = useCallback(
    (instanceId: string) => {
      const project = readPlacement();
      const typeId = project.widgetInstances[instanceId]?.typeId;
      const returnRegion = dockFloatingPlacement({ instanceId, project, widgets });

      if (returnRegion && typeId) {
        focusRegion(returnRegion, typeId);
      }
    },
    [focusRegion, readPlacement, widgets]
  );
  const handleRemoveFloating = useCallback(
    (instanceId: string) => {
      const project = readPlacement();
      const typeId = project.widgetInstances[instanceId]?.typeId;
      const removed = removeFloatingPlacement({ instanceId, project, widgets });

      if (!removed) {
        return;
      }

      // The marker's menu that asked and the marker itself are both gone.
      if (removed.restoresCenter) {
        focusRegion('center', typeId);
        return;
      }

      focusRegion(removed.returnRegion === region && isPanelShown ? region : 'center');
    },
    [focusRegion, isPanelShown, readPlacement, region, widgets]
  );
  // The enable menu stays open and keeps focus, so removing a window from it moves none.
  const handleToggle = useCallback(
    (item: WidgetBarItem) =>
      item.isEnabled && item.isFloating
        ? removeFloatingPlacement({ instanceId: item.id, project: readPlacement(), widgets })
        : item.isEnabled
          ? closeWidgetPlacement({ widgets, getWidgetById, instanceId: item.id, project: readPlacement(), region })
          : openWidgetPlacement({
              widgets,
              getWidgetsForRegion,
              options: { createNew: item.allowMultiple, preferredRegions: [region] },
              typeId: item.typeId,
            }),
    [readPlacement, region, widgets]
  );

  const rail = (
    <WidgetBar
      edgeRegion={isPanelShown ? region : 'center'}
      groups={groups}
      menuItems={menuItems}
      projectId={projectId}
      side={region}
      onDock={handleDock}
      onRemoveFloating={handleRemoveFloating}
      onSelect={handleSelect}
      onToggle={handleToggle}
    />
  );
  const panel = <WidgetPanelSlot instanceId={activeInstanceId} isShown={isPanelShown} region={region} />;

  return region === 'left' ? (
    <>
      {rail}
      {panel}
    </>
  ) : (
    <>
      {panel}
      {rail}
    </>
  );
};
