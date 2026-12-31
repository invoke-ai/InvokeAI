import type { WidgetRegion } from '@workbench/layoutContracts';
import type { WidgetInstanceId } from '@workbench/widgetContracts';

import { useActiveProjectId, useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { createContext, use, useMemo } from 'react';

import {
  areInstanceIdListsEqual,
  getActiveInstanceIdsOutside,
  useMountedInstanceIds,
  withoutInstancesShownElsewhere,
  withPreparedInstances,
} from './useMountedInstanceIds';

export type KeptRegion = Exclude<WidgetRegion, 'bottom'>;

export interface PreparedInstance {
  instanceId: WidgetInstanceId;
  region: KeptRegion;
}

/** Instances ready to mount hidden ahead of a first visit; `LayoutPreparation` provides them. */
export const PreparedInstancesContext = createContext<readonly PreparedInstance[]>([]);

/** The instances a region keeps mounted, in an order that never moves their DOM as the shown one changes. */
export const useKeptInstanceIds = (region: KeptRegion, shownId: string | undefined): string[] => {
  const projectId = useActiveProjectId();
  const prepared = use(PreparedInstancesContext);
  const activeIdsElsewhere = useActiveProjectSelector(
    (project) => getActiveInstanceIdsOutside(project.widgetRegions, region, project.floatingWidgets),
    areInstanceIdListsEqual
  );
  const recentIds = useMountedInstanceIds(shownId, projectId);

  return useMemo(() => {
    const preparedIds = prepared.flatMap((instance) => (instance.region === region ? [instance.instanceId] : []));

    return [
      ...withoutInstancesShownElsewhere(withPreparedInstances(recentIds, preparedIds), shownId, activeIdsElsewhere),
    ].sort();
  }, [activeIdsElsewhere, prepared, recentIds, region, shownId]);
};
