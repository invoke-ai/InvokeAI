import type { FloatingWidgetState } from '@workbench/layoutContracts';
import type { WidgetInstanceId } from '@workbench/widgetContracts';

import { remoteWorkersAvailabilityStore } from '@features/queue';
import { shallowEqual, useActiveProjectId, useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { lazy, Suspense } from 'react';

// The window chrome loads only once a widget actually floats, keeping it out of the shell's eager bundle — nothing
// renders while no widget floats.
const FloatingWidgetWindow = lazy(() =>
  import('./FloatingWidgetWindow').then((module) => ({ default: module.FloatingWidgetWindow }))
);

const EMPTY_FLOATING: Record<WidgetInstanceId, FloatingWidgetState> = {};

/** Windows render in a fixed DOM order and stack by z-index: moving a node would drop its keyboard focus. */
export const FloatingWidgetLayer = () => {
  const projectId = useActiveProjectId();
  const floatingWidgets = useActiveProjectSelector(
    (project) => project.floatingWidgets ?? EMPTY_FLOATING,
    shallowEqual
  );
  const remoteWorkersAvailable = remoteWorkersAvailabilityStore.useSelector((state) => state.status === 'enabled');
  const instanceIds = useActiveProjectSelector(
    (project) =>
      Object.keys(project.floatingWidgets ?? EMPTY_FLOATING)
        .filter((id) => remoteWorkersAvailable || project.widgetInstances[id]?.typeId !== 'remote-workers')
        .sort(),
    shallowEqual
  );

  if (instanceIds.length === 0) {
    return null;
  }

  const stackRanks = new Map(
    [...instanceIds]
      .sort((left, right) => floatingWidgets[left].stackOrder - floatingWidgets[right].stackOrder)
      .map((instanceId, stackRank) => [instanceId, stackRank])
  );

  return (
    <Suspense fallback={null}>
      {instanceIds.map((instanceId) => (
        <FloatingWidgetWindow
          key={`${projectId}:${instanceId}`}
          instanceId={instanceId}
          stackRank={stackRanks.get(instanceId) ?? 0}
          state={floatingWidgets[instanceId]}
        />
      ))}
    </Suspense>
  );
};
