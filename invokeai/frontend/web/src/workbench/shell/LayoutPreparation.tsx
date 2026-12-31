import type { WidgetInstanceId, WidgetTypeId } from '@workbench/widgetContracts';
import type { WorkbenchSnapshot } from '@workbench/workbenchStore';

import { LAYOUTS_READY_MARK, markSemanticReady } from '@platform/performance/semanticReady';
import { useMountEffect } from '@platform/react/useMountEffect';
import { getOrderedLayoutPresets } from '@workbench/layoutPresetCollection';
import { getLayoutPresetArrangement } from '@workbench/layoutPresetSnapshots';
import { getLayoutWidgetTypeIds } from '@workbench/layoutWidgetSet';
import { areWidgetsLoaded, getWidgetById, loadWidgets, prefetchWidgets } from '@workbench/widgetRegistry';
import { useActiveProjectId, useWorkbenchQueries, useWorkbenchSelector } from '@workbench/WorkbenchContext';
import { Component, startTransition, useCallback, useState, type ComponentType, type ReactNode } from 'react';

import { PreparedInstancesContext, type KeptRegion, type PreparedInstance } from './useKeptInstanceIds';
import { getActiveInstanceIdsOutside, MOUNTED_INSTANCE_LIMIT } from './useMountedInstanceIds';

const PREPARED_REGIONS: readonly KeptRegion[] = ['center', 'left', 'right'];
const NOTHING_PREPARED: { prepared: readonly PreparedInstance[]; unavailable: readonly WidgetTypeId[] } = {
  prepared: [],
  unavailable: [],
};

const isPrepared = (prepared: readonly PreparedInstance[], region: KeptRegion, instanceId: WidgetInstanceId) =>
  prepared.some((instance) => instance.region === region && instance.instanceId === instanceId);

/** What one press can open: the widgets other presets show, in strip order, then the rest of this layout. */
const listOpenableInstances = ({
  account,
  activeProject: project,
}: Pick<WorkbenchSnapshot, 'account' | 'activeProject'>): PreparedInstance[] => {
  const shownByPresets = getOrderedLayoutPresets(account).flatMap((preset) => {
    if (preset.id === project.layout.presetId) {
      return [];
    }
    const { layout, widgetRegions } = getLayoutPresetArrangement(project, preset);
    const isOpen = {
      center: true,
      left: layout.panels.isLeftOpen && !widgetRegions.left.isCollapsed,
      right: layout.panels.isRightOpen && !widgetRegions.right.isCollapsed,
    };

    return PREPARED_REGIONS.flatMap((region) => {
      const { activeInstanceId: instanceId, instanceIds } = widgetRegions[region];

      return isOpen[region] && instanceIds.includes(instanceId) ? [{ instanceId, region }] : [];
    });
  });
  const placed = PREPARED_REGIONS.flatMap((region) =>
    project.widgetRegions[region].instanceIds.map((instanceId) => ({ instanceId, region }))
  );

  return [...shownByPresets, ...placed];
};

/** The next widget to ready that no region or window shows now. */
export const findNextPreparation = (
  snapshot: Pick<WorkbenchSnapshot, 'account' | 'activeProject'>,
  prepared: readonly PreparedInstance[],
  /** Widgets whose code failed to load. */
  unavailable: readonly WidgetTypeId[] = []
): (PreparedInstance & { typeId: WidgetTypeId }) | null => {
  const { floatingWidgets, widgetInstances, widgetRegions } = snapshot.activeProject;
  const shownIds = new Set(getActiveInstanceIdsOutside(widgetRegions, undefined, floatingWidgets));
  const planned: Record<KeptRegion, Set<WidgetInstanceId>> = { center: new Set(), left: new Set(), right: new Set() };

  for (const { instanceId, region } of listOpenableInstances(snapshot)) {
    const typeId = widgetInstances[instanceId]?.typeId;

    if (
      typeId === undefined ||
      getWidgetById(typeId)?.status !== 'enabled' ||
      unavailable.includes(typeId) ||
      shownIds.has(instanceId) ||
      planned[region].has(instanceId) ||
      // The shown instance takes one of the region's slots.
      planned[region].size >= MOUNTED_INSTANCE_LIMIT - 1
    ) {
      continue;
    }

    planned[region].add(instanceId);

    if (!isPrepared(prepared, region, instanceId)) {
      return { instanceId, region, typeId };
    }
  }

  return null;
};

const requestIdle = (callback: () => void): (() => void) => {
  // Safari ships no requestIdleCallback.
  if (typeof requestIdleCallback === 'undefined') {
    const timer = setTimeout(callback, 200);

    return () => clearTimeout(timer);
  }

  const handle = requestIdleCallback(callback);

  return () => cancelIdleCallback(handle);
};

/**
 * Readies every widget one press can open, one per idle period, so a first visit reveals it instead of loading it.
 * React renders a hidden Activity in interruptible slices and runs none of its effects, so nothing is fetched.
 */
export const LayoutPreparation = ({ children }: { children: ReactNode }) => {
  const projectId = useActiveProjectId();
  const [state, setState] = useState({ ...NOTHING_PREPARED, projectId });
  const { prepared, unavailable } = state.projectId === projectId ? state : NOTHING_PREPARED;
  const next = useWorkbenchSelector((snapshot) => findNextPreparation(snapshot, prepared, unavailable));
  const settle = useCallback(
    (instance: PreparedInstance, failedTypeId?: WidgetTypeId) =>
      startTransition(() =>
        setState((current) => {
          const { prepared, unavailable } = current.projectId === projectId ? current : NOTHING_PREPARED;

          return failedTypeId === undefined
            ? { prepared: [...prepared, instance], projectId, unavailable }
            : { prepared, projectId, unavailable: [...unavailable, failedTypeId] };
        })
      ),
    [projectId]
  );

  return (
    <PreparedInstancesContext value={prepared}>
      {children}
      {next ? (
        <PrepareWhenIdle
          key={`${projectId}:${next.region}:${next.instanceId}`}
          instanceId={next.instanceId}
          region={next.region}
          typeId={next.typeId}
          onSettled={settle}
        />
      ) : (
        <FinishPreparation key={projectId} />
      )}
    </PreparedInstancesContext>
  );
};

const FinishPreparation = () => {
  const queries = useWorkbenchQueries();

  // Idle again only once React has rendered the last hidden widget.
  useMountEffect(() =>
    requestIdle(() => {
      // Code alone for widgets a preset would add to this project.
      const presets = getOrderedLayoutPresets(queries.getSnapshot().account);
      const typeIds = presets.flatMap(({ snapshot }) => getLayoutWidgetTypeIds(snapshot));

      void prefetchWidgets([...new Set(typeIds)]).then(() => markSemanticReady(LAYOUTS_READY_MARK));
    })
  );

  return null;
};

/** Preparation is optional: the widget reports the same failure when it is opened. */
class PrepareBoundary extends Component<{ children: ReactNode }, { hasFailed: boolean }> {
  state = { hasFailed: false };
  static getDerivedStateFromError() {
    return { hasFailed: true };
  }
  render() {
    return this.state.hasFailed ? null : this.props.children;
  }
}

const PrepareWhenIdle = ({
  instanceId,
  onSettled,
  region,
  typeId,
}: PreparedInstance & {
  onSettled: (instance: PreparedInstance, failedTypeId?: WidgetTypeId) => void;
  typeId: WidgetTypeId;
}) => {
  const queries = useWorkbenchQueries();
  const [Prepare, setPrepare] = useState<ComponentType | null>(null);

  useMountEffect(() => {
    let isCancelled = false;
    let cancelIdle = (): void => {};
    const idle = () =>
      new Promise<void>((resolve) => {
        cancelIdle = requestIdle(resolve);
      });

    const prepare = async () => {
      await loadWidgets(getLayoutWidgetTypeIds(queries.getSnapshot().activeProject));
      await idle();
      if (isCancelled) {
        return;
      }
      getWidgetById(typeId)?.host?.preload();
      await prefetchWidgets([typeId]);
      await idle();
      if (isCancelled) {
        return;
      }
      if (!areWidgetsLoaded([typeId])) {
        onSettled({ instanceId, region }, typeId);
        return;
      }
      const prepareWidget = (await getWidgetById(typeId)?.implementation.load())?.Prepare;
      if (prepareWidget) {
        setPrepare(() => prepareWidget);
        await idle();
      }
      if (!isCancelled) {
        onSettled({ instanceId, region });
      }
    };

    void prepare();

    return () => {
      isCancelled = true;
      cancelIdle();
    };
  });

  return Prepare ? (
    <PrepareBoundary>
      <Prepare />
    </PrepareBoundary>
  ) : null;
};
