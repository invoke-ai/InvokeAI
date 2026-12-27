import type { ModelConfig } from '@features/models';

import { getModelsSnapshot, subscribeModels } from '@features/models';
import {
  getArchitectureCapabilitiesSnapshot,
  subscribeArchitectureCapabilities,
} from '@features/models/architecturesStore';
import { useMountEffect } from '@platform/react/useMountEffect';
import { createProjectedExternalStore } from '@platform/state/projectedExternalStore';
import { getProjectWidgetInstance } from '@workbench/widgetState';
import { useWorkbenchInternalStore } from '@workbench/WorkbenchContext';

import { createWidgetModelSyncRuntime, type WidgetModelSyncProject } from './widgetModelSync';

/** App-owned composition of Upscale, Video, Models, and Workbench; the loads start with `GenerateWidgetSyncRuntime`. */
export const WidgetModelSyncRuntime = () => {
  const store = useWorkbenchInternalStore();

  useMountEffect(() => {
    const project = createProjectedExternalStore({
      isEqual: (left: WidgetModelSyncProject, right: WidgetModelSyncProject) =>
        left.id === right.id && left.upscaleValues === right.upscaleValues && left.videoValues === right.videoValues,
      select: ({ activeProject }) => ({
        id: activeProject.id,
        upscaleValues: getProjectWidgetInstance(activeProject, 'upscale')?.state.values ?? null,
        videoValues: getProjectWidgetInstance(activeProject, 'video')?.state.values ?? null,
      }),
      source: { getSnapshot: store.getSnapshot, subscribe: store.subscribe },
    });
    const models = createProjectedExternalStore({
      select: (snapshot): readonly ModelConfig[] | null => (snapshot.status === 'loaded' ? snapshot.models : null),
      source: { getSnapshot: getModelsSnapshot, subscribe: subscribeModels },
    });
    const capabilitiesRevision = createProjectedExternalStore({
      select: (snapshot) => snapshot.revision,
      source: { getSnapshot: getArchitectureCapabilitiesSnapshot, subscribe: subscribeArchitectureCapabilities },
    });
    const runtime = createWidgetModelSyncRuntime({
      capabilitiesRevision,
      models,
      patchValues: (widgetId, values, projectId) =>
        store.commands.widgets.patchValues(widgetId, values, projectId, 'system'),
      project,
    });

    return () => runtime.dispose();
  });

  return null;
};
