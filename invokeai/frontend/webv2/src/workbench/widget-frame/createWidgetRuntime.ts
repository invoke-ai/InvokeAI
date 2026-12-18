import type { ExtensionRegistry } from '@workbench/extensions/extensionRegistry';
import type { WidgetRegion } from '@workbench/layoutContracts';
import type { WorkbenchState } from '@workbench/projectContracts';
import type {
  WidgetHotkeyApi,
  OpenWorkbenchWidgetOptions,
  RegisteredWidget,
  WidgetContributionSource,
  WidgetInstanceRuntimeMeta,
  WidgetRuntimeStateApi,
  WidgetRuntimeApi,
  WidgetTypeId,
  WorkbenchRegion,
} from '@workbench/widgetContracts';
import type { WidgetPlacementProject } from '@workbench/widgetPlacementCommands';
import type { WorkbenchWidgetCommands } from '@workbench/workbenchStore';

import { createLogger } from '@platform/logging/logger';
import { isWidgetRegion as isKnownWidgetRegion } from '@workbench/layoutContracts';
import { closeWidgetPlacement, openWidgetPlacement, revealWidgetPlacement } from '@workbench/widgetPlacementCommands';
import { getWidgetPlacementProject } from '@workbench/widgetPlacementMeta';
import { resolveWidgetValues } from '@workbench/widgetState';
import { useActiveProjectId, useWorkbenchExtensions, useWorkbenchInternalStore } from '@workbench/WorkbenchContext';
import { useMemo } from 'react';

const isWidgetRegion = (region: WorkbenchRegion): region is WidgetRegion => isKnownWidgetRegion(region);

const cloneWidgetRuntimeValue = (value: unknown): unknown => {
  if (Array.isArray(value)) {
    return value.map(cloneWidgetRuntimeValue);
  }

  if (value instanceof Map) {
    return new Map(Array.from(value, ([key, item]) => [key, cloneWidgetRuntimeValue(item)]));
  }

  if (value instanceof Set) {
    return new Set(Array.from(value, cloneWidgetRuntimeValue));
  }

  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>).map(([key, item]) => [key, cloneWidgetRuntimeValue(item)])
    );
  }

  return value;
};

export const cloneWidgetRuntimeState = <State extends Record<string, unknown>>(state: State): State => {
  try {
    return structuredClone(state) as State;
  } catch {
    return cloneWidgetRuntimeValue(state) as State;
  }
};

/** A copy of the instance's values as it reads them: its pins over the user's defaults for its type. */
export const getProjectWidgetRuntimeState = <State extends Record<string, unknown>>(
  { projects, scopedDefaults }: Pick<WorkbenchState, 'projects' | 'scopedDefaults'>,
  projectId: string,
  instanceId: string
): State =>
  cloneWidgetRuntimeState(
    resolveWidgetValues(
      projects.find((project) => project.id === projectId)?.widgetInstances[instanceId],
      scopedDefaults
    ) as State
  );

export const createWidgetRuntime = ({
  extensions,
  getPlacementProject,
  getWidgetsForRegion,
  getWidgetById,
  instance,
  projectId,
  region,
  state,
  widgets,
}: {
  extensions: ExtensionRegistry;
  /**
   * The widget project's placements as they are when a command runs, so layout edits never replace the runtime; null
   * once that project has closed.
   */
  getPlacementProject: () => WidgetPlacementProject | null;
  getWidgetById: (typeId: WidgetTypeId) => RegisteredWidget | undefined;
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  instance: WidgetInstanceRuntimeMeta;
  projectId: string;
  region: WorkbenchRegion;
  state: WidgetRuntimeStateApi;
  widgets: WorkbenchWidgetCommands;
}): WidgetRuntimeApi => {
  const source: WidgetContributionSource = {
    instanceId: instance.id,
    projectId,
    region,
    typeId: instance.typeId,
  };
  const commands = {
    execute: (commandId, ...args) => extensions.commands.executeForSource(commandId, source, ...args),
    executeForSource: extensions.commands.executeForSource,
    register: (command) => extensions.commands.register({ ...command, source }),
  } satisfies WidgetRuntimeApi['commands'];
  const hotkeys: WidgetHotkeyApi = {
    register: (hotkey) =>
      extensions.hotkeys.register({
        ...hotkey,
        scope: hotkey.scope ?? 'widget',
        source,
      }),
  };
  const diagnostics = {
    logger: (namespace) =>
      createLogger({
        area: instance.typeId,
        namespace,
        projectId,
        widget: { instanceId: instance.id, region, typeId: instance.typeId },
      }),
  } satisfies WidgetRuntimeApi['diagnostics'];

  return {
    commands,
    diagnostics,
    hotkeys,
    instanceId: instance.id,
    palette: {
      register: (entry) => extensions.palette.register({ ...entry, source }),
    },
    region,
    search: {
      registerProvider: (provider) => extensions.search.registerProvider({ ...provider, source }),
    },
    state,
    typeId: instance.typeId,
    workbench: {
      closeWidgetInstance: (instanceId) => {
        if (!isWidgetRegion(region)) {
          return { ok: false, reason: 'unsupported' };
        }

        const project = getPlacementProject();

        return project
          ? closeWidgetPlacement({ getWidgetById, instanceId, project, region, widgets })
          : { ok: false, reason: 'unavailable' };
      },
      openWidget: (typeId: WidgetTypeId, options?: OpenWorkbenchWidgetOptions) =>
        getPlacementProject()
          ? openWidgetPlacement({ getWidgetsForRegion, options, projectId, typeId, widgets })
          : { ok: false, reason: 'unavailable' },
      revealWidgetInstance: (instanceId) => {
        if (!isWidgetRegion(region)) {
          return { ok: false, reason: 'unsupported' };
        }

        const project = getPlacementProject();

        return project
          ? revealWidgetPlacement({ instanceId, project, region, widgets })
          : { ok: false, reason: 'unavailable' };
      },
    },
  };
};

export const useWidgetRuntime = ({
  getWidgetsForRegion,
  getWidgetById,
  instance,
  region,
}: {
  getWidgetById: (typeId: WidgetTypeId) => RegisteredWidget | undefined;
  getWidgetsForRegion: (region: WidgetRegion) => RegisteredWidget[];
  instance: WidgetInstanceRuntimeMeta;
  region: WorkbenchRegion;
}): WidgetRuntimeApi => {
  const store = useWorkbenchInternalStore();
  const extensions = useWorkbenchExtensions();
  const { widgets } = store.commands;
  // Only a project switch replaces the runtime; every widget's registrations would otherwise rerun on each layout edit.
  const projectId = useActiveProjectId();
  const state = useMemo<WidgetRuntimeStateApi>(
    () => ({
      getSnapshot: () => getProjectWidgetRuntimeState(store.getState(), projectId, instance.id),
      patch: (values) => widgets.patchInstanceValues(instance.id, cloneWidgetRuntimeState(values), projectId),
      set: (values) => widgets.setInstanceValues(instance.id, cloneWidgetRuntimeState(values), projectId),
    }),
    [instance.id, projectId, store, widgets]
  );

  return useMemo(
    () =>
      createWidgetRuntime({
        extensions,
        getPlacementProject: () => {
          const project = store.getState().projects.find(({ id }) => id === projectId);

          return project ? getWidgetPlacementProject(project) : null;
        },
        getWidgetById,
        getWidgetsForRegion,
        instance,
        projectId,
        region,
        state,
        widgets,
      }),
    [extensions, getWidgetById, getWidgetsForRegion, instance, projectId, region, state, store, widgets]
  );
};
