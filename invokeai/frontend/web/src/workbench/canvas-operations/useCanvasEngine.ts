import type { CanvasEngine, ImageResolver } from '@workbench/canvas-engine/api';

import { useFontRuntime } from '@features/fonts/react';
import { galleryImageUrls } from '@features/gallery/utility';
import { useMountEffect } from '@platform/react/useMountEffect';
import { CanvasImageMissingError } from '@workbench/canvas-engine/api';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { publishLayerPanelSelection, readLayerPanelState } from '@workbench/layerPanelState';
import {
  getWorkbenchPreferences,
  patchWorkbenchPreferences,
  subscribeWorkbenchPreferences,
} from '@workbench/settings/store';
import { getSelectedModelBase } from '@workbench/widgets/layers/selectedModel';
import {
  useActiveProjectId,
  useWorkbenchLiveCanvasEngines,
  useWorkbenchCommands,
  useWorkbenchInternalStore,
  useWorkbenchPersistenceService,
} from '@workbench/WorkbenchContext';
import { useMemo, useSyncExternalStore } from 'react';

import type { EngineDeps } from './engineRegistry';

import { createCanvasEngine } from './createCanvasEngine';
import { getOrCreateEngine, peekEngine, prepareEngine, releaseEngine } from './engineRegistry';

export type CanvasEngineHandle = CanvasEngine;

export interface CanvasEngineResource {
  getSnapshot(): CanvasEngine | null;
  prepare(): void;
  subscribe(listener: () => void): () => void;
}

/**
 * Fetches a persisted image asset to a Blob for the engine rasterizers. 404 and 410 say the image does not exist and
 * 403 that this user may not read it (access to its board was lost), which lasts too. A network error, an expired
 * session (401) or any other status may pass, so the engine treats it as transient.
 */
export const createImageResolver = (): ImageResolver => async (imageName, signal) => {
  const response = await fetch(galleryImageUrls.full(imageName), { signal });
  if (response.status === 403 || response.status === 404 || response.status === 410) {
    throw new CanvasImageMissingError(imageName);
  }
  if (!response.ok) {
    throw new Error(`Failed to load canvas image "${imageName}" (${response.status})`);
  }
  return response.blob();
};

/**
 * Turns one registry lease into a React external store. The first subscriber acquires the engine and the last
 * subscriber releases it, so speculative renders never create engines and StrictMode subscriptions remain balanced.
 * Before that a warm engine is only read, so a canvas shown again renders with it at once.
 */
export const createCanvasEngineResource = (projectId: string, deps: EngineDeps): CanvasEngineResource => {
  let engine: CanvasEngine | null = null;
  const listeners = new Set<() => void>();
  return {
    getSnapshot: () => engine ?? peekEngine(projectId, deps.liveEngines) ?? null,
    prepare: () => prepareEngine(projectId, deps, createCanvasEngine),
    subscribe: (listener) => {
      listeners.add(listener);
      if (listeners.size === 1) {
        engine = getOrCreateEngine(projectId, deps, createCanvasEngine);
        listener();
      }
      return () => {
        listeners.delete(listener);
        if (listeners.size === 0 && engine) {
          engine = null;
          releaseEngine(projectId);
        }
      };
    },
  };
};

const useCanvasEngineResource = (): CanvasEngineResource => {
  const fonts = useFontRuntime();
  const store = useWorkbenchInternalStore();
  const persistence = useWorkbenchPersistenceService();
  const liveEngines = useWorkbenchLiveCanvasEngines();
  const { notifications } = useWorkbenchCommands();
  const projectId = useActiveProjectId();

  return useMemo(
    () =>
      createCanvasEngineResource(projectId, {
        ensureProjectOnServer: async () => {
          const project = store.getState().projects.find((candidate) => candidate.id === projectId);
          if (!project) {
            throw new DOMException('The canvas project is no longer open.', 'AbortError');
          }
          await persistence.ensureProjectOnServer(project);
          if (!store.getState().projects.some((candidate) => candidate.id === projectId)) {
            throw new DOMException('The canvas project is no longer open.', 'AbortError');
          }
        },
        liveEngines,
        getMainModelBase: () => {
          const project = store.getState().projects.find((candidate) => candidate.id === projectId);
          return project ? getSelectedModelBase(project) : null;
        },
        getSelectedLayerIds: () => {
          const project = store.getState().projects.find((candidate) => candidate.id === projectId);
          return project ? readLayerPanelState(projectId, project.canvas.document.selectedLayerId).selectedIds : [];
        },
        setSelectedLayerIds: (primaryId, selectedIds) =>
          publishLayerPanelSelection({ primaryId, projectId, selectedIds }),
        imageResolver: createImageResolver(),
        fonts,
        mutationPort: createCanvasProjectMutationPort(store, projectId),
        readSelectObjectAutoUpdate: () => getWorkbenchPreferences().selectObjectAutoUpdate,
        toolMemory: {
          read: () => getWorkbenchPreferences().canvasToolMemory,
          subscribe: (listener) => subscribeWorkbenchPreferences(() => listener()),
          write: (changed) =>
            void patchWorkbenchPreferences({
              canvasToolMemory: { ...getWorkbenchPreferences().canvasToolMemory, ...changed },
            }),
        },
        reportError: notifications.reportError,
      }),
    [fonts, liveEngines, notifications.reportError, persistence, projectId, store]
  );
};

/** Returns the active project's shared engine through a balanced registry lease. */
export const useCanvasEngine = (): CanvasEngineHandle | null => {
  const resource = useCanvasEngineResource();

  return useSyncExternalStore(resource.subscribe, resource.getSnapshot, resource.getSnapshot);
};

/** Readies the active project's engine without a lease, so a hidden canvas or layers panel can render in full. */
export const PrepareCanvasEngine = (): null => {
  const resource = useCanvasEngineResource();
  useMountEffect(resource.prepare);

  return null;
};
