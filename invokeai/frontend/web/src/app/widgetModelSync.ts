import type { ModelConfig } from '@features/models';
import type { ReadableExternalStore } from '@platform/state/projectedExternalStore';

import { getUpscaleModelSyncPatch } from '@features/upscale';
import { getVideoWidgetSyncPatch } from '@features/video';

export interface WidgetModelSyncProject {
  id: string;
  /** Each null while the project has no such widget. */
  upscaleValues: Record<string, unknown> | null;
  videoValues: Record<string, unknown> | null;
}

export interface WidgetModelSyncRuntimeDeps {
  /** Re-runs the sync when the served table arrives; Upscale's patch waits for it. */
  capabilitiesRevision: ReadableExternalStore<number>;
  /** Null until the installed models have loaded. */
  models: ReadableExternalStore<readonly ModelConfig[] | null>;
  patchValues(widgetId: 'upscale' | 'video', values: Record<string, unknown>, projectId: string): void;
  project: ReadableExternalStore<WidgetModelSyncProject>;
}

/** Stores what Upscale and Video resolve to, so edits build on it whether or not their panels ever rendered. */
export const createWidgetModelSyncRuntime = (deps: WidgetModelSyncRuntimeDeps): { dispose(): void } => {
  let isDisposed = false;
  let isReconciling = false;

  const reconcile = (): void => {
    if (isDisposed || isReconciling) {
      return;
    }

    isReconciling = true;

    try {
      const { id, upscaleValues, videoValues } = deps.project.getSnapshot();
      const models = deps.models.getSnapshot() ?? undefined;
      const upscalePatch = upscaleValues && models ? getUpscaleModelSyncPatch(upscaleValues, models) : null;
      const videoPatch = videoValues ? getVideoWidgetSyncPatch(videoValues, models) : null;

      if (upscalePatch) {
        deps.patchValues('upscale', upscalePatch, id);
      }
      if (videoPatch) {
        deps.patchValues('video', videoPatch, id);
      }
    } finally {
      isReconciling = false;
    }
  };

  const unsubscribes = [
    deps.project.subscribe(reconcile),
    deps.models.subscribe(reconcile),
    deps.capabilitiesRevision.subscribe(reconcile),
  ];

  reconcile();

  return {
    dispose: () => {
      if (!isDisposed) {
        isDisposed = true;
        unsubscribes.forEach((unsubscribe) => unsubscribe());
      }
    },
  };
};
