import type { CanvasEngineHandle } from '@workbench/canvas-operations/react';

import { useMountEffect } from '@platform/react/useMountEffect';
import { readCanvasFrameLock } from '@workbench/canvasDimsSync';
import { getWorkbenchPreferences, subscribeWorkbenchPreferences } from '@workbench/settings/store';
import { useWorkbenchQueries, useWorkbenchSubscription } from '@workbench/WorkbenchContext';

/** Feeds Generate's aspect lock into the Frame tool while they share it, so the two are one lock. */
export const CanvasFrameLockFeed = ({
  engine,
  projectId,
}: {
  engine: Pick<CanvasEngineHandle, 'interaction'>;
  projectId: string;
}) => {
  const queries = useWorkbenchQueries();
  const subscribe = useWorkbenchSubscription();
  useMountEffect(() => {
    let fed: string | null = null;
    const feed = (): void => {
      const project = queries.getProject(projectId);
      const lock = project ? readCanvasFrameLock(project, getWorkbenchPreferences().autoSwitchInvocationRoute) : null;
      const key = lock ? `${lock.aspectLocked}:${lock.aspectRatio}` : null;
      if (lock && key !== fed) {
        engine.interaction.set('bboxOptions', lock);
      }
      fed = key;
    };
    feed();
    const unsubscribeProjects = subscribe(feed);
    const unsubscribePreferences = subscribeWorkbenchPreferences(feed);
    return () => {
      unsubscribeProjects();
      unsubscribePreferences();
    };
  });
  return null;
};
