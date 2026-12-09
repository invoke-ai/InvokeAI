import type { QueueJobsScope, QueueLaneScope } from '@features/queue/core/lane';
import type { TFunction } from 'i18next';

import { buildProjectQueueItemOriginPrefix } from '@features/queue/data/events';
import { useCallback, useMemo, useSyncExternalStore } from 'react';

import { useQueueUi, type QueueLocalRun, type QueueViewer } from './QueueUiContext';

export type { QueueJobsScope };

/** `everyone` reads as `mine` but for a multi-user administrator: the server serves other users' batches to them alone. */
export const getQueueQueryScope = ({
  canViewEveryone,
  projectId,
  queueJobsScope,
}: {
  canViewEveryone: boolean;
  projectId: string | null;
  queueJobsScope: QueueJobsScope;
}): QueueLaneScope => {
  const owner = queueJobsScope === 'everyone' && canViewEveryone ? 'all' : 'me';

  return queueJobsScope === 'active-project' && projectId
    ? { originPrefix: buildProjectQueueItemOriginPrefix(projectId), owner }
    : { owner };
};

export const useQueueQueryScope = (): QueueLaneScope => {
  const { activeProjectId: projectId, queueJobsScope, viewer } = useQueueUi();
  const canViewEveryone = viewer === 'admin';

  return useMemo(
    () => getQueueQueryScope({ canViewEveryone, projectId, queueJobsScope }),
    [canViewEveryone, projectId, queueJobsScope]
  );
};

/** Same reach as the query scope and bulk actions; cancel-all counts all of them, shown or not. */
export const useScopedLocalRuns = (): readonly QueueLocalRun[] => {
  const { activeProjectId, localRuns, queueJobsScope } = useQueueUi();
  const projectId = queueJobsScope === 'active-project' ? activeProjectId : null;

  return useMemo(
    () => (projectId === null ? localRuns : localRuns.filter((run) => run.projectId === projectId)),
    [localRuns, projectId]
  );
};

/** Showing it sooner would flash a row on every Invoke before the backend's row replaces it. */
export const LOCAL_RUN_REVEAL_DELAY_MS = 1000;

const NO_LOCAL_RUNS: readonly QueueLocalRun[] = [];

/** When a run earns its row: at once after a failure or while offline, otherwise once its enqueue outlasts the delay. */
const getRevealAt = (run: QueueLocalRun, isConnected: boolean): number =>
  run.retry !== null || !isConnected ? Number.NEGATIVE_INFINITY : run.submittedAt + LOCAL_RUN_REVEAL_DELAY_MS;

/** A restored run is old, so it shows at once; one timer at a time re-renders as each comes due. */
export const useShownLocalRuns = (): readonly QueueLocalRun[] => {
  const { isConnected } = useQueueUi();
  const runs = useScopedLocalRuns();
  const revealTimes = useMemo(
    () => runs.map((run) => getRevealAt(run, isConnected)).sort((left, right) => left - right),
    [isConnected, runs]
  );
  // How many reveal times have passed: it changes only as one comes due, so the clock is read outside render.
  const getDueCount = useCallback(() => {
    const now = Date.now();
    const next = revealTimes.findIndex((time) => time > now);

    return next === -1 ? revealTimes.length : next;
  }, [revealTimes]);
  const subscribe = useCallback(
    (notify: () => void) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const schedule = () => {
        const now = Date.now();
        const next = revealTimes.find((time) => time > now);

        if (next !== undefined) {
          // At most the delay: further off means the clock moved back, and past 2^31-1 ms setTimeout fires at once.
          timer = setTimeout(
            () => {
              notify();
              schedule();
            },
            Math.min(next - now, LOCAL_RUN_REVEAL_DELAY_MS)
          );
        }
      };

      schedule();
      return () => clearTimeout(timer);
    },
    [revealTimes]
  );
  const dueCount = useSyncExternalStore(subscribe, getDueCount, getDueCount);

  return useMemo(() => {
    if (dueCount === runs.length) {
      return runs;
    }

    if (dueCount === 0) {
      return NO_LOCAL_RUNS;
    }

    const latestDue = revealTimes[dueCount - 1]!;

    return runs.filter((run) => getRevealAt(run, isConnected) <= latestDue);
  }, [dueCount, isConnected, revealTimes, runs]);
};

/**
 * `all`: the single user's whole queue; `allUsers`: an administrator's Everyone scope; `mine`: the viewer's own work
 * across projects, whose history the server cannot count apart from other users'.
 */
export type QueueActionScope = { kind: 'all' | 'allUsers' | 'mine' } | { kind: 'project'; project: string };

export const getQueueActionScope = ({
  activeProjectId,
  activeProjectName,
  queueJobsScope,
  viewer,
}: {
  activeProjectId: string | null;
  activeProjectName: string | null;
  queueJobsScope: QueueJobsScope;
  viewer: QueueViewer;
}): QueueActionScope => {
  if (queueJobsScope === 'active-project' && activeProjectId) {
    return { kind: 'project', project: activeProjectName ?? '' };
  }

  if (viewer === 'single') {
    return { kind: 'all' };
  }

  return { kind: viewer === 'admin' && queueJobsScope === 'everyone' ? 'allUsers' : 'mine' };
};

export const useQueueActionScope = (): QueueActionScope => {
  const { activeProjectId, activeProjectName, queueJobsScope, viewer } = useQueueUi();

  return useMemo(
    () => getQueueActionScope({ activeProjectId, activeProjectName, queueJobsScope, viewer }),
    [activeProjectId, activeProjectName, queueJobsScope, viewer]
  );
};

/** Translated whole as `<key>.<scope kind>`, so no translation stitches in a fragment; `count` null omits it. */
export const translateScoped = (t: TFunction, key: string, scope: QueueActionScope, count?: number | null): string =>
  t(`${key}.${scope.kind}`, {
    ...(count === null || count === undefined ? {} : { count }),
    ...(scope.kind === 'project' ? { project: scope.project } : {}),
  });
