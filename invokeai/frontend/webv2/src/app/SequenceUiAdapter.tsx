import type { SequenceGenerationPort, SequenceProjectPort, SequenceRenderPort } from '@features/sequence';
import type { ReactNode } from 'react';

import { getGalleryAutoAddBoardId } from '@features/gallery/contracts';
import {
  ensureGalleryBoardDestinations,
  getCachedGalleryBoard,
  getGalleryBoardDestinationIds,
} from '@features/gallery/queries';
import { useModelLoads, useModelsSelector } from '@features/models';
import { getProgressRailSegmentValue } from '@features/queue/contracts';
import { useActiveProgressItemIds, useItemProgress } from '@features/queue/react';
import { SequenceGenerationProvider, SequenceProjectProvider, SequenceRenderProvider } from '@features/sequence';
import {
  getVideoWidgetValidationReasons,
  normalizeVideoWidgetValues,
  syncVideoWidgetValuesWithModels,
  type VideoRegionBinding,
  VideoRegionBindingContext,
} from '@features/video';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import {
  createExternalStoreCore,
  createKeyedTransientStoreCore,
  type ExternalStoreCore,
  type KeyedTransientStoreCore,
} from '@platform/state/externalStoreCore';
import { claimVideoInvoke, getCachedAutoBoardId } from '@workbench/invocationPreparation';
import { findRepeatedWorkflowItem } from '@workbench/projects/projectHalves';
import { getProjectWidgetValues, getResolvedProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectId, useActiveProjectSelector, useWorkbenchInternalStore } from '@workbench/WorkbenchContext';
import { useDeferredValue, useEffect, useMemo, useState } from 'react';

type PanelBinding = { binding: VideoRegionBinding | null; projectId: string | null };

/** The active project's sequence, bound to that project so a late write never lands in the next one. */
export const SequenceUiAdapterProvider = ({ children }: { children: ReactNode }) => {
  const store = useWorkbenchInternalStore();
  const projectId = useActiveProjectId();
  const port = useMemo<SequenceProjectPort>(
    () => ({
      // The rule that keeps such a project whole when it saves (`toProjectCreation`).
      canSave: () => {
        const project = store.queries.getProject(projectId);
        return !project || findRepeatedWorkflowItem(project.workflows.entries) === null;
      },
      read: () => store.queries.getProject(projectId)?.sequence,
      subscribe: store.subscribe,
      write: (sequence) => store.commands.sequence.set(projectId, sequence),
    }),
    [projectId, store]
  );
  const renderPort = useMemo<SequenceRenderPort>(
    () => ({
      // The board a run queued now would go to, Auto resolved; `none` is Uncategorized.
      renderBoard: () => {
        const project = store.queries.getProject(projectId);
        const boardId = project
          ? getCachedAutoBoardId({ activeProject: project, scopedDefaults: store.getSnapshot().scopedDefaults })
          : null;
        const id = boardId === null || boardId === 'none' ? null : boardId;
        return { id, name: id === null ? null : (getCachedGalleryBoard(id)?.name ?? null) };
      },
      // As every gallery run: the board is decided at submit from the listing of boards the account may add to, the
      // panel read before anything is awaited; one no longer allowed falls back to the project board or Uncategorized.
      submitRender: ({ buildGraph, ...request }) => {
        const project = store.queries.getProject(projectId);
        if (!project) {
          return;
        }
        const owner = captureAccountScope();
        const galleryValues = getResolvedProjectWidgetValues(project, 'gallery', store.getSnapshot().scopedDefaults);
        void (async () => {
          await ensureGalleryBoardDestinations();
          if (!isAccountScopeCurrent(owner)) {
            return;
          }
          const destinations = getGalleryBoardDestinationIds();
          const boardId = getGalleryAutoAddBoardId(galleryValues, (id) => destinations.includes(id));
          const galleryBoardId = boardId === null || boardId === 'none' ? null : boardId;
          store.commands.generation.submitPrebuiltGraph({
            ...request,
            backendSupportsCancellation: true,
            galleryBoardId,
            graph: buildGraph(galleryBoardId),
            projectId,
          });
        })();
      },
    }),
    [projectId, store]
  );

  const [runProgress] = useState(() => createKeyedTransientStoreCore<string, RunProgress>(sameRunProgress));
  const [bindings] = useState(() => createExternalStoreCore<PanelBinding>({ binding: null, projectId: null }));
  const generationPort = useSequenceGenerationPort(projectId, runProgress, bindings);

  return (
    <SequenceProjectProvider value={port}>
      <SequenceRenderProvider value={renderPort}>
        <SequenceGenerationProvider value={generationPort}>
          <VideoRegionBindingContext value={bindings}>
            {generationPort.pending.map((run) => (
              <RunProgressFeed key={run.queueItemId} queueItemId={run.queueItemId} sink={runProgress} />
            ))}
            {children}
          </VideoRegionBindingContext>
        </SequenceGenerationProvider>
      </SequenceRenderProvider>
    </SequenceProjectProvider>
  );
};

const samePending = (left: SequenceGenerationPort['pending'], right: SequenceGenerationPort['pending']) =>
  left.length === right.length &&
  left.every(
    (item, index) => item.queueItemId === right[index]!.queueItemId && item.segmentId === right[index]!.segmentId
  );

type RunProgress = NonNullable<ReturnType<SequenceGenerationPort['runProgress']['get']>>;

const sameRunProgress = (left: RunProgress | undefined, right: RunProgress | undefined) =>
  left === right ||
  (!!left &&
    !!right &&
    left.waiting === right.waiting &&
    left.fraction === right.fraction &&
    left.message === right.message &&
    left.image === right.image);

/**
 * Publishes one region run's progress to the timeline. The selector returns a string, so the workbench store's other
 * changes re-render nothing; the active-id list changes only as items start and finish; `useItemProgress` follows the
 * one backend item running. The timeline reads each run by key, so a step re-renders only the parts showing that run.
 */
const RunProgressFeed = ({
  queueItemId,
  sink,
}: {
  queueItemId: string;
  sink: KeyedTransientStoreCore<string, RunProgress>;
}) => {
  const run = useActiveProjectSelector((project) => {
    const item = project.queue.items.find((other) => other.id === queueItemId);
    const done = item?.completedBackendItemIds ?? [];
    return item && (item.status === 'pending' || item.status === 'running')
      ? `${item.status}:${(item.backendItemIds ?? []).filter((id) => !done.includes(id)).join(',')}`
      : null;
  });
  const active = useActiveProgressItemIds();
  const [status, ids = ''] = run?.split(':') ?? [];
  // Of the unfinished ones, the last active in batch order: an item's last progress outlives it in the store.
  const itemId = ids
    .split(',')
    .filter(Boolean)
    .map(Number)
    .filter((id) => active.includes(id))
    .at(-1);
  const progress = useItemProgress(itemId);
  const waiting = status !== 'running';
  const message = waiting ? null : progress?.message || null;
  const isLoadingModels = useModelLoads().length > 0;
  const fraction = waiting ? null : getProgressRailSegmentValue({ isLoadingModels, percentage: progress?.percentage });
  const image = waiting ? null : (progress?.image ?? null);
  useEffect(() => {
    if (run === null) {
      sink.delete(queueItemId);
    } else {
      sink.set(queueItemId, { fraction, image, message, waiting });
    }
  }, [fraction, image, message, queueItemId, run, sink, waiting]);
  useEffect(() => () => sink.delete(queueItemId), [queueItemId, sink]);
  return null;
};

/** Region runs read the Video panel's values and queue through the same reducer path as its Invoke. */
const useSequenceGenerationPort = (
  projectId: string,
  runProgress: SequenceGenerationPort['runProgress'],
  bindings: ExternalStoreCore<PanelBinding>
): SequenceGenerationPort => {
  const store = useWorkbenchInternalStore();
  // Deferred: each keystroke in the Video panel re-renders every region's Generate, which typing need not wait for.
  const rawVideoValues = useDeferredValue(
    useActiveProjectSelector((project) => getProjectWidgetValues(project, 'video'), Object.is)
  );
  const models = useModelsSelector(
    (snapshot) => (snapshot.status === 'loaded' ? snapshot.models : undefined),
    Object.is
  );
  const pending = useActiveProjectSelector(
    (project) =>
      project.queue.items.flatMap((item) =>
        item.snapshot.sequenceTarget && (item.status === 'pending' || item.status === 'running')
          ? [{ queueItemId: item.id, segmentId: item.snapshot.sequenceTarget.segmentId }]
          : []
      ),
    samePending
  );

  return useMemo<SequenceGenerationPort>(() => {
    const toPortValues = (raw: unknown) => {
      const values = normalizeVideoWidgetValues(raw);
      const synced = values && models ? syncVideoWidgetValuesWithModels(values, models) : values;
      return synced?.model ? synced : null;
    };
    return {
      // A timeline closing after another project's opened leaves that one's binding alone.
      bindPanel: (binding) => {
        if (binding || bindings.getSnapshot().projectId === projectId) {
          bindings.setSnapshot({ binding, projectId });
        }
      },
      cancel: (queueItemIds, quiet) =>
        queueItemIds.forEach((queueItemId) =>
          store.commands.queue.cancel(projectId, queueItemId, quiet ? null : undefined)
        ),
      claimInvoke: claimVideoInvoke,
      models,
      pending,
      readVideoValues: () => {
        const project = store.queries.getProject(projectId);
        return project ? toPortValues(getProjectWidgetValues(project, 'video')) : null;
      },
      submit: (segments, prepend) =>
        store.commands.generation.submitSequenceSegments({
          backendSupportsCancellation: true,
          ...(prepend ? { prepend } : {}),
          projectId,
          segments,
        }),
      runProgress,
      validate: (candidate) => getVideoWidgetValidationReasons(candidate, models),
      videoValues: toPortValues(rawVideoValues),
    };
  }, [bindings, models, pending, projectId, rawVideoValues, runProgress, store]);
};
