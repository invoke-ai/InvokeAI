import type { SequenceGenerationPort, SequenceProjectPort, SequenceRenderPort } from '@features/sequence';
import type { Project } from '@workbench/projectContracts';
import type { WorkbenchInternalStore } from '@workbench/workbenchStore';
import type { ReactNode } from 'react';

import { getGalleryAutoAddBoardId } from '@features/gallery/contracts';
import {
  ensureGalleryBoardDestinations,
  getCachedGalleryBoard,
  getGalleryBoardDestinationIds,
} from '@features/gallery/queries';
import { getModelLoads, subscribeModelLoads, useModelsSelector } from '@features/models';
import { getProgressRailSegmentValue } from '@features/queue/contracts';
import { getItemProgress, subscribeItemProgress } from '@features/queue/react';
import { SequenceGenerationProvider, SequenceProjectProvider, SequenceRenderProvider } from '@features/sequence';
import {
  getVideoWidgetValidationReasons,
  normalizeVideoWidgetValues,
  syncVideoWidgetValuesWithModels,
  type VideoRegionBinding,
  VideoRegionBindingContext,
} from '@features/video';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { createExternalStoreCore, type ExternalStoreCore } from '@platform/state/externalStoreCore';
import { claimVideoInvoke, getCachedAutoBoardId } from '@workbench/invocationPreparation';
import { findWorkflowKeepingProjectWhole } from '@workbench/projects/projectHalves';
import { getProjectWidgetValues, getResolvedProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectId, useActiveProjectSelector, useWorkbenchInternalStore } from '@workbench/WorkbenchContext';
import { useDeferredValue, useMemo, useState } from 'react';

// The walk covers every workflow item and the port asks on each store notification: walk each collection once.
const blockingWorkflows = new WeakMap<object, string | null>();

type PanelBinding = { binding: VideoRegionBinding | null; projectId: string | null };

/** The active project's sequence, bound to that project so a late write never lands in the next one. */
export const SequenceUiAdapterProvider = ({ children }: { children: ReactNode }) => {
  const store = useWorkbenchInternalStore();
  const projectId = useActiveProjectId();
  const port = useMemo<SequenceProjectPort>(
    () => ({
      // The rule that keeps such a project whole when it saves (`toProjectCreation`).
      blockingWorkflow: () => {
        const entries = store.queries.getProject(projectId)?.workflows.entries;
        if (!entries) {
          return null;
        }
        if (!blockingWorkflows.has(entries)) {
          blockingWorkflows.set(entries, findWorkflowKeepingProjectWhole(entries));
        }
        return blockingWorkflows.get(entries) ?? null;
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

  const [bindings] = useState(() => createExternalStoreCore<PanelBinding>({ binding: null, projectId: null }));
  const generationPort = useSequenceGenerationPort(projectId, bindings);

  return (
    <SequenceProjectProvider value={port}>
      <SequenceRenderProvider value={renderPort}>
        <SequenceGenerationProvider value={generationPort}>
          <VideoRegionBindingContext value={bindings}>{children}</VideoRegionBindingContext>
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

const pendingRuns = (project: Project): SequenceGenerationPort['pending'] =>
  project.queue.items.flatMap((item) =>
    item.snapshot.sequenceTarget && (item.status === 'pending' || item.status === 'running')
      ? [{ queueItemId: item.id, segmentId: item.snapshot.sequenceTarget.segmentId }]
      : []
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

const WAITING: RunProgress = { fraction: null, image: null, message: null, waiting: true };

/**
 * Each region run's progress, derived on read from the project's queue and the backend items' progress, so nothing is
 * mirrored. A read returns the previous value while it is equal, as `useSyncExternalStore` needs.
 */
const createRunProgress = (store: WorkbenchInternalStore, projectId: string): SequenceGenerationPort['runProgress'] => {
  const previous = new Map<string, RunProgress>();
  const derive = (queueItemId: string): RunProgress | undefined => {
    const item = store.queries.getProject(projectId)?.queue.items.find((other) => other.id === queueItemId);
    if (item?.status === 'pending') {
      return WAITING;
    }
    if (item?.status !== 'running') {
      return undefined;
    }
    // Of the unfinished ones, the last with progress in batch order: an item's last progress outlives it in the store.
    const progress = (item.backendItemIds ?? [])
      .filter((id) => !item.completedBackendItemIds?.includes(id))
      .map((id) => getItemProgress(id))
      .filter((other) => other !== null)
      .at(-1);
    return {
      fraction: getProgressRailSegmentValue({
        isLoadingModels: getModelLoads().length > 0,
        percentage: progress?.percentage,
      }),
      image: progress?.image ?? null,
      message: progress?.message || null,
      waiting: false,
    };
  };
  return {
    get: (queueItemId) => {
      const next = derive(queueItemId);
      const last = previous.get(queueItemId);
      if (next === undefined) {
        previous.delete(queueItemId);
      } else if (!sameRunProgress(last, next)) {
        previous.set(queueItemId, next);
        return next;
      }
      return next && last;
    },
    subscribe: (listener) => {
      const offs = [store.subscribe(listener), subscribeItemProgress(listener), subscribeModelLoads(listener)];
      return () => offs.forEach((off) => off());
    },
  };
};

/** Region runs read the Video panel's values and queue through the same reducer path as its Invoke. */
const useSequenceGenerationPort = (
  projectId: string,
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
  const pending = useActiveProjectSelector(pendingRuns, samePending);

  // Kept apart from the Video panel values: the provider hands runs on alone, which its edits must not replace.
  const runs = useMemo<Pick<SequenceGenerationPort, 'cancel' | 'readPending' | 'runProgress'>>(
    () => ({
      cancel: (queueItemIds, quiet) =>
        queueItemIds.forEach((queueItemId) =>
          store.commands.queue.cancel(projectId, queueItemId, quiet ? null : undefined)
        ),
      // Once another project is active, this one's timeline is gone and an edit made on it is never saved.
      readPending: () => {
        const project = store.getSnapshot().activeProject;
        return project.id === projectId ? pendingRuns(project) : [];
      },
      runProgress: createRunProgress(store, projectId),
    }),
    [projectId, store]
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
      ...runs,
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
      validate: (candidate) => getVideoWidgetValidationReasons(candidate, models),
      videoValues: toPortValues(rawVideoValues),
    };
  }, [bindings, models, pending, projectId, rawVideoValues, runs, store]);
};
