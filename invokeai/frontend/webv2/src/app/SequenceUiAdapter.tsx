import type { SequenceGenerationPort, SequenceProjectPort, SequenceRenderPort } from '@features/sequence';
import type { ReactNode } from 'react';

import { getGalleryAutoAddBoardId } from '@features/gallery/contracts';
import {
  ensureGalleryBoardDestinations,
  getCachedGalleryBoard,
  getGalleryBoardDestinationIds,
} from '@features/gallery/queries';
import { useModelsSelector } from '@features/models';
import { SequenceGenerationProvider, SequenceProjectProvider, SequenceRenderProvider } from '@features/sequence';
import {
  getVideoWidgetValidationReasons,
  normalizeVideoWidgetValues,
  syncVideoWidgetValuesWithModels,
} from '@features/video';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { getCachedAutoBoardId } from '@workbench/invocationPreparation';
import { findRepeatedWorkflowItem } from '@workbench/projects/projectHalves';
import { getProjectWidgetValues, getResolvedProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectId, useActiveProjectSelector, useWorkbenchInternalStore } from '@workbench/WorkbenchContext';
import { useDeferredValue, useMemo } from 'react';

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

  const generationPort = useSequenceGenerationPort(projectId);

  return (
    <SequenceProjectProvider value={port}>
      <SequenceRenderProvider value={renderPort}>
        <SequenceGenerationProvider value={generationPort}>{children}</SequenceGenerationProvider>
      </SequenceRenderProvider>
    </SequenceProjectProvider>
  );
};

const samePending = (left: SequenceGenerationPort['pending'], right: SequenceGenerationPort['pending']) =>
  left.length === right.length &&
  left.every(
    (item, index) => item.queueItemId === right[index]!.queueItemId && item.segmentId === right[index]!.segmentId
  );

/** Region runs read the Video panel's values and queue through the same reducer path as its Invoke. */
const useSequenceGenerationPort = (projectId: string): SequenceGenerationPort => {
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
    const values = normalizeVideoWidgetValues(rawVideoValues);
    const videoValues = values && models ? syncVideoWidgetValuesWithModels(values, models) : values;
    return {
      cancel: (queueItemIds, quiet) =>
        queueItemIds.forEach((queueItemId) =>
          store.commands.queue.cancel(projectId, queueItemId, quiet ? null : undefined)
        ),
      pending,
      submit: (segments) =>
        store.commands.generation.submitSequenceSegments({ backendSupportsCancellation: true, projectId, segments }),
      validate: (candidate) => getVideoWidgetValidationReasons(candidate, models),
      videoValues: videoValues?.model ? videoValues : null,
    };
  }, [models, pending, projectId, rawVideoValues, store]);
};
