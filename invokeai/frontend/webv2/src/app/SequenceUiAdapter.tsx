import type { SequenceProjectPort, SequenceRenderPort } from '@features/sequence';
import type { ReactNode } from 'react';

import { getGalleryAutoAddBoardId } from '@features/gallery/contracts';
import {
  ensureGalleryBoardDestinations,
  getCachedGalleryBoard,
  getGalleryBoardDestinationIds,
} from '@features/gallery/queries';
import { SequenceProjectProvider, SequenceRenderProvider } from '@features/sequence';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { getCachedAutoBoardId } from '@workbench/invocationPreparation';
import { findWorkflowKeepingProjectWhole } from '@workbench/projects/projectHalves';
import { getResolvedProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectId, useWorkbenchInternalStore } from '@workbench/WorkbenchContext';
import { useMemo } from 'react';

// The walk covers every workflow item and the port asks on each store notification: walk each collection once.
const blockingWorkflows = new WeakMap<object, string | null>();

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

  return (
    <SequenceProjectProvider value={port}>
      <SequenceRenderProvider value={renderPort}>{children}</SequenceRenderProvider>
    </SequenceProjectProvider>
  );
};
