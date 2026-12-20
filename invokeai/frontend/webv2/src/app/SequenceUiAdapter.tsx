import type { SequenceProjectPort } from '@features/sequence';
import type { ReactNode } from 'react';

import { SequenceProjectProvider } from '@features/sequence';
import { findWorkflowKeepingProjectWhole } from '@workbench/projects/projectHalves';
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

  return <SequenceProjectProvider value={port}>{children}</SequenceProjectProvider>;
};
