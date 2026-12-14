import type { SequenceProjectPort } from '@features/sequence';
import type { ReactNode } from 'react';

import { SequenceProjectProvider } from '@features/sequence';
import { findRepeatedWorkflowItem } from '@workbench/projects/projectHalves';
import { useActiveProjectId, useWorkbenchInternalStore } from '@workbench/WorkbenchContext';
import { useMemo } from 'react';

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

  return <SequenceProjectProvider value={port}>{children}</SequenceProjectProvider>;
};
