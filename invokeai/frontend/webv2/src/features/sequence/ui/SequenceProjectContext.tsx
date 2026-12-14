import type { SequenceProjectPort } from '@features/sequence/core/projectSync';

import { createContext, use } from 'react';

const SequenceProjectContext = createContext<SequenceProjectPort | null>(null);

/** App supplies the active project's port; a new port (another project) remounts the timeline on it. */
export const SequenceProjectProvider = SequenceProjectContext.Provider;

export const useSequenceProject = (): SequenceProjectPort => {
  const port = use(SequenceProjectContext);
  if (!port) {
    throw new Error('The timeline needs an App-composed SequenceProjectProvider.');
  }
  return port;
};
