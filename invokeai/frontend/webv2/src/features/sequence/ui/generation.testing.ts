import type { SequenceGenerationPort } from './SequenceProjectContext';

/** A Video panel with no model and an idle queue; tests override what they exercise. */
export const stubGenerationPort = (overrides: Partial<SequenceGenerationPort> = {}): SequenceGenerationPort => {
  const port: SequenceGenerationPort = {
    bindPanel: () => {},
    cancel: () => {},
    claimInvoke: () => () => {},
    models: undefined,
    pending: [],
    readPending: () => port.pending,
    readVideoValues: () => port.videoValues,
    runProgress: { get: () => undefined, subscribe: () => () => {} },
    submit: () => {},
    validate: () => [],
    videoValues: null,
    ...overrides,
  };
  return port;
};
