import type { SequenceGenerationPort } from './SequenceProjectContext';

/** A Video panel with no model and an idle queue; tests override what they exercise. */
export const stubGenerationPort = (overrides: Partial<SequenceGenerationPort> = {}): SequenceGenerationPort => ({
  cancel: () => {},
  pending: [],
  runProgress: { get: () => undefined, subscribeKey: () => () => {} },
  submit: () => {},
  validate: () => [],
  videoValues: null,
  ...overrides,
});
