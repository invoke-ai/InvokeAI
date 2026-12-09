import { describe, expect, it } from 'vitest';

import { getQueueActivity, getQueueChipParts, getQueueOpenCounts } from './queueActivity';

const read = (overrides: Partial<Parameters<typeof getQueueActivity>[0]>) =>
  getQueueActivity({ hasOpenWork: true, isConnected: true, isLoadingModels: false, isPaused: false, ...overrides });

const counts = {
  canceled: 0,
  completed: 4,
  failed: 0,
  inProgress: 3,
  pending: 40,
  queueId: 'default',
  total: 47,
  waiting: 0,
};

describe('getQueueActivity', () => {
  it('reads offline over paused over a loading model over running; paused shows with nothing queued', () => {
    expect(read({ isConnected: false, isLoadingModels: true, isPaused: true })).toBe('offline');
    expect(read({ isLoadingModels: true, isPaused: true })).toBe('paused');
    expect(read({ isLoadingModels: true })).toBe('loading-model');
    expect(read({})).toBe('running');
    expect(read({ hasOpenWork: false, isPaused: true })).toBe('paused');
    expect(read({ hasOpenWork: false, isConnected: false, isPaused: true })).toBe('idle');
  });
});

describe('queue chip', () => {
  it('counts the viewer’s own work, or everyone’s when the scope is everyone’s', () => {
    const shared = { ...counts, userInProgress: 2, userPending: 33 };

    expect(getQueueOpenCounts(shared, 'me')).toEqual({ queued: 33, running: 2 });
    expect(getQueueOpenCounts(shared, 'all')).toEqual({ queued: 40, running: 3 });
    expect(getQueueOpenCounts(counts, 'me')).toEqual({ queued: 40, running: 3 });
  });

  it.each([
    ['running', { queued: 33, running: 2 }, ['running 2', 'queued 33']],
    ['running', { queued: 0, running: 1 }, ['running 1']],
    ['running', { queued: 5, running: 0 }, ['queued 5']],
    ['loading-model', { queued: 2, running: 0 }, ['loading', 'queued 2']],
    ['paused', { queued: 33, running: 1 }, ['paused', 'finishing 1']],
    ['paused', { queued: 33, running: 0 }, ['paused', 'queued 33']],
    ['paused', { queued: 0, running: 0 }, ['paused']],
    ['offline', { queued: 33, running: 2 }, ['reconnecting', 'queued 33']],
    ['idle', { queued: 0, running: 0 }, ['idle']],
  ] as const)('words %s with %o as %o', (activity, open, expected) => {
    expect(
      getQueueChipParts(activity, open).map((part) => ('count' in part ? `${part.kind} ${part.count}` : part.kind))
    ).toEqual(expected);
  });
});
