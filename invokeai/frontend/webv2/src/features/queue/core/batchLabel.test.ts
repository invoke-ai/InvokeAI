import { describe, expect, it } from 'vitest';

import type { QueueBatchSummary } from './lane';

import { describeQueueBatch, getMoreResultsCount } from './batchLabel';

const batch = (overrides: Partial<QueueBatchSummary> = {}): QueueBatchSummary => ({
  avgDurationSeconds: null,
  batchId: 'batch-1',
  completedAt: null,
  counts: { canceled: 0, completed: 0, failed: 0, inProgress: 0, pending: 10, total: 10, waiting: 0 },
  createdAt: '2026-01-01T00:00:00Z',
  destination: 'gallery',
  firstError: null,
  origin: null,
  pauseAfter: false,
  priority: 0,
  projectId: null,
  queueId: 'default',
  resultPreview: { refs: [], total: 0 },
  running: [],
  runs: 1,
  sampleFieldValues: [
    { fieldName: 'value', nodePath: 'positive_prompt', value: 'portrait of a sailor, studio light' },
    { fieldName: 'value', nodePath: 'seed', value: 3812044771 },
  ],
  startedAt: null,
  userDisplayName: null,
  userEmail: null,
  userId: 'user-1',
  variations: null,
  workflowName: null,
  ...overrides,
});

describe('describeQueueBatch', () => {
  it('names what varies, ignoring fixed inputs, and gives only the total when the server recorded nothing', () => {
    const varied = batch({
      variations: [
        { distinct: 5, fieldName: 'value', nodePath: 'positive_prompt' },
        { distinct: 2, fieldName: 'value', nodePath: 'seed' },
        { distinct: 1, fieldName: 'value', nodePath: 'negative_prompt' },
        { distinct: 3, fieldName: 'seed', nodePath: 'noise_3f1c' },
        { distinct: 4, fieldName: 'image', nodePath: 'image_batch' },
      ],
    });

    expect(describeQueueBatch(varied).variety).toEqual({
      axes: { otherValues: 4, prompts: 5, seeds: 3 },
      runs: 1,
      total: 10,
    });
    expect(describeQueueBatch(batch({ runs: 2 })).variety).toEqual({ axes: null, runs: 2, total: 10 });
  });

  it('titles by workflow, else prompt, and estimates what is left across running items', () => {
    const running = batch({
      avgDurationSeconds: 14,
      counts: { canceled: 0, completed: 3, failed: 1, inProgress: 2, pending: 14, total: 20, waiting: 0 },
      firstError: { errorMessage: '\nCUDA out of memory.\nTried to allocate 2.50 GiB', errorType: 'OOM', itemId: 7 },
    });

    expect(describeQueueBatch(running)).toMatchObject({
      averageSeconds: 14,
      error: { itemId: 7, line: 'CUDA out of memory.' },
      progress: { done: 4, total: 20 },
      remainingSeconds: 112,
      title: { kind: 'prompt', text: 'portrait of a sailor, studio light' },
    });
    expect(describeQueueBatch(batch({ workflowName: '  Upscale 4x ' })).title).toEqual({
      kind: 'workflow',
      text: 'Upscale 4x',
    });
    expect(describeQueueBatch(batch({ avgDurationSeconds: 14, sampleFieldValues: null }))).toMatchObject({
      remainingSeconds: 140,
      title: { kind: 'none' },
    });
  });
});

describe('getMoreResultsCount', () => {
  const image = (name: string) => ({ kind: 'image' as const, name });

  it('counts past the shown thumbnails, but never results deleted since', () => {
    // Four delivered, two deleted: the preview holds every live one, so nothing is hidden.
    expect(getMoreResultsCount({ refs: [image('a'), image('b')], total: 4 }, 2)).toBe(0);
    expect(getMoreResultsCount({ refs: [image('a'), image('b'), image('c')], total: 3 }, 2)).toBe(1);
    // Past the preview cap only the total knows how many there are.
    expect(getMoreResultsCount({ refs: Array.from({ length: 6 }, (_, i) => image(`r${i}`)), total: 40 }, 5)).toBe(35);
  });
});
