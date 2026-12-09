import type { QueueBatchSummary } from '@features/queue/core/lane';

import { getQueueBatchIdentity } from '@features/queue/core/lane';
import { describe, expect, it } from 'vitest';

import { buildLaneRows, type LaneRowsInput, type LaneSectionData } from './laneRows';

const batch = (batchId: string, userId: string, priority = 0): QueueBatchSummary =>
  ({
    batchId,
    priority,
    userDisplayName: userId === 'me' ? 'Me' : 'Ada',
    userEmail: null,
    userId,
  }) as QueueBatchSummary;

const loaded = (batches: QueueBatchSummary[], hasNextPage = false): LaneSectionData => ({
  batches,
  hasNextPage,
  pageCount: 1,
  status: 'success',
});

const input = (overrides: Partial<LaneRowsInput>): LaneRowsInput => ({
  collapsed: [],
  groupByOwner: false,
  hasLocalRuns: false,
  history: loaded([]),
  next: loaded([]),
  now: loaded([]),
  nowIds: [],
  othersCount: 0,
  viewerUserId: 'me',
  ...overrides,
});

const keys = (overrides: Partial<LaneRowsInput>) => buildLaneRows(input(overrides)).map((row) => row.key);

describe('buildLaneRows', () => {
  it('keeps a held batch out of Up next, ranks First, labels Last, and pages per section', () => {
    expect(
      keys({
        next: loaded([batch('held', 'me'), batch('a', 'me', 1), batch('b', 'me'), batch('c', 'me', -1)], true),
        now: loaded([]),
        nowIds: [getQueueBatchIdentity(batch('held', 'me'))],
        othersCount: 3,
      })
    ).toEqual([
      'header:now',
      'batch:held',
      'header:next',
      'band:me:first',
      'batch:a',
      'batch:b',
      'band:me:last',
      'batch:c',
      'others',
      'more:next:1',
      'header:history',
      'state:history',
    ]);
    const rows = buildLaneRows(input({ next: loaded([batch('a', 'me', 1), batch('b', 'me', 1)]) }));
    expect(rows.flatMap((row) => (row.kind === 'batch' ? [row.firstRank] : []))).toEqual([1, 2]);
  });

  it('groups Everyone by owner, stops a collapsed section at its header, and lists local runs while Up next loads', () => {
    expect(
      keys({
        collapsed: ['history'],
        groupByOwner: true,
        history: loaded([batch('old', 'me')]),
        next: loaded([batch('mine', 'me'), batch('theirs', 'ada')]),
      })
    ).toEqual([
      'header:now',
      'state:now',
      'header:next',
      'owner:me',
      'batch:me:mine',
      'owner:ada',
      'batch:ada:theirs',
      'header:history',
    ]);
    expect(keys({ hasLocalRuns: true, next: { ...loaded([]), status: 'pending' } }).slice(2, 5)).toEqual([
      'header:next',
      'local-runs',
      'state:next',
    ]);
  });

  it('shows a batch caught between two sections once, in the earlier section', () => {
    const finishing = batch('x', 'me');
    const retried = batch('y', 'me');

    expect(
      keys({
        history: loaded([finishing, retried]),
        next: loaded([retried]),
        now: loaded([finishing]),
        nowIds: [getQueueBatchIdentity(finishing)],
      })
    ).toEqual(['header:now', 'batch:x', 'header:next', 'batch:y', 'header:history', 'state:history']);
    // A collapsed section's paused read does not hide a batch that has moved on.
    expect(keys({ collapsed: ['next'], history: loaded([retried]), next: loaded([retried]) })).toContain('batch:y');
    // Everyone's view tells owners apart, so one legacy id per owner stays, in Now as elsewhere.
    const shared = [batch('z', 'me'), batch('z', 'ada')];
    expect(
      keys({ groupByOwner: true, now: loaded(shared), nowIds: shared.map(getQueueBatchIdentity) }).filter((key) =>
        key.startsWith('batch:')
      )
    ).toEqual(['batch:me:z', 'batch:ada:z']);
  });
});
