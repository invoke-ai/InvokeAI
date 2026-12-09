import { describe, expect, it } from 'vitest';

import type { QueueBatchSummary } from './lane';

import { bandOfPriority, getDemotedBand, getPromotedBand, getQueueBatchIdentity, resolveStickyNow } from './lane';

describe('queue bands', () => {
  it('reads the band from priority and steps one band per promote or demote', () => {
    expect([3, 1, 0, -1, -7].map(bandOfPriority)).toEqual(['first', 'first', 'normal', 'last', 'last']);
    expect([getPromotedBand('last'), getPromotedBand('normal'), getPromotedBand('first')]).toEqual([
      'normal',
      'first',
      null,
    ]);
    expect([getDemotedBand('first'), getDemotedBand('normal'), getDemotedBand('last')]).toEqual([
      'normal',
      'last',
      null,
    ]);
  });
});

describe('sticky Now', () => {
  const batch = (batchId: string, pending = 0) =>
    ({ batchId, counts: { pending }, userId: 'ada' }) as unknown as QueueBatchSummary;
  const ids = (sticky: { batches: readonly QueueBatchSummary[] }) => sticky.batches.map(({ batchId }) => batchId);
  const castle = batch('castle');
  const train = batch('train');

  it('keeps a batch between two of its items for the grace, showing its Up next summary, then lets it go', () => {
    const shown = resolveStickyNow(null, { history: new Set(), next: [], now: [castle, train] }, 1_000);
    const queuedCastle = batch('castle', 3);
    const handOff = resolveStickyNow(shown, { history: new Set(), next: [queuedCastle], now: [train] }, 2_000);

    expect(handOff).toMatchObject({ batches: [queuedCastle, train], expiresAt: 3_500 });
    expect(ids(resolveStickyNow(handOff, { history: new Set(), next: [queuedCastle], now: [train] }, 3_000))).toEqual([
      'castle',
      'train',
    ]);
    expect(resolveStickyNow(handOff, { history: new Set(), next: [queuedCastle], now: [train] }, 3_500)).toMatchObject({
      batches: [train],
      expiresAt: null,
    });
  });

  it('holds a batch whose Now read lands before Up next has it, and drops it once History has it', () => {
    const shown = resolveStickyNow(null, { history: new Set(), next: [], now: [castle] }, 0);
    const nowLanded = resolveStickyNow(shown, { history: new Set(), next: [], now: [] }, 10);

    expect(nowLanded.batches).toEqual([castle]);
    expect(ids(resolveStickyNow(nowLanded, { history: new Set(), next: [batch('castle', 2)], now: [] }, 20))).toEqual([
      'castle',
    ]);
    expect(
      resolveStickyNow(nowLanded, { history: new Set([getQueueBatchIdentity(castle)]), next: [], now: [] }, 20)
    ).toMatchObject({
      batches: [],
      expiresAt: null,
    });
  });
});
