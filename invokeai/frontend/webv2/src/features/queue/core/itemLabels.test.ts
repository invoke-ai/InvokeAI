import { describe, expect, it } from 'vitest';

import type { QueueItem } from './historyTypes';

import { getQueueItemSnapshotLabel, shortenQueueLabel } from './itemLabels';

const snapshotItem = (backendSubmission: object, positivePrompt?: string): QueueItem =>
  ({ snapshot: { backendSubmission, presentation: { positivePrompt } } }) as unknown as QueueItem;

describe('queue item labels', () => {
  it('names a submitted run by its workflow, else by its prompt', () => {
    expect(getQueueItemSnapshotLabel(snapshotItem({ kind: 'workflow', workflow: { name: 'Tiled upscale' } }))).toBe(
      'Tiled upscale'
    );
    expect(getQueueItemSnapshotLabel(snapshotItem({ kind: 'generate' }, 'A castle at dusk'))).toBe('A castle at dusk');
    expect(getQueueItemSnapshotLabel(snapshotItem({ kind: 'workflow' }))).toBe('');
  });

  it('cuts long labels at a word with an ellipsis', () => {
    const label = shortenQueueLabel('a very long prompt about a lighthouse standing in a storm at night', 30);

    expect(label).toBe('a very long prompt about a…');
    expect(label.length).toBeLessThanOrEqual(30);
  });
});
