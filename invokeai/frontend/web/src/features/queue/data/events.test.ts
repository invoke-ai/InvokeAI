import { describe, expect, it } from 'vitest';

import { buildQueueItemOrigin, buildUtilityQueueItemOrigin, isClientQueueItemOrigin } from './events';

describe('isClientQueueItemOrigin', () => {
  it('recognizes every origin this client builds and no other client', () => {
    // Gallery skips these completions; an unrecognized form would double-refresh, a false match would miss one.
    expect(isClientQueueItemOrigin(buildQueueItemOrigin('local-1'))).toBe(true);
    expect(isClientQueueItemOrigin(buildQueueItemOrigin('local-1', 'project-1'))).toBe(true);
    expect(isClientQueueItemOrigin(buildUtilityQueueItemOrigin('filter-1'))).toBe(true);

    expect(isClientQueueItemOrigin('canvas')).toBe(false);
    expect(isClientQueueItemOrigin('chatbot:webv2:1')).toBe(false);
    expect(isClientQueueItemOrigin(null)).toBe(false);
  });
});
