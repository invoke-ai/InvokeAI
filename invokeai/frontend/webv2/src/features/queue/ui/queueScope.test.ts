import type { QueueJobsScope } from '@features/queue/core/lane';

import { describe, expect, it } from 'vitest';

import { getQueueQueryScope } from './queueScope';

describe('getQueueQueryScope', () => {
  it('scopes to the active project or the owner, and reads everyone as mine for members', () => {
    const scope = (queueJobsScope: QueueJobsScope, canViewEveryone: boolean) =>
      getQueueQueryScope({ canViewEveryone, projectId: 'project-1', queueJobsScope });

    expect(scope('active-project', true)).toEqual({ originPrefix: 'webv2:p:project-1:q:', owner: 'me' });
    expect(scope('mine', true)).toEqual({ owner: 'me' });
    expect(scope('everyone', true)).toEqual({ owner: 'all' });
    expect(scope('everyone', false)).toEqual({ owner: 'me' });
  });
});
