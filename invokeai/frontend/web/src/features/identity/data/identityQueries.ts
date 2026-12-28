import { queryOptions } from '@tanstack/react-query';

import { listOwnIdentities, listUserIdentities } from './api';

/** Every identity list shares this prefix, so one invalidation refreshes them all. */
export const IDENTITIES_QUERY_KEY = ['identity', 'identities'] as const;

export const ownIdentitiesQuery = (userId: string) =>
  queryOptions({
    queryFn: ({ signal }) => listOwnIdentities(signal),
    queryKey: [...IDENTITIES_QUERY_KEY, 'self', userId],
  });

export const userIdentitiesQuery = (userId: string) =>
  queryOptions({
    queryFn: ({ signal }) => listUserIdentities(userId, signal),
    queryKey: [...IDENTITIES_QUERY_KEY, 'managed', userId],
  });
