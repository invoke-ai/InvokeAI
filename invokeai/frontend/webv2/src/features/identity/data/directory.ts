import type { components } from '@api/schema';
import type { QueryClient } from '@tanstack/react-query';

import { type AccountScope, assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { apiFetchJson, sleep } from '@platform/transport/http';
import { queryOptions } from '@tanstack/react-query';

type UserRefDTO = components['schemas']['UserRef'];
type UserDirectoryResultDTO = components['schemas']['UserDirectoryResult'];

/** Another account as the caller may see it: `email` only where the server shows it to them. */
export interface UserRef {
  userId: string;
  displayName: string;
  email: string | null;
  isActive: boolean;
}

export interface UserDirectoryResult {
  /** The server finds an account only by its complete email, never by part of a name. */
  exactEmailOnly: boolean;
  users: UserRef[];
}

/** The server's `DIRECTORY_MIN_SEARCH_LENGTH`: shorter text finds no one. */
export const DIRECTORY_MIN_SEARCH_LENGTH = 2;
const DIRECTORY_LIMIT = 10;
const DIRECTORY_DEBOUNCE_MS = 250;

const toUserRef = (dto: UserRefDTO): UserRef => ({
  displayName: dto.display_name,
  email: dto.email ?? null,
  isActive: dto.is_active,
  userId: dto.user_id,
});

/** Never the caller, a deactivated account, or the internal `system` account; nobody in single-user mode. */
const searchUserDirectory = async (
  query: string,
  { limit = DIRECTORY_LIMIT, signal }: { limit?: number; signal?: AbortSignal } = {}
): Promise<UserDirectoryResult> => {
  const params = new URLSearchParams({ limit: String(limit), q: query });
  const body = await apiFetchJson<UserDirectoryResultDTO>(`/api/v1/auth/directory?${params.toString()}`, { signal });

  return { exactEmailOnly: body.exact_email_only, users: body.users.map(toUserRef) };
};

const getAccountKey = (owner: AccountScope) => ({ accountId: owner.accountId, epoch: owner.epoch });

const directoryKeys = {
  searchesForAccount: (owner: AccountScope) => ['identity', 'directory', getAccountKey(owner)] as const,
  setting: (owner: AccountScope) => ['identity', 'directory-setting', getAccountKey(owner)] as const,
};

/**
 * Text is keyed as typed, so a result always answers the text it was asked for. A non-empty search waits briefly first:
 * the next keystroke changes the key, and Query cancels the unobserved read before it is sent. The empty search costs
 * nothing on the server and says which mode it runs in.
 */
export const userDirectoryQueryOptions = (query: string, owner: AccountScope = captureAccountScope()) =>
  queryOptions({
    queryFn: async ({ signal }) => {
      const requestSignal = AbortSignal.any([signal, owner.signal]);

      if (query !== '') {
        await sleep(DIRECTORY_DEBOUNCE_MS, requestSignal);
      }
      const result = await searchUserDirectory(query, { signal: requestSignal });

      assertAccountScopeCurrent(owner);

      return result;
    },
    queryKey: [...directoryKeys.searchesForAccount(owner), query] as const,
    retry: false,
    staleTime: 30_000,
  });

/** `GET/PATCH /app/runtime_config` nest the settings under `config`; only this field is read here. */
interface RuntimeConfigDTO {
  config?: { user_directory_search?: unknown } | null;
}

/** The server's default is on: only an explicit false turns it off. */
const readUserDirectorySearch = (dto: RuntimeConfigDTO | null): boolean => dto?.config?.user_directory_search !== false;

export const userDirectorySearchSettingOptions = (owner: AccountScope = captureAccountScope()) =>
  queryOptions({
    queryFn: async ({ signal }) => {
      const dto = await apiFetchJson<RuntimeConfigDTO>('/api/v1/app/runtime_config', {
        signal: AbortSignal.any([signal, owner.signal]),
      });

      assertAccountScopeCurrent(owner);

      return readUserDirectorySearch(dto);
    },
    queryKey: directoryKeys.setting(owner),
    staleTime: 30_000,
  });

/** Admin-only. Earlier searches answered under the other mode, so they are dropped. */
export const updateUserDirectorySearch = async (
  client: QueryClient,
  enabled: boolean,
  owner: AccountScope = captureAccountScope()
): Promise<void> => {
  const dto = await apiFetchJson<RuntimeConfigDTO>('/api/v1/app/runtime_config', {
    body: JSON.stringify({ user_directory_search: enabled }),
    method: 'PATCH',
    signal: owner.signal,
  });

  assertAccountScopeCurrent(owner);
  client.setQueryData(directoryKeys.setting(owner), readUserDirectorySearch(dto));
  client.removeQueries({ queryKey: directoryKeys.searchesForAccount(owner) });
};
