import type { components } from '@api/schema';
import type { AccountScope } from '@platform/state/accountLifecycle';

import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { apiFetch, apiFetchJson } from '@platform/transport/http';
import { queryOptions } from '@tanstack/react-query';

import { listUsers } from './api';

export type WorkerTokenDTO = components['schemas']['WorkerTokenDTO'];
type WorkerTokenCreateRequest = components['schemas']['WorkerTokenCreateRequest'];
/** `token` is the only copy of the secret: never put this in a query cache or store. */
type WorkerTokenCreated = components['schemas']['WorkerTokenCreated'];

const WORKER_TOKENS_BASE = '/api/v1/worker_tokens';

/** Keys carry the account lifetime so one account's answers are never shown to the next. */
export const workerTokenKeys = {
  forAccount: ({ accountId, epoch }: AccountScope) => ['worker-tokens', { accountId, epoch }] as const,
  accounts: (owner: AccountScope) => [...workerTokenKeys.forAccount(owner), 'accounts'] as const,
  enabled: (owner: AccountScope) => [...workerTokenKeys.forAccount(owner), 'enabled'] as const,
  tokens: (owner: AccountScope) => [...workerTokenKeys.forAccount(owner), 'tokens'] as const,
};

const fenced = async <T>(
  owner: AccountScope,
  signal: AbortSignal,
  request: (signal: AbortSignal) => Promise<T>
): Promise<T> => {
  const result = await request(AbortSignal.any([signal, owner.signal]));
  assertAccountScopeCurrent(owner);
  return result;
};

/** The server switch `remote_workers_enabled`; admin-only, and it changes only with a restart. */
export const workerTokensEnabledQueryOptions = (owner = captureAccountScope()) =>
  queryOptions({
    queryFn: ({ signal }) =>
      fenced(owner, signal, async (fencedSignal) => {
        const response = await apiFetchJson<components['schemas']['InvokeAIAppConfigWithSetFields']>(
          '/api/v1/app/runtime_config',
          { signal: fencedSignal }
        );
        return response.config.remote_workers_enabled === true;
      }),
    queryKey: workerTokenKeys.enabled(owner),
  });

export const workerTokensQueryOptions = (owner = captureAccountScope()) =>
  queryOptions({
    queryFn: ({ signal }) =>
      fenced(owner, signal, (fencedSignal) =>
        apiFetchJson<WorkerTokenDTO[]>(`${WORKER_TOKENS_BASE}/`, { signal: fencedSignal })
      ),
    queryKey: workerTokenKeys.tokens(owner),
  });

export const workerTokenAccountsQueryOptions = (owner = captureAccountScope()) =>
  queryOptions({
    queryFn: ({ signal }) => fenced(owner, signal, () => listUsers()),
    queryKey: workerTokenKeys.accounts(owner),
  });

export const createWorkerToken = async (request: WorkerTokenCreateRequest): Promise<WorkerTokenCreated> => {
  const owner = captureAccountScope();
  const created = await apiFetchJson<WorkerTokenCreated>(`${WORKER_TOKENS_BASE}/`, {
    body: JSON.stringify(request),
    method: 'POST',
    signal: owner.signal,
  });
  assertAccountScopeCurrent(owner);
  return created;
};

export const revokeWorkerToken = async (tokenId: string): Promise<void> => {
  await apiFetch(`${WORKER_TOKENS_BASE}/i/${encodeURIComponent(tokenId)}`, {
    method: 'DELETE',
    signal: captureAccountScope().signal,
  });
};
