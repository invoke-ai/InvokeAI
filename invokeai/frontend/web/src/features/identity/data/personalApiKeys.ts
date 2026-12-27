import type { components } from '@api/schema';
import type { AccountScope } from '@platform/state/accountLifecycle';

import { canAccessPersonalApiKeys } from '@features/identity/capabilities';
import { isApiKeyLifetimeValid, normalizeApiKeyName } from '@features/identity/core/apiKeyCreation';
import { getAuthSession } from '@features/identity/session';
import { apiFetch, apiFetchJson, type ApiError } from '@platform/transport/http';
import { queryOptions, type QueryClient } from '@tanstack/react-query';

import {
  createApiKeyAccess,
  historyForAccount,
  InvalidApiKeyRequestError,
  InvalidApiKeyResponseError,
  metadataForAccount,
  permissionForAccount,
  requestApiKey,
  type ApiKeyAccess,
  type ApiKeyMetadata,
  type ApiKeyPermission,
} from './apiKeyRequests';

export type ApiKeyCreateRequest = components['schemas']['ApiKeyCreateRequest'];
export type ApiKeyCreateResponse = components['schemas']['ApiKeyCreateResponse'];

const PERSONAL_PATH = '/api/v1/auth/me';

export const personalApiKeyOwnerKey = (owner: AccountScope) =>
  ['identity', 'personal-api-keys', owner.accountId, owner.epoch] as const;

export const createPersonalApiKeyAccess = (
  owner: AccountScope,
  client: QueryClient,
  onRejected: (error: ApiError) => void
): ApiKeyAccess => createApiKeyAccess(owner, client, personalApiKeyOwnerKey(owner), onRejected);

export const personalApiKeyPermissionQuery = (access: ApiKeyAccess) =>
  queryOptions({
    enabled: canAccessPersonalApiKeys(getAuthSession()) && !access.signal.aborted,
    queryKey: [...personalApiKeyOwnerKey(access.owner), 'permission'],
    queryFn: ({ signal }) =>
      requestApiKey(
        access.owner,
        canAccessPersonalApiKeys,
        async (init) =>
          permissionForAccount(
            await apiFetchJson<ApiKeyPermission>(`${PERSONAL_PATH}/api-key-permission`, init),
            access.owner.accountId ?? ''
          ),
        signal,
        access
      ),
    retry: false,
  });

export const personalApiKeyListQuery = (access: ApiKeyAccess) =>
  queryOptions({
    enabled: canAccessPersonalApiKeys(getAuthSession()) && !access.signal.aborted,
    queryKey: [...personalApiKeyOwnerKey(access.owner), 'keys'],
    queryFn: ({ signal }) =>
      requestApiKey(
        access.owner,
        canAccessPersonalApiKeys,
        async (init) =>
          historyForAccount(
            await apiFetchJson<ApiKeyMetadata[]>(`${PERSONAL_PATH}/api-keys`, init),
            access.owner.accountId ?? ''
          ),
        signal,
        access
      ),
    retry: false,
  });

// Issuance is an imperative operation, never a Query mutation: its result contains a one-time secret.
export const createPersonalApiKey = (access: ApiKeyAccess, input: ApiKeyCreateRequest): Promise<ApiKeyCreateResponse> =>
  requestApiKey(
    access.owner,
    canAccessPersonalApiKeys,
    async (init) => {
      const name = normalizeApiKeyName(input.name);
      const lifetime = input.lifetime_days;
      const maxLifetime = getAuthSession().apiKeys?.maxLifetimeDays ?? 0;
      if (name === null || !isApiKeyLifetimeValid(lifetime, maxLifetime)) {
        throw new InvalidApiKeyRequestError();
      }
      const body: ApiKeyCreateRequest = { name, lifetime_days: lifetime };
      const created = await apiFetchJson<ApiKeyCreateResponse>(`${PERSONAL_PATH}/api-keys`, {
        ...init,
        body: JSON.stringify(body),
        method: 'POST',
      });
      const metadata = metadataForAccount(created?.metadata, access.owner.accountId ?? '');
      const secret = created?.secret;
      if (
        typeof secret !== 'string' ||
        secret.length !== 48 ||
        !/^invk_[A-Za-z0-9_-]{43}$/.test(secret) ||
        metadata.key_prefix !== secret.slice(0, 12) ||
        metadata.status !== 'active' ||
        metadata.revoked_at !== null
      ) {
        throw new InvalidApiKeyResponseError('Invalid API-key creation response.');
      }
      return { metadata, secret };
    },
    undefined,
    access
  );

export const revokePersonalApiKey = async (access: ApiKeyAccess, keyId: string): Promise<void> => {
  await requestApiKey(
    access.owner,
    canAccessPersonalApiKeys,
    (init) => apiFetch(`${PERSONAL_PATH}/api-keys/${encodeURIComponent(keyId)}`, { ...init, method: 'DELETE' }),
    undefined,
    access
  );
};

export const removePersonalApiKeyHistory = async (access: ApiKeyAccess, keyId: string): Promise<void> => {
  await requestApiKey(
    access.owner,
    canAccessPersonalApiKeys,
    (init) => apiFetch(`${PERSONAL_PATH}/api-keys/${encodeURIComponent(keyId)}/history`, { ...init, method: 'DELETE' }),
    undefined,
    access
  );
};
