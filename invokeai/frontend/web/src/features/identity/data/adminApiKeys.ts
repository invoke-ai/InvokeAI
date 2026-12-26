import type { components } from '@api/schema';

import { canAccessPersonalApiKeys } from '@features/identity/capabilities';
import { getAuthSession, type AuthSession } from '@features/identity/session';
import { captureAccountScope, type AccountScope } from '@platform/state/accountLifecycle';
import { apiFetch, apiFetchJson, type ApiError } from '@platform/transport/http';
import { queryOptions, type QueryClient } from '@tanstack/react-query';

import {
  createApiKeyAccess,
  historyForAccount,
  InvalidApiKeyResponseError,
  permissionForAccount,
  requestApiKey,
  type ApiKeyAccess,
  type ApiKeyMetadata,
  type ApiKeyPermission,
} from './apiKeyRequests';

export type { ApiKeyMetadata, ApiKeyPermission } from './apiKeyRequests';

export const canManageAccountApiKeys = (session: AuthSession): boolean =>
  canAccessPersonalApiKeys(session) && session.user?.is_admin === true;

const accountPath = (userId: string): string => `/api/v1/auth/users/${encodeURIComponent(userId)}`;

const adminApiKeyOwnerKey = (owner: AccountScope) =>
  ['identity', 'admin-api-keys', owner.accountId, owner.epoch] as const;

export const createAdminApiKeyAccess = (
  owner: AccountScope,
  client: QueryClient,
  onRejected: (error: ApiError) => void
): ApiKeyAccess => createApiKeyAccess(owner, client, adminApiKeyOwnerKey(owner), onRejected);

export const adminApiKeyAccountKey = (owner: AccountScope, userId: string) =>
  [...adminApiKeyOwnerKey(owner), userId] as const;

export const adminApiKeyPermissionQuery = (userId: string, owner = captureAccountScope(), access?: ApiKeyAccess) =>
  queryOptions({
    enabled: canManageAccountApiKeys(getAuthSession()) && !access?.signal.aborted,
    queryKey: [...adminApiKeyAccountKey(owner, userId), 'permission'],
    queryFn: ({ signal }) =>
      requestApiKey(
        owner,
        canManageAccountApiKeys,
        async (init) =>
          permissionForAccount(
            await apiFetchJson<ApiKeyPermission>(`${accountPath(userId)}/api-key-permission`, init),
            userId
          ),
        signal,
        access
      ),
    retry: false,
  });

export const adminApiKeyListQuery = (userId: string, owner = captureAccountScope(), access?: ApiKeyAccess) =>
  queryOptions({
    enabled: canManageAccountApiKeys(getAuthSession()) && !access?.signal.aborted,
    queryKey: [...adminApiKeyAccountKey(owner, userId), 'keys'],
    queryFn: ({ signal }) =>
      requestApiKey(
        owner,
        canManageAccountApiKeys,
        async (init) =>
          historyForAccount(await apiFetchJson<ApiKeyMetadata[]>(`${accountPath(userId)}/api-keys`, init), userId),
        signal,
        access
      ),
    retry: false,
  });

export const setAdminApiKeyPermission = (
  owner: AccountScope,
  userId: string,
  allowed: boolean,
  access?: ApiKeyAccess
): Promise<ApiKeyPermission> => {
  const body: components['schemas']['ApiKeyPermissionRequest'] = { allowed };
  return requestApiKey(
    owner,
    canManageAccountApiKeys,
    async (init) => {
      const permission = permissionForAccount(
        await apiFetchJson<ApiKeyPermission>(`${accountPath(userId)}/api-key-permission`, {
          body: JSON.stringify(body),
          method: 'PUT',
          ...init,
        }),
        userId
      );
      if (permission.allowed !== allowed) {
        throw new InvalidApiKeyResponseError('API-key permission change was not confirmed.');
      }
      return permission;
    },
    undefined,
    access
  );
};

export const revokeAdminApiKey = async (
  owner: AccountScope,
  userId: string,
  keyId: string,
  access?: ApiKeyAccess
): Promise<void> => {
  await requestApiKey(
    owner,
    canManageAccountApiKeys,
    (init) => apiFetch(`${accountPath(userId)}/api-keys/${encodeURIComponent(keyId)}`, { ...init, method: 'DELETE' }),
    undefined,
    access
  );
};

export const removeAdminApiKeyHistory = async (
  owner: AccountScope,
  userId: string,
  keyId: string,
  access?: ApiKeyAccess
): Promise<void> => {
  await requestApiKey(
    owner,
    canManageAccountApiKeys,
    (init) =>
      apiFetch(`${accountPath(userId)}/api-keys/${encodeURIComponent(keyId)}/history`, { ...init, method: 'DELETE' }),
    undefined,
    access
  );
};
