import type { components } from '@api/schema';
import type { QueryClient, QueryKey } from '@tanstack/react-query';

import { getAuthSession, type AuthSession } from '@features/identity/session';
import { assertAccountScopeCurrent, type AccountScope } from '@platform/state/accountLifecycle';
import { ApiError, HttpRequestIdentityExpiredError, type HttpRequestOptions } from '@platform/transport/http';

export type ApiKeyPermission = components['schemas']['ApiKeyPermissionResponse'];
export type ApiKeyMetadata = components['schemas']['ApiKeyMetadataResponse'];

// Only locally constructed, fixed validation errors may cross the request boundary unchanged.
export class InvalidApiKeyResponseError extends Error {}

export class InvalidApiKeyRequestError extends Error {
  constructor() {
    super('Invalid API-key creation request.');
  }
}

// Keep only the public contract fields at the cache boundary; never retain extra response fields.
export const permissionForAccount = (permission: ApiKeyPermission, userId: string): ApiKeyPermission => {
  if (permission?.user_id !== userId || typeof permission.allowed !== 'boolean') {
    throw new InvalidApiKeyResponseError('Invalid API-key permission response for the selected account.');
  }
  return { user_id: permission.user_id, allowed: permission.allowed };
};

export const metadataForAccount = (key: ApiKeyMetadata, userId: string): ApiKeyMetadata => {
  if (key?.user_id !== userId) {
    throw new InvalidApiKeyResponseError('API-key metadata does not belong to the selected account.');
  }
  if (
    typeof key.key_id !== 'string' ||
    typeof key.name !== 'string' ||
    typeof key.key_prefix !== 'string' ||
    key.key_prefix.length !== 12 ||
    !/^invk_[A-Za-z0-9_-]{7}$/.test(key.key_prefix) ||
    typeof key.created_at !== 'string' ||
    typeof key.expires_at !== 'string' ||
    (key.last_used_at !== null && typeof key.last_used_at !== 'string') ||
    (key.revoked_at !== null && typeof key.revoked_at !== 'string') ||
    !['active', 'revoked', 'expired', 'invalidated'].includes(key.status)
  ) {
    throw new InvalidApiKeyResponseError('Invalid API-key metadata response.');
  }
  return {
    key_id: key.key_id,
    user_id: key.user_id,
    name: key.name,
    key_prefix: key.key_prefix,
    created_at: key.created_at,
    expires_at: key.expires_at,
    last_used_at: key.last_used_at,
    revoked_at: key.revoked_at,
    status: key.status,
  };
};

export const historyForAccount = (keys: ApiKeyMetadata[], userId: string): ApiKeyMetadata[] => {
  if (!Array.isArray(keys) || keys.length > 100) {
    throw new InvalidApiKeyResponseError('Invalid API-key metadata response.');
  }
  const metadata = keys.map((key) => metadataForAccount(key, userId));
  if (new Set(metadata.map((key) => key.key_id)).size !== metadata.length) {
    throw new InvalidApiKeyResponseError('Invalid API-key metadata response: duplicate credential identifiers.');
  }
  return metadata;
};

export interface ApiKeyAccess {
  readonly owner: AccountScope;
  readonly signal: AbortSignal;
  dispose: () => void;
  rejectAuthorization: (error: ApiError) => void;
}

// The dialog owner disposes this lifetime on close or locally observed capability loss.
export const createApiKeyAccess = (
  owner: AccountScope,
  client: QueryClient,
  queryKey: QueryKey,
  onRejected: (error: ApiError) => void
): ApiKeyAccess => {
  const controller = new AbortController();
  const dispose = (): void => {
    if (!controller.signal.aborted) {
      controller.abort();
      client.removeQueries({ queryKey });
    }
  };
  return {
    owner,
    signal: controller.signal,
    dispose,
    rejectAuthorization: (error) => {
      if (controller.signal.aborted) {
        return;
      }
      controller.abort();
      try {
        onRejected(error);
      } finally {
        client.removeQueries({ queryKey });
      }
    },
  };
};

export const requestApiKey = async <T>(
  owner: AccountScope,
  canAccess: (session: AuthSession) => boolean,
  request: (init: HttpRequestOptions) => Promise<T>,
  signal?: AbortSignal,
  access?: ApiKeyAccess
): Promise<T> => {
  const assertScope = (): void => {
    assertAccountScopeCurrent(owner);
    const session = getAuthSession();
    if (
      !canAccess(session) ||
      session.user?.user_id !== owner.accountId ||
      session.accountEpoch !== owner.epoch ||
      (access && access.owner !== owner)
    ) {
      throw new Error('Account API-key management is unavailable.');
    }
  };
  assertScope();
  const requestSignal = AbortSignal.any([
    owner.signal,
    ...(signal ? [signal] : []),
    ...(access ? [access.signal] : []),
  ]);
  const assertNotAborted = (): void => {
    if (requestSignal.aborted) {
      throw new DOMException('Account API-key request aborted.', 'AbortError');
    }
  };
  assertNotAborted();
  let result: T;
  try {
    result = await request({ cache: 'no-store', sensitive: true, signal: requestSignal });
  } catch (error) {
    assertScope();
    assertNotAborted();
    if (error instanceof InvalidApiKeyResponseError || error instanceof InvalidApiKeyRequestError) {
      throw error;
    }
    if (error instanceof HttpRequestIdentityExpiredError) {
      throw new HttpRequestIdentityExpiredError();
    }
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new DOMException('Account API-key request aborted.', 'AbortError');
    }
    if (error instanceof ApiError) {
      const sanitized = new ApiError('Account API-key request failed.', error.status);
      if (error.status === 401 || error.status === 403) {
        access?.rejectAuthorization(sanitized);
      }
      throw sanitized;
    }
    throw new Error('Account API-key request failed.');
  }
  assertScope();
  assertNotAborted();
  return result;
};
