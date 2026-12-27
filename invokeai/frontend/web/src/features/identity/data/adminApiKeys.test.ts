import type { AuthSession } from '@features/identity/session';

import { accountLifecycle, captureAccountScope } from '@platform/state/accountLifecycle';
import { ApiError, HttpRequestIdentityExpiredError } from '@platform/transport/http';
import { QueryClient } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  adminApiKeyListQuery,
  adminApiKeyPermissionQuery,
  createAdminApiKeyAccess,
  removeAdminApiKeyHistory,
  revokeAdminApiKey,
  setAdminApiKeyPermission,
  type ApiKeyMetadata,
} from './adminApiKeys';

const mocks = vi.hoisted(() => ({ apiFetch: vi.fn(), apiFetchJson: vi.fn(), getAuthSession: vi.fn() }));
vi.mock('@features/identity/session', () => ({ getAuthSession: mocks.getAuthSession }));
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  apiFetch: mocks.apiFetch,
  apiFetchJson: mocks.apiFetchJson,
}));

const admin = {
  created_at: '',
  email: 'admin@example.com',
  is_active: true,
  is_admin: true,
  last_login_at: null,
  updated_at: '',
  user_id: 'admin',
  username: 'Admin',
};

const setSession = (overrides: Partial<AuthSession> = {}): void => {
  mocks.getAuthSession.mockReturnValue({
    accountEpoch: captureAccountScope().epoch,
    apiKeys: { maxLifetimeDays: 90 },
    expiredUserId: null,
    hasSingleUserWork: false,
    multiuserEnabled: true,
    phase: 'ready',
    sessionExpired: false,
    setupRequired: false,
    strictPasswordChecking: false,
    switchingAccount: false,
    user: admin,
    ...overrides,
  } satisfies AuthSession);
};

const key: ApiKeyMetadata = {
  key_id: 'key-a',
  user_id: 'target-a',
  name: 'Worker',
  key_prefix: 'invk_example',
  created_at: '2026-12-01T00:00:00Z',
  expires_at: '2027-01-01T00:00:00Z',
  last_used_at: null,
  revoked_at: null,
  status: 'active',
};

let client: QueryClient;

beforeEach(() => {
  accountLifecycle.activate(admin.user_id);
  setSession();
  client = new QueryClient();
  mocks.apiFetch.mockReset();
  mocks.apiFetchJson.mockReset();
});

afterEach(() => {
  client.clear();
  accountLifecycle.invalidate();
});

describe('administrator API-key data', () => {
  it('reads only the selected account and does not share its metadata with another target', async () => {
    mocks.apiFetchJson
      .mockResolvedValueOnce([key])
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce({ allowed: true, user_id: 'target-a' });
    const first = adminApiKeyListQuery('target-a');
    const second = adminApiKeyListQuery('target-b');
    const permission = adminApiKeyPermissionQuery('target-a');

    await expect(client.fetchQuery(first)).resolves.toEqual([key]);
    await expect(client.fetchQuery(second)).resolves.toEqual([]);
    await expect(client.fetchQuery(permission)).resolves.toEqual({ allowed: true, user_id: 'target-a' });
    expect(client.getQueryData(first.queryKey)).toEqual([key]);
    expect(client.getQueryData(second.queryKey)).toEqual([]);
    expect(mocks.apiFetchJson.mock.calls.map(([path]) => path)).toEqual([
      '/api/v1/auth/users/target-a/api-keys',
      '/api/v1/auth/users/target-b/api-keys',
      '/api/v1/auth/users/target-a/api-key-permission',
    ]);
  });

  it('keeps only documented metadata and permission fields in the cache', async () => {
    mocks.apiFetchJson
      .mockResolvedValueOnce([{ ...key, secret: 'unexpected-secret', key_hash: 'unexpected-hash' }])
      .mockResolvedValueOnce({ allowed: true, user_id: 'target-a', secret: 'unexpected-secret' });
    const list = adminApiKeyListQuery('target-a');
    const permission = adminApiKeyPermissionQuery('target-a');
    await client.fetchQuery(list);
    await client.fetchQuery(permission);
    expect(client.getQueryData(list.queryKey)).toEqual([key]);
    expect(client.getQueryData(permission.queryKey)).toEqual({ allowed: true, user_id: 'target-a' });
  });

  it.each([401, 403, 404, 503])('keeps only the HTTP status in cached management errors (%i)', async (status) => {
    const original = new ApiError('synthetic-body-secret', status, { 'x-private': 'synthetic-header-secret' });
    original.cause = new Error('synthetic-cause-secret');
    mocks.apiFetchJson.mockRejectedValue(original);
    const list = adminApiKeyListQuery('target-a');
    const permission = adminApiKeyPermissionQuery('target-a');

    await expect(client.fetchQuery(list)).rejects.toMatchObject({ message: 'Account API-key request failed.', status });
    await expect(client.fetchQuery(permission)).rejects.toMatchObject({
      message: 'Account API-key request failed.',
      status,
    });
    for (const options of [list, permission]) {
      const cached = client.getQueryState(options.queryKey)?.error;
      expect(cached).toBeInstanceOf(ApiError);
      expect(cached).not.toBe(original);
      expect((cached as ApiError).headers.get('x-private')).toBeNull();
      expect(cached?.message).not.toContain('synthetic-body-secret');
      expect(cached?.stack).not.toContain('synthetic-body-secret');
      expect(cached?.cause).toBeUndefined();
      expect(client.getQueryData(options.queryKey)).toBeUndefined();
    }
  });

  it.each([401, 403])(
    'clears the initiating owner cache and fences late reads after authorization refusal (%i)',
    async (status) => {
      const owner = captureAccountScope();
      const onRejected = vi.fn();
      const access = createAdminApiKeyAccess(owner, client, onRejected);
      const list = adminApiKeyListQuery('target-a', owner, access);
      const permission = adminApiKeyPermissionQuery('target-a', owner, access);
      const otherTarget = adminApiKeyPermissionQuery('target-b', owner, access);
      client.setQueryData(list.queryKey, [key]);
      client.setQueryData(otherTarget.queryKey, { allowed: true, user_id: 'target-b' });
      client.setQueryData(['unrelated'], 'keep');
      let resolve!: (keys: ApiKeyMetadata[]) => void;
      const late = new Promise<ApiKeyMetadata[]>((complete) => {
        resolve = complete;
      });
      mocks.apiFetchJson.mockReturnValueOnce(late).mockRejectedValueOnce(new ApiError('private', status));
      const pending = client.fetchQuery(list).catch((error: unknown) => error);
      await vi.waitFor(() => expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1));
      await expect(client.fetchQuery(permission)).rejects.toBeDefined();
      expect(access.signal.aborted).toBe(true);
      expect(onRejected).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ status, message: 'Account API-key request failed.' })
      );
      expect(client.getQueryState(list.queryKey)).toBeUndefined();
      expect(client.getQueryState(otherTarget.queryKey)).toBeUndefined();
      expect(client.getQueryState(permission.queryKey)).toBeUndefined();
      expect(client.getQueryData(['unrelated'])).toBe('keep');
      resolve([key]);
      await late;
      await pending;
      expect(client.getQueryState(list.queryKey)).toBeUndefined();
      await expect(setAdminApiKeyPermission(owner, 'target-a', false, access)).rejects.toMatchObject({
        name: 'AbortError',
      });
      await expect(revokeAdminApiKey(owner, 'target-a', 'key-a', access)).rejects.toMatchObject({ name: 'AbortError' });
      expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
      expect(mocks.apiFetch).not.toHaveBeenCalled();
    }
  );

  it('sanitizes errors from permission and revocation mutations without retrying', async () => {
    const original = new ApiError('synthetic-body-secret', 503, { 'x-private': 'synthetic-header-secret' });
    mocks.apiFetchJson.mockRejectedValue(original);
    mocks.apiFetch.mockRejectedValue(original);
    const owner = captureAccountScope();
    for (const request of [
      () => setAdminApiKeyPermission(owner, 'target-a', false),
      () => revokeAdminApiKey(owner, 'target-a', 'key-a'),
    ]) {
      const error = await request().catch((reason: unknown) => reason);
      expect(error).toBeInstanceOf(ApiError);
      expect(error).not.toBe(original);
      expect(error).toMatchObject({ message: 'Account API-key request failed.', status: 503 });
      expect((error as ApiError).headers.get('x-private')).toBeNull();
      expect((error as Error).cause).toBeUndefined();
    }
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    expect(mocks.apiFetch).toHaveBeenCalledTimes(1);
  });

  it('does not cache raw JSON parsing diagnostics', async () => {
    mocks.apiFetchJson.mockRejectedValue(new SyntaxError('Unexpected token synthetic-body-secret'));
    const options = adminApiKeyListQuery('target-a');
    await expect(client.fetchQuery(options)).rejects.toThrow('Account API-key request failed.');
    const error = client.getQueryState(options.queryKey)?.error;
    expect(error?.message).toBe('Account API-key request failed.');
    expect(error?.stack).not.toContain('synthetic-body-secret');
    expect(error?.cause).toBeUndefined();
  });

  it('preserves transport identity expiry without retaining the original error', async () => {
    const original = new HttpRequestIdentityExpiredError();
    mocks.apiFetchJson.mockRejectedValue(original);
    const options = adminApiKeyListQuery('target-a');
    await expect(client.fetchQuery(options)).rejects.toBeInstanceOf(HttpRequestIdentityExpiredError);
    expect(client.getQueryState(options.queryKey)?.error).not.toBe(original);
  });

  it('preserves abort classification without retaining the transport abort message', async () => {
    const original = new DOMException('synthetic-body-secret', 'AbortError');
    mocks.apiFetchJson.mockRejectedValue(original);
    const options = adminApiKeyListQuery('target-a');
    await expect(client.fetchQuery(options)).rejects.toMatchObject({
      name: 'AbortError',
      message: 'Account API-key request aborted.',
    });
    expect(client.getQueryState(options.queryKey)?.error).not.toBe(original);
  });

  it('rejects a transport failure after the initiating lifetime ends without caching its diagnostics', async () => {
    let reject!: (reason: unknown) => void;
    mocks.apiFetchJson.mockImplementation(
      () =>
        new Promise((_, fail) => {
          reject = fail;
        })
    );
    const onRejected = vi.fn();
    const owner = captureAccountScope();
    const access = createAdminApiKeyAccess(owner, client, onRejected);
    const options = adminApiKeyListQuery('target-a', owner, access);
    const pending = client.fetchQuery(options);
    const rejected = expect(pending).rejects.toThrow('account scope');
    await vi.waitFor(() => expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1));
    accountLifecycle.activate(admin.user_id);
    setSession();
    const replacement = adminApiKeyListQuery('target-a');
    client.setQueryData(replacement.queryKey, [key]);
    reject(new ApiError('synthetic-body-secret', 403, { 'x-private': 'synthetic-header-secret' }));
    await rejected;
    expect(onRejected).not.toHaveBeenCalled();
    expect(client.getQueryData(replacement.queryKey)).toEqual([key]);
    expect(client.getQueryData(options.queryKey)).toBeUndefined();
    expect(client.getQueryState(options.queryKey)?.error?.message).not.toContain('synthetic-body-secret');
  });

  it.each([
    { allowed: true, user_id: 'target-b' },
    { allowed: 'true', user_id: 'target-a' },
  ])('rejects invalid permission responses before caching: %j', async (response) => {
    mocks.apiFetchJson.mockResolvedValue(response);
    const permission = adminApiKeyPermissionQuery('target-a');
    await expect(client.fetchQuery(permission)).rejects.toThrow('Invalid API-key permission response');
    expect(client.getQueryData(permission.queryKey)).toBeUndefined();
    await expect(setAdminApiKeyPermission(captureAccountScope(), 'target-a', true)).rejects.toThrow(
      'Invalid API-key permission response'
    );
  });

  it('rejects malformed metadata before caching it', async () => {
    mocks.apiFetchJson.mockResolvedValue([{ ...key, name: { secret: 'unexpected-secret' } }]);
    const list = adminApiKeyListQuery('target-a');
    await expect(client.fetchQuery(list)).rejects.toThrow('Invalid API-key metadata response');
    expect(client.getQueryData(list.queryKey)).toBeUndefined();
  });

  it.each([
    { label: 'non-array history', response: { keys: [key] } },
    { label: 'oversized history', response: Array.from({ length: 101 }, (_, i) => ({ ...key, key_id: `key-${i}` })) },
    { label: 'unknown status', response: [{ ...key, status: 'unknown' }] },
    { label: 'secret in public prefix', response: [{ ...key, key_prefix: `invk_${'A'.repeat(43)}` }] },
    { label: 'invalid creation timestamp type', response: [{ ...key, created_at: 123 }] },
    { label: 'invalid expiry timestamp type', response: [{ ...key, expires_at: null }] },
    { label: 'invalid last-use timestamp type', response: [{ ...key, last_used_at: false }] },
    { label: 'invalid revocation timestamp type', response: [{ ...key, revoked_at: 123 }] },
    { label: 'null record', response: [key, null] },
    { label: 'duplicate identifiers', response: [key, { ...key, name: 'Another worker' }] },
  ])('rejects $label without caching partial metadata', async ({ response }) => {
    mocks.apiFetchJson.mockResolvedValue(response);
    const list = adminApiKeyListQuery('target-a');
    await expect(client.fetchQuery(list)).rejects.toThrow(/API-key metadata/);
    expect(client.getQueryData(list.queryKey)).toBeUndefined();
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it('accepts the full bounded history with distinct credential identifiers', async () => {
    const keys = Array.from({ length: 100 }, (_, i) => ({ ...key, key_id: `key-${i}` }));
    mocks.apiFetchJson.mockResolvedValue(keys);
    const list = adminApiKeyListQuery('target-a');
    await expect(client.fetchQuery(list)).resolves.toEqual(keys);
    expect(client.getQueryData(list.queryKey)).toEqual(keys);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it('rejects a permission mutation whose response does not confirm the requested value', async () => {
    mocks.apiFetchJson.mockResolvedValue({ allowed: false, user_id: 'target-a' });
    await expect(setAdminApiKeyPermission(captureAccountScope(), 'target-a', true)).rejects.toThrow('not confirmed');
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it('rejects a permission mutation completed after the initiating lifetime ends', async () => {
    let resolve!: (value: { allowed: boolean; user_id: string }) => void;
    mocks.apiFetchJson.mockImplementation(
      () =>
        new Promise((done) => {
          resolve = done;
        })
    );
    const owner = captureAccountScope();
    const pending = setAdminApiKeyPermission(owner, 'target-a', true);
    const rejected = expect(pending).rejects.toThrow('account scope');
    accountLifecycle.activate(admin.user_id);
    setSession();
    expect(owner.signal.aborted).toBe(true);
    resolve({ allowed: true, user_id: 'target-a' });
    await rejected;
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it('rejects a mixed-account list rather than caching another account’s metadata', async () => {
    mocks.apiFetchJson.mockResolvedValue([key, { ...key, key_id: 'key-b', user_id: 'target-b' }]);
    const options = adminApiKeyListQuery('target-a');
    await expect(client.fetchQuery(options)).rejects.toThrow('does not belong to the selected account');
    expect(client.getQueryData(options.queryKey)).toBeUndefined();
  });

  it.each([
    { multiuserEnabled: false },
    { apiKeys: undefined },
    { phase: 'unavailable' },
    { user: null },
    { user: { ...admin, is_admin: false } },
    { user: { ...admin, is_active: false } },
    { switchingAccount: true },
  ] satisfies Partial<AuthSession>[])(
    'does not dispatch management requests when unavailable: %j',
    async (overrides) => {
      setSession(overrides);
      const owner = captureAccountScope();
      const permission = adminApiKeyPermissionQuery('target-a', owner);
      const list = adminApiKeyListQuery('target-a', owner);
      expect(permission.enabled).toBe(false);
      expect(list.enabled).toBe(false);
      // Imperative Query calls ignore enabled: the request itself must still fail closed.
      await expect(client.fetchQuery(permission)).rejects.toThrow('management is unavailable');
      await expect(client.fetchQuery(list)).rejects.toThrow('management is unavailable');
      await expect(setAdminApiKeyPermission(owner, 'target-a', true)).rejects.toThrow('management is unavailable');
      await expect(revokeAdminApiKey(owner, 'target-a', 'key-a')).rejects.toThrow('management is unavailable');
      expect(mocks.apiFetchJson).not.toHaveBeenCalled();
      expect(mocks.apiFetch).not.toHaveBeenCalled();
    }
  );

  it('removes account history through the administrator-scoped sensitive endpoint', async () => {
    const owner = captureAccountScope();
    mocks.apiFetch.mockResolvedValue(new Response(null, { status: 204 }));
    await removeAdminApiKeyHistory(owner, 'target/a', 'key/b');
    expect(mocks.apiFetch).toHaveBeenCalledExactlyOnceWith('/api/v1/auth/users/target%2Fa/api-keys/key%2Fb/history', {
      cache: 'no-store',
      method: 'DELETE',
      sensitive: true,
      signal: expect.any(AbortSignal),
    });
    accountLifecycle.activate(admin.user_id);
    setSession();
    await expect(removeAdminApiKeyHistory(owner, 'target/a', 'key/b')).rejects.toThrow('account scope');
    expect(mocks.apiFetch).toHaveBeenCalledTimes(1);
  });

  it('uses the initiating account scope for permission changes and revocation', async () => {
    const owner = captureAccountScope();
    mocks.apiFetchJson.mockResolvedValue({ allowed: false, user_id: 'target/a' });
    mocks.apiFetch.mockResolvedValue(new Response(null, { status: 204 }));
    await setAdminApiKeyPermission(owner, 'target/a', false);
    await revokeAdminApiKey(owner, 'target/a', 'key/b');
    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v1/auth/users/target%2Fa/api-key-permission', {
      body: JSON.stringify({ allowed: false }),
      cache: 'no-store',
      method: 'PUT',
      sensitive: true,
      signal: expect.any(AbortSignal),
    });
    expect(mocks.apiFetch).toHaveBeenCalledWith('/api/v1/auth/users/target%2Fa/api-keys/key%2Fb', {
      cache: 'no-store',
      method: 'DELETE',
      sensitive: true,
      signal: expect.any(AbortSignal),
    });

    const permissionSignal = mocks.apiFetchJson.mock.calls[0]?.[1]?.signal as AbortSignal;
    const revokeSignal = mocks.apiFetch.mock.calls[0]?.[1]?.signal as AbortSignal;
    expect(permissionSignal.aborted).toBe(false);
    expect(revokeSignal.aborted).toBe(false);

    accountLifecycle.activate(admin.user_id);
    setSession();
    expect(permissionSignal.aborted).toBe(true);
    expect(revokeSignal.aborted).toBe(true);
    await expect(setAdminApiKeyPermission(owner, 'target/a', true)).rejects.toThrow('account scope');
    await expect(revokeAdminApiKey(owner, 'target/a', 'key/b')).rejects.toThrow('account scope');
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    expect(mocks.apiFetch).toHaveBeenCalledTimes(1);
  });

  it('rejects a late metadata response even if transport ignores account cancellation', async () => {
    let resolve!: (value: ApiKeyMetadata[]) => void;
    mocks.apiFetchJson.mockImplementation(
      () =>
        new Promise<ApiKeyMetadata[]>((done) => {
          resolve = done;
        })
    );
    const owner = captureAccountScope();
    const options = adminApiKeyListQuery('target-a', owner);
    const pending = client.fetchQuery(options);
    const rejected = expect(pending).rejects.toThrow('account scope');
    await vi.waitFor(() => expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1));
    const signal = mocks.apiFetchJson.mock.calls[0]?.[1]?.signal as AbortSignal;
    accountLifecycle.activate(admin.user_id);
    setSession();
    expect(signal.aborted).toBe(true);
    resolve([key]);
    await rejected;
    expect(client.getQueryData(options.queryKey)).toBeUndefined();
    expect(adminApiKeyListQuery('target-a').queryKey).not.toEqual(options.queryKey);
  });
});
