import type { AuthSession } from '@features/identity/session';

import { accountLifecycle, captureAccountScope } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { QueryClient } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { adminApiKeyListQuery, createAdminApiKeyAccess } from './adminApiKeys';
import {
  createPersonalApiKey,
  createPersonalApiKeyAccess,
  personalApiKeyListQuery,
  personalApiKeyPermissionQuery,
  removePersonalApiKeyHistory,
  revokePersonalApiKey,
} from './personalApiKeys';

const mocks = vi.hoisted(() => ({ apiFetch: vi.fn(), apiFetchJson: vi.fn(), getAuthSession: vi.fn() }));
vi.mock('@features/identity/session', () => ({ getAuthSession: mocks.getAuthSession }));
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  apiFetch: mocks.apiFetch,
  apiFetchJson: mocks.apiFetchJson,
}));

const user = {
  created_at: '',
  email: 'user@example.com',
  is_active: true,
  is_admin: false,
  last_login_at: null,
  updated_at: '',
  user_id: 'user-a',
  username: 'User',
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
    user,
    ...overrides,
  } satisfies AuthSession);
};

const secret = `invk_${'A'.repeat(43)}`;
const key = {
  key_id: 'key/a',
  user_id: user.user_id,
  name: 'Worker',
  key_prefix: 'invk_AAAAAAA',
  created_at: '2026-12-25T00:00:00Z',
  expires_at: '2027-01-24T00:00:00Z',
  last_used_at: null,
  revoked_at: null,
  status: 'active',
} as const;
const input = { name: 'Worker', lifetime_days: 30 };
let client: QueryClient;

beforeEach(() => {
  accountLifecycle.activate(user.user_id);
  setSession();
  client = new QueryClient();
  mocks.apiFetch.mockReset();
  mocks.apiFetchJson.mockReset();
});

afterEach(() => {
  client.clear();
  accountLifecycle.invalidate();
});

const openAccess = () => createPersonalApiKeyAccess(captureAccountScope(), client, vi.fn());

describe('personal API-key data', () => {
  it('reads and revokes personal history without creation permission, retaining only public fields', async () => {
    const access = openAccess();
    mocks.apiFetchJson
      .mockResolvedValueOnce({ allowed: false, user_id: user.user_id, secret })
      .mockResolvedValueOnce([{ ...key, secret, key_hash: 'private-hash' }]);
    mocks.apiFetch.mockResolvedValue(new Response(null, { status: 204 }));
    const permission = personalApiKeyPermissionQuery(access);
    const list = personalApiKeyListQuery(access);
    await expect(client.fetchQuery(permission)).resolves.toEqual({ allowed: false, user_id: user.user_id });
    await expect(client.fetchQuery(list)).resolves.toEqual([key]);
    await revokePersonalApiKey(access, key.key_id);
    expect(mocks.apiFetchJson.mock.calls.map(([path]) => path)).toEqual([
      '/api/v1/auth/me/api-key-permission',
      '/api/v1/auth/me/api-keys',
    ]);
    expect(mocks.apiFetch).toHaveBeenCalledExactlyOnceWith('/api/v1/auth/me/api-keys/key%2Fa', {
      cache: 'no-store',
      method: 'DELETE',
      sensitive: true,
      signal: expect.any(AbortSignal),
    });
    expect(client.getQueryData(list.queryKey)).toEqual([key]);
  });

  it('removes only the selected personal history entry using the fenced sensitive endpoint', async () => {
    const access = openAccess();
    mocks.apiFetch.mockResolvedValue(new Response(null, { status: 204 }));
    await removePersonalApiKeyHistory(access, key.key_id);
    expect(mocks.apiFetch).toHaveBeenCalledExactlyOnceWith('/api/v1/auth/me/api-keys/key%2Fa/history', {
      cache: 'no-store',
      method: 'DELETE',
      sensitive: true,
      signal: expect.any(AbortSignal),
    });
    access.dispose();
    await expect(removePersonalApiKeyHistory(access, key.key_id)).rejects.toMatchObject({ name: 'AbortError' });
    expect(mocks.apiFetch).toHaveBeenCalledTimes(1);
  });

  it('issues exactly one personal key without retaining the response in Query or mutation caches', async () => {
    const access = openAccess();
    mocks.apiFetchJson.mockResolvedValue({ metadata: { ...key, key_hash: 'private' }, secret, extra: 'private' });
    await expect(createPersonalApiKey(access, { ...input, user_id: 'other' } as typeof input)).resolves.toEqual({
      metadata: key,
      secret,
    });
    expect(mocks.apiFetchJson).toHaveBeenCalledExactlyOnceWith('/api/v1/auth/me/api-keys', {
      body: JSON.stringify(input),
      cache: 'no-store',
      method: 'POST',
      sensitive: true,
      signal: expect.any(AbortSignal),
    });
    expect(client.getQueryCache().getAll()).toEqual([]);
    expect(client.getMutationCache().getAll()).toEqual([]);
  });

  it('rejects non-printable names before issuing a request', async () => {
    await expect(createPersonalApiKey(openAccess(), { ...input, name: 'worker\u200bname' })).rejects.toThrow(
      'Invalid API-key creation request.'
    );
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
  });

  it.each([0, 91, 1.5, NaN])('rejects a lifetime outside the live configured limit (%s)', async (lifetime_days) => {
    await expect(createPersonalApiKey(openAccess(), { ...input, lifetime_days })).rejects.toThrow(
      'Invalid API-key creation request.'
    );
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
  });

  it.each([
    { metadata: { ...key, user_id: 'other' }, secret },
    { metadata: key, secret: 'invalid-secret' },
    { metadata: { ...key, key_prefix: 'invk_BBBBBBB' }, secret },
    { metadata: { ...key, status: 'revoked' }, secret },
    { metadata: null, secret },
  ])('rejects malformed issuance without exposing diagnostics', async (response) => {
    mocks.apiFetchJson.mockResolvedValue(response);
    const error = await createPersonalApiKey(openAccess(), input).catch((reason: unknown) => reason);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).not.toContain(secret);
    expect((error as Error).cause).toBeUndefined();
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it.each([
    { ...key, user_id: 'other' },
    { ...key, key_prefix: secret },
  ])('rejects unsafe personal metadata before caching it', async (invalid) => {
    const access = openAccess();
    const list = personalApiKeyListQuery(access);
    mocks.apiFetchJson.mockResolvedValue([invalid]);
    await expect(client.fetchQuery(list)).rejects.toThrow(/API-key metadata/);
    expect(client.getQueryData(list.queryKey)).toBeUndefined();
  });

  it('rejects a permission response owned by another account', async () => {
    const permission = personalApiKeyPermissionQuery(openAccess());
    mocks.apiFetchJson.mockResolvedValue({ allowed: true, user_id: 'other' });
    await expect(client.fetchQuery(permission)).rejects.toThrow('Invalid API-key permission response');
    expect(client.getQueryData(permission.queryKey)).toBeUndefined();
  });

  it.each([503, 409, 429])('does not retry or leak an unsuccessful creation response (%i)', async (status) => {
    const original = new ApiError(secret, status, { 'x-private': secret });
    original.cause = new Error(secret);
    mocks.apiFetchJson.mockRejectedValue(original);
    const error = await createPersonalApiKey(openAccess(), input).catch((reason: unknown) => reason);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ message: 'Account API-key request failed.', status });
    expect((error as ApiError).headers.get('x-private')).toBeNull();
    expect((error as Error).cause).toBeUndefined();
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
  });

  it('ends a refused creation lifetime and permits a fresh read of withdrawn permission', async () => {
    const rejected = vi.fn();
    const access = createPersonalApiKeyAccess(captureAccountScope(), client, rejected);
    const list = personalApiKeyListQuery(access);
    client.setQueryData(list.queryKey, [key]);
    client.setQueryData(['unrelated'], 'keep');
    mocks.apiFetchJson.mockRejectedValueOnce(new ApiError(secret, 403));
    await expect(createPersonalApiKey(access, input)).rejects.toMatchObject({ status: 403 });
    expect(rejected).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ status: 403 }));
    expect(access.signal.aborted).toBe(true);
    expect(client.getQueryState(list.queryKey)).toBeUndefined();
    expect(client.getQueryData(['unrelated'])).toBe('keep');
    await expect(createPersonalApiKey(access, input)).rejects.toMatchObject({ name: 'AbortError' });
    mocks.apiFetchJson.mockResolvedValueOnce({ allowed: false, user_id: user.user_id });
    await expect(client.fetchQuery(personalApiKeyPermissionQuery(openAccess()))).resolves.toEqual({
      allowed: false,
      user_id: user.user_id,
    });
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
  });

  it('discards a pending creation when a concurrent history read loses authorization', async () => {
    const access = openAccess();
    let resolve!: (value: unknown) => void;
    mocks.apiFetchJson
      .mockImplementationOnce(
        () =>
          new Promise((complete) => {
            resolve = complete;
          })
      )
      .mockRejectedValueOnce(new ApiError(secret, 403));
    const pending = createPersonalApiKey(access, input);
    const assertion = expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    const history = personalApiKeyListQuery(access);
    await expect(client.fetchQuery(history)).rejects.toBeDefined();
    resolve({ metadata: key, secret });
    await assertion;
    expect(access.signal.aborted).toBe(true);
    expect(client.getQueryState(history.queryKey)).toBeUndefined();
  });

  it.each(['close', 'logout', 'same-account-login', 'capability-loss'] as const)(
    'discards a late creation response after %s',
    async (transition) => {
      const access = openAccess();
      let resolve!: (value: unknown) => void;
      mocks.apiFetchJson.mockImplementation(
        () =>
          new Promise((complete) => {
            resolve = complete;
          })
      );
      const pending = createPersonalApiKey(access, input);
      const assertion = expect(pending).rejects.toThrow();
      if (transition === 'close') {
        access.dispose();
      } else if (transition === 'logout') {
        accountLifecycle.invalidate();
      } else if (transition === 'same-account-login') {
        accountLifecycle.activate(user.user_id);
        setSession();
      } else {
        setSession({ apiKeys: undefined });
      }
      resolve({ metadata: key, secret });
      await assertion;
      expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    }
  );

  it('disposes only the originating personal cache and fences late history results', async () => {
    const access = openAccess();
    const list = personalApiKeyListQuery(access);
    const adminList = adminApiKeyListQuery(user.user_id);
    client.setQueryData(adminList.queryKey, [key]);
    let resolve!: (value: unknown) => void;
    mocks.apiFetchJson.mockImplementation(
      () =>
        new Promise((complete) => {
          resolve = complete;
        })
    );
    const pending = client.fetchQuery(list).catch((reason: unknown) => reason);
    await vi.waitFor(() => expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1));
    access.dispose();
    resolve([key]);
    await pending;
    expect(access.signal.aborted).toBe(true);
    expect(client.getQueryState(list.queryKey)).toBeUndefined();
    expect(client.getQueryData(adminList.queryKey)).toEqual([key]);
    client.setQueryData(list.queryKey, [key]);
    access.dispose();
    expect(client.getQueryData(list.queryKey)).toEqual([key]);
  });

  it('disposes administrator metadata on explicit access retirement without touching personal history', () => {
    setSession({ user: { ...user, is_admin: true } });
    const owner = captureAccountScope();
    const adminAccess = createAdminApiKeyAccess(owner, client, vi.fn());
    const adminList = adminApiKeyListQuery(user.user_id, owner, adminAccess);
    const personalList = personalApiKeyListQuery(openAccess());
    client.setQueryData(adminList.queryKey, [key]);
    client.setQueryData(personalList.queryKey, [key]);
    adminAccess.dispose();
    expect(adminAccess.signal.aborted).toBe(true);
    expect(client.getQueryState(adminList.queryKey)).toBeUndefined();
    expect(client.getQueryData(personalList.queryKey)).toEqual([key]);
  });

  it.each([
    { multiuserEnabled: false },
    { apiKeys: undefined },
    { phase: 'unavailable' },
    { user: null },
    { user: { ...user, is_active: false } },
    { switchingAccount: true },
  ] satisfies Partial<AuthSession>[])('fails closed when personal management is unavailable: %j', async (overrides) => {
    setSession(overrides);
    const access = openAccess();
    const permission = personalApiKeyPermissionQuery(access);
    const list = personalApiKeyListQuery(access);
    expect(permission.enabled).toBe(false);
    expect(list.enabled).toBe(false);
    await expect(client.fetchQuery(permission)).rejects.toThrow('management is unavailable');
    await expect(client.fetchQuery(list)).rejects.toThrow('management is unavailable');
    await expect(createPersonalApiKey(access, input)).rejects.toThrow('management is unavailable');
    await expect(revokePersonalApiKey(access, key.key_id)).rejects.toThrow('management is unavailable');
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
    expect(mocks.apiFetch).not.toHaveBeenCalled();
  });
});
