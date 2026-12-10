import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({ apiFetch: vi.fn(), apiFetchJson: vi.fn(), apiFetchRaw: vi.fn() }));

vi.mock('@platform/transport/http', () => ({
  apiFetch: mocks.apiFetch,
  apiFetchJson: mocks.apiFetchJson,
  apiFetchRaw: mocks.apiFetchRaw,
  assertOk: (response: Response) => Promise.resolve(response),
  buildApiUrl: (path: string) => `https://app.example/invoke${path}`,
  REFRESHED_TOKEN_HEADER: 'X-Refreshed-Token',
}));

import {
  createUser,
  deleteUser,
  exchangeExternalSession,
  linkExternalIdentity,
  oidcStartUrl,
  probeProxyLoginRedirect,
  updateUser,
} from './api';

describe('Identity user mutations', () => {
  beforeEach(() => {
    mocks.apiFetch.mockReset().mockImplementation(() => Promise.resolve(new Response('{}')));
    mocks.apiFetchJson.mockReset().mockResolvedValue({});
  });

  it('creates users with the backend DTO shape', async () => {
    const request = { display_name: 'Ada', email: 'ada@example.com', is_admin: true, password: 'secret' };

    await createUser(request);

    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v1/auth/users', {
      body: JSON.stringify(request),
      method: 'POST',
    });
  });

  it('encodes user ids for update and delete mutations', async () => {
    await updateUser('user/with space', { is_active: false });
    await deleteUser('user/with space');

    expect(mocks.apiFetch).toHaveBeenCalledWith('/api/v1/auth/users/user%2Fwith%20space', {
      body: JSON.stringify({ is_active: false }),
      headers: { 'Content-Type': 'application/json' },
      method: 'PATCH',
    });
    expect(mocks.apiFetch).toHaveBeenCalledWith('/api/v1/auth/users/user%2Fwith%20space', { method: 'DELETE' });
  });

  it("returns the edited user with the replacement token for the caller's own credential", async () => {
    mocks.apiFetch.mockResolvedValueOnce(
      new Response(JSON.stringify({ user_id: 'admin' }), { headers: { 'X-Refreshed-Token': 'replacement' } })
    );

    await expect(updateUser('admin', { password: 'new-password' })).resolves.toEqual({
      refreshedToken: 'replacement',
      user: { user_id: 'admin' },
    });
  });
});

describe('proxy login redirect probe', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('stops at the redirect instead of following it to the proxy login', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ type: 'opaqueredirect' });
    vi.stubGlobal('fetch', fetchMock);

    await expect(probeProxyLoginRedirect()).resolves.toBe(true);
    expect(fetchMock).toHaveBeenCalledWith('https://app.example/invoke/api/v1/auth/status', {
      cache: 'no-store',
      credentials: 'same-origin',
      redirect: 'manual',
      signal: expect.any(AbortSignal),
    });
  });

  it('reports no redirect for an ordinary response or an unreachable server', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ type: 'basic' }));
    await expect(probeProxyLoginRedirect()).resolves.toBe(false);

    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(probeProxyLoginRedirect()).resolves.toBe(false);
  });
});

describe('single sign-on start address', () => {
  it('is built from the API address, so a deployment under a base path leaves from there', () => {
    expect(oidcStartUrl()).toBe('https://app.example/invoke/api/v1/auth/oidc/start');
  });
});

describe('external sign-in requests', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('names whose identity counts in the exchange and in the link', async () => {
    mocks.apiFetchRaw.mockImplementation(() => Promise.resolve(new Response('{"token":"t"}')));
    mocks.apiFetchJson.mockResolvedValue({});

    await exchangeExternalSession('oidc');
    await exchangeExternalSession('proxy');
    await linkExternalIdentity({ email: 'a@b.c', password: 'pw', source: 'oidc' });

    expect(mocks.apiFetchRaw.mock.calls.map(([, init]) => init.body)).toEqual([
      '{"source":"oidc"}',
      '{"source":"proxy"}',
    ]);
    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v1/auth/external/link', {
      body: '{"email":"a@b.c","password":"pw","source":"oidc"}',
      method: 'POST',
      signal: undefined,
    });
  });
});
