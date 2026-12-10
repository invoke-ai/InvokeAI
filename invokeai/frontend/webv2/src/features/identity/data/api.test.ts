import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({ apiFetch: vi.fn(), apiFetchJson: vi.fn() }));

vi.mock('@platform/transport/http', () => ({
  apiFetch: mocks.apiFetch,
  apiFetchJson: mocks.apiFetchJson,
  buildApiUrl: (path: string) => `https://app.example/invoke${path}`,
  REFRESHED_TOKEN_HEADER: 'X-Refreshed-Token',
}));

import { createUser, deleteUser, probeProxyLoginRedirect, updateUser } from './api';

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
