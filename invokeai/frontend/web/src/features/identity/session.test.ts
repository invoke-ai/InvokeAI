import type { ApiError as ApiErrorClass } from '@platform/transport/http';

import { createAccountLifecycle, type AccountLifecycle } from '@platform/state/accountLifecycle';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type * as oidcReturnModule from './core/externalSignIn';
import type { LoginResult } from './data/api';
import type * as sessionModule from './session';

const testState = vi.hoisted(() => {
  const events: string[] = [];
  const listeners = new Set<() => void>();
  let stored: string | null = null;
  const rotations = new Map<string, { at: number; id: string; userId: string }>();
  let blocked = false;

  const tokenAdapter = {
    clear: vi.fn(() => {
      events.push('token.clear');
      if (!blocked) {
        stored = null;
      }
    }),
    clearRotation: (id: string) => {
      rotations.delete(id);
    },
    read: vi.fn(() => (blocked ? undefined : stored)),
    readRotations: () => (blocked ? undefined : [...rotations.values()]),
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    write: vi.fn((nextToken: string) => {
      events.push(`token.set:${nextToken}`);
      if (!blocked) {
        stored = nextToken;
      }
    }),
    writeRotation: (marker: { at: number; id: string; userId: string }) => {
      if (!blocked) {
        rotations.set(marker.id, marker);
      }
    },
  };

  return {
    blockStorage: () => {
      blocked = true;
    },
    events,
    getToken: () => stored,
    /** Another tab changed the shared token; this tab hears about it through a storage event. */
    otherTabStores: (token: string | null) => {
      stored = token;
      for (const listener of listeners) {
        listener();
      }
    },
    reset: () => {
      events.length = 0;
      listeners.clear();
      stored = null;
      rotations.clear();
      blocked = false;
      tokenAdapter.clear.mockClear();
      tokenAdapter.read.mockClear();
      tokenAdapter.write.mockClear();
    },
    /** Storage changed without an event reaching this tab, e.g. while it sat in the back/forward cache. */
    seed: (token: string | null) => {
      stored = token;
    },
    tokenAdapter,
  };
});

const api = vi.hoisted(() => ({
  exchangeExternalSession: vi.fn(),
  getAuthStatus: vi.fn(),
  getCurrentUser: vi.fn(),
  linkExternalIdentity: vi.fn(),
  login: vi.fn(),
  logout: vi.fn(),
  oidcStartUrl: vi.fn(),
  probeProxyLoginRedirect: vi.fn(),
  refreshMediaCookie: vi.fn(),
  setupAdmin: vi.fn(),
  updateCurrentUser: vi.fn(),
  updateUser: vi.fn(),
}));

vi.mock('./core/tokenStorage', () => ({
  browserIdentityTokenAdapter: testState.tokenAdapter,
}));

vi.mock('./data/api', () => api);

const user = {
  created_at: '2026-07-25T12:00:00Z',
  username: 'Ada',
  email: 'ada@example.com',
  is_active: true,
  is_admin: false,
  last_login_at: '2026-07-25T12:00:00Z',
  has_password: true,
  updated_at: '2026-07-25T12:00:00Z',
  user_id: 'user-a',
};

const userB = {
  ...user,
  username: 'Grace',
  email: 'grace@example.com',
  user_id: 'user-b',
};

const createDeferred = <Value>(): {
  promise: Promise<Value>;
  reject: (reason?: unknown) => void;
  resolve: (value: Value) => void;
} => {
  let reject!: (reason?: unknown) => void;
  let resolve!: (value: Value) => void;
  const promise = new Promise<Value>((resolvePromise, rejectPromise) => {
    reject = rejectPromise;
    resolve = resolvePromise;
  });

  return { promise, reject, resolve };
};

let session: typeof sessionModule;

const dismissProxySignInNotice = (): void => session.dismissProxySignInNotice();

const heldToken = (): string | null => session.identityTransportAuthAdapter.capture().token;

/** What the transport reports when a request carrying the held credential is rejected. */
const rejectHeldCredential = (): void => {
  session.identityTransportAuthAdapter.onUnauthorized(session.identityTransportAuthAdapter.capture());
};

const createObservedLifecycle = (): {
  lifecycle: AccountLifecycle;
  port: sessionModule.IdentityAccountLifecycle;
} => {
  const lifecycle = createAccountLifecycle();

  lifecycle.register({
    clear: () => {
      testState.events.push('cache.clear');
    },
    name: 'test-account-cache',
  });
  const port = {
    activate: (accountId: string, storageSuffix?: string) => {
      testState.events.push(`lifecycle.activate:${accountId}`);
      return lifecycle.activate(accountId, storageSuffix);
    },
    capture: () => lifecycle.capture(),
    invalidate: () => {
      testState.events.push('lifecycle.invalidate');
      return lifecycle.invalidate();
    },
  };

  return {
    lifecycle,
    port,
  };
};

const resolveSignedOutMultiuserSession = async (): Promise<ReturnType<typeof createObservedLifecycle>> => {
  const observed = createObservedLifecycle();

  session.configureIdentityAccountLifecycle(observed.port);
  await session.ensureAuthSession();
  testState.events.length = 0;

  return observed;
};

beforeEach(async () => {
  vi.resetModules();
  testState.reset();
  api.exchangeExternalSession.mockReset();
  api.linkExternalIdentity.mockReset();
  api.getAuthStatus.mockReset();
  api.getCurrentUser.mockReset();
  api.login.mockReset();
  api.logout.mockReset();
  api.probeProxyLoginRedirect.mockReset().mockResolvedValue(false);
  api.refreshMediaCookie.mockReset();
  api.setupAdmin.mockReset();
  api.updateCurrentUser.mockReset();
  api.updateUser.mockReset();
  api.refreshMediaCookie.mockImplementation(() => {
    testState.events.push('api.refreshMediaCookie');
    return Promise.resolve({ success: true });
  });

  api.getAuthStatus.mockResolvedValue({
    admin_email: 'admin@example.com',
    has_single_user_work: false,
    multiuser_enabled: true,
    setup_required: false,
    strict_password_checking: true,
  });
  api.login.mockImplementation(() => {
    testState.events.push('api.login');
    return Promise.resolve({ expires_in: 3600, token: 'token-a', user });
  });
  api.logout.mockResolvedValue({ success: true });

  session = await import('./session');
});

describe('identity account transitions', () => {
  it('invalidates old account state before installing a token and publishing a login', async () => {
    await resolveSignedOutMultiuserSession();
    const unsubscribe = session.subscribeAuthSession(() => {
      const snapshot = session.getAuthSession();
      testState.events.push(`publish:${snapshot.user?.user_id ?? 'signed-out'}:${snapshot.accountEpoch}`);
    });

    await session.loginWithCredentials(user.username, 'password', true);

    const accountEpoch = session.getAuthSession().accountEpoch;
    expect(testState.events).toEqual([
      'lifecycle.invalidate',
      'cache.clear',
      expect.stringMatching(/^publish:signed-out:\d+$/),
      'api.login',
      'token.set:token-a',
      'lifecycle.activate:user-a',
      'cache.clear',
      `publish:user-a:${accountEpoch}`,
    ]);
    expect(testState.getToken()).toBe('token-a');
    unsubscribe();
  });

  it('signs in with the username or email as the identifier', async () => {
    await resolveSignedOutMultiuserSession();

    await session.loginWithCredentials('Ada', 'password', true);
    await session.logoutSession();
    await session.loginWithCredentials('ada@example.com', 'password', false);

    expect(api.login.mock.calls.map(([request]) => request)).toEqual([
      { identifier: 'Ada', password: 'password', remember_me: true },
      { identifier: 'ada@example.com', password: 'password', remember_me: false },
    ]);
  });

  it.each([
    { account: { email: 'ada@example.com', username: 'Ada' }, name: 'both', signInAs: 'Ada' },
    { account: { email: null, username: 'Ada' }, name: 'only a username', signInAs: 'Ada' },
    { account: { email: 'ada@example.com', username: null }, name: 'only an email', signInAs: 'ada@example.com' },
  ])('creates the administrator with $name and signs in with it', async ({ account, signInAs }) => {
    api.getAuthStatus.mockResolvedValue({
      admin_email: null,
      has_single_user_work: false,
      multiuser_enabled: true,
      setup_required: true,
      strict_password_checking: false,
    });
    api.setupAdmin.mockResolvedValue({ success: true, user });
    await resolveSignedOutMultiuserSession();

    await session.completeAdminSetup(account, 'password');

    expect(api.setupAdmin).toHaveBeenCalledWith({ ...account, password: 'password' });
    expect(api.login).toHaveBeenCalledWith(
      { identifier: signInAs, password: 'password', remember_me: false },
      expect.anything()
    );
  });

  it('clears account-owned state and the token before publishing transport expiry', async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    testState.events.length = 0;
    const unsubscribe = session.subscribeAuthSession(() => {
      const snapshot = session.getAuthSession();
      testState.events.push(`publish:${snapshot.user?.user_id ?? 'signed-out'}:${snapshot.accountEpoch}`);
    });

    rejectHeldCredential();

    const snapshot = session.getAuthSession();
    expect(testState.events).toEqual([
      'lifecycle.invalidate',
      'cache.clear',
      'token.clear',
      `publish:signed-out:${snapshot.accountEpoch}`,
    ]);
    // The expired account is remembered so its own sign-in can return where it was.
    expect(snapshot).toMatchObject({ expiredUserId: user.user_id, sessionExpired: true, user: null });
    expect(testState.getToken()).toBeNull();
    unsubscribe();

    await session.loginWithCredentials(user.username, 'password', true);
    expect(session.getAuthSession()).toMatchObject({ expiredUserId: null, sessionExpired: false });
  });

  it('completes local logout without waiting for the best-effort server request', async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    testState.events.length = 0;
    let resolveLogout: ((result: { success: boolean }) => void) | undefined;
    api.logout.mockImplementation(() => {
      testState.events.push('api.logout');
      return new Promise((resolve) => {
        resolveLogout = resolve;
      });
    });
    const unsubscribe = session.subscribeAuthSession(() => {
      const snapshot = session.getAuthSession();
      testState.events.push(`publish:${snapshot.user?.user_id ?? 'signed-out'}:${snapshot.accountEpoch}`);
    });

    await session.logoutSession();

    const snapshot = session.getAuthSession();
    expect(testState.events).toEqual([
      'api.logout',
      'lifecycle.invalidate',
      'cache.clear',
      'token.clear',
      `publish:signed-out:${snapshot.accountEpoch}`,
    ]);
    expect(snapshot).toMatchObject({ sessionExpired: false, user: null });
    resolveLogout?.({ success: true });
    unsubscribe();
  });

  it('rotates the epoch when the same user authenticates again', async () => {
    const { lifecycle } = await resolveSignedOutMultiuserSession();

    await session.loginWithCredentials(user.username, 'password', true);
    const firstSession = session.getAuthSession();
    const firstScope = lifecycle.capture();

    api.login.mockResolvedValueOnce({ expires_in: 3600, token: 'token-a-refreshed', user });
    await session.loginWithCredentials(user.username, 'new-password', false);

    const secondSession = session.getAuthSession();
    const secondScope = lifecycle.capture();
    expect(secondSession.user?.user_id).toBe(firstSession.user?.user_id);
    expect(secondSession.accountEpoch).toBeGreaterThan(firstSession.accountEpoch);
    expect(secondScope.accountId).toBe(firstScope.accountId);
    expect(secondScope).not.toBe(firstScope);
    expect(firstScope.signal.aborted).toBe(true);
    expect(lifecycle.isCurrent(firstScope)).toBe(false);
    expect(lifecycle.isCurrent(secondScope)).toBe(true);
    expect(testState.getToken()).toBe('token-a-refreshed');
  });

  it('stays signed in when the revoked token is rejected while an own email change is in flight', async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    const update = createDeferred<{ refreshedToken: string | null; user: typeof user }>();
    api.updateCurrentUser.mockReturnValueOnce(update.promise);

    const change = session.updateOwnProfile({ current_password: 'password', email: 'moved@example.com' });
    await Promise.resolve();
    rejectHeldCredential();
    update.resolve({ refreshedToken: 'token-b', user: { ...user, email: 'moved@example.com' } });
    await change;

    expect(session.getAuthSession()).toMatchObject({ sessionExpired: false, user: { email: 'moved@example.com' } });
    expect(heldToken()).toBe('token-b');
  });

  it('rejects a profile completion owned by an expired account epoch', async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    const update = createDeferred<{ refreshedToken: string | null; user: typeof user }>();
    api.updateCurrentUser.mockReturnValueOnce(update.promise);

    const lateUpdate = session.updateOwnProfile({ username: 'Late User A' });
    await session.logoutSession();
    update.resolve({ refreshedToken: null, user: { ...user, username: 'Late User A' } });
    await lateUpdate;

    expect(session.getAuthSession().user).toBeNull();
  });

  it("shows an administrator's edit of their own account in the session, and leaves another account's out", async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    api.updateUser.mockResolvedValueOnce({ refreshedToken: null, user: { ...user, username: 'Ada L.' } });

    await session.updateManagedUser(user.user_id, { username: 'Ada L.' });
    expect(session.getAuthSession().user).toMatchObject({ user_id: user.user_id, username: 'Ada L.' });

    api.updateUser.mockResolvedValueOnce({ refreshedToken: null, user: { ...userB, username: 'Grace H.' } });
    await session.updateManagedUser(userB.user_id, { username: 'Grace H.' });
    expect(session.getAuthSession().user).toMatchObject({ user_id: user.user_id, username: 'Ada L.' });
  });

  it('fails closed when auth status is unavailable, even with a stored token', async () => {
    testState.seed('stored-token');
    testState.events.length = 0;
    api.getAuthStatus.mockRejectedValue(new Error('backend unavailable'));
    const { lifecycle } = createObservedLifecycle();
    session.configureIdentityAccountLifecycle({
      activate: (accountId, storageSuffix) => lifecycle.activate(accountId, storageSuffix),
      capture: () => lifecycle.capture(),
      invalidate: () => lifecycle.invalidate(),
    });

    const snapshot = await session.ensureAuthSession();

    expect(snapshot).toMatchObject({
      multiuserEnabled: false,
      phase: 'unavailable',
      user: null,
    });
    expect(lifecycle.capture()).toMatchObject({ accountId: null, storageSuffix: '' });
    expect(testState.getToken()).toBe('stored-token');
    // No lifetime owns the stored token until its principal resolves, so nothing sends it.
    expect(heldToken()).toBeNull();
    expect(api.getCurrentUser).not.toHaveBeenCalled();
    expect(() => session.getUserStorageScope()).toThrow(session.AuthSessionUnavailableError);
    await expect(session.loginWithCredentials(user.username, 'password', true)).rejects.toBeInstanceOf(
      session.AuthSessionUnavailableError
    );
    expect(api.login).not.toHaveBeenCalled();
    expect(testState.getToken()).toBe('stored-token');
    await expect(session.ensureReadyAuthSession()).rejects.toBeInstanceOf(session.AuthSessionUnavailableError);
  });

  it('never sends a restored token whose principal could not be resolved', async () => {
    testState.seed('stored-token');
    api.getCurrentUser.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    session.configureIdentityAccountLifecycle(createObservedLifecycle().port);

    expect((await session.ensureAuthSession()).phase).toBe('unavailable');
    expect(heldToken()).toBeNull();
    expect(testState.getToken()).toBe('stored-token');
  });

  it('lets the newest concurrent login win when an older response arrives last', async () => {
    await resolveSignedOutMultiuserSession();
    const first = createDeferred<LoginResult>();
    const second = createDeferred<LoginResult>();
    let firstSignal: AbortSignal | undefined;
    api.login
      .mockImplementationOnce((_request, signal: AbortSignal | undefined) => {
        firstSignal = signal;
        return first.promise;
      })
      .mockImplementationOnce(() => second.promise);

    const firstOutcome = session.loginWithCredentials(user.username, 'password-a', true).catch((error) => error);
    const secondLogin = session.loginWithCredentials(userB.username, 'password-b', false);

    expect(firstSignal?.aborted).toBe(true);
    second.resolve({ expires_in: 3600, token: 'token-b', user: userB });
    await secondLogin;
    first.resolve({ expires_in: 3600, token: 'token-a-late', user });

    expect(await firstOutcome).toBeInstanceOf(session.LoginAttemptSupersededError);
    expect(session.getAuthSession().user).toEqual(userB);
    expect(testState.getToken()).toBe('token-b');
  });

  it('does not let a pending login undo logout', async () => {
    await resolveSignedOutMultiuserSession();
    const pending = createDeferred<LoginResult>();
    let signal: AbortSignal | undefined;
    api.login.mockImplementationOnce((_request, nextSignal: AbortSignal | undefined) => {
      signal = nextSignal;
      return pending.promise;
    });
    const loginOutcome = session.loginWithCredentials(user.username, 'password', true).catch((error) => error);

    await session.logoutSession();
    pending.resolve({ expires_in: 3600, token: 'late-token', user });

    expect(signal?.aborted).toBe(true);
    expect(await loginOutcome).toBeInstanceOf(session.LoginAttemptSupersededError);
    expect(session.getAuthSession()).toMatchObject({ sessionExpired: false, user: null });
    expect(testState.getToken()).toBeNull();
  });
});

describe('media cookie recovery on restore', () => {
  it('re-issues the media cookie when a stored token restores a session', async () => {
    testState.seed('stored-token');
    api.getCurrentUser.mockResolvedValue(user);
    const observed = createObservedLifecycle();
    session.configureIdentityAccountLifecycle(observed.port);

    await session.ensureAuthSession();

    // Restored JWT sessions need a media cookie refresh; login already sets it.
    expect(api.refreshMediaCookie).toHaveBeenCalledTimes(1);
    expect(session.getAuthSession()).toMatchObject({ phase: 'ready', user });
  });
});

describe('protected media cookie recovery', () => {
  it('shares one in-flight refresh between concurrent callers in the same account epoch', async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    const refresh = createDeferred<{ success: boolean }>();
    api.refreshMediaCookie.mockReturnValueOnce(refresh.promise);

    const first = session.refreshProtectedMediaCookie();
    const second = session.refreshProtectedMediaCookie();

    expect(api.refreshMediaCookie).toHaveBeenCalledTimes(1);

    refresh.resolve({ success: true });

    await expect(Promise.all([first, second])).resolves.toEqual([true, true]);
  });

  it('aborts the old cookie request before a new account transport starts and gives the new epoch a fresh flight', async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    const oldRefresh = createDeferred<{ success: boolean }>();
    const newRefresh = createDeferred<{ success: boolean }>();
    let oldSignal: AbortSignal | undefined;
    let newSignal: AbortSignal | undefined;
    api.refreshMediaCookie
      .mockImplementationOnce((signal?: AbortSignal) => {
        oldSignal = signal;
        signal?.addEventListener(
          'abort',
          () => {
            testState.events.push('refresh.abort');
          },
          { once: true }
        );
        return oldRefresh.promise;
      })
      .mockImplementationOnce((signal?: AbortSignal) => {
        newSignal = signal;
        return newRefresh.promise;
      });

    const staleOutcome = session.refreshProtectedMediaCookie();
    expect(oldSignal?.aborted).toBe(false);

    testState.events.length = 0;
    api.login.mockImplementationOnce(() => {
      testState.events.push('api.login:new-account');
      return Promise.resolve({ expires_in: 3600, token: 'token-b', user: userB });
    });
    await session.loginWithCredentials(userB.username, 'password', true);

    expect(oldSignal?.aborted).toBe(true);
    expect(testState.events.indexOf('refresh.abort')).toBeGreaterThanOrEqual(0);
    expect(testState.events.indexOf('refresh.abort')).toBeLessThan(testState.events.indexOf('api.login:new-account'));

    const currentOutcome = session.refreshProtectedMediaCookie();

    expect(api.refreshMediaCookie).toHaveBeenCalledTimes(2);
    expect(newSignal?.aborted).toBe(false);
    expect(newSignal).not.toBe(oldSignal);

    newRefresh.resolve({ success: true });
    await expect(currentOutcome).resolves.toBe(true);

    oldRefresh.resolve({ success: true });
    await expect(staleOutcome).resolves.toBe(false);
  });
});

/** An unsigned token carrying the backend's `user_id` claim; only the claim matters to the client. */
const tokenFor = (userId: string, nonce: string, exp?: number): string => {
  const encode = (value: object): string =>
    btoa(JSON.stringify(value)).replaceAll('=', '').replaceAll('+', '-').replaceAll('/', '_');

  return `${encode({ alg: 'HS256' })}.${encode({ exp, nonce, user_id: userId })}.signature`;
};

describe('cross-tab credential reconciliation', () => {
  let stopSync: (() => void) | null = null;
  let page: EventTarget;
  let visibleDocument: EventTarget & { visibilityState: DocumentVisibilityState };

  const startSync = (): void => {
    page = new EventTarget();
    visibleDocument = Object.assign(new EventTarget(), { visibilityState: 'visible' as DocumentVisibilityState });
    vi.stubGlobal('window', page);
    vi.stubGlobal('document', visibleDocument);
    stopSync = session.startIdentityCredentialSync();
  };

  const recordPublications = (): (() => void) =>
    session.subscribeAuthSession(() => {
      const snapshot = session.getAuthSession();
      testState.events.push(`publish:${snapshot.user?.user_id ?? 'signed-out'}`);
    });

  const signInAsUserA = async (): Promise<ReturnType<typeof createObservedLifecycle>> => {
    const observed = await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', true);
    startSync();
    testState.events.length = 0;

    return observed;
  };

  afterEach(() => {
    stopSync?.();
    stopSync = null;
    vi.unstubAllGlobals();
  });

  it("adopts another tab's renewal for the same principal within the current lifetime", async () => {
    const { lifecycle } = await signInAsUserA();
    const scope = lifecycle.capture();
    const renewed = tokenFor(user.user_id, 'renewed');

    testState.otherTabStores(renewed);

    expect(heldToken()).toBe(renewed);
    expect(lifecycle.capture()).toBe(scope);
    expect(testState.events).toEqual([]);
    expect(api.getCurrentUser).not.toHaveBeenCalled();
  });

  it('signs out locally, without expiring the session, when another tab signs out', async () => {
    await signInAsUserA();
    const unsubscribe = recordPublications();

    testState.otherTabStores(null);
    expect(session.getAuthSession().expiredUserId).toBeNull();

    expect(testState.events).toEqual(['lifecycle.invalidate', 'cache.clear', 'publish:signed-out']);
    expect(session.getAuthSession()).toMatchObject({ sessionExpired: false, user: null });
    expect(heldToken()).toBeNull();
    expect(api.logout).not.toHaveBeenCalled();
    unsubscribe();
  });

  it('keeps a sign-in working for the tab lifetime when storage is unavailable', async () => {
    testState.blockStorage();
    await signInAsUserA();

    visibleDocument.dispatchEvent(new Event('visibilitychange'));

    expect(session.getAuthSession().user).toEqual(user);
    expect(heldToken()).toBe('token-a');
  });
});

describe('session expiry warning', () => {
  const MINUTE = 60_000;

  afterEach(() => {
    vi.useRealTimers();
  });

  const signInWith = async (token: string): Promise<void> => {
    api.login.mockResolvedValueOnce({ expires_in: 3600, token, user });
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.username, 'password', false);
  };

  it('warns once the held token is within the lead of its expiry, and withdraws the warning on renewal', async () => {
    vi.useFakeTimers({ now: 0 });
    await signInWith(tokenFor(user.user_id, 'a', 60));
    const warnings: { expiresAt: number; signal: AbortSignal }[] = [];
    const stop = session.watchSessionExpiry((warning) => warnings.push(warning), { leadMs: 10_000 });

    vi.advanceTimersByTime(49_999);
    expect(warnings).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(warnings.map((warning) => warning.expiresAt)).toEqual([60_000]);

    // A sliding renewal carries a later expiry: the old warning is moot and the next one waits for the new token.
    session.identityTransportAuthAdapter.onRefreshedToken(
      session.identityTransportAuthAdapter.capture(),
      tokenFor(user.user_id, 'renewed', 60 * 60)
    );
    expect(warnings[0]!.signal.aborted).toBe(true);
    vi.advanceTimersByTime(10 * MINUTE);
    expect(warnings).toHaveLength(1);
    stop();
  });
});

describe('trusted proxy sign-in', () => {
  const proxyStatus = {
    admin_email: 'admin@example.com',
    has_single_user_work: false,
    multiuser_enabled: true,
    proxy_auth_enabled: true,
    proxy_logout_url: null as string | null,
    setup_identity: null,
    setup_required: false,
    strict_password_checking: true,
  };
  // The session module is re-imported per test, so its ApiError class is the freshly loaded one.
  let ApiError: typeof ApiErrorClass;
  const refusalError = (code: string) =>
    new ApiError(
      JSON.stringify({
        detail: { can_link: true, code, identity: { provider: 'proxy', subject: 'ada' }, message: 'x' },
      }),
      403,
      new Headers()
    );
  const storage = new Map<string, string>();
  const assign = vi.fn();

  beforeEach(async () => {
    ({ ApiError } = await import('@platform/transport/http'));
    storage.clear();
    assign.mockReset();
    vi.stubGlobal('window', {
      localStorage: {
        getItem: (key: string) => storage.get(key) ?? null,
        removeItem: (key: string) => storage.delete(key),
        setItem: (key: string, value: string) => storage.set(key, value),
      },
      location: { assign, href: 'https://invoke.example/app/' },
    });
    api.getAuthStatus.mockResolvedValue(proxyStatus);
    api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: 'exchanged-a', user });
    api.getCurrentUser.mockImplementation(() => Promise.resolve(user));
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  /** Signs in as ada through the exchange, then lets the exchange answer `next` for the re-exchange. */
  const signedInThroughProxy = async (): Promise<void> => {
    await resolveSignedOutMultiuserSession();
    expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
    testState.events.length = 0;
  };

  it('signs in through the exchange at startup and shares the token with other tabs', async () => {
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({ proxyAuthEnabled: true, user: { user_id: user.user_id } });
    expect(testState.getToken()).toBe('exchanged-a');
    expect(heldToken()).toBe('exchanged-a');
  });

  it('keeps a refusal for the login screen and exchanges nothing while paused', async () => {
    api.exchangeExternalSession.mockRejectedValue(refusalError('not_linked'));
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({
      externalRefusal: { canLink: true, code: 'not_linked', identity: { subject: 'ada' } },
      user: null,
    });

    storage.set('auth_external_paused', '1');
    api.exchangeExternalSession.mockClear();
    vi.resetModules();
    session = await import('./session');
    await resolveSignedOutMultiuserSession();

    expect(api.exchangeExternalSession).not.toHaveBeenCalled();
    expect(session.getAuthSession().externalSignInPaused).toBe(true);
  });

  it('renews the same person in place when the held credential is rejected', async () => {
    await signedInThroughProxy();
    const epoch = session.getAuthSession().accountEpoch;
    api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: 'exchanged-b', user });

    rejectHeldCredential();
    await vi.waitFor(() => expect(heldToken()).toBe('exchanged-b'));

    expect(session.getAuthSession()).toMatchObject({ accountEpoch: epoch, user: { user_id: user.user_id } });
    expect(testState.events).not.toContain('lifecycle.invalidate');
    expect(testState.getToken()).toBe('exchanged-b');
  });

  it('switches accounts, ending the old lifetime first, when the proxy now names another person', async () => {
    await signedInThroughProxy();
    api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: 'exchanged-grace', user: userB });
    api.getCurrentUser.mockResolvedValue(userB);

    rejectHeldCredential();
    await vi.waitFor(() => expect(session.getAuthSession().user?.user_id).toBe(userB.user_id));

    expect(testState.events.indexOf('lifecycle.invalidate')).toBeLessThan(
      testState.events.indexOf('lifecycle.activate:user-b')
    );
    expect(testState.getToken()).toBe('exchanged-grace');
  });

  it('exchanges once per credential: a failed or immediately rejected exchange signs out', async () => {
    await signedInThroughProxy();
    api.exchangeExternalSession.mockRejectedValue(refusalError('inactive'));

    rejectHeldCredential();
    rejectHeldCredential();
    await vi.waitFor(() => expect(session.getAuthSession().user).toBeNull());

    expect(api.exchangeExternalSession).toHaveBeenCalledTimes(2);
    expect(session.getAuthSession()).toMatchObject({ externalRefusal: { code: 'inactive' }, sessionExpired: true });
    expect(testState.getToken()).toBeNull();
  });

  it('does not exchange again for a token the exchange just minted', async () => {
    await signedInThroughProxy();
    api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: 'exchanged-b', user });
    rejectHeldCredential();
    await vi.waitFor(() => expect(heldToken()).toBe('exchanged-b'));
    api.exchangeExternalSession.mockClear();

    rejectHeldCredential();

    expect(api.exchangeExternalSession).not.toHaveBeenCalled();
    expect(session.getAuthSession().user).toBeNull();
  });

  it('pauses the exchange across tabs when signing out without a logout page, until the person continues', async () => {
    await signedInThroughProxy();

    await session.logoutSession();

    expect(storage.get('auth_external_paused')).toBe('1');
    expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: true, user: null });
    expect(assign).not.toHaveBeenCalled();

    await session.continueWithExternalSignIn();

    expect(storage.has('auth_external_paused')).toBe(false);
    expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: false, user: { user_id: user.user_id } });
  });

  it('leaves for the proxy logout page after the logout request, without pausing', async () => {
    api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/outpost/sign_out' });
    await signedInThroughProxy();
    const logoutDone = createDeferred<{ success: boolean }>();
    api.logout.mockReturnValue(logoutDone.promise);

    const leaving = session.logoutSession();
    await Promise.resolve();

    expect(assign).not.toHaveBeenCalled();
    logoutDone.resolve({ success: true });
    await leaving;

    expect(assign).toHaveBeenCalledWith('/outpost/sign_out');
    expect(storage.has('auth_external_paused')).toBe(false);
  });

  const flush = (): Promise<void> =>
    new Promise((resolve) => {
      setTimeout(resolve, 0);
    });
  const failure = (status: number, code: string) =>
    new ApiError(JSON.stringify({ detail: { code, message: 'x' } }), status, new Headers());

  /** An exchange that answers when the test says so, for a re-exchange that must be interrupted. */
  const pendingExchange = () => {
    const exchange = createDeferred<LoginResult>();
    api.exchangeExternalSession.mockReturnValueOnce(exchange.promise);

    return exchange;
  };

  it('keeps a failed exchange, and the pause, in the session until a Continue succeeds', async () => {
    api.exchangeExternalSession.mockRejectedValue(failure(500, 'boom'));
    await resolveSignedOutMultiuserSession();
    expect(session.getAuthSession().externalRefusal).toMatchObject({ code: 'unavailable', identity: null });

    storage.set('auth_external_paused', '1');
    api.exchangeExternalSession.mockRejectedValue(failure(401, 'no_identity'));
    await expect(session.continueWithExternalSignIn()).rejects.toBeInstanceOf(ApiError);

    expect(session.getAuthSession().externalRefusal).toMatchObject({ code: 'no_identity' });
    expect(storage.get('auth_external_paused')).toBe('1');

    api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: 'exchanged-a', user });
    await session.continueWithExternalSignIn();

    expect(storage.has('auth_external_paused')).toBe(false);
    expect(session.getAuthSession()).toMatchObject({ externalRefusal: null, user: { user_id: user.user_id } });
  });

  it('says nothing when the proxy names nobody at startup', async () => {
    api.exchangeExternalSession.mockRejectedValue(failure(401, 'no_identity'));
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({ externalRefusal: null, proxyAuthEnabled: true, user: null });
  });

  it('does not let a startup exchange undo a sign-out another tab made meanwhile', async () => {
    const exchange = pendingExchange();
    const resolving = resolveSignedOutMultiuserSession();
    await flush();
    storage.set('auth_external_paused', '1');
    exchange.resolve({ expires_in: 3600, token: 'exchanged-a', user });
    await resolving;

    expect(session.getAuthSession().user).toBeNull();
    expect(testState.getToken()).toBeNull();
  });

  it('keeps the proxy flags while setup is required, so they hold once setup completes', async () => {
    api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/out', setup_required: true });
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({
      proxyAuthEnabled: true,
      proxyLogoutUrl: '/out',
      setupRequired: true,
    });
    expect(api.exchangeExternalSession).not.toHaveBeenCalled();
  });

  it('discards a late re-exchange after a sign-out, even one that names another person', async () => {
    // With a logout page the sign-out sets no pause: the late answer is discarded because finish() sees the ended
    // lifetime and credential.
    api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/outpost/sign_out' });
    await signedInThroughProxy();
    const exchange = pendingExchange();
    rejectHeldCredential();

    await session.logoutSession();
    exchange.resolve({ expires_in: 3600, token: 'exchanged-grace', user: userB });
    await flush();

    expect(session.getAuthSession().user).toBeNull();
    expect(heldToken()).toBeNull();
    expect(testState.getToken()).toBeNull();
  });

  it('shows why a re-exchange failed when no account refused it', async () => {
    await signedInThroughProxy();
    api.exchangeExternalSession.mockRejectedValueOnce(failure(500, 'boom'));

    rejectHeldCredential();
    await flush();

    expect(session.getAuthSession()).toMatchObject({
      externalRefusal: { code: 'unavailable', identity: null },
      sessionExpired: true,
      user: null,
    });
  });

  it('the fallback leaves a sign-in another tab completed meanwhile alone', async () => {
    api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/outpost/sign_out' });
    await signedInThroughProxy();
    vi.stubGlobal('window', { ...window, addEventListener: () => undefined, removeEventListener: () => undefined });
    vi.stubGlobal('document', {
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      visibilityState: 'visible',
    });
    const stop = session.startIdentityCredentialSync();
    vi.useFakeTimers();

    try {
      await session.logoutSession();
      expect(session.getAuthSession().signingOut).toBe(true);

      // Another tab pressed Continue: it lifted the pause and stored its token.
      storage.set('auth_token_origin', 'external');
      testState.otherTabStores(tokenFor(user.user_id, 'other-tab'));
      await vi.advanceTimersByTimeAsync(0);
      expect(session.getAuthSession().user?.user_id).toBe(user.user_id);

      await vi.advanceTimersByTimeAsync(5000);

      expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: false, signingOut: false });
      expect(storage.has('auth_external_paused')).toBe(false);
    } finally {
      vi.useRealTimers();
      stop();
    }
  });

  it('does not pause when a token is stored by the time the page should have left', async () => {
    api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/outpost/sign_out' });
    await signedInThroughProxy();
    vi.useFakeTimers();

    try {
      await session.logoutSession();
      testState.seed(tokenFor(user.user_id, 'other-tab'));

      await vi.advanceTimersByTimeAsync(5000);

      expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: false, signingOut: false });
      expect(storage.has('auth_external_paused')).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it('Continue marks the session as minted by the exchange, and sign-out clears the mark', async () => {
    await signedInThroughProxy();
    await session.logoutSession();
    expect(storage.has('auth_token_origin')).toBe(false);

    await session.continueWithExternalSignIn();

    expect(storage.get('auth_token_origin')).toBe('external');
  });

  it('stops signing out when the page does not leave, and pauses the exchange', async () => {
    api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/outpost/sign_out' });
    await signedInThroughProxy();
    vi.useFakeTimers();

    try {
      await session.logoutSession();
      expect(session.getAuthSession().signingOut).toBe(true);
      expect(assign).toHaveBeenCalledOnce();

      await vi.advanceTimersByTimeAsync(5000);

      expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: true, signingOut: false, user: null });
      expect(storage.get('auth_external_paused')).toBe('1');
    } finally {
      vi.useRealTimers();
    }
  });

  it('leaves a re-exchange to a password change that started meanwhile', async () => {
    await signedInThroughProxy();
    const exchange = pendingExchange();
    rejectHeldCredential();
    const rotation = createDeferred<{ refreshedToken: string | null; user: typeof user }>();
    api.updateCurrentUser.mockReturnValue(rotation.promise);
    const change = session.updateOwnProfile({ current_password: 'old', new_password: 'new' });
    await flush();

    exchange.resolve({ expires_in: 3600, token: 'exchanged-b', user });
    await flush();
    expect(heldToken()).toBe('exchanged-a');

    rotation.resolve({ refreshedToken: 'rotated', user });
    await change;

    expect(heldToken()).toBe('rotated');
    expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
  });

  it("follows another tab's newer token instead of overwriting it with a renewal", async () => {
    await signedInThroughProxy();
    const exchange = pendingExchange();
    rejectHeldCredential();
    const newer = tokenFor(user.user_id, 'other-tab');

    testState.seed(newer);
    exchange.resolve({ expires_in: 3600, token: 'exchanged-b', user });
    await flush();

    expect(heldToken()).toBe(newer);
    expect(testState.getToken()).toBe(newer);
  });

  it('signs out instead of renewing when another tab paused the exchange meanwhile', async () => {
    await signedInThroughProxy();
    const exchange = pendingExchange();
    rejectHeldCredential();

    storage.set('auth_external_paused', '1');
    exchange.resolve({ expires_in: 3600, token: 'exchanged-b', user });
    await flush();

    expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: true, user: null });
    expect(testState.getToken()).toBeNull();
  });

  describe('expiry warning', () => {
    const soon = (nonce: string): string => tokenFor(user.user_id, nonce, Math.floor(Date.now() / 1000) + 60);

    const warns = (): boolean => {
      const onWarning = vi.fn();
      const stop = session.watchSessionExpiry(onWarning);

      stop();

      return onWarning.mock.calls.length > 0;
    };

    /** A reload: a fresh module that resolves the stored token against the same storage. */
    const reload = async (): Promise<void> => {
      vi.resetModules();
      session = await import('./session');
      await resolveSignedOutMultiuserSession();
    };

    it('stays quiet for a session the exchange minted, also after a reload', async () => {
      api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: soon('exchanged'), user });
      await resolveSignedOutMultiuserSession();
      expect(warns()).toBe(false);

      await reload();
      expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
      expect(warns()).toBe(false);
    });

    it('stays quiet after a sliding renewal of an exchanged session', async () => {
      api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: soon('exchanged'), user });
      await resolveSignedOutMultiuserSession();
      const credential = session.identityTransportAuthAdapter.capture();

      session.identityTransportAuthAdapter.onRefreshedToken(credential, soon('renewed'));

      expect(heldToken()).not.toBe(credential.token);
      expect(warns()).toBe(false);
    });

    it('warns again for an exchanged session once the server no longer has the proxy enabled', async () => {
      api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: soon('exchanged'), user });
      await resolveSignedOutMultiuserSession();
      expect(warns()).toBe(false);

      api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_auth_enabled: false });
      await reload();

      expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
      expect(warns()).toBe(true);
    });

    it('still warns for a password session on a proxy-enabled server, also after a reload', async () => {
      api.exchangeExternalSession.mockRejectedValue(failure(401, 'no_identity'));
      api.login.mockResolvedValue({ expires_in: 3600, token: soon('password'), user });
      await resolveSignedOutMultiuserSession();
      await session.loginWithCredentials(user.email, 'password', false);
      expect(warns()).toBe(true);

      await reload();
      expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
      expect(warns()).toBe(true);
    });
  });

  describe('proxy sign-in required after the proxy session ends', () => {
    const networkFailure = (): void => session.identityTransportAuthAdapter.onNetworkFailure();
    const at = (time: string): void => {
      vi.setSystemTime(new Date(`2026-12-05T${time}Z`));
    };

    beforeEach(() => {
      vi.useFakeTimers({ toFake: ['Date'] });
      at('12:00:00');
    });

    it('asks to sign in again, never reloading by itself, when the proxy redirects to its login', async () => {
      await signedInThroughProxy();
      api.probeProxyLoginRedirect.mockResolvedValue(true);

      networkFailure();
      await flush();

      expect(session.getAuthSession().proxySignInRequired).toBe(true);

      dismissProxySignInNotice();
      expect(session.getAuthSession().proxySignInRequired).toBe(false);
    });

    it('shares one probe between concurrent failures, even past the cooldown while it is still pending', async () => {
      await signedInThroughProxy();
      const probe = createDeferred<boolean>();
      api.probeProxyLoginRedirect.mockReturnValue(probe.promise);

      networkFailure();
      networkFailure();
      at('12:00:30');
      networkFailure();
      probe.resolve(false);
      await flush();

      expect(api.probeProxyLoginRedirect).toHaveBeenCalledTimes(1);
    });

    it('probes again only ten seconds after the last probe finished', async () => {
      await signedInThroughProxy();

      networkFailure();
      await flush();
      at('12:00:09');
      networkFailure();
      await flush();
      expect(api.probeProxyLoginRedirect).toHaveBeenCalledTimes(1);

      at('12:00:11');
      networkFailure();
      await flush();
      expect(api.probeProxyLoginRedirect).toHaveBeenCalledTimes(2);
    });

    it('stays quiet when the probe sees no redirect', async () => {
      await signedInThroughProxy();

      networkFailure();
      await flush();

      expect(session.getAuthSession().proxySignInRequired).toBe(false);
    });

    it('stays dismissed while requests keep failing, and asks again after the session worked once more', async () => {
      await signedInThroughProxy();
      api.probeProxyLoginRedirect.mockResolvedValue(true);
      networkFailure();
      await flush();
      dismissProxySignInNotice();

      at('12:00:11');
      networkFailure();
      await flush();
      expect(session.getAuthSession().proxySignInRequired).toBe(false);

      // The server answered with a renewed token, so the proxy let a request through.
      session.identityTransportAuthAdapter.onRefreshedToken(
        session.identityTransportAuthAdapter.capture(),
        tokenFor(user.user_id, 'renewed')
      );
      at('12:00:22');
      networkFailure();
      await flush();
      expect(session.getAuthSession().proxySignInRequired).toBe(true);
    });

    it('asks again after a dismissal when the person chooses to continue with single sign-on', async () => {
      await signedInThroughProxy();
      api.probeProxyLoginRedirect.mockResolvedValue(true);
      networkFailure();
      await flush();
      dismissProxySignInNotice();
      api.exchangeExternalSession.mockRejectedValue(new ApiError('Unauthorized', 401, new Headers()));

      await expect(session.continueWithExternalSignIn()).rejects.toThrow();

      expect(session.getAuthSession().proxySignInRequired).toBe(true);
    });

    it.each([
      ['Continue', () => session.continueWithExternalSignIn(), api.exchangeExternalSession],
      ['a password login', () => session.loginWithCredentials(user.username, 'password', false), api.login],
    ])('asks again after a dismissal when %s runs into the redirect', async (_way, signIn, request) => {
      await signedInThroughProxy();
      api.probeProxyLoginRedirect.mockResolvedValue(true);
      networkFailure();
      await flush();
      dismissProxySignInNotice();
      await session.logoutSession();

      // A redirect to another origin reaches the page as a network failure, not as an answer.
      request.mockImplementationOnce(() => {
        networkFailure();
        return Promise.reject(new TypeError('Failed to fetch'));
      });
      at('12:00:11');

      await expect(signIn()).rejects.toThrow('Failed to fetch');
      await flush();

      expect(session.getAuthSession().proxySignInRequired).toBe(true);
    });

    it('never probes without the proxy enabled', async () => {
      api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_auth_enabled: false });
      await resolveSignedOutMultiuserSession();

      networkFailure();
      await flush();

      expect(api.probeProxyLoginRedirect).not.toHaveBeenCalled();
    });

    it('does not probe while the sign-out is leaving for the proxy logout page', async () => {
      api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/outpost/sign_out' });
      await signedInThroughProxy();
      api.logout.mockReturnValue(createDeferred<{ success: boolean }>().promise);
      void session.logoutSession();
      await vi.waitFor(() => expect(session.getAuthSession().signingOut).toBe(true));

      networkFailure();
      await flush();

      expect(api.probeProxyLoginRedirect).not.toHaveBeenCalled();
    });

    describe('after the proxy answered a re-exchange', () => {
      const blocked = async (): Promise<string | null> => {
        await signedInThroughProxy();
        api.exchangeExternalSession.mockRejectedValue(new ApiError('Unauthorized', 401, new Headers()));
        const token = heldToken();

        rejectHeldCredential();
        await vi.waitFor(() => expect(session.getAuthSession().proxySignInRequired).toBe(true));

        return token;
      };

      it('keeps the session, the held token and the stored token', async () => {
        const token = await blocked();

        expect(session.getAuthSession()).toMatchObject({ externalRefusal: null, sessionExpired: false });
        expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
        expect(heldToken()).toBe(token);
        expect(testState.getToken()).toBe(token);
      });

      it('stays quiet within ten seconds, without exchanging or reopening the dismissed notice', async () => {
        await blocked();
        dismissProxySignInNotice();
        at('12:00:09');

        rejectHeldCredential();
        await flush();

        expect(api.exchangeExternalSession).toHaveBeenCalledTimes(2);
        expect(session.getAuthSession().proxySignInRequired).toBe(false);
      });

      it('retries after ten seconds without reopening the dismissed notice', async () => {
        await blocked();
        dismissProxySignInNotice();
        at('12:00:11');

        rejectHeldCredential();
        await flush();

        expect(api.exchangeExternalSession).toHaveBeenCalledTimes(3);
        expect(session.getAuthSession().proxySignInRequired).toBe(false);
        expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
      });

      it('renews silently and clears the block once the proxy is back', async () => {
        await blocked();
        at('12:00:11');
        api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: 'renewed-a', user });

        rejectHeldCredential();
        await vi.waitFor(() => expect(heldToken()).toBe('renewed-a'));

        expect(session.getAuthSession()).toMatchObject({ proxySignInRequired: false });
        expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
      });

      it("signs out when InvokeAI's own refusal answers the retry", async () => {
        await blocked();
        at('12:00:11');
        api.exchangeExternalSession.mockRejectedValue(refusalError('inactive'));

        rejectHeldCredential();
        await vi.waitFor(() => expect(session.getAuthSession().user).toBeNull());

        expect(session.getAuthSession()).toMatchObject({ externalRefusal: { code: 'inactive' }, sessionExpired: true });
      });
    });

    it('withdraws the request when another tab signs in through the proxy and this tab adopts its token', async () => {
      await signedInThroughProxy();
      vi.stubGlobal('window', { ...window, addEventListener: () => undefined, removeEventListener: () => undefined });
      vi.stubGlobal('document', {
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        visibilityState: 'visible',
      });
      const stop = session.startIdentityCredentialSync();

      try {
        api.exchangeExternalSession.mockRejectedValue(new ApiError('Forbidden', 403, new Headers()));
        rejectHeldCredential();
        await vi.waitFor(() => expect(session.getAuthSession().proxySignInRequired).toBe(true));

        testState.otherTabStores(tokenFor(user.user_id, 'other-tab'));

        expect(session.getAuthSession().proxySignInRequired).toBe(false);
      } finally {
        stop();
      }
    });

    it('ignores a probe result that arrives after the sign-out started', async () => {
      api.getAuthStatus.mockResolvedValue({ ...proxyStatus, proxy_logout_url: '/outpost/sign_out' });
      await signedInThroughProxy();
      const probe = createDeferred<boolean>();
      api.probeProxyLoginRedirect.mockReturnValue(probe.promise);
      networkFailure();
      api.logout.mockReturnValue(createDeferred<{ success: boolean }>().promise);
      void session.logoutSession();
      await vi.waitFor(() => expect(session.getAuthSession().signingOut).toBe(true));

      probe.resolve(true);
      await flush();

      expect(session.getAuthSession().proxySignInRequired).toBe(false);
    });

    it('keeps the proxy-wrote-it reading for a startup exchange and for Continue', async () => {
      api.exchangeExternalSession.mockRejectedValue(new ApiError('Forbidden', 403, new Headers()));
      await resolveSignedOutMultiuserSession();
      expect(session.getAuthSession()).toMatchObject({ externalRefusal: null, proxySignInRequired: true });

      dismissProxySignInNotice();
      await expect(session.continueWithExternalSignIn()).rejects.toBeInstanceOf(ApiError);
      expect(session.getAuthSession()).toMatchObject({ externalRefusal: null, proxySignInRequired: true });
    });

    it("keeps InvokeAI's own no_identity answer on the login screen", async () => {
      await signedInThroughProxy();
      api.exchangeExternalSession.mockRejectedValue(failure(401, 'no_identity'));

      rejectHeldCredential();
      await vi.waitFor(() => expect(session.getAuthSession().user).toBeNull());

      expect(session.getAuthSession()).toMatchObject({
        externalRefusal: { code: 'no_identity' },
        proxySignInRequired: false,
      });
    });
  });
});

describe('administrator edits of their own account', () => {
  it('keeps the administrator signed in with the replacement token after changing their own email', async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.email, 'password', true);
    api.updateUser.mockResolvedValue({
      refreshedToken: 'token-after-email',
      user: { ...user, email: 'new@example.com' },
    });

    await session.updateManagedUser(user.user_id, { email: 'new@example.com' });

    expect(heldToken()).toBe('token-after-email');
    expect(testState.getToken()).toBe('token-after-email');
    expect(session.getAuthSession().user).toMatchObject({ email: 'new@example.com', user_id: user.user_id });
  });

  it("leaves this tab's credential alone when the email of another account changes", async () => {
    await resolveSignedOutMultiuserSession();
    await session.loginWithCredentials(user.email, 'password', true);
    api.updateUser.mockResolvedValue({ refreshedToken: null, user: { ...userB, email: 'new@example.com' } });

    await session.updateManagedUser(userB.user_id, { email: 'new@example.com' });

    expect(heldToken()).toBe('token-a');
    expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
  });
});

describe('single sign-on', () => {
  const oidcStatus = {
    admin_email: 'admin@example.com',
    has_single_user_work: false,
    multiuser_enabled: true,
    oidc_display_name: 'Authelia',
    oidc_enabled: true,
    proxy_auth_enabled: false,
    proxy_logout_url: null as string | null,
    setup_identity: null,
    setup_required: false,
    strict_password_checking: true,
  };
  let ApiError: typeof ApiErrorClass;
  let oidcReturn: typeof oidcReturnModule;
  const local = new Map<string, string>();
  const tabStorage = new Map<string, string>();
  const replaceState = vi.fn();
  const assign = vi.fn();
  const win = { hash: '' };

  const failure = (status: number, code: string) =>
    new ApiError(JSON.stringify({ detail: { code, message: 'x' } }), status, new Headers());
  const refusal = (code: string, canLink: boolean) =>
    new ApiError(
      JSON.stringify({
        detail: {
          can_link: canLink,
          code,
          identity: { provider: 'https://sso.example', subject: 'sub-1' },
          message: 'x',
        },
      }),
      403,
      new Headers()
    );
  const storageOf = (map: Map<string, string>) => ({
    getItem: (key: string) => map.get(key) ?? null,
    removeItem: (key: string) => map.delete(key),
    setItem: (key: string, value: string) => map.set(key, value),
  });
  /** The page the callback sent the browser to, read the way the app reads it before the session resolves. */
  const arriveFrom = (hash: string): void => {
    win.hash = hash;
    oidcReturn.captureOidcReturn();
  };
  /** A page reload: every module is new, so `ApiError` must be taken again for errors the new session recognises. */
  const reload = async (): Promise<void> => {
    vi.resetModules();
    session = await import('./session');
    oidcReturn = await import('./core/externalSignIn');
    ({ ApiError } = await import('@platform/transport/http'));
  };
  const soon = (nonce: string): string => tokenFor(user.user_id, nonce, Math.floor(Date.now() / 1000) + 60);
  const warns = (): boolean => {
    const onWarning = vi.fn();

    session.watchSessionExpiry(onWarning)();

    return onWarning.mock.calls.length > 0;
  };

  beforeEach(async () => {
    ({ ApiError } = await import('@platform/transport/http'));
    oidcReturn = await import('./core/externalSignIn');
    local.clear();
    tabStorage.clear();
    replaceState.mockReset();
    assign.mockReset();
    win.hash = '';
    vi.stubGlobal('window', {
      history: { replaceState, state: { key: 'k' } },
      localStorage: storageOf(local),
      location: {
        assign,
        get hash() {
          return win.hash;
        },
        pathname: '/app/',
        search: '',
      },
      sessionStorage: storageOf(tabStorage),
    });
    // Like the browser, replaceState moves the address, so a reload reads what the marker's removal left.
    replaceState.mockImplementation((_state: unknown, _title: string, url: string) => {
      win.hash = url.includes('#') ? url.slice(url.indexOf('#')) : '';
    });
    api.getAuthStatus.mockResolvedValue(oidcStatus);
    api.exchangeExternalSession.mockResolvedValue({ expires_in: 3600, token: soon('oidc'), user });
    api.getCurrentUser.mockImplementation(() => Promise.resolve(user));
    api.oidcStartUrl.mockReturnValue('https://invoke.example/base/api/v1/auth/oidc/start');
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('exchanges the ticket after the callback although proxy sign-in is off, and removes the marker once', async () => {
    arriveFrom('#/login?oidc=complete');

    expect(replaceState).toHaveBeenCalledExactlyOnceWith({ key: 'k' }, '', '/app/#/login');

    await resolveSignedOutMultiuserSession();

    expect(api.exchangeExternalSession).toHaveBeenCalledExactlyOnceWith('oidc');
    expect(session.getAuthSession()).toMatchObject({
      oidc: { displayName: 'Authelia' },
      proxyAuthEnabled: false,
      user: { user_id: user.user_id },
    });
    expect(local.get('auth_token_origin')).toBe('oidc');

    // A reload with no stored credential reads the address the removal left: no marker, so no second exchange.
    testState.seed(null);
    await reload();
    api.exchangeExternalSession.mockClear();
    oidcReturn.captureOidcReturn();
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({ phase: 'ready', user: null });
    expect(api.exchangeExternalSession).not.toHaveBeenCalled();
  });

  it('keeps the marker until the session resolves, so a retry after an unreachable backend still exchanges', async () => {
    arriveFrom('#/login?oidc=complete');
    api.getAuthStatus.mockRejectedValueOnce(new Error('offline'));
    session.configureIdentityAccountLifecycle(createObservedLifecycle().port);
    await session.ensureAuthSession();
    expect(session.getAuthSession().phase).toBe('unavailable');
    expect(api.exchangeExternalSession).not.toHaveBeenCalled();

    await session.ensureAuthSession();

    expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
  });

  it('returns to the saved path only for the account that expired, and drops the entry either way', async () => {
    oidcReturn.saveSignInReturn({ expiredUserId: user.user_id, returnTo: '/app?project=p1' });
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession().postSignInPath).toBe('/app?project=p1');
    expect(tabStorage.size).toBe(0);

    session.clearPostSignInPath();
    expect(session.getAuthSession().postSignInPath).toBeNull();
  });

  it('lands at Home when another account than the expired one signs in', async () => {
    oidcReturn.saveSignInReturn({ expiredUserId: userB.user_id, returnTo: '/app?project=p1' });
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({ postSignInPath: null, user: { user_id: user.user_id } });
    expect(tabStorage.size).toBe(0);
  });

  it('never returns to a saved path that leaves the app', async () => {
    tabStorage.set('auth_oidc_return', JSON.stringify({ expiredUserId: user.user_id, returnTo: '//evil.example' }));
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession().postSignInPath).toBeNull();
  });

  it('keeps a refusal and its ticket for the link form, and links as a single sign-on session', async () => {
    oidcReturn.saveSignInReturn({ expiredUserId: user.user_id, returnTo: '/app?project=p1' });
    api.exchangeExternalSession.mockRejectedValue(refusal('not_linked', true));
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({
      externalRefusal: { canLink: true, code: 'not_linked', identity: { subject: 'sub-1' }, viaOidc: true },
      user: null,
    });
    expect(tabStorage.size).toBe(1);

    api.linkExternalIdentity.mockResolvedValue({ expires_in: 3600, token: soon('linked'), user });
    await session.linkExternalAccount(user.email, 'password');

    expect(api.linkExternalIdentity).toHaveBeenCalledExactlyOnceWith(
      { identifier: user.email, password: 'password', source: 'oidc' },
      expect.any(AbortSignal)
    );
    expect(local.get('auth_token_origin')).toBe('oidc');
    expect(session.getAuthSession()).toMatchObject({
      externalRefusal: null,
      postSignInPath: '/app?project=p1',
      user: { user_id: user.user_id },
    });
    expect(tabStorage.size).toBe(0);
  });

  it('shows a refusal that cannot be linked with its identity', async () => {
    api.exchangeExternalSession.mockRejectedValue(refusal('inactive', false));
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession().externalRefusal).toMatchObject({ canLink: false, code: 'inactive', viaOidc: true });
  });

  it('reports a missing ticket as no identity and never falls back to the proxy', async () => {
    api.getAuthStatus.mockResolvedValue({ ...oidcStatus, proxy_auth_enabled: true });
    api.exchangeExternalSession.mockRejectedValue(failure(401, 'no_identity'));
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(api.exchangeExternalSession.mock.calls).toEqual([['oidc']]);
    expect(session.getAuthSession()).toMatchObject({
      externalRefusal: { code: 'no_identity', identity: null, viaOidc: true },
      proxySignInRequired: false,
      user: null,
    });
  });

  it.each([
    ['a bare 401', () => new ApiError('Unauthorized', 401, new Headers())],
    ['a bare 403', () => new ApiError('Forbidden', 403, new Headers())],
    ['a 500', () => new ApiError('boom', 500, new Headers())],
    ['a network failure', () => new TypeError('Failed to fetch')],
  ])('reports %s of its own exchange as InvokeAI failing, never as a proxy login', async (_name, makeError) => {
    api.exchangeExternalSession.mockRejectedValue(makeError());
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(session.getAuthSession()).toMatchObject({
      externalRefusal: { code: 'exchange_failed', viaOidc: true },
      proxySignInRequired: false,
    });
  });

  it("asks for the proxy's identity when the proxy signs in at startup", async () => {
    api.getAuthStatus.mockResolvedValue({ ...oidcStatus, proxy_auth_enabled: true });
    await resolveSignedOutMultiuserSession();

    expect(api.exchangeExternalSession.mock.calls).toEqual([['proxy']]);
  });

  describe('with the proxy pause set', () => {
    beforeEach(() => {
      api.getAuthStatus.mockResolvedValue({ ...oidcStatus, proxy_auth_enabled: true });
      local.set('auth_external_paused', '1');
    });

    it('signs in at startup despite the pause, and lifts it in storage and in the session', async () => {
      arriveFrom('#/login?oidc=complete');
      await resolveSignedOutMultiuserSession();

      expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: false, user: { user_id: user.user_id } });
      expect(local.has('auth_external_paused')).toBe(false);
    });

    it('lifts it when linking the identity signs in', async () => {
      api.exchangeExternalSession.mockRejectedValue(refusal('not_linked', true));
      arriveFrom('#/login?oidc=complete');
      await resolveSignedOutMultiuserSession();
      expect(local.has('auth_external_paused')).toBe(true);

      api.linkExternalIdentity.mockResolvedValue({ expires_in: 3600, token: soon('linked'), user });
      await session.linkExternalAccount(user.email, 'password');

      expect(session.getAuthSession()).toMatchObject({ externalSignInPaused: false, user: { user_id: user.user_id } });
      expect(local.has('auth_external_paused')).toBe(false);
    });
  });

  describe('beside a proxy that also signs in at startup', () => {
    beforeEach(() => {
      api.getAuthStatus.mockResolvedValue({ ...oidcStatus, proxy_auth_enabled: true });
    });

    it('keeps the reason the round trip failed when the proxy refuses too', async () => {
      api.exchangeExternalSession.mockRejectedValue(refusal('not_linked', true));
      arriveFrom('#/login?oidc_error=denied');
      await resolveSignedOutMultiuserSession();

      expect(session.getAuthSession().externalRefusal).toMatchObject({ code: 'denied', viaOidc: true });
    });

    it('drops the reason once the proxy signs the person in', async () => {
      arriveFrom('#/login?oidc_error=denied');
      await resolveSignedOutMultiuserSession();

      expect(session.getAuthSession()).toMatchObject({ externalRefusal: null, user: { user_id: user.user_id } });
    });
  });

  it('applies the saved return path to a single sign-on only, not to a password sign-in', async () => {
    await resolveSignedOutMultiuserSession();
    oidcReturn.saveSignInReturn({ expiredUserId: user.user_id, returnTo: '/app?project=p1' });

    await session.loginWithCredentials(user.email, 'password', false);

    expect(session.getAuthSession()).toMatchObject({ postSignInPath: null, user: { user_id: user.user_id } });
    // Any sign-in drops the entry, so it cannot apply to a later single sign-on.
    expect(tabStorage.size).toBe(0);
  });

  it('shows the provider failure from the marker and exchanges nothing', async () => {
    arriveFrom('#/login?oidc_error=state_mismatch');
    await resolveSignedOutMultiuserSession();

    expect(api.exchangeExternalSession).not.toHaveBeenCalled();
    expect(session.getAuthSession()).toMatchObject({
      externalRefusal: { canLink: false, code: 'state_mismatch', identity: null, viaOidc: true },
      user: null,
    });
  });

  it('ignores the marker when single sign-on is not configured', async () => {
    api.getAuthStatus.mockResolvedValue({ ...oidcStatus, oidc_display_name: null, oidc_enabled: false });
    arriveFrom('#/login?oidc=complete');
    await resolveSignedOutMultiuserSession();

    expect(api.exchangeExternalSession).not.toHaveBeenCalled();
    expect(session.getAuthSession()).toMatchObject({ externalRefusal: null, oidc: null });
  });

  it('saves the return path and leaves for the provider through the API address', () => {
    session.beginOidcSignIn({ expiredUserId: user.user_id, returnTo: '/app?project=p1' });

    expect(JSON.parse(tabStorage.get('auth_oidc_return') ?? '')).toEqual({
      expiredUserId: user.user_id,
      returnTo: '/app?project=p1',
    });
    expect(assign).toHaveBeenCalledExactlyOnceWith('https://invoke.example/base/api/v1/auth/oidc/start');
  });

  it('keeps the saved path when a retry carries none', () => {
    session.beginOidcSignIn({ expiredUserId: user.user_id, returnTo: '/app?project=p1' });
    session.beginOidcSignIn({ expiredUserId: null });

    expect(JSON.parse(tabStorage.get('auth_oidc_return') ?? '')).toMatchObject({ returnTo: '/app?project=p1' });
    expect(assign).toHaveBeenCalledTimes(2);
  });

  describe('a session it minted', () => {
    it('is signed out by a 401 without asking the proxy again, also on a proxy-enabled server', async () => {
      api.getAuthStatus.mockResolvedValue({ ...oidcStatus, proxy_auth_enabled: true });
      arriveFrom('#/login?oidc=complete');
      await resolveSignedOutMultiuserSession();
      expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
      api.exchangeExternalSession.mockClear();

      rejectHeldCredential();
      await vi.waitFor(() => expect(session.getAuthSession().user).toBeNull());

      expect(api.exchangeExternalSession).not.toHaveBeenCalled();
      expect(session.getAuthSession().sessionExpired).toBe(true);
      expect(local.has('auth_token_origin')).toBe(false);
    });

    it('still warns before it expires, with the proxy off or on, and after a reload', async () => {
      arriveFrom('#/login?oidc=complete');
      await resolveSignedOutMultiuserSession();
      expect(warns()).toBe(true);

      api.getAuthStatus.mockResolvedValue({ ...oidcStatus, proxy_auth_enabled: true });
      vi.resetModules();
      session = await import('./session');
      await resolveSignedOutMultiuserSession();

      expect(session.getAuthSession().user?.user_id).toBe(user.user_id);
      expect(warns()).toBe(true);
    });

    it('renews in place like a password session and keeps warning', async () => {
      arriveFrom('#/login?oidc=complete');
      await resolveSignedOutMultiuserSession();
      const credential = session.identityTransportAuthAdapter.capture();

      session.identityTransportAuthAdapter.onRefreshedToken(credential, soon('renewed'));

      expect(heldToken()).not.toBe(credential.token);
      expect(local.get('auth_token_origin')).toBe('oidc');
      expect(warns()).toBe(true);
    });
  });
});
