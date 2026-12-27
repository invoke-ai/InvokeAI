import type * as ApiModule from '@features/identity/data/api';
import type * as SessionModule from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
import { adminApiKeyListQuery } from '@features/identity/data/adminApiKeys';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { AppToaster, toaster } from '@platform/ui/toaster';
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

const admin = vi.hoisted(() => ({
  created_at: '2026-01-01T00:00:00Z',
  email: 'ada@example.com',
  is_active: true,
  is_admin: true,
  last_login_at: null,
  updated_at: '2026-01-01T00:00:00Z',
  user_id: 'ada',
  username: 'Ada',
}));

const signedIn = vi.hoisted(() => ({
  user: null as SessionModule.AuthSession['user'],
  apiKeys: undefined as SessionModule.AuthSession['apiKeys'],
  multiuserEnabled: true,
  publish: (): void => undefined,
}));
vi.mock('@features/identity/session', async (importOriginal) => {
  const original = await importOriginal<typeof SessionModule>();
  const { useSyncExternalStore } = await import('react');
  const session = (): SessionModule.AuthSession => ({
    accountEpoch: accountLifecycle.capture().epoch,
    apiKeys: signedIn.apiKeys,
    expiredUserId: null,
    hasSingleUserWork: false,
    multiuserEnabled: signedIn.multiuserEnabled,
    phase: 'ready',
    sessionExpired: false,
    setupRequired: false,
    strictPasswordChecking: false,
    switchingAccount: false,
    user: signedIn.user,
  });

  // Match the real session hook: React must observe changes even when its parents are memoized.
  const listeners = new Set<() => void>();
  let snapshot: SessionModule.AuthSession | undefined;
  const getSnapshot = () => (snapshot ??= session());
  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  };
  signedIn.publish = () => {
    snapshot = session();
    for (const listener of listeners) {
      listener();
    }
  };

  return {
    ...original,
    getAuthSession: getSnapshot,
    subscribeAuthSession: subscribe,
    useAuthSession: () => useSyncExternalStore(subscribe, getSnapshot),
  };
});
/** Each test answers the directory's loads in turn. */
const directory = vi.hoisted(() => ({ loads: [] as (() => Promise<unknown>)[] }));
const accounts = vi.hoisted(() => ({ createUser: vi.fn(), updateUser: vi.fn() }));
/** What the internal system account owns; a transfer moves all of it. */
const systemWork = vi.hoisted(() => ({
  boards: 0,
  fails: null as Error | null,
  projects: 0,
  reads: 0,
  transfers: 0,
  wildcardsInUse: 0,
}));
vi.mock('@features/identity/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ApiModule>()),
  getSingleUserWork: () => {
    systemWork.reads += 1;
    return Promise.resolve({ boards: systemWork.boards, projects: systemWork.projects });
  },
  createUser: accounts.createUser,
  listUsers: () => (directory.loads.shift() ?? (() => Promise.resolve([admin])))(),
  updateUser: accounts.updateUser,
  transferSingleUserWork: () => {
    systemWork.transfers += 1;
    if (systemWork.fails !== null) {
      return Promise.reject(systemWork.fails);
    }
    const moved = { boards: systemWork.boards, projects: systemWork.projects };
    systemWork.boards = systemWork.projects = 0;
    return Promise.resolve({ moved, skipped: { wildcards: systemWork.wildcardsInUse } });
  },
}));
// A stable `t`, as react-i18next's is: the directory reloads whenever it changes.
const translation = vi.hoisted(() => ({
  t: (key: string, values?: { count?: number; name?: string }) =>
    values?.count !== undefined ? `${key}:${values.count}` : values?.name !== undefined ? `${key}:${values.name}` : key,
}));
vi.mock('react-i18next', () => ({ useTranslation: () => translation }));

import { UsersPage } from './UsersPage';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
let queryClient: QueryClient;
let unregisterQueryClient: () => void;

beforeEach(() => {
  signedIn.user = admin;
  signedIn.apiKeys = undefined;
  signedIn.multiuserEnabled = true;
  accountLifecycle.activate(admin.user_id);
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  unregisterQueryClient = accountLifecycle.register({
    name: 'users-page-test-query',
    clear: () => queryClient.clear(),
  });
  accounts.createUser.mockReset().mockResolvedValue({});
  accounts.updateUser.mockReset().mockResolvedValue({ refreshedToken: null, user: {} });
  Object.assign(systemWork, { boards: 0, fails: null, projects: 0, reads: 0, transfers: 0, wildcardsInUse: 0 });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  directory.loads = [];
  toaster.remove();
  await act(() => root.unmount());
  accountLifecycle.invalidate();
  unregisterQueryClient();
  vi.unstubAllGlobals();
  host.remove();
});

const renderPage = (other?: ReactNode) =>
  act(() => {
    signedIn.publish();
    root.render(
      <QueryClientProvider client={queryClient}>
        <ChakraProvider value={system}>
          <UsersPage />
          {other}
          <AppToaster />
        </ChakraProvider>
      </QueryClientProvider>
    );
  });

describe('UsersPage', () => {
  describe('account API-key permission', () => {
    const bob = { ...admin, email: 'bob@example.com', is_admin: false, user_id: 'bob', username: 'Bob' };
    const openBob = () => page.getByRole('button', { name: 'users.apiKeys.manageNamed:Bob' }).click();
    const permissionSwitch = () => page.getByRole('checkbox', { name: 'users.apiKeys.allow' });
    const togglePermission = () => page.getByText('users.apiKeys.allow', { exact: true }).click();

    const makeKey = (index: number, status: 'active' | 'revoked' | 'expired' | 'invalidated' = 'active') => ({
      key_id: `key-${index}`,
      user_id: 'bob',
      name: `Worker ${index}`,
      key_prefix: `invk_${String(index).padStart(7, '0')}`,
      created_at: '2026-12-01T00:00:00Z',
      expires_at: '2027-01-01T00:00:00Z',
      last_used_at: null,
      revoked_at: status === 'revoked' ? '2026-12-02T00:00:00Z' : null,
      status,
    });
    const servePermission = (
      initialAllowed: boolean,
      failFirstRead = false,
      initialKeys: ReturnType<typeof makeKey>[] = []
    ) => {
      let allowed = initialAllowed;
      let rejectChangeStatus: number | null = null;
      let loseChangeResponse = false;
      let keys = initialKeys;
      let rejectRevoke = false;
      let loseRevokeResponse = false;
      let failList = false;
      let forbidList = false;
      const listReads: string[] = [];
      const revocations: string[] = [];
      const removals: string[] = [];
      const reads: string[] = [];
      const changes: { userId: string; allowed: boolean }[] = [];
      const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const path = new URL(String(input), window.location.origin).pathname;
        const userId = path.split('/')[5];
        if (userId === 'bob' && path === '/api/v1/auth/users/bob/api-keys') {
          listReads.push(userId);
          if (forbidList) {
            return Promise.resolve(Response.json({ detail: 'refused' }, { status: 403 }));
          }
          if (failList) {
            failList = false;
            return Promise.resolve(Response.json({ detail: 'busy' }, { status: 503 }));
          }
          return Promise.resolve(Response.json(keys));
        }
        if (userId === 'bob' && path.startsWith('/api/v1/auth/users/bob/api-keys/') && init?.method === 'DELETE') {
          const keyId = path.split('/')[7];
          if (path.endsWith('/history')) {
            const key = keys.find((item) => item.key_id === keyId);
            if (!key) {
              return Promise.resolve(Response.json({ detail: 'missing' }, { status: 404 }));
            }
            if (key.status === 'active') {
              return Promise.resolve(Response.json({ detail: 'active' }, { status: 409 }));
            }
            removals.push(keyId);
            keys = keys.filter((item) => item.key_id !== keyId);
            return Promise.resolve(new Response(null, { status: 204 }));
          }
          revocations.push(keyId);
          if (rejectRevoke) {
            return Promise.resolve(Response.json({ detail: 'refused' }, { status: 403 }));
          }
          keys = keys.map((key) =>
            key.key_id === keyId && key.status !== 'revoked'
              ? { ...key, status: 'revoked' as const, revoked_at: '2026-12-02T00:00:00Z' }
              : key
          );
          if (loseRevokeResponse) {
            return Promise.resolve(Response.json({ detail: 'unavailable' }, { status: 503 }));
          }
          return Promise.resolve(new Response(null, { status: 204 }));
        }
        if (path !== `/api/v1/auth/users/${userId}/api-key-permission` || userId !== 'bob') {
          return Promise.resolve(new Response(null, { status: 404 }));
        }
        if (init?.method === 'PUT') {
          const body = JSON.parse(String(init.body)) as { allowed: boolean };
          changes.push({ userId, allowed: body.allowed });
          if (rejectChangeStatus !== null) {
            return Promise.resolve(Response.json({ detail: 'refused' }, { status: rejectChangeStatus }));
          }
          allowed = body.allowed;
          if (!allowed) {
            keys = keys.map((key) =>
              key.status === 'revoked'
                ? key
                : { ...key, status: 'revoked' as const, revoked_at: '2026-12-02T00:00:00Z' }
            );
          }
          if (loseChangeResponse) {
            loseChangeResponse = false;
            return Promise.resolve(Response.json({ detail: 'unavailable' }, { status: 503 }));
          }
        } else {
          reads.push(userId);
          if (failFirstRead && reads.length === 1) {
            return Promise.resolve(Response.json({ detail: 'busy' }, { status: 503 }));
          }
        }
        return Promise.resolve(Response.json({ user_id: userId, allowed }));
      });
      vi.stubGlobal('fetch', fetchMock);
      return {
        reads,
        changes,
        fetchMock,
        listReads,
        revocations,
        removals,
        rejectRevoke: () => {
          rejectRevoke = true;
        },
        loseRevokeResponse: () => {
          loseRevokeResponse = true;
        },
        forbidHistory: () => {
          forbidList = true;
        },
        failNextList: () => {
          failList = true;
        },
        replaceKeys: (replacement: ReturnType<typeof makeKey>[]) => {
          keys = replacement;
        },
        loseChangeResponse: () => {
          loseChangeResponse = true;
        },
        rejectChange: (status = 403) => {
          rejectChangeStatus = status;
        },
      };
    };

    // Deliberately ignore cancellation at the transport boundary; release the original response after the transition.
    const holdResponse = (backend: ReturnType<typeof servePermission>, suffix: string, method: string) => {
      let release: () => void = () => undefined;
      let pending: Promise<Response> | undefined;
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
        const response = backend.fetchMock(input, init);
        if (
          new URL(String(input), window.location.origin).pathname.endsWith(suffix) &&
          (init?.method ?? 'GET') === method
        ) {
          pending = response.then(async (value) => {
            await gate;
            return value;
          });
          return pending;
        }
        return response;
      });
      return async () => {
        release();
        await pending;
      };
    };

    const replaceAccount = async () => {
      const replacement = { ...admin, user_id: 'replacement', username: 'Replacement' };
      await act(() => {
        accountLifecycle.activate(replacement.user_id);
        signedIn.user = replacement;
      });
      directory.loads.push(() => Promise.resolve([replacement]));
      await renderPage();
      await expect.element(page.getByRole('button', { name: 'users.apiKeys.manageNamed:Replacement' })).toBeVisible();
    };

    const expectManagementClosed = async () => {
      await expect.element(page.getByRole('dialog', { name: 'users.apiKeys.title' })).not.toBeInTheDocument();
      await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
      await expect.element(permissionSwitch()).not.toBeInTheDocument();
      await expect.element(page.getByText('invk_0000001', { exact: true })).not.toBeInTheDocument();
      expect(queryClient.getQueriesData({ queryKey: ['identity', 'admin-api-keys'] })).toEqual([]);
    };

    it('closes management on logout during a permission read', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      const release = holdResponse(backend, '/api-key-permission', 'GET');
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await vi.waitFor(() => expect(backend.reads).toEqual(['bob']));
      const oldScope = accountLifecycle.capture();
      await act(() => {
        signedIn.user = null;
        accountLifecycle.invalidate();
      });
      await renderPage();
      await expect.element(page.getByText('users.adminOnly')).toBeVisible();
      await act(release);
      expect(oldScope.signal.aborted).toBe(true);
      await expectManagementClosed();
      expect(backend.changes).toEqual([]);
    });

    it('rejects a late history response after switching administrators', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      const release = holdResponse(backend, '/api-keys', 'GET');
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await vi.waitFor(() => expect(backend.listReads).toEqual(['bob']));
      await replaceAccount();
      await act(release);
      await expectManagementClosed();
      expect(backend.listReads).toEqual(['bob']);
    });

    it('dismisses destructive confirmation when the administrator lifetime changes', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await togglePermission();
      await expect.element(page.getByRole('alertdialog')).toBeVisible();
      await replaceAccount();
      await expectManagementClosed();
      expect(backend.changes).toEqual([]);
      expect(backend.revocations).toEqual([]);
    });

    it.each(['permission', 'revocation'] as const)(
      'ignores a late %s mutation after account switching',
      async (kind) => {
        signedIn.apiKeys = { maxLifetimeDays: 90 };
        const backend = servePermission(true, false, [makeKey(1)]);
        const release = holdResponse(
          backend,
          kind === 'permission' ? '/api-key-permission' : '/api-keys/key-1',
          kind === 'permission' ? 'PUT' : 'DELETE'
        );
        directory.loads.push(() => Promise.resolve([admin, bob]));
        await renderPage();
        await openBob();
        await expect.element(permissionSwitch()).toBeChecked();
        if (kind === 'permission') {
          await togglePermission();
          await page.getByRole('alertdialog').getByRole('button', { name: 'users.apiKeys.withdraw' }).click();
          await vi.waitFor(() => expect(backend.changes).toEqual([{ userId: 'bob', allowed: false }]));
        } else {
          await page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 1 (invk_0000001)' }).click();
          await page.getByRole('alertdialog').getByRole('button', { name: 'users.apiKeys.revoke' }).click();
          await vi.waitFor(() => expect(backend.revocations).toEqual(['key-1']));
        }
        await replaceAccount();
        await act(release);
        await expectManagementClosed();
        await expect.element(page.getByText('users.apiKeys.changeFailed')).not.toBeInTheDocument();
        await expect.element(page.getByText('users.apiKeys.revokeFailed')).not.toBeInTheDocument();
        expect(backend.reads).toEqual(['bob']);
        expect(backend.listReads).toEqual(['bob']);
        expect(backend.changes).toHaveLength(kind === 'permission' ? 1 : 0);
        expect(backend.revocations).toHaveLength(kind === 'revocation' ? 1 : 0);
      }
    );

    it('removes management controls and confirmation after locally observed administrator demotion', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await togglePermission();
      await expect.element(page.getByRole('alertdialog')).toBeVisible();
      signedIn.user = { ...admin, is_admin: false };
      await renderPage();
      await expect.element(page.getByText('users.adminOnly')).toBeVisible();
      await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
      await expect.element(page.getByRole('dialog', { name: 'users.apiKeys.title' })).not.toBeInTheDocument();
      await expect.element(page.getByRole('button', { name: /users\.apiKeys\.manageNamed/ })).not.toBeInTheDocument();
      expect(backend.changes).toEqual([]);
      expect(queryClient.getQueriesData({ queryKey: ['identity', 'admin-api-keys'] })).toEqual([]);
    });

    it('does not reopen a previously selected dialog when capability returns in the same lifetime', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await expect.element(page.getByText('invk_0000001', { exact: true })).toBeVisible();
      const owner = accountLifecycle.capture();
      signedIn.apiKeys = undefined;
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await expect.element(page.getByRole('dialog', { name: 'users.apiKeys.title' })).not.toBeInTheDocument();
      await expect.element(page.getByRole('button', { name: /users\.apiKeys\.manageNamed/ })).not.toBeInTheDocument();
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await expect.element(page.getByRole('button', { name: 'users.apiKeys.manageNamed:Bob' })).toBeVisible();
      await expect.element(page.getByRole('dialog', { name: 'users.apiKeys.title' })).not.toBeInTheDocument();
      expect(accountLifecycle.capture()).toBe(owner);
      expect(backend.reads).toEqual(['bob']);
      expect(backend.listReads).toEqual(['bob']);
      expect(queryClient.getQueriesData({ queryKey: ['identity', 'admin-api-keys'] })).toEqual([]);
    });

    it('purges administrator history on close without clearing unrelated account data', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      servePermission(true, false, [makeKey(1)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      const unrelated = ['identity', 'personal-api-keys', admin.user_id, accountLifecycle.capture().epoch, 'keys'];
      queryClient.setQueryData(unrelated, []);
      await openBob();
      await expect.element(page.getByText('invk_0000001', { exact: true })).toBeVisible();
      await page
        .getByRole('dialog', { name: 'users.apiKeys.title' })
        .getByRole('button', { name: 'common.close', exact: true })
        .click();
      await vi.waitFor(() =>
        expect(queryClient.getQueriesData({ queryKey: ['identity', 'admin-api-keys'] })).toEqual([])
      );
      await expectManagementClosed();
      expect(queryClient.getQueryData(unrelated)).toEqual([]);
    });

    it('retires pending administrator work when capability is lost and restored before rendering', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      const release = holdResponse(backend, '/api-key-permission', 'PUT');
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await togglePermission();
      await page.getByRole('alertdialog').getByRole('button', { name: 'users.apiKeys.withdraw' }).click();
      await vi.waitFor(() => expect(backend.changes).toEqual([{ userId: 'bob', allowed: false }]));
      const signal = backend.fetchMock.mock.calls.find(([, init]) => init?.method === 'PUT')?.[1]?.signal;
      expect(signal?.aborted).toBe(false);
      await act(() => {
        signedIn.apiKeys = undefined;
        signedIn.publish();
        expect(signal?.aborted).toBe(true);
        signedIn.apiKeys = { maxLifetimeDays: 90 };
        signedIn.publish();
      });
      await act(release);
      await expectManagementClosed();
      expect(backend.reads).toEqual(['bob']);
      expect(backend.listReads).toEqual(['bob']);
      expect(backend.changes).toHaveLength(1);
    });

    it.each(['disabled', 'single-user', 'non-admin'] as const)('keeps management unavailable when %s', async (mode) => {
      const backend = servePermission(false);
      if (mode !== 'disabled') {
        signedIn.apiKeys = { maxLifetimeDays: 90 };
      }
      if (mode === 'single-user') {
        signedIn.multiuserEnabled = false;
      }
      if (mode === 'non-admin') {
        signedIn.user = bob;
      }
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await expect
        .element(page.getByText(mode === 'disabled' ? 'users.accountCount:2' : 'users.adminOnly'))
        .toBeVisible();
      await expect.element(page.getByRole('button', { name: /users\.apiKeys\.manageNamed/ })).not.toBeInTheDocument();
      expect(backend.fetchMock).not.toHaveBeenCalled();
    });

    it('renders only the selected account history, even without permission', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(false, false, [
        makeKey(1, 'revoked'),
        makeKey(2, 'expired'),
        makeKey(3, 'invalidated'),
      ]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await expect.element(page.getByText('users.accountCount:2')).toBeVisible();
      expect(backend.listReads).toEqual([]);
      await openBob();
      await expect.element(page.getByText('invk_0000001')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.status.expired')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.status.invalidated')).toBeVisible();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 1 (invk_0000001)' }))
        .not.toBeInTheDocument();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 2 (invk_0000002)' }))
        .toBeVisible();
      expect(backend.listReads).toEqual(['bob']);
    });

    it('paginates the bounded history without further requests', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(
        true,
        false,
        Array.from({ length: 11 }, (_, index) => makeKey(index + 1))
      );
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(page.getByText('invk_0000010', { exact: true })).toBeVisible();
      await expect.element(page.getByText('invk_0000011', { exact: true })).not.toBeInTheDocument();
      await page.getByRole('button', { name: 'users.apiKeys.next' }).click();
      await expect.element(page.getByText('invk_0000011', { exact: true })).toBeVisible();
      await expect.element(page.getByText('invk_0000001', { exact: true })).not.toBeInTheDocument();
      await page.getByRole('button', { name: 'users.apiKeys.previous' }).click();
      await expect.element(page.getByText('invk_0000001', { exact: true })).toBeVisible();
      expect(backend.listReads).toEqual(['bob']);
    });

    it('restores keyboard focus when reaching either pagination boundary', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(
        true,
        false,
        Array.from({ length: 11 }, (_, index) => makeKey(index + 1))
      );
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      const next = page.getByRole('button', { name: 'users.apiKeys.next' });
      const previous = page.getByRole('button', { name: 'users.apiKeys.previous' });
      const heading = page.getByRole('heading', { name: 'users.apiKeys.history' });
      await expect.element(next).toBeEnabled();
      await expect.element(previous).toBeDisabled();
      await act(() => (next.element() as HTMLElement).focus());
      await userEvent.keyboard('{Enter}');
      await expect.element(page.getByText('invk_0000011', { exact: true })).toBeVisible();
      await expect.element(next).toBeDisabled();
      await expect.element(heading).toHaveFocus();
      await expect.element(previous).toBeEnabled();
      await act(() => (previous.element() as HTMLElement).focus());
      await userEvent.keyboard('{Enter}');
      await expect.element(page.getByText('invk_0000001', { exact: true })).toBeVisible();
      await expect.element(previous).toBeDisabled();
      await expect.element(heading).toHaveFocus();
      expect(backend.listReads).toEqual(['bob']);
    });

    it.each(['shorter history', 'revoked credential', 'failed history'] as const)(
      'restores keyboard focus after a background refresh: %s',
      async (scenario) => {
        signedIn.apiKeys = { maxLifetimeDays: 90 };
        const backend = servePermission(
          true,
          false,
          Array.from({ length: 11 }, (_, index) => makeKey(index + 1))
        );
        directory.loads.push(() => Promise.resolve([admin, bob]));
        await renderPage();
        await openBob();
        const next = page.getByRole('button', { name: 'users.apiKeys.next' });
        await expect.element(next).toBeEnabled();
        await next.click();
        const revoke = page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 11 (invk_0000011)' });
        await expect.element(revoke).toBeEnabled();
        await act(() => (revoke.element() as HTMLElement).focus());
        await expect.element(revoke).toHaveFocus();

        if (scenario === 'shorter history') {
          backend.replaceKeys([makeKey(1)]);
        } else if (scenario === 'revoked credential') {
          backend.replaceKeys(
            Array.from({ length: 11 }, (_, index) => makeKey(index + 1, index === 10 ? 'revoked' : 'active'))
          );
        } else {
          backend.failNextList();
        }
        const release = holdResponse(backend, '/api-keys', 'GET');
        const { queryKey } = adminApiKeyListQuery(bob.user_id);
        await act(() => {
          void queryClient.invalidateQueries({ queryKey, exact: true });
        });
        await vi.waitFor(() => expect(backend.listReads).toEqual(['bob', 'bob']));
        await act(release);

        if (scenario === 'shorter history') {
          await expect.element(page.getByText('invk_0000001', { exact: true })).toBeVisible();
          await expect.element(next).not.toBeInTheDocument();
        } else if (scenario === 'revoked credential') {
          await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
        } else {
          await expect.element(page.getByText('users.apiKeys.historyFailed')).toBeVisible();
        }
        await expect.element(revoke).not.toBeInTheDocument();
        await expect.element(page.getByRole('heading', { name: 'users.apiKeys.history' })).toHaveFocus();
        expect(backend.changes).toEqual([]);
        expect(backend.revocations).toEqual([]);
      }
    );

    it('does not steal focus from the permission control during background history refresh', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(page.getByText('invk_0000001', { exact: true })).toBeVisible();
      await expect.element(permissionSwitch()).toBeEnabled();
      await act(() => (permissionSwitch().element() as HTMLElement).focus());
      await expect.element(permissionSwitch()).toHaveFocus();
      backend.replaceKeys([makeKey(1, 'revoked')]);
      const { queryKey } = adminApiKeyListQuery(bob.user_id);
      await act(async () => {
        await queryClient.invalidateQueries({ queryKey, exact: true });
      });
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      await expect.element(permissionSwitch()).toHaveFocus();
      expect(backend.listReads).toEqual(['bob', 'bob']);
      expect(backend.revocations).toEqual([]);
    });

    it('withdraws permission by keyboard only after confirmation and restores focus after Escape', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      const trigger = page.getByRole('button', { name: 'users.apiKeys.manageNamed:Bob' });
      await expect.element(trigger).toBeVisible();
      await act(() => (trigger.element() as HTMLElement).focus());
      await userEvent.keyboard('{Enter}');
      await expect.element(permissionSwitch()).toBeChecked();
      await expect.element(permissionSwitch()).toBeEnabled();
      await act(() => (permissionSwitch().element() as HTMLElement).focus());
      await userEvent.keyboard(' ');
      const confirm = page.getByRole('alertdialog');
      const cancel = confirm.getByRole('button', { name: 'common.cancel' });
      const withdraw = confirm.getByRole('button', { name: 'users.apiKeys.withdraw' });
      await expect.element(cancel).toHaveFocus();
      expect(backend.changes).toEqual([]);
      await userEvent.keyboard('{Escape}');
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(permissionSwitch()).toBeChecked();
      await expect.element(permissionSwitch()).toHaveFocus();
      expect(backend.changes).toEqual([]);

      await userEvent.keyboard(' ');
      await expect.element(cancel).toHaveFocus();
      await userEvent.keyboard('{Tab}');
      await expect.element(withdraw).toHaveFocus();
      await userEvent.keyboard('{Enter}');
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(permissionSwitch()).not.toBeChecked();
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      expect(backend.changes).toEqual([{ userId: 'bob', allowed: false }]);
      await userEvent.keyboard('{Escape}');
      await expect.element(page.getByRole('dialog', { name: 'users.apiKeys.title' })).not.toBeInTheDocument();
      await expect.element(trigger).toHaveFocus();
    });

    it('keeps keyboard navigation in the confirmation and revokes only the focused credential', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1), makeKey(2)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      const revoke = page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 1 (invk_0000001)' });
      await expect.element(revoke).toBeEnabled();
      await act(() => (revoke.element() as HTMLElement).focus());
      await userEvent.keyboard('{Enter}');
      const confirm = page.getByRole('alertdialog');
      const cancel = confirm.getByRole('button', { name: 'common.cancel' });
      const commit = confirm.getByRole('button', { name: 'users.apiKeys.revoke' });
      await expect.element(cancel).toHaveFocus();
      await userEvent.keyboard('{Shift>}{Tab}{/Shift}');
      expect(confirm.element().contains(document.activeElement)).toBe(true);
      await userEvent.keyboard('{Tab}');
      await expect.element(cancel).toHaveFocus();
      await userEvent.keyboard('{Tab}');
      await expect.element(commit).toHaveFocus();
      await userEvent.keyboard('{Tab}');
      expect(confirm.element().contains(document.activeElement)).toBe(true);
      await userEvent.keyboard('{Tab}');
      await expect.element(cancel).toHaveFocus();
      expect(backend.revocations).toEqual([]);
      await userEvent.keyboard('{Escape}');
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(revoke).toHaveFocus();
      await userEvent.keyboard('{Enter}');
      await expect.element(cancel).toHaveFocus();
      await userEvent.keyboard('{Tab}');
      await expect.element(commit).toHaveFocus();
      await userEvent.keyboard('{Enter}');
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(revoke).not.toBeInTheDocument();
      await expect.element(page.getByRole('heading', { name: 'users.apiKeys.history' })).toHaveFocus();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 2 (invk_0000002)' }))
        .toBeEnabled();
      expect(backend.revocations).toEqual(['key-1']);
    });

    it('revokes only the confirmed key and reloads history', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1), makeKey(2)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      const revoke = page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 1 (invk_0000001)' });
      await revoke.click();
      const confirm = page.getByRole('alertdialog');
      await expect.element(confirm).toHaveAccessibleDescription('users.apiKeys.revokeBody:Worker 1 (invk_0000001)');
      await confirm.getByRole('button', { name: 'common.cancel' }).click();
      await expect.element(confirm).not.toBeInTheDocument();
      expect(backend.revocations).toEqual([]);
      await revoke.click();
      await confirm.getByRole('button', { name: 'users.apiKeys.revoke' }).click();
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(revoke).not.toBeInTheDocument();
      await expect.element(page.getByRole('heading', { name: 'users.apiKeys.history' })).toHaveFocus();
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 2 (invk_0000002)' }))
        .toBeVisible();
      expect(backend.revocations).toEqual(['key-1']);
      expect(backend.listReads).toEqual(['bob', 'bob']);
    });

    it('removes only the selected inactive account history entry', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(false, false, [makeKey(1, 'revoked'), makeKey(2), makeKey(3, 'expired')]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      const remove = page.getByRole('button', { name: 'users.apiKeys.removeHistoryNamed:Worker 1 (invk_0000001)' });
      await expect.element(remove).toBeEnabled();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.removeHistoryNamed:Worker 2 (invk_0000002)' }))
        .not.toBeInTheDocument();
      await remove.click();
      const confirm = page.getByRole('alertdialog');
      await confirm.getByRole('button', { name: 'common.cancel' }).click();
      await expect.element(confirm).not.toBeInTheDocument();
      expect(backend.removals).toEqual([]);
      await remove.click();
      await confirm.getByRole('button', { name: 'users.apiKeys.removeHistory' }).click();
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(remove).not.toBeInTheDocument();
      await expect.element(page.getByText('Worker 1', { exact: true })).not.toBeInTheDocument();
      await expect.element(page.getByRole('heading', { name: 'users.apiKeys.history' })).toHaveFocus();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 2 (invk_0000002)' }))
        .toBeEnabled();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.removeHistoryNamed:Worker 3 (invk_0000003)' }))
        .toBeEnabled();
      expect(backend.removals).toEqual(['key-1']);
      expect(backend.revocations).toEqual([]);
      expect(backend.listReads).toEqual(['bob', 'bob']);
    });

    it('discards management data after a forbidden revocation', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      backend.rejectRevoke();
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      const revoke = page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 1 (invk_0000001)' });
      await revoke.click();
      await page.getByRole('alertdialog').getByRole('button', { name: 'users.apiKeys.revoke' }).click();
      await expect.element(page.getByText('users.apiKeys.errorForbidden')).toBeVisible();
      expect(document.body.textContent).not.toContain('refused');
      await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
      await expect.element(page.getByText('invk_0000001', { exact: true })).not.toBeInTheDocument();
      await expect.element(permissionSwitch()).not.toBeInTheDocument();
      await expect.element(revoke).not.toBeInTheDocument();
      expect(backend.revocations).toEqual(['key-1']);
      expect(backend.listReads).toEqual(['bob']);
    });

    it('does not retry a revocation whose response failed after committing', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1, 'expired')]);
      backend.loseRevokeResponse();
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      const revoke = page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 1 (invk_0000001)' });
      await revoke.click();
      await page.getByRole('alertdialog').getByRole('button', { name: 'users.apiKeys.revoke' }).click();
      await expect.element(page.getByText('users.apiKeys.revokeFailed')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.errorUnavailable')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      await expect.element(revoke).not.toBeInTheDocument();
      expect(backend.revocations).toEqual(['key-1']);
      expect(backend.listReads).toEqual(['bob', 'bob']);
    });

    it('discards permission and history when a history read is forbidden', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      backend.failNextList();
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await expect.element(page.getByText('users.apiKeys.historyFailed')).toBeVisible();
      backend.forbidHistory();
      await page.getByRole('button', { name: 'common.retry' }).click();
      await expect.element(page.getByText('users.apiKeys.errorForbidden')).toBeVisible();
      await expect.element(permissionSwitch()).not.toBeInTheDocument();
      await expect.element(page.getByText('invk_0000001', { exact: true })).not.toBeInTheDocument();
      expect(backend.listReads).toEqual(['bob', 'bob']);
      expect(backend.changes).toEqual([]);
      expect(backend.revocations).toEqual([]);
    });

    it('offers a history retry after a failed read and shows an empty state', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true);
      backend.failNextList();
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(page.getByText('users.apiKeys.historyFailed')).toBeVisible();
      await page.getByRole('button', { name: 'common.retry' }).click();
      await expect.element(page.getByText('users.apiKeys.empty')).toBeVisible();
      expect(backend.listReads).toEqual(['bob', 'bob']);
      expect(backend.revocations).toEqual([]);
    });

    it('refreshes credential history when permission is withdrawn', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(page.getByText('users.apiKeys.status.active')).toBeVisible();
      await expect.element(permissionSwitch()).toBeChecked();
      await togglePermission();
      await page.getByRole('alertdialog').getByRole('button', { name: 'users.apiKeys.withdraw' }).click();
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      await expect.element(permissionSwitch()).not.toBeChecked();
      expect(backend.changes).toEqual([{ userId: 'bob', allowed: false }]);
      expect(backend.listReads).toEqual(['bob', 'bob']);
    });

    it('reconciles committed permission withdrawal after a lost response without reviving keys', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, false, [makeKey(1)]);
      backend.loseChangeResponse();
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await expect.element(page.getByText('users.apiKeys.status.active')).toBeVisible();
      await togglePermission();
      const confirm = page.getByRole('alertdialog');
      await confirm.getByRole('button', { name: 'users.apiKeys.withdraw' }).click();
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(page.getByText('users.apiKeys.changeFailed')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.errorUnavailable')).toBeVisible();
      await expect.element(permissionSwitch()).not.toBeChecked();
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      expect(backend.changes).toEqual([{ userId: 'bob', allowed: false }]);
      expect(backend.reads).toEqual(['bob', 'bob']);
      expect(backend.listReads).toEqual(['bob', 'bob']);

      await togglePermission();
      await expect.element(permissionSwitch()).toBeChecked();
      await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.changeFailed')).not.toBeInTheDocument();
      await expect
        .element(page.getByRole('button', { name: 'users.apiKeys.revokeNamed:Worker 1 (invk_0000001)' }))
        .not.toBeInTheDocument();
      expect(backend.changes).toEqual([
        { userId: 'bob', allowed: false },
        { userId: 'bob', allowed: true },
      ]);
      expect(backend.reads).toEqual(['bob', 'bob', 'bob']);
      expect(backend.listReads).toEqual(['bob', 'bob', 'bob']);
      expect(backend.revocations).toEqual([]);
    });

    it('loads only the selected account and grants access from server-confirmed state', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(false);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await expect.element(page.getByRole('button', { name: 'users.apiKeys.manageNamed:Bob' })).toBeVisible();
      expect(backend.reads).toEqual([]);
      await openBob();
      await expect.element(permissionSwitch()).not.toBeChecked();
      await togglePermission();
      await expect.element(permissionSwitch()).toBeChecked();
      expect(backend.changes).toEqual([{ userId: 'bob', allowed: true }]);
      expect(backend.reads).toEqual(['bob', 'bob']);
    });

    it('requires confirmation before permanently withdrawing permission', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).toBeChecked();
      await togglePermission();
      const confirm = page.getByRole('alertdialog');
      await expect.element(confirm).toHaveAccessibleDescription('users.apiKeys.withdrawBody:Bob');
      await expect.element(confirm.getByRole('button', { name: 'common.cancel' })).toHaveFocus();
      await confirm.getByRole('button', { name: 'common.cancel' }).click();
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(permissionSwitch()).toBeChecked();
      expect(backend.changes).toEqual([]);
      await togglePermission();
      await confirm.getByRole('button', { name: 'users.apiKeys.withdraw' }).click();
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(permissionSwitch()).not.toBeChecked();
      expect(backend.changes).toEqual([{ userId: 'bob', allowed: false }]);
    });

    it('offers a retry after a failed permission read, without exposing an editable default', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(true, true);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(page.getByText('users.apiKeys.loadFailed')).toBeVisible();
      await expect.element(permissionSwitch()).not.toBeInTheDocument();
      await page.getByRole('button', { name: 'common.retry' }).click();
      await expect.element(permissionSwitch()).toBeChecked();
      expect(backend.reads).toEqual(['bob', 'bob']);
      expect(backend.changes).toEqual([]);
    });

    it('reloads actual permission after a non-authorization failure without retrying the mutation', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(false);
      backend.rejectChange(503);
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).not.toBeChecked();
      await togglePermission();
      await expect.element(page.getByText('users.apiKeys.changeFailed')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.errorUnavailable')).toBeVisible();
      await expect.element(permissionSwitch()).not.toBeChecked();
      expect(backend.changes).toEqual([{ userId: 'bob', allowed: true }]);
      expect(backend.reads).toEqual(['bob', 'bob']);
    });

    it('discards management data after a forbidden permission change', async () => {
      signedIn.apiKeys = { maxLifetimeDays: 90 };
      const backend = servePermission(false);
      backend.rejectChange();
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();
      await openBob();
      await expect.element(permissionSwitch()).not.toBeChecked();
      await togglePermission();
      await expect.element(page.getByText('users.apiKeys.errorForbidden')).toBeVisible();
      expect(document.body.textContent).not.toContain('refused');
      await expect.element(permissionSwitch()).not.toBeInTheDocument();
      expect(backend.changes).toEqual([{ userId: 'bob', allowed: true }]);
      expect(backend.reads).toEqual(['bob']);
    });
  });

  it('names the page once, with the account count above the directory', async () => {
    await renderPage();

    await expect.element(page.getByText('users.accountCount:1')).toBeVisible();
    expect([...host.querySelectorAll('h1, h2, h3, h4, h5, h6')].map((heading) => heading.textContent)).toEqual([
      'users.title',
    ]);
    expect(host.textContent?.match(/users\.title/g)).toHaveLength(1);
    await expect.element(page.getByText('users.description')).toBeVisible();
    await expect.element(page.getByRole('button', { name: 'users.addUser' })).toBeVisible();
  });

  it('describes the page once while the directory loads, with no count yet', async () => {
    directory.loads.push(() => new Promise(() => {}));
    await renderPage();

    await expect.element(page.getByRole('button', { name: 'users.addUser' })).toBeVisible();
    expect(host.textContent?.match(/users\.description/g)).toHaveLength(1);
    expect(host.textContent).not.toContain('users.accountCount');
    expect(host.querySelector('table')).toBeNull();
  });

  it('offers a retry when the directory fails to load, then shows the count', async () => {
    directory.loads.push(() => Promise.reject(new Error('Backend offline')));
    await renderPage();

    await expect.element(page.getByText('Backend offline')).toBeVisible();
    expect(host.textContent).not.toContain('users.accountCount');
    await page.getByRole('button', { name: 'common.retry' }).click();

    await expect.element(page.getByText('users.accountCount:1')).toBeVisible();
    expect(host.textContent).not.toContain('Backend offline');
  });

  it('offers the work of single-user mode to an administrator until it is transferred', async () => {
    Object.assign(systemWork, { boards: 2, projects: 1, wildcardsInUse: 1 });
    await renderPage();

    const banner = page.getByRole('region', { name: 'users.singleUserWork.title' });
    await expect.element(banner).toBeVisible();
    await banner.getByRole('button', { name: 'users.singleUserWork.transfer' }).click();
    const dialog = page.getByRole('alertdialog');
    await expect.element(dialog.getByText('users.singleUserWork.kinds.projects:1')).toBeVisible();
    await expect.element(dialog.getByText('users.singleUserWork.kinds.boards:2')).toBeVisible();
    await expect.element(dialog).toHaveAccessibleDescription(/users\.singleUserWork\.returnLater/);
    expect(systemWork.transfers).toBe(0);

    await dialog.getByRole('button', { name: 'users.singleUserWork.transfer' }).click();

    await expect.element(banner).not.toBeInTheDocument();
    expect(systemWork.transfers).toBe(1);
    // What stayed behind because the administrator already uses its name is said, with how to take it.
    await expect.element(page.getByText('users.singleUserWork.skipped.wildcards:1')).toBeVisible();
  });

  it('closes the dialog without waiting for the rest of the app to reload', async () => {
    // A failed transfer keeps the banner, and with it the dialog, mounted.
    Object.assign(systemWork, { fails: new Error('Transfer refused'), projects: 1 });
    let otherLoads = 0;
    const Other = () => {
      // Its first load answers; a reload after the transfer never does.
      useQuery({
        queryFn: () => (++otherLoads === 1 ? Promise.resolve(1) : new Promise<number>(() => {})),
        queryKey: ['other'],
      });
      return null;
    };
    await renderPage(<Other />);

    const banner = page.getByRole('region', { name: 'users.singleUserWork.title' });
    await banner.getByRole('button', { name: 'users.singleUserWork.transfer' }).click();
    await page.getByRole('alertdialog').getByRole('button', { name: 'users.singleUserWork.transfer' }).click();

    await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
    expect(otherLoads).toBe(2);
    await expect.element(banner).toBeVisible();
  });

  it('says nothing was left when another administrator took the work first', async () => {
    systemWork.projects = 1;
    await renderPage();

    const banner = page.getByRole('region', { name: 'users.singleUserWork.title' });
    await banner.getByRole('button', { name: 'users.singleUserWork.transfer' }).click();
    systemWork.projects = 0;
    await page.getByRole('alertdialog').getByRole('button', { name: 'users.singleUserWork.transfer' }).click();

    await expect.element(page.getByText('users.singleUserWork.nothingLeft')).toBeVisible();
    expect(host.textContent).not.toContain('users.singleUserWork.transferred');
    await expect.element(banner).not.toBeInTheDocument();
  });

  it('keeps the banner and reports the error when a transfer fails', async () => {
    Object.assign(systemWork, { fails: new Error('Transfer refused'), projects: 1 });
    await renderPage();

    const banner = page.getByRole('region', { name: 'users.singleUserWork.title' });
    await banner.getByRole('button', { name: 'users.singleUserWork.transfer' }).click();
    await page.getByRole('alertdialog').getByRole('button', { name: 'users.singleUserWork.transfer' }).click();

    await expect.element(page.getByText('Transfer refused')).toBeVisible();
    await expect.element(page.getByText('users.singleUserWork.couldNotTransfer')).toBeVisible();
    await expect.element(banner).toBeVisible();
  });

  it('explains a refused transfer in the interface language, not the server text', async () => {
    Object.assign(systemWork, {
      fails: new ApiError('A job from single-user mode is still running', 409),
      projects: 1,
    });
    await renderPage();

    const banner = page.getByRole('region', { name: 'users.singleUserWork.title' });
    await banner.getByRole('button', { name: 'users.singleUserWork.transfer' }).click();
    await page.getByRole('alertdialog').getByRole('button', { name: 'users.singleUserWork.transfer' }).click();

    await expect.element(page.getByText('users.singleUserWork.conflict')).toBeVisible();
    expect(host.textContent).not.toContain('still running');
  });

  it('shows no banner when nothing is waiting', async () => {
    await renderPage();

    await expect.element(page.getByText('users.accountCount:1')).toBeVisible();
    expect(systemWork.reads).toBe(1);
    expect(host.textContent).not.toContain('users.singleUserWork');
  });

  it('never asks about the work for an account that is not an administrator', async () => {
    systemWork.projects = 1;
    signedIn.user = { ...admin, is_admin: false, user_id: 'bob' };
    await renderPage();

    await expect.element(page.getByText('users.adminOnly')).toBeVisible();
    expect(systemWork.reads).toBe(0);
    expect(host.textContent).not.toContain('users.singleUserWork');
  });

  describe('usernames and emails', () => {
    const bob = { ...admin, email: 'bob@example.com', is_admin: false, user_id: 'bob', username: 'Bob' };
    const eve = { ...admin, email: 'eve@example.com', is_admin: false, user_id: 'eve', username: null };
    const noEmail = { ...admin, email: null, is_admin: false, user_id: 'kim', username: 'Kim' };

    const openEdit = async (name: string) => {
      await page.getByRole('button', { name: `users.editUserNamed:${name}` }).click();
    };

    it('lists both, shows an account without a username by its email, and an empty email as a dash', async () => {
      directory.loads.push(() => Promise.resolve([admin, eve, noEmail]));
      await renderPage();

      await expect.element(page.getByText('Kim')).toBeVisible();
      const table = host.querySelector('table')!;
      const nameAndEmail = [...table.querySelectorAll('tbody tr')].map((row) => {
        const cells = row.querySelectorAll('td');

        return [cells[0]?.querySelector('p')?.textContent, cells[1]?.textContent];
      });

      // A missing username or email is a dash; the account is still named by its email where it needs a name.
      expect(nameAndEmail).toEqual([
        ['Ada', 'ada@example.com'],
        ['—', 'eve@example.com'],
        ['Kim', '—'],
      ]);
      await expect.element(page.getByRole('button', { name: 'users.editUserNamed:eve@example.com' })).toBeVisible();
      expect([...table.querySelectorAll('thead th')].slice(0, 2).map((header) => header.textContent)).toEqual([
        'users.username',
        'users.email',
      ]);
    });

    it('sends only what changed when editing, and null for an email that was cleared', async () => {
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();

      await openEdit('Bob');
      await expect.element(page.getByRole('textbox', { name: 'users.username' })).toHaveValue('Bob');
      await expect.element(page.getByRole('textbox', { name: 'users.emailOptional' })).toHaveValue('bob@example.com');
      await userEvent.fill(page.getByRole('textbox', { name: 'users.emailOptional' }), '');
      await page.getByRole('button', { name: 'users.saveChanges' }).click();

      await expect.poll(() => accounts.updateUser.mock.calls).toEqual([['bob', { email: null }]]);
    });

    it.each([
      { change: 'Robert', expected: { username: 'Robert' }, name: 'a changed username alone' },
      { change: '', expected: { username: null }, name: 'a cleared username as null' },
    ])('sends $name', async ({ change, expected }) => {
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();

      await openEdit('Bob');
      await userEvent.fill(page.getByRole('textbox', { name: 'users.username' }), change);
      await page.getByRole('button', { name: 'users.saveChanges' }).click();

      await expect.poll(() => accounts.updateUser.mock.calls).toEqual([['bob', expected]]);
    });

    it('keeps an account from losing both, and from a username with an @', async () => {
      directory.loads.push(() => Promise.resolve([admin, bob]));
      await renderPage();

      await openEdit('Bob');
      await userEvent.fill(page.getByRole('textbox', { name: 'users.username' }), '');
      await userEvent.fill(page.getByRole('textbox', { name: 'users.emailOptional' }), '');
      await page.getByRole('button', { name: 'users.saveChanges' }).click();
      await expect.element(page.getByText('Enter a username, an email, or both.')).toBeVisible();

      await userEvent.fill(page.getByRole('textbox', { name: 'users.username' }), 'bob@example.com');
      await page.getByRole('button', { name: 'users.saveChanges' }).click();
      await expect
        .element(page.getByText("A username can't contain @. Enter an address as the email instead."))
        .toBeVisible();
      expect(accounts.updateUser).not.toHaveBeenCalled();
    });

    it.each([
      { email: '', expected: { email: null, username: 'Kim' }, name: 'a username alone', username: 'Kim' },
      {
        email: 'kim@example.com',
        expected: { email: 'kim@example.com', username: null },
        name: 'an email alone',
        username: '',
      },
    ])('creates an account with $name', async ({ email, expected, username }) => {
      await renderPage();

      await page.getByRole('button', { name: 'users.addUser' }).click();
      await userEvent.fill(page.getByRole('textbox', { name: 'users.username' }), username);
      await userEvent.fill(page.getByRole('textbox', { name: 'users.emailOptional' }), email);
      await userEvent.fill(page.getByLabelText('users.password', { exact: true }), 'pw');
      await page.getByRole('button', { name: 'users.createUser' }).click();

      await expect
        .poll(() => accounts.createUser.mock.calls)
        .toEqual([[{ ...expected, is_admin: false, password: 'pw' }]]);
    });
  });
});
