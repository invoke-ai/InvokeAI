import type { ApiKeyMetadata } from '@features/identity/data/apiKeyRequests';
import type * as SessionModule from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
import { personalApiKeyOwnerKey } from '@features/identity/data/personalApiKeys';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act, StrictMode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

const fixture = vi.hoisted(() => ({
  session: null as unknown as SessionModule.AuthSession,
  publish: (): void => undefined,
  apiFetch: vi.fn(),
  apiFetchJson: vi.fn(),
}));
vi.mock('@features/identity/session', async (importOriginal) => {
  const original = await importOriginal<typeof SessionModule>();
  const { useSyncExternalStore } = await import('react');
  const listeners = new Set<() => void>();
  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  };
  const snapshot = () => fixture.session;
  fixture.publish = () => {
    for (const listener of listeners) {
      listener();
    }
  };
  return {
    ...original,
    getAuthSession: snapshot,
    subscribeAuthSession: subscribe,
    useAuthSession: () => useSyncExternalStore(subscribe, snapshot),
  };
});
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  apiFetch: fixture.apiFetch,
  apiFetchJson: fixture.apiFetchJson,
}));
vi.mock('@tanstack/react-router', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useNavigate: () => vi.fn(),
}));
const clipboard = vi.hoisted(() => ({ canCopyText: () => true, copyText: vi.fn<(value: string) => Promise<void>>() }));
vi.mock('@platform/browser/clipboard', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ...clipboard,
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

import { AccountMenu } from './AccountMenu';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const user = {
  created_at: '',
  email: 'ada@example.com',
  is_active: true,
  is_admin: false,
  last_login_at: null,
  updated_at: '',
  user_id: 'ada',
  username: 'Ada',
};
const secret = `invk_${'A'.repeat(43)}`;
const metadata: ApiKeyMetadata = {
  key_id: 'key-a',
  user_id: user.user_id,
  name: 'Worker',
  key_prefix: secret.slice(0, 12),
  created_at: '2026-12-25T00:00:00Z',
  expires_at: '2027-01-24T00:00:00Z',
  last_used_at: null,
  revoked_at: null,
  status: 'active',
};
const keyPath = '/api/v1/auth/me/api-keys';
const permissionPath = '/api/v1/auth/me/api-key-permission';
let client: QueryClient;
let host: HTMLDivElement;
let root: Root;
let allowed: boolean;
let keys: ApiKeyMetadata[];
let issue: () => Promise<unknown>;
const commitIssue = () => {
  keys = [metadata];
  return { metadata, secret };
};

beforeEach(() => {
  clipboard.copyText.mockReset().mockResolvedValue(undefined);
  accountLifecycle.activate(user.user_id);
  fixture.session = {
    accountEpoch: accountLifecycle.capture().epoch,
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
  };
  fixture.publish();
  allowed = true;
  keys = [];
  issue = () => Promise.resolve(commitIssue());
  fixture.apiFetchJson.mockReset().mockImplementation((path: string, init: RequestInit) => {
    if (path === permissionPath) {
      return Promise.resolve({ allowed, user_id: user.user_id });
    }
    if (path === keyPath && init.method === 'POST') {
      return issue();
    }
    if (path === keyPath) {
      return Promise.resolve(keys);
    }
    return Promise.reject(new Error('Unexpected endpoint'));
  });
  fixture.apiFetch.mockReset().mockImplementation((path: string) => {
    const suffix = path.slice(keyPath.length + 1);
    const removing = suffix.endsWith('/history');
    const keyId = decodeURIComponent(removing ? suffix.slice(0, -'/history'.length) : suffix);
    const key = keys.find((item) => item.key_id === keyId);
    if (!key || (!removing && key.status === 'revoked')) {
      return Promise.reject(new ApiError('Missing key', 404));
    }
    if (removing && key.status === 'active') {
      return Promise.reject(new ApiError('Active key', 409));
    }
    keys = removing
      ? keys.filter((item) => item.key_id !== keyId)
      : keys.map((item) =>
          item.key_id === keyId ? { ...item, status: 'revoked', revoked_at: '2026-12-25T01:00:00Z' } : item
        );
    return Promise.resolve(new Response(null, { status: 204 }));
  });
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  client.clear();
  accountLifecycle.invalidate();
  host.remove();
});

const renderMenu = () =>
  act(() =>
    root.render(
      <StrictMode>
        <ChakraProvider value={system}>
          <QueryClientProvider client={client}>
            <AccountMenu />
          </QueryClientProvider>
        </ChakraProvider>
      </StrictMode>
    )
  );
const menuTrigger = () => host.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]')!;
const menuItem = () => page.getByRole('menuitem', { name: 'users.apiKeys.personalTitle' });
const open = async () => {
  await act(() => userEvent.click(menuTrigger()));
  await act(() => userEvent.click(menuItem()));
  await expect.element(page.getByRole('dialog', { name: 'users.apiKeys.personalTitle' })).toBeVisible();
};
const nameInput = () => page.getByRole('textbox', { name: 'users.apiKeys.createName' });
const submit = () => page.getByRole('button', { name: 'users.apiKeys.create', exact: true });
const disclosure = () => page.getByRole('textbox', { name: 'users.apiKeys.secretLabel' });
const postCount = () =>
  fixture.apiFetchJson.mock.calls.filter(([path, init]) => path === keyPath && init.method === 'POST').length;
const enterName = async () => {
  await expect.element(submit()).toBeEnabled();
  await act(() => userEvent.fill(nameInput(), 'Worker'));
};
const close = async () => {
  await act(() => userEvent.click(page.getByRole('button', { name: 'common.close', exact: true })));
  await expect.element(page.getByRole('dialog', { name: 'users.apiKeys.personalTitle' })).not.toBeInTheDocument();
};
const assertNoCachedSecret = () => {
  expect(
    JSON.stringify(
      client
        .getQueryCache()
        .getAll()
        .map((query) => query.state.data)
    )
  ).not.toContain(secret);
  expect(client.getMutationCache().getAll()).toEqual([]);
};

describe('personal API-key management', () => {
  it('does not request credentials until opened and hides the entry when disabled', async () => {
    fixture.session = { ...fixture.session, apiKeys: undefined };
    await renderMenu();
    await act(() => userEvent.click(menuTrigger()));
    await expect.element(menuItem()).not.toBeInTheDocument();
    expect(fixture.apiFetchJson).not.toHaveBeenCalled();
  });

  it('creates once by keyboard, restores focus through disclosure and revocation, and purges metadata on close', async () => {
    await renderMenu();
    expect(fixture.apiFetchJson).not.toHaveBeenCalled();
    await open();
    await enterName();
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(disclosure()).toHaveValue(secret);
    await expect.element(page.getByRole('heading', { name: 'users.apiKeys.secretTitle' })).toHaveFocus();
    expect(postCount()).toBe(1);
    assertNoCachedSecret();
    const heading = page.getByRole('heading', { name: 'users.apiKeys.history' });
    const dismiss = page.getByRole('button', { name: 'users.apiKeys.secretDismiss' });
    await act(() => (dismiss.element() as HTMLButtonElement).focus());
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(disclosure()).not.toBeInTheDocument();
    await expect.element(heading).toHaveFocus();
    const revoke = page.getByRole('button', { name: 'users.apiKeys.revokeNamed' });
    const confirm = page.getByRole('alertdialog');
    const cancel = confirm.getByRole('button', { name: 'common.cancel' });
    const commit = confirm.getByRole('button', { name: 'users.apiKeys.revoke' });
    await expect.element(revoke).toBeEnabled();
    await act(() => (revoke.element() as HTMLButtonElement).focus());
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(cancel).toHaveFocus();
    await act(() => userEvent.keyboard('{Escape}'));
    await expect.element(confirm).not.toBeInTheDocument();
    await expect.element(revoke).toHaveFocus();
    expect(fixture.apiFetch).not.toHaveBeenCalled();
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(cancel).toHaveFocus();
    await act(() => userEvent.keyboard('{Tab}'));
    await expect.element(commit).toHaveFocus();
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.element(confirm).not.toBeInTheDocument();
    await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
    await expect.element(heading).toHaveFocus();
    expect(fixture.apiFetch).toHaveBeenCalledTimes(1);
    await close();
    expect(client.getQueriesData({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) })).toEqual([]);
    await vi.waitFor(() => expect(document.activeElement).toBe(menuTrigger()));
  });

  it.each([false, true])(
    'removes only inactive history without creation permission (lost response: %s)',
    async (lostResponse) => {
      allowed = false;
      keys = [
        metadata,
        { ...metadata, key_id: 'old-key', name: 'Old Worker', status: 'revoked', revoked_at: metadata.created_at },
      ];
      if (lostResponse) {
        fixture.apiFetch.mockImplementationOnce(() => {
          keys = keys.filter((key) => key.key_id !== 'old-key');
          return Promise.reject(new ApiError(secret, 503));
        });
      }
      await renderMenu();
      await open();
      const remove = page.getByRole('button', { name: 'users.apiKeys.removeHistoryNamed' });
      const confirm = page.getByRole('alertdialog');
      await expect.element(remove).toBeVisible();
      await act(() => userEvent.click(remove));
      await expect.element(confirm).toBeVisible();
      await act(() => userEvent.click(confirm.getByRole('button', { name: 'common.cancel' })));
      await expect.element(confirm).not.toBeInTheDocument();
      expect(fixture.apiFetch).not.toHaveBeenCalled();
      await act(() => userEvent.click(remove));
      await act(() => userEvent.click(confirm.getByRole('button', { name: 'users.apiKeys.removeHistory' })));
      await expect.element(confirm).not.toBeInTheDocument();
      await expect.element(page.getByText('Old Worker', { exact: true })).not.toBeInTheDocument();
      await expect.element(page.getByText('Worker', { exact: true })).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.status.active')).toBeVisible();
      await expect.element(remove).not.toBeInTheDocument();
      await expect.element(page.getByRole('heading', { name: 'users.apiKeys.history' })).toHaveFocus();
      expect(fixture.apiFetch).toHaveBeenCalledExactlyOnceWith(
        `${keyPath}/old-key/history`,
        expect.objectContaining({ method: 'DELETE' })
      );
      if (lostResponse) {
        await expect.element(page.getByText('users.apiKeys.removeHistoryFailed')).toBeVisible();
        await expect.element(page.getByText('users.apiKeys.errorUnavailable')).toBeVisible();
        expect(document.body.textContent).not.toContain(secret);
      }
      await close();
      await open();
      await expect.element(page.getByText('Worker', { exact: true })).toBeVisible();
      await expect.element(remove).not.toBeInTheDocument();
    }
  );

  it.each([false, true])('revokes only the selected credential (lost response: %s)', async (lostResponse) => {
    keys = [metadata, { ...metadata, key_id: 'key-b', name: 'Second Worker', key_prefix: 'invk_BBBBBBB' }];
    if (lostResponse) {
      fixture.apiFetch.mockImplementationOnce((path: string) => {
        if (path !== `${keyPath}/key-b`) {
          return Promise.reject(new ApiError('Unexpected key', 404));
        }
        keys = keys.map((key) =>
          key.key_id === 'key-b' ? { ...key, status: 'revoked', revoked_at: metadata.created_at } : key
        );
        return Promise.reject(new ApiError(secret, 503));
      });
    }
    await renderMenu();
    await open();
    const actions = page.getByRole('button', { name: 'users.apiKeys.revokeNamed' });
    await expect.element(actions.nth(1)).toBeEnabled();
    await act(() => userEvent.click(actions.nth(1)));
    await act(() =>
      userEvent.click(page.getByRole('alertdialog').getByRole('button', { name: 'users.apiKeys.revoke' }))
    );
    await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
    await expect.element(page.getByText('users.apiKeys.status.active')).toBeVisible();
    await expect.element(actions.nth(0)).toBeEnabled();
    await expect.element(actions.nth(1)).not.toBeInTheDocument();
    expect(keys.map(({ key_id, status }) => [key_id, status])).toEqual([
      ['key-a', 'active'],
      ['key-b', 'revoked'],
    ]);
    expect(fixture.apiFetch).toHaveBeenCalledExactlyOnceWith(
      `${keyPath}/key-b`,
      expect.objectContaining({ method: 'DELETE' })
    );
    if (lostResponse) {
      await expect.element(page.getByText('users.apiKeys.revokeFailed')).toBeVisible();
      await expect.element(page.getByText('users.apiKeys.errorUnavailable')).toBeVisible();
      expect(document.body.textContent).not.toContain(secret);
    }
  });

  it('shows history but no creation form when permission is denied', async () => {
    allowed = false;
    keys = [{ ...metadata, status: 'revoked', revoked_at: metadata.created_at }];
    await renderMenu();
    await open();
    await expect.element(page.getByText('users.apiKeys.creationNotAllowed')).toBeVisible();
    await expect.element(page.getByText('Worker', { exact: true })).toBeVisible();
    await expect.element(submit()).not.toBeInTheDocument();
    expect(postCount()).toBe(0);
  });

  it('reconciles a committed creation with a lost response without retrying or revealing diagnostics', async () => {
    issue = () => {
      commitIssue();
      return Promise.reject(new ApiError(secret, 503));
    };
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await expect.element(page.getByText('users.apiKeys.createUncertain')).toBeVisible();
    await expect.element(page.getByText('Worker', { exact: true })).toBeVisible();
    expect(postCount()).toBe(1);
    await expect.element(disclosure()).not.toBeInTheDocument();
    expect(document.body.textContent).not.toContain(secret);
    assertNoCachedSecret();
  });

  it('re-establishes read access after refused creation only through an explicit permission check', async () => {
    issue = () => {
      allowed = false;
      return Promise.reject(new ApiError(secret, 403));
    };
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await expect.element(page.getByText('users.apiKeys.errorForbidden')).toBeVisible();
    await act(() => userEvent.click(page.getByRole('button', { name: 'users.apiKeys.recheck' })));
    await expect.element(page.getByText('users.apiKeys.creationNotAllowed')).toBeVisible();
    expect(postCount()).toBe(1);
    await expect.element(disclosure()).not.toBeInTheDocument();
  });

  it('discards issuance that completes after the dialog closes even if transport ignores cancellation', async () => {
    let resolve!: (result: unknown) => void;
    issue = () =>
      new Promise((complete) => {
        resolve = complete;
      });
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await vi.waitFor(() => expect(postCount()).toBe(1));
    await close();
    await act(() => resolve(commitIssue()));
    await expect.element(disclosure()).not.toBeInTheDocument();
    expect(client.getQueriesData({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) })).toEqual([]);
    assertNoCachedSecret();
    await open();
    await expect.element(page.getByText('Worker', { exact: true })).toBeVisible();
    await expect.element(disclosure()).not.toBeInTheDocument();
  });

  it('removes a disclosed key on locally observed permission withdrawal and never restores it', async () => {
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await expect.element(disclosure()).toHaveValue(secret);
    allowed = false;
    keys = [{ ...metadata, status: 'revoked', revoked_at: metadata.created_at }];
    await act(() => client.invalidateQueries({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) }));
    await expect.element(page.getByText('users.apiKeys.creationNotAllowed')).toBeVisible();
    await expect.element(disclosure()).not.toBeInTheDocument();
    allowed = true;
    await act(() => client.invalidateQueries({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) }));
    await expect.element(submit()).toBeEnabled();
    await expect.element(disclosure()).not.toBeInTheDocument();
  });

  it('blocks a stale clipboard action synchronously on permission loss and restores focus', async () => {
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await expect.element(disclosure()).toHaveValue(secret);
    const button = page.getByRole('button', { name: 'users.apiKeys.secretCopy' }).element() as HTMLButtonElement;
    await act(() => button.focus());
    allowed = false;
    await act(() => {
      client.setQueryData([...personalApiKeyOwnerKey(accountLifecycle.capture()), 'permission'], {
        allowed: false,
        user_id: user.user_id,
      });
      button.click();
    });
    expect(clipboard.copyText).not.toHaveBeenCalled();
    await expect.element(disclosure()).not.toBeInTheDocument();
    await expect.element(page.getByRole('heading', { name: 'users.apiKeys.history' })).toHaveFocus();
    assertNoCachedSecret();
  });

  it.each(['revoked', 'expired', 'invalidated', 'removed'] as const)(
    'retires an existing disclosure when history confirms the key is %s',
    async (status) => {
      await renderMenu();
      await open();
      await enterName();
      await act(() => userEvent.click(submit()));
      await expect.element(disclosure()).toHaveValue(secret);
      const historyKey = [...personalApiKeyOwnerKey(accountLifecycle.capture()), 'keys'];
      const other: ApiKeyMetadata = { ...metadata, key_id: 'other', name: 'Other Worker', key_prefix: 'invk_BBBBBBB' };
      keys = [metadata, other];
      await act(() => client.invalidateQueries({ queryKey: historyKey }));
      await expect.element(disclosure()).toHaveValue(secret);
      const button = page.getByRole('button', { name: 'users.apiKeys.secretCopy' }).element() as HTMLButtonElement;
      await act(() => button.focus());
      keys =
        status === 'removed'
          ? [other]
          : [{ ...metadata, status, revoked_at: status === 'revoked' ? metadata.created_at : null }, other];
      await act(() => {
        client.setQueryData(historyKey, keys);
        button.click();
      });
      expect(clipboard.copyText).not.toHaveBeenCalled();
      await expect.element(disclosure()).not.toBeInTheDocument();
      await expect.element(page.getByRole('heading', { name: 'users.apiKeys.history' })).toHaveFocus();
      await expect.element(page.getByText('Other Worker', { exact: true })).toBeVisible();
      await expect.element(submit()).toBeEnabled();
      assertNoCachedSecret();
      // Even a later successful active snapshot cannot resurrect a retired disclosure.
      keys = [metadata, other];
      await act(() => client.invalidateQueries({ queryKey: historyKey }));
      await expect.element(disclosure()).not.toBeInTheDocument();
    }
  );

  it('does not disclose a credential already revoked during post-creation reconciliation', async () => {
    issue = () => {
      const created = commitIssue();
      keys = [{ ...metadata, status: 'revoked', revoked_at: metadata.created_at }];
      return Promise.resolve(created);
    };
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await expect.element(page.getByText('users.apiKeys.createUncertain')).toBeVisible();
    await expect.element(page.getByText('users.apiKeys.status.revoked')).toBeVisible();
    await expect.element(disclosure()).not.toBeInTheDocument();
    expect(postCount()).toBe(1);
    assertNoCachedSecret();
  });

  it('does not disclose a pending issuance after permission was withdrawn and then restored', async () => {
    let resolve!: (result: unknown) => void;
    issue = () =>
      new Promise((complete) => {
        resolve = complete;
      });
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await vi.waitFor(() => expect(postCount()).toBe(1));
    allowed = false;
    await act(() => client.invalidateQueries({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) }));
    await expect.element(page.getByText('users.apiKeys.creationNotAllowed')).toBeVisible();
    allowed = true;
    await act(() => client.invalidateQueries({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) }));
    await act(() => resolve(commitIssue()));
    await expect.element(page.getByText('users.apiKeys.createUncertain')).toBeVisible();
    await expect.element(disclosure()).not.toBeInTheDocument();
    expect(postCount()).toBe(1);
    assertNoCachedSecret();
  });

  it('discards late issuance after account rotation without retaining the old account cache', async () => {
    let resolve!: (result: unknown) => void;
    issue = () =>
      new Promise((complete) => {
        resolve = complete;
      });
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await vi.waitFor(() => expect(postCount()).toBe(1));
    const oldOwner = accountLifecycle.capture();
    await act(() => {
      const next = accountLifecycle.activate('other-account');
      fixture.session = { ...fixture.session, accountEpoch: next.epoch, user: { ...user, user_id: 'other-account' } };
      fixture.publish();
    });
    await act(() => resolve(commitIssue()));
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
    await expect.element(disclosure()).not.toBeInTheDocument();
    expect(client.getQueriesData({ queryKey: personalApiKeyOwnerKey(oldOwner) })).toEqual([]);
    assertNoCachedSecret();
  });

  it('closes and retires pending issuance even when feature loss and restoration are batched', async () => {
    let resolve!: (result: unknown) => void;
    issue = () =>
      new Promise((complete) => {
        resolve = complete;
      });
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await vi.waitFor(() => expect(postCount()).toBe(1));
    const signal = fixture.apiFetchJson.mock.calls.find(
      ([path, init]) => path === keyPath && init.method === 'POST'
    )?.[1]?.signal;
    expect(signal?.aborted).toBe(false);
    await act(() => {
      fixture.session = { ...fixture.session, apiKeys: undefined };
      fixture.publish();
      expect(signal?.aborted).toBe(true);
      fixture.session = { ...fixture.session, apiKeys: { maxLifetimeDays: 90 } };
      fixture.publish();
    });
    await act(() => resolve(commitIssue()));
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
    await expect.element(disclosure()).not.toBeInTheDocument();
    expect(client.getQueriesData({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) })).toEqual([]);
    assertNoCachedSecret();
    expect(postCount()).toBe(1);
  });

  it('disposes the dialog and cached metadata on local feature loss without reopening on restoration', async () => {
    await renderMenu();
    await open();
    await enterName();
    await act(() => userEvent.click(submit()));
    await expect.element(disclosure()).toHaveValue(secret);
    await act(() => {
      fixture.session = { ...fixture.session, apiKeys: undefined };
      fixture.publish();
    });
    await expect.element(disclosure()).not.toBeInTheDocument();
    expect(client.getQueriesData({ queryKey: personalApiKeyOwnerKey(accountLifecycle.capture()) })).toEqual([]);
    await act(() => {
      fixture.session = { ...fixture.session, apiKeys: { maxLifetimeDays: 90 } };
      fixture.publish();
    });
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
  });
});
