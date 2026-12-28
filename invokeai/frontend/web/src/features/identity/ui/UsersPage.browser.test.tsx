import type * as ApiModule from '@features/identity/data/api';
import type * as SessionModule from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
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
  has_password: true,
  updated_at: '2026-01-01T00:00:00Z',
  user_id: 'ada',
  username: 'Ada',
}));

const signedIn = vi.hoisted(() => ({ proxy: false, user: null as SessionModule.AuthSession['user'] }));
vi.mock('@features/identity/session', async (importOriginal) => {
  const original = await importOriginal<typeof SessionModule>();
  const session = (): SessionModule.AuthSession => ({
    accountEpoch: 1,
    expiredUserId: null,
    hasSingleUserWork: false,
    multiuserEnabled: true,
    phase: 'ready',
    sessionExpired: false,
    setupRequired: false,
    strictPasswordChecking: false,
    switchingAccount: false,
    externalRefusal: null,
    externalSignInPaused: false,
    signingOut: false,
    proxyAuthEnabled: signedIn.proxy,
    proxyLogoutUrl: null,
    oidc: null,
    postSignInPath: null,
    proxySignInRequired: false,
    setupIdentity: null,
    user: signedIn.user,
  });

  return { ...original, useAuthSession: session };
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

beforeEach(() => {
  signedIn.proxy = false;
  signedIn.user = admin;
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
  host.remove();
});

const renderPage = (other?: ReactNode) =>
  act(() =>
    root.render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ChakraProvider value={system}>
          <UsersPage />
          {other}
          <AppToaster />
        </ChakraProvider>
      </QueryClientProvider>
    )
  );

describe('UsersPage', () => {
  it('marks an account that only signs in through single sign-on beside its name, not under its email', async () => {
    const bob = { ...admin, email: null, has_password: false, is_admin: false, user_id: 'bob', username: 'Bob' };
    directory.loads.push(() => Promise.resolve([admin, bob]));
    signedIn.proxy = true;
    await renderPage();

    const row = page.getByRole('row').filter({ hasText: 'Bob' });
    await expect.element(row.getByText('users.signIns.onlySso')).toBeVisible();
    await expect.element(row.getByRole('cell').nth(1)).toHaveTextContent('—');
    expect(page.getByRole('row').filter({ hasText: 'Ada' }).getByText('users.signIns.onlySso').query()).toBeNull();
  });

  it('shows no single sign-on marker while sign-in through a proxy is off', async () => {
    const bob = { ...admin, email: null, has_password: false, is_admin: false, user_id: 'bob', username: 'Bob' };
    directory.loads.push(() => Promise.resolve([admin, bob]));
    await renderPage();

    await expect.element(page.getByText('Bob')).toBeVisible();
    expect(page.getByText('users.signIns.onlySso').query()).toBeNull();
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
