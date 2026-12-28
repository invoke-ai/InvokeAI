/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type * as ApiModule from '@features/identity/data/api';
import type * as SessionModule from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
import { ApiError } from '@platform/transport/http';
import { AppToaster, toaster } from '@platform/ui/toaster';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

const mocks = vi.hoisted(() => ({
  createUser: vi.fn(),
  identities: [] as { identity_id: string; subject: string }[],
  linkUserIdentity: vi.fn(),
  listFails: false,
  oidc: null as { displayName: string | null } | null,
  proxyAuthEnabled: false,
  request: null as Promise<unknown> | null,
  unlinkUserIdentity: vi.fn(),
  updateManagedUser: vi.fn(),
}));
vi.mock('@features/identity/session', async (importOriginal) => ({
  ...(await importOriginal<typeof SessionModule>()),
  updateManagedUser: mocks.updateManagedUser,
  useAuthSession: () => ({
    oidc: mocks.oidc,
    proxyAuthEnabled: mocks.proxyAuthEnabled,
    strictPasswordChecking: false,
    user: { user_id: 'ada' },
  }),
}));
vi.mock('@features/identity/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ApiModule>()),
  createUser: mocks.createUser,
  linkUserIdentity: mocks.linkUserIdentity,
  listUserIdentities: () =>
    (mocks.request = mocks.listFails
      ? Promise.reject(new Error('offline'))
      : Promise.resolve(mocks.identities.map((identity) => ({ ...identity, provider: 'proxy' })))),
  unlinkUserIdentity: mocks.unlinkUserIdentity,
}));
const translation = vi.hoisted(() => ({
  t: (key: string, values?: { host?: string; name?: string }) => {
    const detail = values?.name ?? values?.host;

    return detail === undefined ? key : `${key}:${detail}`;
  },
}));
vi.mock('react-i18next', () => ({ useTranslation: () => translation }));

import { UserFormDialog, type UserFormTarget } from './UserFormDialog';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const userFor = (userId: string, email: string) => ({
  created_at: '2026-01-01T00:00:00Z',
  email,
  has_password: true,
  is_active: true,
  is_admin: userId === 'ada',
  last_login_at: null,
  updated_at: '2026-01-01T00:00:00Z',
  user_id: userId,
  username: null,
});

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(mocks, { identities: [], listFails: false, oidc: null, proxyAuthEnabled: false });
  mocks.createUser.mockReset().mockResolvedValue(userFor('new', 'new@example.com'));
  mocks.linkUserIdentity.mockReset();
  mocks.unlinkUserIdentity.mockReset().mockResolvedValue(undefined);
  mocks.updateManagedUser.mockReset().mockResolvedValue(userFor('bob', 'bob@example.com'));
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  toaster.remove();
  await act(() => root.unmount());
  host.remove();
});

const renderDialog = (target: UserFormTarget) =>
  act(() =>
    root.render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ChakraProvider value={system}>
          <UserFormDialog target={target} onClose={() => undefined} onSaved={() => undefined} />
          <AppToaster />
        </ChakraProvider>
      </QueryClientProvider>
    )
  );

const emailField = () => page.getByRole('textbox', { name: 'users.emailOptional' });

describe('UserFormDialog', () => {
  it('sends only a changed email when editing, and warns that it ends the account sessions', async () => {
    await renderDialog({ mode: 'edit', user: userFor('bob', 'bob@example.com') });
    await expect.element(page.getByText('users.emailChangeHelp')).toBeVisible();

    await userEvent.fill(emailField(), 'robert@example.com');
    await userEvent.click(page.getByRole('button', { name: 'users.saveChanges' }));

    await expect.poll(() => mocks.updateManagedUser.mock.calls).toEqual([['bob', { email: 'robert@example.com' }]]);
  });

  it('requires a password when creating, unless single sign-on is enabled', async () => {
    await renderDialog({ mode: 'create' });
    await userEvent.fill(emailField(), 'new@example.com');
    await userEvent.click(page.getByRole('button', { name: 'users.createUser' }));
    await expect.element(page.getByText('Enter a password.')).toBeVisible();
    expect(mocks.createUser).not.toHaveBeenCalled();

    mocks.proxyAuthEnabled = true;
    await renderDialog({ mode: 'create' });
    await userEvent.fill(emailField(), 'new@example.com');
    await userEvent.click(page.getByRole('button', { name: 'users.createUser' }));

    await expect.poll(() => mocks.createUser.mock.calls.length).toBe(1);
    expect(mocks.createUser.mock.calls[0]![0].password).toBeUndefined();
  });

  it('still requires a password with single sign-on alone, and offers no ID to type', async () => {
    // An OIDC identity is linked with the account's password, so an account without one could never sign in.
    mocks.oidc = { displayName: 'Authelia' };
    mocks.identities = [{ identity_id: 'identity-bob', subject: 'sub-1' }];
    await renderDialog({ mode: 'create' });
    await userEvent.fill(emailField(), 'new@example.com');
    await userEvent.click(page.getByRole('button', { name: 'users.createUser' }));
    await expect.element(page.getByText('users.passwordOptionalHelp')).not.toBeInTheDocument();
    expect(mocks.createUser).not.toHaveBeenCalled();

    await renderDialog({ mode: 'edit', user: userFor('bob', 'bob@example.com') });
    await expect.element(page.getByText('sub-1', { exact: true })).toBeVisible();
    expect(page.getByRole('textbox', { name: 'users.signIns.linkLabel' }).query()).toBeNull();
  });

  it('shows linked sign-ins only with single sign-on enabled or an existing link', async () => {
    await renderDialog({ mode: 'edit', user: userFor('bob', 'bob@example.com') });
    await expect.element(page.getByText('users.emailChangeHelp')).toBeVisible();
    // The section renders nothing until its query settles, so the absence only means something afterwards.
    await act(async () => void (await mocks.request?.catch(() => undefined)));
    expect(document.body.textContent).not.toContain('users.signIns.title');

    mocks.identities = [{ identity_id: 'identity-bob', subject: 'bob' }];
    await renderDialog({ mode: 'edit', user: userFor('carol', 'carol@example.com') });
    await expect.element(page.getByText('bob', { exact: true })).toBeVisible();
  });

  it('unlinks after a confirmation that says the account is signed out everywhere', async () => {
    mocks.proxyAuthEnabled = true;
    mocks.identities = [{ identity_id: 'identity-bob', subject: 'bob' }];
    await renderDialog({ mode: 'edit', user: userFor('bob', 'bob@example.com') });

    await userEvent.click(page.getByRole('button', { name: 'users.signIns.unlinkNamed:bob' }));
    await expect.element(page.getByText('users.signIns.unlinkBody:bob')).toBeVisible();
    mocks.identities = [];
    await userEvent.click(page.getByRole('button', { name: 'users.signIns.unlink', exact: true }));

    await expect.poll(() => mocks.unlinkUserIdentity.mock.calls).toEqual([['bob', 'identity-bob']]);
    await expect.element(page.getByText('users.signIns.none')).toBeVisible();
  });

  it('links an ID and shows the server message when it belongs to another account', async () => {
    mocks.proxyAuthEnabled = true;
    await renderDialog({ mode: 'edit', user: userFor('bob', 'bob@example.com') });
    const subject = page.getByRole('textbox', { name: 'users.signIns.linkLabel' });
    const link = page.getByRole('button', { name: 'users.signIns.link', exact: true });

    mocks.linkUserIdentity.mockRejectedValueOnce(
      new ApiError(JSON.stringify({ detail: 'This ID is already linked to ada@example.com' }), 409, new Headers())
    );
    await userEvent.fill(subject, 'alice');
    await userEvent.click(link);
    await expect.element(page.getByText('This ID is already linked to ada@example.com')).toBeVisible();

    mocks.linkUserIdentity.mockResolvedValueOnce({ identity_id: 'identity-new', subject: 'carol' });
    mocks.identities = [{ identity_id: 'identity-new', subject: 'carol' }];
    await userEvent.fill(subject, 'carol');
    await userEvent.click(link);

    await expect
      .poll(() => mocks.linkUserIdentity.mock.calls)
      .toEqual([
        ['bob', 'alice'],
        ['bob', 'carol'],
      ]);
    await expect.element(page.getByText('carol', { exact: true })).toBeVisible();
  });

  it('trims only spaces and tabs from a typed ID, since any other space is part of it', async () => {
    mocks.proxyAuthEnabled = true;
    await renderDialog({ mode: 'edit', user: userFor('bob', 'bob@example.com') });
    mocks.linkUserIdentity.mockResolvedValueOnce({ identity_id: 'identity-new', subject: 'alice\u00a0' });

    await userEvent.fill(page.getByRole('textbox', { name: 'users.signIns.linkLabel' }), '  alice\u00a0 ');
    await userEvent.click(page.getByRole('button', { name: 'users.signIns.link', exact: true }));

    await expect.poll(() => mocks.linkUserIdentity.mock.calls).toEqual([['bob', 'alice\u00a0']]);
  });

  it('says so when the linked sign-ins cannot be loaded, and links with Enter', async () => {
    mocks.proxyAuthEnabled = true;
    mocks.listFails = true;
    await renderDialog({ mode: 'edit', user: userFor('bob', 'bob@example.com') });
    await expect.element(page.getByText('users.signIns.couldNotLoad')).toBeVisible();

    mocks.listFails = false;
    await userEvent.click(page.getByRole('button', { name: 'common.retry' }));
    mocks.linkUserIdentity.mockResolvedValueOnce({ identity_id: 'identity-new', subject: 'carol' });
    await userEvent.fill(page.getByRole('textbox', { name: 'users.signIns.linkLabel' }), 'carol');
    await userEvent.keyboard('{Enter}');

    await expect.poll(() => mocks.linkUserIdentity.mock.calls).toEqual([['bob', 'carol']]);
  });
});
