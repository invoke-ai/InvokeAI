/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type * as ApiModule from '@features/identity/data/api';
import type * as SessionModule from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
import { ApiError } from '@platform/transport/http';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

const account = vi.hoisted(() => ({
  identities: [] as unknown[],
  oidc: null as { displayName: string | null } | null,
  proxyAuthEnabled: false,
  request: null as Promise<unknown> | null,
}));
const profile = vi.hoisted(() => ({ updateOwnProfile: vi.fn() }));
const onClose = vi.fn();
vi.mock('@features/identity/session', async (importOriginal) => ({
  ...(await importOriginal<typeof SessionModule>()),
  updateOwnProfile: profile.updateOwnProfile,
  useAuthSession: () => ({
    oidc: account.oidc,
    proxyAuthEnabled: account.proxyAuthEnabled,
    strictPasswordChecking: false,
  }),
}));
vi.mock('@features/identity/data/api', async (importOriginal) => ({
  ...(await importOriginal<typeof ApiModule>()),
  listOwnIdentities: () => (account.request = Promise.resolve(account.identities)),
}));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: { host?: string; name?: string }) => {
      const value = values?.host ?? values?.name;

      return value === undefined ? key : `${key}:${value}`;
    },
  }),
}));

import { ProfileDialog } from './ProfileDialog';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const user = {
  created_at: '2026-01-01T00:00:00Z',
  email: 'ada@example.com',
  has_password: true,
  is_active: true,
  is_admin: false,
  last_login_at: null,
  updated_at: '2026-01-01T00:00:00Z',
  user_id: 'ada',
  username: 'Ada',
};

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(account, { identities: [], oidc: null, proxyAuthEnabled: false });
  onClose.mockReset();
  profile.updateOwnProfile.mockReset().mockResolvedValue(user);
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const renderDialog = (account: typeof user | (Omit<typeof user, 'email'> & { email: null })) =>
  act(() =>
    root.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <ProfileDialog isOpen user={account} onClose={onClose} />
        </QueryClientProvider>
      </ChakraProvider>
    )
  );

const identity = {
  created_at: '2026-01-01T00:00:00Z',
  email: 'alice@example.com',
  identity_id: 'identity-alice',
  last_login_at: null,
  provider: 'proxy',
  subject: 'alice',
  user_id: 'ada',
};

const username = () => page.getByRole('textbox', { name: 'users.username' });
const email = () => page.getByRole('textbox', { name: 'users.emailOptional' });
const currentPassword = () => page.getByLabelText('auth.currentPassword', { exact: true });
const save = () => page.getByRole('button', { name: 'users.saveChanges' });

describe('ProfileDialog', () => {
  it('names the account by its username and fills both fields', async () => {
    await renderDialog(user);

    await expect.element(page.getByText('auth.signedInAs:Ada')).toBeVisible();
    await expect.element(username()).toHaveValue('Ada');
    await expect.element(email()).toHaveValue('ada@example.com');
  });

  it('closes without a request when nothing changed', async () => {
    await renderDialog(user);
    await save().click();

    await expect.poll(() => onClose.mock.calls.length).toBe(1);
    expect(profile.updateOwnProfile).not.toHaveBeenCalled();
  });

  it('blocks a rename without the current password, and sends it with one', async () => {
    await renderDialog(user);
    await userEvent.fill(username(), 'Ada L.');
    await save().click();

    await expect.element(page.getByText('Enter your current password to change your username or email.')).toBeVisible();
    expect(profile.updateOwnProfile).not.toHaveBeenCalled();

    await userEvent.fill(currentPassword(), 'old-password');
    await save().click();
    await expect
      .poll(() => profile.updateOwnProfile.mock.calls)
      .toEqual([[{ current_password: 'old-password', username: 'Ada L.' }]]);
  });

  it('sends only the field that changed, and null for a cleared email', async () => {
    await renderDialog(user);
    await userEvent.fill(email(), '');
    await userEvent.fill(currentPassword(), 'old-password');
    await save().click();

    await expect
      .poll(() => profile.updateOwnProfile.mock.calls)
      .toEqual([[{ current_password: 'old-password', email: null }]]);
  });

  it('adds an email to an account that has none', async () => {
    await renderDialog({ ...user, email: null });

    await expect.element(email()).toHaveValue('');
    await userEvent.fill(email(), 'new@example.com');
    await userEvent.fill(currentPassword(), 'old-password');
    await save().click();

    await expect
      .poll(() => profile.updateOwnProfile.mock.calls)
      .toEqual([[{ current_password: 'old-password', email: 'new@example.com' }]]);
  });

  it('shows the server message when the password is wrong', async () => {
    profile.updateOwnProfile.mockRejectedValue(new ApiError('{"detail":"Current password is incorrect"}', 400));
    await renderDialog(user);
    await userEvent.fill(username(), 'Ada L.');
    await userEvent.fill(currentPassword(), 'wrong');
    await save().click();

    await expect.element(page.getByText('Current password is incorrect')).toBeVisible();
  });

  it('keeps one of the two', async () => {
    await renderDialog(user);
    await userEvent.fill(username(), '');
    await userEvent.fill(email(), '');
    await save().click();

    await expect.element(page.getByText('Enter a username, an email, or both.')).toBeVisible();
    expect(profile.updateOwnProfile).not.toHaveBeenCalled();
  });
});

describe('ProfileDialog sign-ins', () => {
  it('offers the password change to an account that has a password', async () => {
    await renderDialog(user);

    await expect.element(page.getByText('auth.currentPassword')).toBeVisible();
    expect(document.body.textContent).not.toContain('auth.external.noPassword');
  });

  it('replaces the password section with a line for an account that signs in with single sign-on', async () => {
    await renderDialog({ ...user, has_password: false });

    await expect.element(page.getByText('auth.external.noPassword')).toBeVisible();
    expect(document.body.textContent).not.toContain('auth.currentPassword');
  });

  it('shows the username and email of a single sign-on account as read-only, with the reason, and nothing to save', async () => {
    await renderDialog({ ...user, has_password: false });

    await expect.element(username()).toHaveAttribute('readonly');
    await expect.element(email()).toHaveAttribute('readonly');
    expect(page.getByText('auth.managedBySso').elements()).toHaveLength(2);
    await expect.element(save()).toBeDisabled();
  });

  it('lists the linked sign-ins read-only, with no way to unlink them', async () => {
    account.identities = [identity];
    await renderDialog(user);

    await expect.element(page.getByText('alice', { exact: true })).toBeVisible();
    expect(page.getByRole('button', { name: /unlink/i }).query()).toBeNull();
  });

  it('shows the list only when single sign-on is enabled or the account has a link', async () => {
    await renderDialog(user);
    await expect.element(page.getByText('auth.currentPassword')).toBeVisible();
    // The list renders nothing until its query settles, so the absence only means something afterwards.
    await act(async () => void (await account.request));
    expect(document.body.textContent).not.toContain('users.signIns.title');

    account.proxyAuthEnabled = true;
    // A new object, so that the dialog renders again: the setting is read from the mocked session on each render.
    await renderDialog({ ...user });
    await expect.element(page.getByText('users.signIns.none')).toBeVisible();
  });

  it('shows the list for single sign-on alone, even while nothing is linked', async () => {
    account.oidc = { displayName: null };
    await renderDialog(user);

    await expect.element(page.getByText('users.signIns.none')).toBeVisible();
  });

  it('names an OpenID Connect provider by the host of its issuer', async () => {
    account.identities = [{ ...identity, provider: 'https://sso.example.com/realms/home', subject: 'sub-1' }];
    await renderDialog(user);

    await expect.element(page.getByText(/users.signIns.providerHost:sso.example.com/)).toBeVisible();
  });
});
