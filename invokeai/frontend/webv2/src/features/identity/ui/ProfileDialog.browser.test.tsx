/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type * as ApiModule from '@features/identity/data/api';
import type * as SessionModule from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';

const account = vi.hoisted(() => ({
  hasPassword: true,
  identities: [] as unknown[],
  oidc: null as { displayName: string | null } | null,
  proxyAuthEnabled: false,
  request: null as Promise<unknown> | null,
}));
vi.mock('@features/identity/session', async (importOriginal) => ({
  ...(await importOriginal<typeof SessionModule>()),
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
const translation = vi.hoisted(() => ({
  t: (key: string, values?: { host?: string }) => (values?.host === undefined ? key : `${key}:${values.host}`),
}));
vi.mock('react-i18next', () => ({ useTranslation: () => translation }));

import { ProfileDialog } from './ProfileDialog';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(account, { hasPassword: true, identities: [], oidc: null, proxyAuthEnabled: false });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const renderDialog = () =>
  act(() =>
    root.render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ChakraProvider value={system}>
          <ProfileDialog
            isOpen
            user={{
              created_at: '2026-01-01T00:00:00Z',
              display_name: 'Ada',
              email: 'ada@example.com',
              has_password: account.hasPassword,
              is_active: true,
              is_admin: false,
              last_login_at: null,
              updated_at: '2026-01-01T00:00:00Z',
              user_id: 'ada',
            }}
            onClose={() => undefined}
          />
        </ChakraProvider>
      </QueryClientProvider>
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

describe('ProfileDialog', () => {
  it('offers the password change to an account that has a password', async () => {
    await renderDialog();

    await expect.element(page.getByText('auth.currentPassword')).toBeVisible();
    expect(document.body.textContent).not.toContain('auth.external.noPassword');
  });

  it('replaces the password section with a line for an account that signs in with single sign-on', async () => {
    account.hasPassword = false;
    await renderDialog();

    await expect.element(page.getByText('auth.external.noPassword')).toBeVisible();
    expect(document.body.textContent).not.toContain('auth.currentPassword');
  });

  it('lists the linked sign-ins read-only, with no way to unlink them', async () => {
    account.identities = [identity];
    await renderDialog();

    await expect.element(page.getByText('alice', { exact: true })).toBeVisible();
    expect(page.getByRole('button', { name: /unlink/i }).query()).toBeNull();
  });

  it('shows the list only when single sign-on is enabled or the account has a link', async () => {
    await renderDialog();
    await expect.element(page.getByText('auth.currentPassword')).toBeVisible();
    // The list renders nothing until its query settles, so the absence only means something afterwards.
    await act(async () => void (await account.request));
    expect(document.body.textContent).not.toContain('users.signIns.title');

    account.proxyAuthEnabled = true;
    await renderDialog();
    await expect.element(page.getByText('users.signIns.none')).toBeVisible();
  });

  it('shows the list for single sign-on alone, even while nothing is linked', async () => {
    account.oidc = { displayName: null };
    await renderDialog();

    await expect.element(page.getByText('users.signIns.none')).toBeVisible();
  });

  it('names an OpenID Connect provider by the host of its issuer', async () => {
    account.identities = [{ ...identity, provider: 'https://sso.example.com/realms/home', subject: 'sub-1' }];
    await renderDialog();

    await expect.element(page.getByText(/users.signIns.providerHost:sso.example.com/)).toBeVisible();
  });
});
