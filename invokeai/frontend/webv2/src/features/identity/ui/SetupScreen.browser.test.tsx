/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { AuthSession } from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
import { DOCS_URL } from '@platform/runtime/appMetadata';
import { createExternalStore } from '@platform/state/externalStore';
import { AppToaster, toaster } from '@platform/ui/toaster';
import {
  createMemoryHistory,
  createRootRoute,
  createRoute,
  createRouter,
  Outlet,
  RouterProvider,
} from '@tanstack/react-router';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { SetupScreen } from './SetupScreen';

const identity = vi.hoisted(() => ({ completeAdminSetup: vi.fn(), getSingleUserWork: vi.fn() }));
vi.mock('@features/identity/data/api', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getSingleUserWork: identity.getSingleUserWork,
}));
const sessionStore = createExternalStore<AuthSession>({
  accountEpoch: 0,
  expiredUserId: null,
  hasSingleUserWork: false,
  multiuserEnabled: true,
  phase: 'ready',
  sessionExpired: false,
  setupRequired: true,
  strictPasswordChecking: false,
  switchingAccount: false,
  externalRefusal: null,
  externalSignInPaused: false,
  signingOut: false,
  proxyAuthEnabled: false,
  proxyLogoutUrl: null,
  oidc: null,
  postSignInPath: null,
  proxySignInRequired: false,
  setupIdentity: null,
  user: null,
});

vi.mock('@features/identity/session', () => ({
  completeAdminSetup: identity.completeAdminSetup,
  getAuthSession: () => sessionStore.getSnapshot(),
  isLoginAttemptSupersededError: () => false,
  useAuthSession: () => sessionStore.useSnapshot(),
}));

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
let router: ReturnType<typeof createRouter>;

beforeEach(async () => {
  identity.getSingleUserWork.mockReset().mockResolvedValue({ projects: 0 });
  identity.completeAdminSetup.mockReset().mockImplementation(() => {
    sessionStore.patchSnapshot({
      setupRequired: false,
      user: {
        created_at: '2026-01-01T00:00:00Z',
        email: 'admin@example.com',
        is_active: true,
        is_admin: true,
        last_login_at: null,
        has_password: true,
        updated_at: '2026-01-01T00:00:00Z',
        user_id: 'admin',
        username: null,
      },
    });
    return Promise.resolve();
  });
  window.localStorage.clear();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await mount();
});

const mount = async () => {
  const rootRoute = createRootRoute({ component: Outlet });
  router = createRouter({
    history: createMemoryHistory({ initialEntries: ['/setup'] }),
    routeTree: rootRoute.addChildren([
      createRoute({ getParentRoute: () => rootRoute, path: '/' }),
      createRoute({ getParentRoute: () => rootRoute, path: 'users' }),
      createRoute({ component: SetupScreen, getParentRoute: () => rootRoute, path: 'setup' }),
    ]),
  });
  await act(async () => {
    root.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <RouterProvider router={router} />
          <AppToaster />
        </I18nextProvider>
      </ChakraProvider>
    );
    await router.load();
  });
};

/** The form takes its initial values from the identity the screen opens with. */
const remountWithIdentity = async (setupIdentity: NonNullable<AuthSession['setupIdentity']>) => {
  await act(() => root.unmount());
  sessionStore.patchSnapshot({ setupIdentity });
  root = createRoot(host);
  await mount();
};

afterEach(async () => {
  toaster.remove();
  await act(() => root.unmount());
  host.remove();
  sessionStore.patchSnapshot({ hasSingleUserWork: false, setupIdentity: null, setupRequired: true, user: null });
});

const fillAccount = async ({ email = '', username = '' }: { email?: string; username?: string }) => {
  await userEvent.fill(page.getByRole('textbox', { name: i18n.t('users.username') }), username);
  await userEvent.fill(page.getByRole('textbox', { name: i18n.t('users.emailOptional') }), email);
  for (const label of [i18n.t('auth.password'), i18n.t('auth.confirmPassword')]) {
    await userEvent.fill(page.getByLabelText(label, { exact: true }), 'AdminPass123');
  }
  await userEvent.click(page.getByRole('button', { name: i18n.t('auth.createAdminAccount') }));
};

const createAdmin = async () => {
  await fillAccount({ email: 'admin@example.com' });
  await expect.poll(() => router.state.location.pathname).toBe('/');
};

describe('setup screen', () => {
  it('explains where earlier work went only when the server reports some', async () => {
    const guide = page.getByRole('link', { name: i18n.t('auth.setupEarlierWorkGuide') });
    const submit = page.getByRole('button', { name: i18n.t('auth.createAdminAccount') });

    expect(page.getByRole('note').query()).toBeNull();
    await expect.element(submit).not.toHaveAttribute('aria-describedby');

    await act(() => sessionStore.patchSnapshot({ hasSingleUserWork: true }));

    await expect.element(page.getByRole('note').getByText(i18n.t('auth.setupEarlierWorkDescription'))).toBeVisible();
    await expect.element(submit).toHaveAccessibleDescription(i18n.t('auth.setupEarlierWorkDescription'));
    await expect
      .element(guide)
      .toHaveAttribute(
        'href',
        `${DOCS_URL}configuration/multi-user-mode/admin-guide/#earlier-work-from-single-user-mode`
      );
    await expect.element(guide).toHaveAttribute('target', '_blank');
  });

  it('asks for a username or an email, in that order, and links the sign-in FAQ', async () => {
    const fields = page.getByRole('textbox');

    await expect.element(fields.nth(0)).toHaveAccessibleName(i18n.t('users.username'));
    await expect.element(fields.nth(1)).toHaveAccessibleName(i18n.t('users.emailOptional'));
    await expect.element(page.getByText(i18n.t('auth.setupEmailHelp'))).toBeVisible();
    await expect
      .element(page.getByRole('link', { name: i18n.t('auth.setupLocalAccountGuide') }))
      .toHaveAttribute('href', `${DOCS_URL}configuration/multi-user-mode/sign-in-faq/`);
  });

  it.each([
    { account: { username: 'ada' }, expected: { email: null, username: 'ada' }, name: 'only a username' },
    {
      account: { email: 'ada@example.com' },
      expected: { email: 'ada@example.com', username: null },
      name: 'only an email',
    },
    {
      account: { email: 'ada@example.com', username: 'ada' },
      expected: { email: 'ada@example.com', username: 'ada' },
      name: 'both',
    },
  ])('creates the administrator with $name', async ({ account, expected }) => {
    await fillAccount(account);
    await expect.poll(() => router.state.location.pathname).toBe('/');

    expect(identity.completeAdminSetup).toHaveBeenCalledWith(expected, 'AdminPass123');
  });

  it('refuses an account with neither, and says nothing about @ for it', async () => {
    await fillAccount({});

    await expect.element(page.getByText('Enter a username, an email, or both.')).toBeVisible();
    expect(page.getByText("A username can't contain @. Enter an address as the email instead.").query()).toBeNull();
    expect(identity.completeAdminSetup).not.toHaveBeenCalled();
  });

  it('refuses a username with an @, explaining the rule only then', async () => {
    await fillAccount({ username: 'ada@example.com' });

    await expect
      .element(page.getByText("A username can't contain @. Enter an address as the email instead."))
      .toBeVisible();
    expect(identity.completeAdminSetup).not.toHaveBeenCalled();
  });

  it('points the new administrator at work a running job held back, and says nothing when all of it moved', async () => {
    await createAdmin();
    await expect.poll(() => identity.getSingleUserWork.mock.calls.length).toBe(1);
    await Promise.resolve();
    expect(page.getByRole('button', { name: i18n.t('users.singleUserWork.openUsers') }).query()).toBeNull();
  });

  it('opens the Users page from the notice when setup deferred the work', async () => {
    identity.getSingleUserWork.mockResolvedValue({ projects: 1 });

    await createAdmin();
    await page.getByRole('button', { name: i18n.t('users.singleUserWork.openUsers') }).click();

    await expect.poll(() => router.state.location.pathname).toBe('/users');
  });

  it('locks the email to the proxy identity when it names accounts by email, and explains the password', async () => {
    await remountWithIdentity({
      by_email: true,
      name: 'Alice',
      email: 'alice@example.com',
      subject: 'alice@example.com',
    });

    const email = page.getByRole('textbox', { name: i18n.t('users.email') });
    await expect.element(email).toHaveValue('alice@example.com');
    await expect.element(email).toBeDisabled();
    await expect.element(page.getByText(i18n.t('auth.external.setupByEmail'))).toBeVisible();
    await expect.element(page.getByRole('textbox', { name: i18n.t('users.username') })).toHaveValue('Alice');
  });

  it('does not prefill a proxy name that cannot be a username', async () => {
    await remountWithIdentity({ by_email: false, name: 'ada@example.com', email: null, subject: 'alice' });

    await expect.element(page.getByRole('textbox', { name: i18n.t('users.username') })).toHaveValue('');
  });

  it('prefills but leaves the email editable when the proxy identity is an ID', async () => {
    await remountWithIdentity({ by_email: false, name: null, email: 'alice@example.com', subject: 'alice' });

    await expect
      .element(page.getByRole('textbox', { name: i18n.t('users.emailOptional') }))
      .toHaveValue('alice@example.com');
    await expect.element(page.getByRole('textbox', { name: i18n.t('users.emailOptional') })).not.toBeDisabled();
    await expect.element(page.getByText(i18n.t('auth.external.setupLinked', { identity: 'alice' }))).toBeVisible();
  });
});
