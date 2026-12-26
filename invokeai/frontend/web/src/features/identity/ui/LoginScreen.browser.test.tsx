/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { AuthSession } from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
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

import { LoginScreen, readLoginReturnPath } from './LoginScreen';

const identity = vi.hoisted(() => ({
  continueWithExternalSignIn: vi.fn(),
  getSingleUserWork: vi.fn(),
  linkExternalAccount: vi.fn(),
  loginWithCredentials: vi.fn(),
}));
vi.mock('@features/identity/data/api', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getSingleUserWork: identity.getSingleUserWork,
}));
const sessionStore = createExternalStore<AuthSession>({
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
  proxyAuthEnabled: false,
  proxyLogoutUrl: null,
  proxySignInRequired: false,
  setupIdentity: null,
  user: null,
});

vi.mock('@features/identity/session', () => ({
  continueWithExternalSignIn: identity.continueWithExternalSignIn,
  linkExternalAccount: identity.linkExternalAccount,
  getAuthSession: () => sessionStore.getSnapshot(),
  isLoginAttemptSupersededError: () => false,
  loginWithCredentials: identity.loginWithCredentials,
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

const userFor = (userId: string) => ({
  created_at: '2026-01-01T00:00:00Z',
  email: `${userId}@example.com`,
  is_active: true,
  is_admin: false,
  last_login_at: null,
  has_password: true,
  updated_at: '2026-01-01T00:00:00Z',
  user_id: userId,
  username: userId,
});

let host: HTMLDivElement;
let root: Root;

const render = async (path: string) => {
  const rootRoute = createRootRoute({ component: Outlet });
  const router = createRouter({
    history: createMemoryHistory({ initialEntries: [path] }),
    routeTree: rootRoute.addChildren([
      createRoute({ getParentRoute: () => rootRoute, path: '/' }),
      createRoute({ getParentRoute: () => rootRoute, path: 'preferences/$section' }),
      createRoute({ getParentRoute: () => rootRoute, path: 'users' }),
      createRoute({
        component: LoginScreen,
        getParentRoute: () => rootRoute,
        path: 'login',
        validateSearch: (search: Record<string, unknown>) => ({ returnTo: readLoginReturnPath(search.returnTo) }),
      }),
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
  return router;
};

const signInAs = async (userId: string, isAdmin = false) => {
  identity.loginWithCredentials.mockImplementationOnce(() => {
    sessionStore.patchSnapshot({
      expiredUserId: null,
      sessionExpired: false,
      user: { ...userFor(userId), is_admin: isAdmin },
    });
    return Promise.resolve();
  });
  await userEvent.fill(page.getByRole('textbox', { name: i18n.t('auth.usernameOrEmail') }), userId);
  await userEvent.fill(page.getByLabelText(i18n.t('auth.password'), { exact: true }), 'password');
  await userEvent.click(page.getByRole('button', { exact: true, name: i18n.t('auth.signIn') }));
};

beforeEach(() => {
  identity.loginWithCredentials.mockReset();
  identity.linkExternalAccount.mockReset().mockResolvedValue(undefined);
  identity.continueWithExternalSignIn.mockReset().mockResolvedValue(undefined);
  identity.getSingleUserWork.mockReset().mockResolvedValue({ projects: 1 });
  window.localStorage.clear();
  sessionStore.patchSnapshot({
    expiredUserId: 'user-a',
    externalRefusal: null,
    externalSignInPaused: false,
    signingOut: false,
    proxyAuthEnabled: false,
    sessionExpired: true,
    user: null,
  });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  toaster.remove();
  await act(() => root.unmount());
  host.remove();
});

describe('login screen', () => {
  it('returns the account whose session expired to where it was, and says who resets passwords', async () => {
    const router = await render('/login?returnTo=%2Fpreferences%2Fbehavior');

    await expect.element(page.getByText(i18n.t('auth.sessionExpired'))).toBeVisible();
    await expect.element(page.getByText(i18n.t('auth.forgotPasswordHint'))).toBeVisible();
    await signInAs('user-a');

    await expect.poll(() => router.state.location.pathname).toBe('/preferences/behavior');
  });

  it('hands whatever was typed to the sign-in as it is, a username or an email', async () => {
    await render('/login');
    const field = page.getByRole('textbox', { name: i18n.t('auth.usernameOrEmail') });

    await expect.element(field).toHaveAttribute('autocomplete', 'username');
    for (const identifier of ['ada', 'ada@example.com', 'admin@localhost']) {
      identity.loginWithCredentials.mockReset().mockRejectedValue(new Error('Incorrect username, email or password'));
      await userEvent.fill(field, identifier);
      await userEvent.fill(page.getByLabelText(i18n.t('auth.password'), { exact: true }), 'password');
      await userEvent.click(page.getByRole('button', { exact: true, name: i18n.t('auth.signIn') }));

      await expect.poll(() => identity.loginWithCredentials.mock.calls).toEqual([[identifier, 'password', false]]);
    }
    await expect.element(page.getByText('Incorrect username, email or password')).toBeVisible();
  });

  it('asks for the identifier when it is empty', async () => {
    await render('/login');

    await userEvent.fill(page.getByLabelText(i18n.t('auth.password'), { exact: true }), 'password');
    await userEvent.click(page.getByRole('button', { exact: true, name: i18n.t('auth.signIn') }));

    await expect.element(page.getByText('Enter your username or email.')).toBeVisible();
    expect(identity.loginWithCredentials).not.toHaveBeenCalled();
  });

  it('starts another account at Home, whatever the way back says', async () => {
    const router = await render('/login?returnTo=%2Fpreferences%2Fbehavior');

    await signInAs('user-b');

    await expect.poll(() => router.state.location.pathname).toBe('/');
    expect(identity.getSingleUserWork).not.toHaveBeenCalled();
  });

  it('points an administrator at the work of single-user mode waiting on the Users page', async () => {
    const router = await render('/login');

    await signInAs('admin', true);
    await page.getByRole('button', { name: i18n.t('users.singleUserWork.openUsers') }).click();

    await expect.poll(() => router.state.location.pathname).toBe('/users');
  });

  it('points each administrator at it once in a browser', async () => {
    await render('/login');
    await signInAs('admin', true);
    await expect.element(page.getByRole('button', { name: i18n.t('users.singleUserWork.openUsers') })).toBeVisible();
    toaster.remove();

    for (const userId of ['admin', 'other-admin']) {
      sessionStore.patchSnapshot({ user: null });
      await render('/login');
      await signInAs(userId, true);
    }

    // The second administrator sees it; the first, signing in again, does not.
    await expect.poll(() => identity.getSingleUserWork.mock.calls.length).toBe(2);
    await expect.element(page.getByRole('button', { name: i18n.t('users.singleUserWork.openUsers') })).toBeVisible();
  });

  it('says nothing when no work is waiting, or when the check fails, and still signs in', async () => {
    for (const answer of [() => Promise.resolve({ boards: 0, projects: 0 }), () => Promise.reject(new Error('down'))]) {
      identity.getSingleUserWork.mockReset().mockImplementation(answer);
      sessionStore.patchSnapshot({ user: null });
      const router = await render('/login');

      await signInAs('admin', true);

      await expect.poll(() => router.state.location.pathname).toBe('/');
      await expect.poll(() => identity.getSingleUserWork.mock.calls.length).toBe(1);
      await Promise.resolve();
      expect(page.getByRole('button', { name: i18n.t('users.singleUserWork.openUsers') }).query()).toBeNull();
    }
  });

  it('returns there too when another tab signs the same account back in', async () => {
    const router = await render('/login?returnTo=%2Fpreferences%2Fbehavior');

    // This tab follows the other tab's sign-in; nothing was submitted here.
    await act(() =>
      sessionStore.patchSnapshot({ expiredUserId: null, sessionExpired: false, user: userFor('user-a') })
    );

    await expect.poll(() => router.state.location.pathname).toBe('/preferences/behavior');
    expect(identity.loginWithCredentials).not.toHaveBeenCalled();
  });

  it('accepts only in-app ways back', () => {
    expect(readLoginReturnPath('/app?project=p1')).toBe('/app?project=p1');
    for (const value of [
      '//evil.example',
      '/\\evil.example',
      '/\tevil.example',
      '/ evil.example',
      'https://evil.example',
      'javascript:alert(1)',
      '/login',
      '/setup',
      3,
    ]) {
      expect(readLoginReturnPath(value)).toBeUndefined();
    }
  });

  describe('with a trusted proxy', () => {
    const identityInfo = { name: 'Alice', email: 'alice@example.com', provider: 'proxy', subject: 'alice' };

    it('links the identity with the account credentials instead of offering the password form', async () => {
      await act(() =>
        sessionStore.patchSnapshot({
          externalRefusal: { canLink: true, code: 'not_linked', identity: identityInfo },
          proxyAuthEnabled: true,
        })
      );
      await render('/login');

      await expect.element(page.getByText(i18n.t('auth.external.notLinked'))).toBeVisible();
      await expect
        .element(page.getByText(i18n.t('auth.external.identity', { identity: 'Alice · alice@example.com · ID alice' })))
        .toBeVisible();
      expect(page.getByRole('checkbox').query()).toBeNull();
      await expect.element(page.getByRole('button', { name: i18n.t('auth.external.retry') })).toBeVisible();

      await userEvent.fill(page.getByRole('textbox', { name: i18n.t('auth.usernameOrEmail') }), 'ada@example.com');
      await userEvent.fill(page.getByLabelText(i18n.t('auth.password'), { exact: true }), 'secret');
      await userEvent.click(page.getByRole('button', { name: i18n.t('auth.external.linkAndSignIn') }));

      await expect.poll(() => identity.linkExternalAccount.mock.calls).toEqual([['ada@example.com', 'secret']]);
    });

    it('says the proxy sent no email and no usable name, and still offers to link an account', async () => {
      await act(() =>
        sessionStore.patchSnapshot({
          externalRefusal: {
            canLink: true,
            code: 'no_identifier',
            identity: { ...identityInfo, email: null, name: null },
          },
          proxyAuthEnabled: true,
        })
      );
      await render('/login');

      await expect.element(page.getByText(i18n.t('auth.external.noIdentifier'))).toBeVisible();
      await expect.element(page.getByRole('button', { name: i18n.t('auth.external.linkAndSignIn') })).toBeVisible();
    });

    it('says an account has the reported name, and offers to link it', async () => {
      await act(() =>
        sessionStore.patchSnapshot({
          externalRefusal: { canLink: true, code: 'username_conflict', identity: identityInfo },
          proxyAuthEnabled: true,
        })
      );
      await render('/login');

      await expect.element(page.getByText(i18n.t('auth.external.usernameConflict'))).toBeVisible();
      await expect.element(page.getByRole('button', { name: i18n.t('auth.external.linkAndSignIn') })).toBeVisible();
    });

    it('shows a refusal that cannot be linked without a password form, and retries the exchange on request', async () => {
      await act(() =>
        sessionStore.patchSnapshot({
          externalRefusal: { canLink: false, code: 'inactive', identity: identityInfo },
          proxyAuthEnabled: true,
        })
      );
      await render('/login');

      await expect.element(page.getByText(i18n.t('auth.external.inactive'))).toBeVisible();
      expect(page.getByLabelText(i18n.t('auth.password'), { exact: true }).query()).toBeNull();

      await userEvent.click(page.getByRole('button', { name: i18n.t('auth.external.retry') }));

      await expect.poll(() => identity.continueWithExternalSignIn.mock.calls.length).toBe(1);
    });

    it('offers to continue without a pause, and shows a failed exchange as an announced error', async () => {
      await act(() =>
        sessionStore.patchSnapshot({
          externalRefusal: { canLink: false, code: 'unavailable', identity: null },
          proxyAuthEnabled: true,
        })
      );
      await render('/login');

      await expect.element(page.getByRole('alert')).toHaveTextContent(i18n.t('auth.external.unavailable'));
      expect(page.getByText(i18n.t('auth.external.signedOut')).query()).toBeNull();
      await userEvent.click(page.getByRole('button', { name: i18n.t('auth.external.continue') }));
      await expect.poll(() => identity.continueWithExternalSignIn.mock.calls.length).toBe(1);
    });

    it('keeps focus on Continue after it fails, and makes it the primary action over the password form', async () => {
      // A disabled busy button drops focus in some browsers; the failure arrives with it blurred.
      identity.continueWithExternalSignIn.mockImplementation(() => {
        (document.activeElement as HTMLElement | null)?.blur();

        return Promise.reject(new Error('no identity'));
      });
      await act(() => sessionStore.patchSnapshot({ proxyAuthEnabled: true }));
      await render('/login');
      const continueButton = page.getByRole('button', { name: i18n.t('auth.external.continue') });

      await expect.element(page.getByText(i18n.t('auth.external.orPassword'))).toBeVisible();
      await userEvent.click(continueButton);

      await expect.poll(() => identity.continueWithExternalSignIn.mock.calls.length).toBe(1);
      await expect.poll(() => document.activeElement?.textContent).toBe(i18n.t('auth.external.continue'));
      const background = (name: string) =>
        getComputedStyle(page.getByRole('button', { exact: true, name }).element()).backgroundColor;
      expect(background(i18n.t('auth.external.continue'))).not.toBe('rgba(0, 0, 0, 0)');
      expect(background(i18n.t('auth.signIn'))).toBe('rgba(0, 0, 0, 0)');
    });

    it('moves focus to the refusal when the screen has no form', async () => {
      await act(() =>
        sessionStore.patchSnapshot({
          externalRefusal: {
            canLink: false,
            code: 'inactive',
            identity: { name: null, email: null, provider: 'proxy', subject: 'alice' },
          },
          proxyAuthEnabled: true,
        })
      );
      await render('/login');

      await expect.poll(() => document.activeElement?.getAttribute('role')).toBe('alert');
    });

    it('offers to continue after signing out and keeps the password form for other accounts', async () => {
      await act(() => sessionStore.patchSnapshot({ externalSignInPaused: true, proxyAuthEnabled: true }));
      await render('/login');

      await userEvent.click(page.getByRole('button', { name: i18n.t('auth.external.continue') }));

      await expect.poll(() => identity.continueWithExternalSignIn.mock.calls.length).toBe(1);
      await expect.element(page.getByRole('button', { exact: true, name: i18n.t('auth.signIn') })).toBeVisible();
    });
  });
});
