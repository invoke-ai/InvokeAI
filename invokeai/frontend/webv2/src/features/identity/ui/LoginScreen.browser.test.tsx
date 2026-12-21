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

const identity = vi.hoisted(() => ({ getSingleUserWork: vi.fn(), loginWithCredentials: vi.fn() }));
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
  rememberMeDays: 7,
  sessionExpired: false,
  setupRequired: false,
  strictPasswordChecking: false,
  switchingAccount: false,
  user: null,
});

vi.mock('@features/identity/session', () => ({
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
  identity.getSingleUserWork.mockReset().mockResolvedValue({ projects: 1 });
  window.localStorage.clear();
  sessionStore.patchSnapshot({ expiredUserId: 'user-a', rememberMeDays: 7, sessionExpired: true, user: null });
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

  it('names the configured remember-me lifetime on the keep-signed-in checkbox', async () => {
    sessionStore.patchSnapshot({ rememberMeDays: 30 });
    await render('/login');

    await expect.element(page.getByRole('checkbox', { name: 'Keep me signed in for 30 days' })).toBeInTheDocument();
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
});
