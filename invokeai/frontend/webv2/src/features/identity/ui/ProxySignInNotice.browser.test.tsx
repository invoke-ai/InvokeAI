import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { ProxySignInNotice } from './ProxySignInNotice';

const identity = vi.hoisted(() => ({ dismissProxySignInNotice: vi.fn(), reloadForProxySignIn: vi.fn() }));

vi.mock('@features/identity/session', () => identity);

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const i18n = createInstance();

await i18n.use(initReactI18next).init({
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        auth: {
          proxySignInRequiredAction: 'Sign in again',
          proxySignInRequiredBody: 'Unsaved work is lost.',
          proxySignInRequiredLater: 'Not now',
          proxySignInRequiredTitle: 'Your sign-in has ended',
        },
        common: { cancel: 'Cancel' },
      },
    },
  },
});

let host: HTMLDivElement;
let root: Root;

beforeEach(async () => {
  identity.dismissProxySignInNotice.mockReset();
  identity.reloadForProxySignIn.mockReset();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <ProxySignInNotice />
        </I18nextProvider>
      </ChakraProvider>
    )
  );
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

describe('proxy sign-in notice', () => {
  it('reloads the page only when the person chooses to sign in again', async () => {
    await expect.element(page.getByRole('alertdialog', { name: 'Your sign-in has ended' })).toBeVisible();
    expect(identity.reloadForProxySignIn).not.toHaveBeenCalled();

    await userEvent.click(page.getByRole('button', { name: 'Sign in again' }));

    expect(identity.reloadForProxySignIn).toHaveBeenCalledOnce();
  });

  it('dismisses without reloading on Not now', async () => {
    await userEvent.click(page.getByRole('button', { name: 'Not now' }));

    expect(identity.dismissProxySignInNotice).toHaveBeenCalledOnce();
    expect(identity.reloadForProxySignIn).not.toHaveBeenCalled();
  });
});
