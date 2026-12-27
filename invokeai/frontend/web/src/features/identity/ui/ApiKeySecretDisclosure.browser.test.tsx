import type { ApiKeyAccess } from '@features/identity/data/apiKeyRequests';

import { ChakraProvider } from '@chakra-ui/react';
import { createAccountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { ApiKeySecretDisclosure } from './ApiKeySecretDisclosure';

const clipboard = vi.hoisted(() => ({ canCopyText: vi.fn(), copyText: vi.fn<(text: string) => Promise<void>>() }));
vi.mock('@platform/browser/clipboard', () => clipboard);
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const secret = `invk_${'A'.repeat(43)}`;
const onDismiss = vi.fn();
const lifecycle = createAccountLifecycle();
let controller: AbortController;
let access: Pick<ApiKeyAccess, 'owner' | 'signal'>;
let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  clipboard.canCopyText.mockReset().mockReturnValue(true);
  clipboard.copyText.mockReset().mockResolvedValue(undefined);
  onDismiss.mockReset();
  controller = new AbortController();
  access = { owner: lifecycle.activate('account-a'), signal: controller.signal };
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  lifecycle.invalidate();
  host.remove();
});

const renderDisclosure = () =>
  act(() =>
    root.render(
      <ChakraProvider value={system}>
        <ApiKeySecretDisclosure access={access} secret={secret} onDismiss={onDismiss} />
      </ChakraProvider>
    )
  );

const keyInput = () => page.getByRole('textbox', { name: 'users.apiKeys.secretLabel' });
const copy = () => page.getByRole('button', { name: 'users.apiKeys.secretCopy' });
const done = () => page.getByRole('button', { name: 'users.apiKeys.secretDismiss' });

const expectHidden = async () => {
  await expect.element(keyInput()).not.toBeInTheDocument();
  expect(host.innerHTML).not.toContain(secret);
};

describe('ApiKeySecretDisclosure', () => {
  it('shows a selectable read-only key, copies only on request, and removes disclosure on dismissal', async () => {
    await renderDisclosure();
    await expect.element(page.getByRole('heading', { name: 'users.apiKeys.secretTitle' })).toHaveFocus();
    await expect.element(keyInput()).toHaveValue(secret);
    await expect.element(keyInput()).toHaveAttribute('readonly');
    expect(clipboard.copyText).not.toHaveBeenCalled();
    await act(() => userEvent.click(copy()));
    expect(clipboard.copyText).toHaveBeenCalledExactlyOnceWith(secret);
    await expect.element(page.getByRole('status')).toHaveTextContent('users.apiKeys.secretCopied');
    await act(() => userEvent.click(done()));
    expect(onDismiss).toHaveBeenCalledTimes(1);
    await expectHidden();
  });

  it('keeps manual selection available without a secure clipboard', async () => {
    clipboard.canCopyText.mockReturnValue(false);
    await renderDisclosure();
    await expect.element(copy()).toHaveAttribute('aria-disabled', 'true');
    await act(() => (copy().element() as HTMLButtonElement).click());
    expect(clipboard.copyText).not.toHaveBeenCalled();
    const field = keyInput().element() as HTMLTextAreaElement;
    await act(() => {
      field.focus();
      field.select();
    });
    expect([field.selectionStart, field.selectionEnd]).toEqual([0, secret.length]);
    await expect.element(keyInput()).toHaveValue(secret);
  });

  it('reports clipboard rejection without exposing the raw exception or losing manual access', async () => {
    clipboard.copyText.mockRejectedValueOnce(new Error(`private diagnostic ${secret}`));
    await renderDisclosure();
    await act(() => userEvent.click(copy()));
    await expect.element(page.getByRole('status')).toHaveTextContent('users.apiKeys.secretCopyFailed');
    expect(host.textContent).not.toContain('private diagnostic');
    await expect.element(keyInput()).toHaveValue(secret);
    expect(clipboard.copyText).toHaveBeenCalledTimes(1);
  });

  it('blocks overlapping copy requests and ignores completion after dismissal', async () => {
    let complete!: () => void;
    clipboard.copyText.mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          complete = resolve;
        })
    );
    await renderDisclosure();
    const button = copy().element() as HTMLButtonElement;
    await act(() => {
      button.click();
      button.click();
    });
    expect(clipboard.copyText).toHaveBeenCalledTimes(1);
    await expect.element(copy()).toBeDisabled();
    await act(() => userEvent.click(done()));
    await act(() => complete());
    await expectHidden();
    expect(host.textContent).not.toContain('users.apiKeys.secretCopied');
  });

  it('removes the key on access cancellation even if a pending clipboard write rejects later', async () => {
    let reject!: (error: Error) => void;
    clipboard.copyText.mockImplementationOnce(
      () =>
        new Promise<void>((_resolve, fail) => {
          reject = fail;
        })
    );
    await renderDisclosure();
    await act(() => userEvent.click(copy()));
    await act(() => controller.abort());
    await expectHidden();
    await act(() => reject(new Error('private diagnostic')));
    await expectHidden();
    expect(host.textContent).not.toContain('users.apiKeys.secretCopyFailed');
  });

  it('removes the key after account rotation and does not reveal an already stale disclosure', async () => {
    await renderDisclosure();
    await act(() => {
      lifecycle.activate('account-b');
    });
    await expectHidden();
    await renderDisclosure();
    await expectHidden();
    expect(clipboard.copyText).not.toHaveBeenCalled();
  });
});
