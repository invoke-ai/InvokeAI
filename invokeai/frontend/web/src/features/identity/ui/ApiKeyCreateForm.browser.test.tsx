import type { ApiKeyCreateRequest } from '@features/identity/data/personalApiKeys';

import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { ApiKeyCreateForm } from './ApiKeyCreateForm';

vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const onCreate = vi.fn<(input: ApiKeyCreateRequest) => Promise<boolean>>();
let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  onCreate.mockReset().mockResolvedValue(true);
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const renderForm = (maxLifetimeDays = 90, disabled = false) =>
  act(() =>
    root.render(
      <ChakraProvider value={system}>
        <ApiKeyCreateForm disabled={disabled} maxLifetimeDays={maxLifetimeDays} onCreate={onCreate} />
      </ChakraProvider>
    )
  );

const name = () => page.getByRole('textbox', { name: 'users.apiKeys.createName' });
const lifetime = () => page.getByRole('textbox', { name: 'users.apiKeys.createLifetime' });
const create = () => page.getByRole('button', { name: 'users.apiKeys.create', exact: true });

const submitTwice = async () => {
  const form = host.querySelector('form');
  if (!form) {
    throw new Error('Missing creation form');
  }
  await act(() => {
    form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
  });
};

describe('ApiKeyCreateForm', () => {
  it('defaults to 30 days and submits a normalized name by keyboard', async () => {
    await renderForm();
    await expect.element(lifetime()).toHaveValue('30');
    await act(() => userEvent.fill(name(), '  Remote worker  '));
    await act(() => userEvent.keyboard('{Enter}'));
    await expect.poll(() => onCreate.mock.calls).toEqual([[{ name: 'Remote worker', lifetime_days: 30 }]]);
    await expect.element(name()).toHaveValue('');
  });

  it('caps the initial lifetime and revalidates against a reduced server limit', async () => {
    await renderForm(7);
    await expect.element(lifetime()).toHaveValue('7');
    await act(() => userEvent.fill(name(), 'Worker'));
    await renderForm(3);
    await act(() => userEvent.click(create()));
    await expect.element(page.getByText('users.apiKeys.createLifetimeInvalid')).toBeVisible();
    await expect.element(lifetime()).toHaveFocus();
    expect(onCreate).not.toHaveBeenCalled();
    await act(() => userEvent.fill(lifetime(), '3'));
    await act(() => userEvent.click(create()));
    await expect.poll(() => onCreate.mock.calls).toEqual([[{ name: 'Worker', lifetime_days: 3 }]]);
  });

  it('rejects missing names and non-decimal lifetime input, with focus on the invalid field', async () => {
    await renderForm();
    await act(() => userEvent.click(create()));
    await expect.element(page.getByText('users.apiKeys.createNameInvalid')).toBeVisible();
    await expect.element(name()).toHaveFocus();
    await act(() => userEvent.fill(name(), 'Worker'));
    await act(() => userEvent.fill(lifetime(), '1e1'));
    await act(() => userEvent.click(create()));
    await expect.element(page.getByText('users.apiKeys.createLifetimeInvalid')).toBeVisible();
    await expect.element(lifetime()).toHaveFocus();
    expect(onCreate).not.toHaveBeenCalled();
  });

  it('blocks submission when the owning interface disables creation', async () => {
    await renderForm();
    await act(() => userEvent.fill(name(), 'Worker'));
    await renderForm(90, true);
    await expect.element(create()).toBeDisabled();
    await submitTwice();
    expect(onCreate).not.toHaveBeenCalled();
  });

  it('blocks overlapping submits and preserves inputs after an unsuccessful creation', async () => {
    let complete!: (result: boolean) => void;
    onCreate.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          complete = resolve;
        })
    );
    await renderForm();
    await act(() => userEvent.fill(name(), 'Worker'));
    await submitTwice();
    expect(onCreate).toHaveBeenCalledTimes(1);
    await expect.element(page.getByRole('button', { name: 'users.apiKeys.creating' })).toBeDisabled();
    await act(() => complete(false));
    await expect.element(name()).toHaveValue('Worker');
    await expect.element(create()).toBeEnabled();
    expect(onCreate).toHaveBeenCalledTimes(1);
  });

  it('does not render a raw callback exception or automatically retry', async () => {
    onCreate.mockRejectedValueOnce(new Error('private diagnostic'));
    await renderForm();
    await act(() => userEvent.fill(name(), 'Worker'));
    await act(() => userEvent.click(create()));
    await expect.element(page.getByText('users.apiKeys.createUncertain')).toBeVisible();
    expect(host.textContent).not.toContain('private diagnostic');
    await expect.element(name()).toHaveValue('Worker');
    expect(onCreate).toHaveBeenCalledTimes(1);
  });
});
