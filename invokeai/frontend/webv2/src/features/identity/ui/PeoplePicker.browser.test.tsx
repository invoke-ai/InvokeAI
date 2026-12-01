/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type * as Http from '@platform/transport/http';

import { ChakraProvider } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { PeoplePicker } from './PeoplePicker';

const directory = vi.hoisted(() => ({ exactEmailOnly: false, queries: [] as string[] }));

vi.mock('@platform/transport/http', async (importOriginal) => {
  const actual = await importOriginal<typeof Http>();
  const people = [
    { display_name: 'Ana Ruiz', email: 'ana@example.com', is_active: true, user_id: 'ana' },
    { display_name: 'Anders', email: 'anders@example.com', is_active: true, user_id: 'anders' },
  ];
  return {
    ...actual,
    apiFetchJson: (path: string) => {
      const query = new URL(path, 'http://test').searchParams.get('q')!;
      directory.queries.push(query);
      return Promise.resolve({
        exact_email_only: directory.exactEmailOnly,
        users: directory.exactEmailOnly
          ? people.filter((person) => person.email === query)
          : people.filter((person) => query.length >= 2 && person.display_name.toLowerCase().includes(query)),
      });
    },
  };
});

vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

const onSelect = vi.fn();
const EXCLUDED = ['anders'];
let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  accountLifecycle.activate('me');
  directory.queries = [];
  onSelect.mockReset();
});

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const renderPicker = async () => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() => {
    root?.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={new QueryClient()}>
          <PeoplePicker aria-label="Add people" excludedIds={EXCLUDED} onSelect={onSelect} />
        </QueryClientProvider>
      </ChakraProvider>
    );
  });
  return page.getByRole('combobox', { name: 'Add people' });
};

it('searches by part of a name once two characters are typed, showing each email and who already has access', async () => {
  const input = await renderPicker();

  await userEvent.type(input, 'a');
  await expect.element(page.getByText('people.searchHint')).toBeVisible();
  await userEvent.type(input, 'n');

  await expect.element(page.getByRole('option', { name: /Ana Ruiz\s*ana@example\.com/ })).toBeVisible();
  await expect
    .element(page.getByRole('option', { name: /Anders.*people\.alreadyHasAccess/ }))
    .toHaveAttribute('aria-disabled', 'true');
  await userEvent.keyboard('{Enter}');

  expect(onSelect).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ userId: 'ana' }));
  // One empty read learns the mode; the single character asks nothing.
  expect(directory.queries).toEqual(['', 'an']);
});

it('never picks from an earlier text’s results while the current text is still being searched', async () => {
  const input = await renderPicker();

  await userEvent.type(input, 'an');
  await expect.element(page.getByRole('option', { name: /Ana Ruiz/ })).toBeVisible();
  // Typed on before the next answer: Ana is still shown, but Enter must not add her.
  await userEvent.keyboard('n{Enter}');

  await vi.waitFor(() => expect(directory.queries).toContain('ann'));
  expect(onSelect).not.toHaveBeenCalled();
});

it('asks for a complete email address when the server finds people only by exact email', async () => {
  directory.exactEmailOnly = true;
  const input = await renderPicker();

  await expect.element(input).toHaveAttribute('placeholder', 'people.exactPlaceholder');
  await userEvent.type(input, 'ana');
  await expect.element(page.getByText('people.exactHint')).toBeVisible();
  await userEvent.type(input, '@example.com');

  await userEvent.click(page.getByRole('option', { name: /Ana Ruiz/ }));
  expect(onSelect).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ userId: 'ana' }));
  expect(directory.queries).toEqual(['', 'ana@example.com']);
});
