import type * as SessionModule from '@features/identity/session';

import { ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

const session = vi.hoisted(() => ({ multiuser: true }));
vi.mock('@features/identity/session', async (importOriginal) => ({
  ...(await importOriginal<typeof SessionModule>()),
  useAuthSession: () => ({
    multiuserEnabled: session.multiuser,
    phase: 'ready',
    user: session.multiuser ? { is_admin: true, user_id: 'ada' } : null,
  }),
}));

import { WorkerTokensSettings } from './WorkerTokensSettings';

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  lng: 'en',
  interpolation: { escapeValue: false },
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});

const SECRET = 'invoke_worker_0123456789abcdefghijklmnopqrstuvwxyzABCDE';
const account = (user_id: string, username: string, { is_active = true, is_admin = false } = {}) => ({
  is_active,
  is_admin,
  user_id,
  username,
});
const ADMIN = account('ada', 'Ada', { is_admin: true });
const ACCOUNTS = [
  ADMIN,
  account('bob', 'Bob'),
  account('eve', 'Eve', { is_active: false }),
  account('mal', 'Mal', { is_active: false, is_admin: true }),
];
const openUsers = vi.fn();
const workerToken = (id: string, name: string) => ({
  created_at: '2027-01-01 10:00:00.000',
  id,
  last_used_at: null,
  name,
  purpose: 'remote_invoke',
  user_id: 'bob',
});

const server = {
  accounts: ACCOUNTS,
  enabled: true,
  bodies: [] as unknown[],
  failing: null as string | null,
  revokeStatus: 204,
  requests: [] as string[],
  tokens: [] as ReturnType<typeof workerToken>[],
};

const respond = (input: RequestInfo | URL, init?: RequestInit): Response => {
  const path = new URL(input instanceof Request ? input.url : input, location.href).pathname;
  const method = init?.method ?? 'GET';
  server.requests.push(`${method} ${path}`);

  if (method === 'GET' && path === server.failing) {
    return Response.json({ detail: 'database is locked' }, { status: 500 });
  }

  if (path === '/api/v1/app/runtime_config') {
    return Response.json({ config: { remote_workers_enabled: server.enabled } });
  }
  if (path === '/api/v1/auth/users') {
    return Response.json(server.accounts);
  }
  if (path === '/api/v1/worker_tokens/' && method === 'GET') {
    return Response.json(server.tokens);
  }
  if (path === '/api/v1/worker_tokens/' && method === 'POST') {
    server.bodies.push(JSON.parse(String(init?.body)));
    const created = workerToken('new', (server.bodies.at(-1) as { name: string }).name);
    server.tokens = [...server.tokens, created];
    return Response.json({ token: SECRET, worker_token: created }, { status: 201 });
  }
  if (path.startsWith('/api/v1/worker_tokens/i/') && method === 'DELETE') {
    if (server.revokeStatus !== 204) {
      return Response.json({ detail: 'database is locked' }, { status: server.revokeStatus });
    }
    server.tokens = server.tokens.filter((token) => !path.endsWith(`/${token.id}`));
    return new Response(null, { status: 204 });
  }
  return new Response(null, { status: 404 });
};

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let host: HTMLDivElement;
let root: Root;
let queryClient: QueryClient;

const render = async () => {
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <QueryClientProvider client={queryClient}>
            <WorkerTokensSettings onOpenUsers={openUsers} />
          </QueryClientProvider>
        </I18nextProvider>
      </ChakraProvider>
    )
  );
};

beforeEach(() => {
  session.multiuser = true;
  openUsers.mockClear();
  Object.assign(server, {
    accounts: ACCOUNTS,
    enabled: true,
    bodies: [],
    failing: null,
    requests: [],
    revokeStatus: 204,
    tokens: [workerToken('a', 'Office PC')],
  });
  vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => Promise.resolve(respond(input, init)));
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  queryClient.clear();
  host.remove();
  vi.restoreAllMocks();
});

const everything = () =>
  document.body.textContent +
  Array.from(document.querySelectorAll('textarea, input'), (field) => (field as HTMLInputElement).value).join();

describe('WorkerTokensSettings', () => {
  it('shows a created token once and keeps no copy after closing', async () => {
    const writeText = vi.spyOn(navigator.clipboard, 'writeText').mockResolvedValue();
    await render();
    await userEvent.click(page.getByRole('button', { name: 'Create token' }));
    await userEvent.keyboard('{Escape}');
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
    await userEvent.click(page.getByRole('button', { name: 'Create token' }));
    await userEvent.fill(page.getByRole('textbox', { name: 'Name' }), 'Laptop');
    await expect
      .element(page.getByRole('combobox', { name: 'Account' }))
      .toHaveAccessibleDescription(/administrator accounts are not offered/);
    await userEvent.click(page.getByRole('combobox', { name: 'Account' }));
    await expect.element(page.getByRole('option', { name: 'Bob' })).toBeVisible();
    // Neither administrators nor deactivated accounts are offered.
    expect(page.getByRole('option').elements()).toHaveLength(1);
    await userEvent.click(page.getByRole('option', { name: 'Bob' }));
    await userEvent.click(page.getByRole('dialog').getByRole('button', { name: 'Create token' }));

    const field = page.getByRole('textbox', { name: 'Token' });
    await expect.element(field).toHaveValue(SECRET);
    await expect.element(field).toHaveFocus();
    await expect.element(field).toHaveAccessibleDescription(/It will not be shown again\./);
    expect(server.bodies).toEqual([{ name: 'Laptop', purpose: 'remote_invoke', user_id: 'bob' }]);
    await userEvent.click(page.getByRole('button', { name: 'Copy token' }));
    expect(writeText).toHaveBeenCalledWith(SECRET);
    // Neither Escape nor a press outside may throw the token away.
    await userEvent.keyboard('{Escape}');
    await userEvent.click(document.body, { position: { x: 2, y: 2 } });
    await expect.element(field).toBeVisible();

    await userEvent.click(page.getByRole('button', { name: 'Done' }));
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
    await expect.element(page.getByText('Laptop')).toBeVisible();
    await expect.element(page.getByRole('button', { name: 'Create token' })).toHaveFocus();
    expect(everything()).not.toContain(SECRET);
    expect(
      JSON.stringify([
        queryClient
          .getQueryCache()
          .getAll()
          .map((query) => query.state.data),
        queryClient.getMutationCache().getAll(),
      ])
    ).not.toContain(SECRET);

    await userEvent.click(page.getByRole('button', { name: 'Create token' }));
    await expect.element(page.getByRole('textbox', { name: 'Name' })).toHaveValue('');
    expect(everything()).not.toContain(SECRET);
  });

  it('says why a token does not work for its account right now', async () => {
    const tokenFor = (id: string, name: string, user_id: string) => ({ ...workerToken(id, name), user_id });
    server.tokens = [
      ...server.tokens,
      tokenFor('e', 'Old laptop', 'eve'),
      tokenFor('p', 'Promoted box', 'ada'),
      tokenFor('m', 'Both', 'mal'),
    ];
    await render();

    const notice = (name: string) =>
      page
        .getByRole('listitem')
        .filter({ hasText: name })
        .getByText(/Does not work/);
    await expect
      .element(notice('Old laptop'))
      .toHaveTextContent('Does not work right now: the account is deactivated.');
    await expect
      .element(notice('Promoted box'))
      .toHaveTextContent('Does not work right now: the account is an administrator.');
    await expect.element(notice('Both')).toHaveTextContent('Does not work right now: the account is deactivated.');
    await expect.element(notice('Office PC')).not.toBeInTheDocument();
  });

  it('leads to the Users page when no account can have a token', async () => {
    server.accounts = [ADMIN];
    await render();
    await userEvent.click(page.getByRole('button', { name: 'Create token' }));

    const dialog = page.getByRole('dialog');
    await expect.element(dialog.getByText('without admin rights', { exact: false })).toBeVisible();
    await expect.element(dialog.getByRole('combobox')).not.toBeInTheDocument();
    await expect.element(dialog.getByRole('button', { name: 'Create token' })).not.toBeInTheDocument();
    await userEvent.click(dialog.getByRole('button', { name: 'Open Users page' }));
    expect(openUsers).toHaveBeenCalledOnce();
    await expect.element(page.getByRole('dialog')).not.toBeInTheDocument();
  });

  it('revokes only after confirmation', async () => {
    await render();
    await userEvent.click(page.getByRole('button', { name: 'Revoke Office PC' }));
    await userEvent.click(page.getByRole('button', { name: 'Cancel' }));
    await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
    await expect.element(page.getByRole('button', { name: 'Revoke Office PC' })).toHaveFocus();
    expect(server.requests.filter((request) => request.startsWith('DELETE'))).toEqual([]);

    await userEvent.click(page.getByRole('button', { name: 'Revoke Office PC' }));
    await userEvent.click(page.getByRole('alertdialog').getByRole('button', { name: 'Revoke' }));
    await expect.element(page.getByText('No worker tokens yet.')).toBeVisible();
    expect(server.requests).toContain('DELETE /api/v1/worker_tokens/i/a');
    await expect.element(page.getByRole('button', { name: 'Create token' })).toHaveFocus();
  });

  it('reports a failed revoke and stays on the token', async () => {
    server.revokeStatus = 500;
    await render();
    await userEvent.click(page.getByRole('button', { name: 'Revoke Office PC' }));
    await userEvent.click(page.getByRole('alertdialog').getByRole('button', { name: 'Revoke' }));

    await expect.element(page.getByRole('alert')).toHaveTextContent("Couldn't revoke the token. database is locked");
    await expect.element(page.getByRole('button', { name: 'Revoke Office PC' })).toHaveFocus();
    await userEvent.click(page.getByRole('button', { name: 'Create token' }));
    await expect.element(page.getByText("Couldn't revoke the token.", { exact: false })).not.toBeInTheDocument();
  });

  it('only says how to switch the feature on while it is off', async () => {
    server.enabled = false;
    await render();

    await expect.element(page.getByText('remote_workers_enabled: true')).toBeVisible();
    await expect.element(page.getByRole('button')).not.toBeInTheDocument();
    expect(server.requests).toEqual(['GET /api/v1/app/runtime_config']);
  });

  it('asks for nothing in single-user mode', async () => {
    session.multiuser = false;
    await render();

    await expect.element(page.getByText('single-user mode', { exact: false })).toBeVisible();
    expect(server.requests).toEqual([]);
  });

  it.each(['/api/v1/worker_tokens/', '/api/v1/auth/users'])(
    'reports a failed read of %s instead of an empty list, and retries it',
    async (path) => {
      server.failing = path;
      await render();

      await expect.element(page.getByRole('alert').getByText("Couldn't load worker tokens.")).toBeVisible();
      await expect.element(page.getByRole('alert').getByText('database is locked')).toBeVisible();
      await expect.element(page.getByText('No worker tokens yet.')).not.toBeInTheDocument();

      server.failing = null;
      await userEvent.click(page.getByRole('button', { name: 'Retry' }));
      await expect.element(page.getByText('Office PC')).toBeVisible();
      await expect.element(page.getByRole('button', { name: 'Create token' })).toHaveFocus();
    }
  );
});
