/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { GalleryBoard, GalleryBoardAction } from '@features/gallery/core/types';
import type { GalleryUiAdapter } from '@features/gallery/react';
import type { GalleryWidgetContextValue } from '@features/gallery/ui/GalleryWidgetContext';
import type * as Http from '@platform/transport/http';

import { ChakraProvider } from '@chakra-ui/react';
import { GalleryUiProvider } from '@features/gallery/react';
import { GalleryWidgetContext } from '@features/gallery/ui/GalleryWidgetContext';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { BoardShareDialog } from './BoardShareDialog';

interface Ref {
  display_name: string;
  email: string | null;
  is_active: boolean;
  user_id: string;
}

/** A small in-memory server for the board's members, its transfer and the people directory. */
const server = vi.hoisted(() => {
  const ref = (user_id: string, display_name: string, is_active = true): Ref => ({
    display_name,
    email: `${user_id}@example.com`,
    is_active,
    user_id,
  });
  return {
    directory: [ref('ben', 'Ben'), ref('eli', 'Eli Navarro')],
    members: [] as { role: string; user: Ref }[],
    owner: ref('me', 'Me'),
    ref,
    refusal: null as { body: unknown; status: number } | null,
    requests: [] as string[],
    selfId: 'me',
  };
});

vi.mock('@platform/transport/http', async (importOriginal) => {
  const actual = await importOriginal<typeof Http>();
  const respond = (path: string, init?: RequestInit): unknown => {
    const method = init?.method ?? 'GET';
    const body = typeof init?.body === 'string' ? (JSON.parse(init.body) as Record<string, string>) : {};
    server.requests.push(`${method} ${path}${init?.body ? ` ${String(init.body)}` : ''}`);
    if (method !== 'GET' && server.refusal) {
      throw new actual.ApiError(JSON.stringify(server.refusal.body), server.refusal.status);
    }
    const url = new URL(path, 'http://test');
    const member = /\/members\/([^/]+)$/.exec(url.pathname)?.[1];
    if (url.pathname === '/api/v1/auth/directory') {
      const query = url.searchParams.get('q')!.toLowerCase();
      return {
        exact_email_only: false,
        users:
          query.length < 2
            ? []
            : server.directory.filter((user) => `${user.display_name} ${user.email}`.toLowerCase().includes(query)),
      };
    }
    if (url.pathname.endsWith('/members') && method === 'GET') {
      return {
        members: server.members.map((entry) => ({ ...entry, granted_at: '2026-01-01T00:00:00Z', granted_by: null })),
        owner: server.owner,
      };
    }
    if (member && method === 'PUT') {
      const user = server.directory.find((candidate) => candidate.user_id === member)!;
      server.members = [...server.members.filter((entry) => entry.user.user_id !== member), { role: body.role!, user }];
      return { granted_at: '2026-01-01T00:00:00Z', granted_by: null, role: body.role, user };
    }
    if (member && method === 'DELETE') {
      server.members = server.members.filter((entry) => entry.user.user_id !== member);
      return null;
    }
    if (url.pathname.endsWith('/transfer')) {
      return { archived: false, asset_count: 0, board_id: 'board-1', board_name: 'Moodboard', image_count: 0 };
    }
    throw new actual.ApiError(JSON.stringify({ detail: 'Not Found' }), 404);
  };
  return {
    ...actual,
    apiFetch: (path: string, init?: RequestInit) => {
      respond(path, init);
      return Promise.resolve(new Response(null, { status: 204 }));
    },
    apiFetchJson: (path: string, init?: RequestInit) => Promise.resolve().then(() => respond(path, init)),
  };
});

vi.mock('@features/identity', () => ({ useAuthSession: () => ({ user: { user_id: server.selfId } }) }));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: Record<string, unknown>) =>
      values?.name === undefined ? key : `${key}(${String(values.name)})`,
  }),
}));

const OWNER_ACTIONS: GalleryBoardAction[] = ['read', 'set_general_access', 'manage_members', 'transfer'];

const boardWith = (actions: GalleryBoardAction[], role: 'owner' | 'viewer'): GalleryBoard => ({
  access: { actions, adminOverride: false, generalAccess: 'restricted', role },
  archived: false,
  assetCount: 0,
  assetVideoCount: 0,
  id: 'board-1',
  imageCount: 0,
  isInbox: false,
  kind: 'board',
  name: 'Moodboard',
  ownerName: role === 'owner' ? 'Me' : 'Ana',
  projectId: null,
  videoCount: 0,
});

const actions = { refresh: vi.fn(), reportBoardError: vi.fn(), setBoardGeneralAccess: vi.fn() };
const notifications = { add: vi.fn(), reportError: vi.fn() };
const onClose = vi.fn();
let host: HTMLDivElement | null = null;
let queryClient = new QueryClient();
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  accountLifecycle.activate('me');
  server.members = [{ role: 'contributor', user: server.directory[0]! }];
  server.owner = server.ref('me', 'Me');
  server.refusal = null;
  server.requests = [];
  server.selfId = 'me';
  queryClient = new QueryClient();
  vi.clearAllMocks();
});

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const renderDialog = async (board: GalleryBoard) => {
  if (!root) {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  }
  const context = { actions, gallery: { boards: [board] } } as unknown as GalleryWidgetContextValue;

  await act(() => {
    root?.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={queryClient}>
          <GalleryUiProvider adapter={{ notifications } as unknown as GalleryUiAdapter}>
            <GalleryWidgetContext value={context}>
              <BoardShareDialog board={board} onClose={onClose} />
            </GalleryWidgetContext>
          </GalleryUiProvider>
        </QueryClientProvider>
      </ChakraProvider>
    );
  });
  await expect.element(page.getByText('Ben', { exact: true })).toBeVisible();
};

const people = () =>
  Array.from(document.querySelectorAll('[role="dialog"] li')).map((row) => row.querySelector('p')?.textContent);

const pickRole = async (name: string, option: string) => {
  await userEvent.click(page.getByRole('combobox', { exact: true, name }));
  await userEvent.click(page.getByRole('option', { name: new RegExp(`^${option.replaceAll('.', '\\.')}`) }));
};

const addPeople = () => page.getByRole('combobox', { name: 'widgets.gallery.sharing.addPeople' });

it('lets the owner add someone at once, change a role, and remove someone, keeping focus on the list', async () => {
  await renderDialog(boardWith(OWNER_ACTIONS, 'owner'));

  expect(people()).toEqual(['Me', 'Ben']);
  await userEvent.type(addPeople(), 'eli');
  await userEvent.click(page.getByRole('option', { name: /Eli Navarro/ }));

  await vi.waitFor(() => expect(people()).toEqual(['Me', 'Ben', 'Eli Navarro']));
  expect(server.requests).toContain('PUT /api/v1/boards/board-1/members/eli {"role":"viewer"}');
  await expect
    .element(page.getByRole('status'))
    .toHaveTextContent('widgets.gallery.sharing.announce.added(Eli Navarro)');

  await pickRole('widgets.gallery.sharing.roleFor(Ben)', 'widgets.gallery.sharing.role.editor');
  await vi.waitFor(() => expect(server.requests).toContain('PUT /api/v1/boards/board-1/members/ben {"role":"editor"}'));

  // The removed row held focus; the next row's control takes it, and the heading once no row is left to take it.
  await pickRole('widgets.gallery.sharing.roleFor(Ben)', 'widgets.gallery.sharing.removeAccess');
  await vi.waitFor(() => expect(people()).toEqual(['Me', 'Eli Navarro']));
  expect(server.requests).toContain('DELETE /api/v1/boards/board-1/members/ben');
  await expect
    .element(page.getByRole('combobox', { exact: true, name: 'widgets.gallery.sharing.roleFor(Eli Navarro)' }))
    .toHaveFocus();
  await pickRole('widgets.gallery.sharing.roleFor(Eli Navarro)', 'widgets.gallery.sharing.removeAccess');
  await expect.element(page.getByText('widgets.gallery.sharing.peopleHeading')).toHaveFocus();
});

it('takes back a change the server refuses and says why, and leaves a refused board to the gallery', async () => {
  await renderDialog(boardWith(OWNER_ACTIONS, 'owner'));
  server.refusal = { body: { detail: { code: 'user_inactive', message: 'Deactivated' } }, status: 409 };

  await userEvent.type(addPeople(), 'eli');
  await userEvent.click(page.getByRole('option', { name: /Eli Navarro/ }));

  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent('widgets.gallery.sharing.error.userInactive(Eli Navarro)');
  expect(people()).toEqual(['Me', 'Ben']);

  server.refusal = { body: { detail: { code: 'board_action_denied', message: 'Denied' } }, status: 403 };
  await pickRole('widgets.gallery.sharing.roleFor(Ben)', 'widgets.gallery.sharing.role.editor');
  await vi.waitFor(() => expect(actions.reportBoardError).toHaveBeenCalledWith('board-1', expect.anything()));
  expect(vi.mocked(actions.reportBoardError).mock.calls[0]![1]).toMatchObject({ status: 403 });
});

it('becomes read-only once the caller may no longer manage who has access', async () => {
  await renderDialog(boardWith(OWNER_ACTIONS, 'owner'));
  await expect.element(addPeople()).toBeVisible();

  await renderDialog(boardWith(['read'], 'viewer'));

  await expect.element(page.getByText('widgets.gallery.sharing.readOnlyTitle(Moodboard)')).toBeVisible();
  expect(document.querySelectorAll('[role="dialog"] [role="combobox"]')).toHaveLength(0);
});

it('shows a member who may not manage people the list without controls, starting on Done, and lets them leave', async () => {
  server.owner = server.ref('ana', 'Ana');
  server.members = [
    { role: 'contributor', user: server.directory[0]! },
    { role: 'viewer', user: server.ref('me', 'Me') },
  ];
  await renderDialog(boardWith(['read'], 'viewer'));

  await expect.element(page.getByRole('button', { name: 'common.done' })).toHaveFocus();
  expect(people()).toEqual(['Ana', 'Ben', 'Me']);
  expect(document.querySelectorAll('[role="dialog"] [role="combobox"]')).toHaveLength(0);

  await userEvent.click(page.getByRole('button', { name: 'widgets.gallery.sharing.leave' }));
  await userEvent.click(page.getByRole('alertdialog').getByRole('button', { name: 'widgets.gallery.sharing.leave' }));

  await vi.waitFor(() => expect(onClose).toHaveBeenCalled());
  expect(server.requests).toContain('DELETE /api/v1/boards/board-1/members/me');
  expect(actions.refresh).toHaveBeenCalled();
});

it('asks for the new owner and states what changes before transferring', async () => {
  await renderDialog(boardWith(OWNER_ACTIONS, 'owner'));

  await userEvent.click(page.getByRole('button', { name: 'widgets.gallery.sharing.transfer' }));
  const confirm = page.getByRole('button', { name: 'widgets.gallery.sharing.transferConfirm' });
  await expect.element(confirm).toBeDisabled();
  // The step opens on its picker, which hears the first keystrokes; an existing member may take the board.
  await expect.element(page.getByRole('combobox', { name: 'widgets.gallery.sharing.transferPick' })).toHaveFocus();
  await userEvent.keyboard('ben');
  await userEvent.click(page.getByRole('option', { name: /Ben/ }));

  await expect.element(page.getByRole('button', { name: 'widgets.gallery.sharing.transferChange' })).toHaveFocus();
  await expect.element(page.getByText('widgets.gallery.sharing.transferYouStay')).toBeVisible();
  expect(page.getByText('widgets.gallery.sharing.transferOwner(Ben)').query()).not.toBeNull();
  await userEvent.click(confirm);

  await vi.waitFor(() => expect(onClose).toHaveBeenCalled());
  expect(server.requests).toContain('POST /api/v1/boards/board-1/transfer {"user_id":"ben"}');
  expect(actions.refresh).toHaveBeenCalled();
});
