/* eslint-disable react-perf/jsx-no-new-function-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import {
  ListItem,
  ListItemUndo,
  type PendingDeleteController,
  type PendingDeleteRows,
  usePendingDeleteController,
  usePendingDeletes,
} from './ListItem';
import { ListStack } from './ListStack';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, options?: { name?: string }) => (options?.name ? `${key}: ${options.name}` : key),
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

interface Item {
  id: string;
  name: string;
}

const NO_DELETES: PendingDeleteRows = { hold: () => undefined, status: () => 'undoable', undo: () => undefined };

const THUMB = <span style={{ display: 'block', flexShrink: 0, height: 36, width: 36 }} />;

const ITEMS: Item[] = [
  { id: 'a', name: 'Poster' },
  { id: 'b', name: 'Banner' },
];

let host: HTMLDivElement;
let outside: HTMLButtonElement;
let root: Root;

beforeEach(() => {
  accountLifecycle.activate('pending-deletes');
  host = document.createElement('div');
  host.style.cssText = 'width:320px;';
  outside = document.createElement('button');
  outside.textContent = 'Outside';
  document.body.append(host, outside);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  outside.remove();
  accountLifecycle.invalidate();
});

const getKey = (item: Item) => item.id;

interface RowsProps {
  commit: (item: Item) => Promise<unknown> | void;
  controller: PendingDeleteController<Item>;
  onEdit: (item: Item) => void;
  onError: (error: unknown, item: Item) => void;
}

const Rows = ({ commit, controller, onEdit, onError }: RowsProps) => {
  const deletes = usePendingDeletes(controller, { commit, onError });

  return (
    <ListStack label="Items">
      {ITEMS.map((item) =>
        deletes.status(item.id) ? (
          <ListItemUndo key={item.id} deletes={deletes} itemKey={item.id} title={item.name} />
        ) : (
          <ListItem
            key={item.id}
            itemKey={item.id}
            title={item.name}
            onDelete={(row) => deletes.remove(item, row)}
            onEdit={() => onEdit(item)}
            onPress={() => undefined}
          />
        )
      )}
    </ListStack>
  );
};

/** The controller's owner, as a popover's trigger is: the list inside it can close and reopen. */
const Owner = ({
  durationMs,
  isOpen,
  ...rows
}: Omit<RowsProps, 'controller'> & { durationMs: number; isOpen: boolean }) => {
  const controller = usePendingDeleteController({ durationMs, getKey });

  return isOpen ? <Rows controller={controller} {...rows} /> : null;
};

const render = async ({
  commit = vi.fn(),
  durationMs = 60_000,
  isOpen = true,
  onEdit = vi.fn(),
  onError = vi.fn(),
}: {
  commit?: (item: Item) => Promise<unknown> | void;
  durationMs?: number;
  isOpen?: boolean;
  onEdit?: (item: Item) => void;
  onError?: (error: unknown, item: Item) => void;
} = {}) => {
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <Owner commit={commit} durationMs={durationMs} isOpen={isOpen} onEdit={onEdit} onError={onError} />
      </ChakraProvider>
    )
  );
};

const button = (name: string) =>
  [...host.querySelectorAll<HTMLButtonElement>('button')].find(
    (candidate) => candidate.getAttribute('aria-label') === name || candidate.textContent === name
  );
/** Moves the pointer and focus off the Undo row, which holds its window open while it has either. */
const leaveUndo = async () => {
  await userEvent.hover(outside);
  outside.focus();
};
const rowPrimary = (id: string) => host.querySelector<HTMLElement>(`[data-list-row="${id}"] [data-list-primary]`)!;
const undoOf = (name: string) => button(`common.list.undoDelete: ${name}`);

describe('pending deletes', () => {
  it('hides a deleted row behind its Undo at once, and Undo restores it without deleting, focus following', async () => {
    const commit = vi.fn();
    await render({ commit });

    await userEvent.click(button('common.delete: Poster')!);

    expect(button('Poster')).toBeUndefined();
    expect(document.activeElement).toBe(undoOf('Poster'));
    expect(host.querySelector('[data-list-row="a"]')?.textContent).toContain('Poster');

    await userEvent.keyboard('{Enter}');

    expect(undoOf('Poster')).toBeUndefined();
    expect(document.activeElement).toBe(rowPrimary('a'));
    expect(commit).not.toHaveBeenCalled();
  });

  it('commits exactly once when the Undo window ends', async () => {
    const commit = vi.fn(() => Promise.resolve());
    await render({ commit, durationMs: 20 });

    await userEvent.click(button('common.delete: Banner')!);
    await leaveUndo();

    await vi.waitFor(() => expect(commit).toHaveBeenCalledOnce());
    expect(commit).toHaveBeenCalledWith(ITEMS[1]);
    // Undo after the window ends does nothing.
    await act(() => undoOf('Banner')?.click());
    await new Promise((resolve) => {
      setTimeout(resolve, 40);
    });
    expect(commit).toHaveBeenCalledOnce();
  });

  it('keeps the Undo window through a closed list, showing the Undo again when it reopens', async () => {
    const commit = vi.fn();
    await render({ commit });

    await userEvent.click(button('common.delete: Poster')!);
    await render({ commit, isOpen: false });
    await render({ commit });

    expect(undoOf('Poster')).toBeDefined();
    expect(button('Poster')).toBeUndefined();
    expect(commit).not.toHaveBeenCalled();
  });

  it('commits a window that ends while the list is closed', async () => {
    const commit = vi.fn(() => Promise.resolve());
    await render({ commit, durationMs: 20 });

    await userEvent.click(button('common.delete: Poster')!);
    await render({ commit, durationMs: 20, isOpen: false });

    await vi.waitFor(() => expect(commit).toHaveBeenCalledExactlyOnceWith(ITEMS[0]));
  });

  it('holds the window while its Undo has focus, running out once focus leaves', async () => {
    const commit = vi.fn(() => Promise.resolve());
    await render({ commit, durationMs: 20 });

    await userEvent.click(button('common.delete: Poster')!);
    await userEvent.hover(outside);
    await new Promise((resolve) => {
      setTimeout(resolve, 60);
    });
    expect(document.activeElement).toBe(undoOf('Poster'));
    expect(commit).not.toHaveBeenCalled();

    outside.focus();
    await vi.waitFor(() => expect(commit).toHaveBeenCalledExactlyOnceWith(ITEMS[0]));
  });

  it('commits pending deletes when their owner unmounts', async () => {
    const commit = vi.fn();
    await render({ commit });

    await userEvent.click(button('common.delete: Poster')!);
    await act(() => root.unmount());

    expect(commit).toHaveBeenCalledExactlyOnceWith(ITEMS[0]);
    root = createRoot(host);
  });

  it('never commits once the account the delete started in has ended', async () => {
    const commit = vi.fn();
    await render({ commit });

    await userEvent.click(button('common.delete: Poster')!);
    accountLifecycle.activate('someone-else');
    await act(() => root.unmount());

    expect(commit).not.toHaveBeenCalled();
    root = createRoot(host);
  });

  it('puts the row back and reports a failed commit', async () => {
    const failure = new Error('offline');
    const onError = vi.fn();
    await render({ commit: () => Promise.reject(failure), durationMs: 20, onError });

    await userEvent.click(button('common.delete: Poster')!);
    await leaveUndo();

    await vi.waitFor(() => expect(onError).toHaveBeenCalledExactlyOnceWith(failure, ITEMS[0]));
    await vi.waitFor(() => expect(button('Poster')).toBeDefined());
    expect(undoOf('Poster')).toBeUndefined();
  });

  it('edits with F2 and deletes with Delete from a focused row', async () => {
    const onEdit = vi.fn();
    await render({ onEdit });

    rowPrimary('b').focus();
    await userEvent.keyboard('{F2}');
    expect(onEdit).toHaveBeenCalledExactlyOnceWith(ITEMS[1]);

    await userEvent.keyboard('{Delete}');
    expect(document.activeElement).toBe(undoOf('Banner'));
  });

  it('offers Edit and Delete from the right-click menu, leaving focus where each action puts it', async () => {
    const onEdit = vi.fn();
    await render({ onEdit });
    const menuItem = (label: string) =>
      [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((item) => item.textContent === label);

    await userEvent.click(rowPrimary('a'), { button: 'right' });
    await vi.waitFor(() => expect(menuItem('common.edit')).toBeDefined());
    await userEvent.click(menuItem('common.edit')!);
    expect(onEdit).toHaveBeenCalledExactlyOnceWith(ITEMS[0]);

    await userEvent.click(rowPrimary('b'), { button: 'right' });
    await vi.waitFor(() => expect(menuItem('common.delete')).toBeDefined());
    await userEvent.click(menuItem('common.delete')!);

    await vi.waitFor(() => expect(document.querySelector('[role="menu"]')).toBeNull());
    expect(document.activeElement).toBe(undoOf('Banner'));
  });

  it("keeps a long Undo title struck through in the row's title column at regular density", async () => {
    const longName = 'Wide cinematic establishing shot with dramatic lighting';
    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <ListStack label="Items">
            <ListItem itemKey="a" leading={THUMB} title="Poster" onPress={() => undefined} />
            <ListItemUndo deletes={NO_DELETES} itemKey="b" leading={THUMB} title={longName} />
          </ListStack>
        </ChakraProvider>
      )
    );

    const titleOf = (key: string) => host.querySelector<HTMLElement>(`[data-list-row="${key}"] [title]`)!;
    const live = titleOf('a');
    const undone = titleOf('b');

    expect(undone.getAttribute('title')).toBe(longName);
    expect(getComputedStyle(undone).textDecorationLine).toBe('line-through');
    expect(getComputedStyle(undone).color).not.toBe(getComputedStyle(live).color);
    expect(getComputedStyle(undone).fontSize).toBe(getComputedStyle(live).fontSize);
    expect(undone.getBoundingClientRect().left).toBeCloseTo(live.getBoundingClientRect().left, 0);
  });
});
