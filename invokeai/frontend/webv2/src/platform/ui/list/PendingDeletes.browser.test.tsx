/* eslint-disable react-perf/jsx-no-new-function-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { ListItem, ListItemUndo } from './ListItem';
import { ListStack, usePendingDeletes } from './ListStack';

vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

interface Item {
  id: string;
  name: string;
}

const THUMB = <span style={{ display: 'block', flexShrink: 0, height: 36, width: 36 }} />;

const ITEMS: Item[] = [
  { id: 'a', name: 'Poster' },
  { id: 'b', name: 'Banner' },
];

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  accountLifecycle.activate('pending-deletes');
  host = document.createElement('div');
  host.style.cssText = 'width:320px;';
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  accountLifecycle.invalidate();
});

const Rows = ({
  commit,
  durationMs,
  onEdit,
  onError,
}: {
  commit: (item: Item) => Promise<unknown> | void;
  durationMs: number;
  onEdit: (item: Item) => void;
  onError: (error: unknown, item: Item) => void;
}) => {
  const [getKey] = useState(() => (item: Item) => item.id);
  const deletes = usePendingDeletes({ commit, durationMs, getKey, onError });

  return (
    <ListStack label="Items">
      {ITEMS.map((item) => {
        const status = deletes.status(item.id);

        return status ? (
          <ListItemUndo
            key={item.id}
            isCommitting={status === 'committing'}
            itemKey={item.id}
            title={item.name}
            onUndo={(row) => deletes.undo(item.id, row)}
          />
        ) : (
          <ListItem
            key={item.id}
            itemKey={item.id}
            title={item.name}
            onDelete={(row) => deletes.remove(item, row)}
            onEdit={() => onEdit(item)}
            onPress={() => undefined}
          />
        );
      })}
    </ListStack>
  );
};

const render = async ({
  commit = vi.fn(),
  durationMs = 60_000,
  onEdit = vi.fn(),
  onError = vi.fn(),
}: {
  commit?: (item: Item) => Promise<unknown> | void;
  durationMs?: number;
  onEdit?: (item: Item) => void;
  onError?: (error: unknown, item: Item) => void;
} = {}) => {
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <Rows commit={commit} durationMs={durationMs} onEdit={onEdit} onError={onError} />
      </ChakraProvider>
    )
  );
};

const button = (name: string) =>
  [...host.querySelectorAll<HTMLButtonElement>('button')].find(
    (candidate) => candidate.getAttribute('aria-label') === name || candidate.textContent === name
  );
const rowPrimary = (id: string) => host.querySelector<HTMLElement>(`[data-list-row="${id}"] [data-list-primary]`)!;
const undoOf = (name: string) => button(`common.undo: ${name}`);

describe('usePendingDeletes', () => {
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

    await vi.waitFor(() => expect(commit).toHaveBeenCalledOnce());
    expect(commit).toHaveBeenCalledWith(ITEMS[1]);
    // Undo after the window ends does nothing.
    await act(() => undoOf('Banner')?.click());
    await new Promise((resolve) => {
      setTimeout(resolve, 40);
    });
    expect(commit).toHaveBeenCalledOnce();
  });

  it('commits pending deletes when the list unmounts', async () => {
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
            <ListItemUndo itemKey="b" leading={THUMB} title={longName} onUndo={() => undefined} />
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
