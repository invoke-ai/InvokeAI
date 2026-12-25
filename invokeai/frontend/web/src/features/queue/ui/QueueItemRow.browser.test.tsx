/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { QueueItemReadModel } from '@features/queue/core/types';

import { ChakraProvider } from '@chakra-ui/react';
import { setServerRemoteWorkersEnabled } from '@features/identity/data/api';
import { buildQueueItemOrigin } from '@features/queue/data/events';
import { createMenuPartLoader, MenuActionItem } from '@platform/ui/Menu';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type * as QueueDataStore from './queueDataStore';

import { QueueItemRow } from './QueueItemRow';
import { createTestQueueUiAdapter } from './queueUiAdapter.testing';
import { QueueUiProvider, type QueueUiAdapter } from './QueueUiContext';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: { id?: number; model?: string }) =>
      key === 'widgets.queue.itemTitle'
        ? `Queue item #${values?.id}`
        : key === 'widgets.queue.itemNumber'
          ? `#${values?.id}`
          : key === 'widgets.queue.loadingModel'
            ? `Loading ${values?.model}…`
            : key,
  }),
}));
const commands = vi.hoisted(() => ({
  cancelItem: vi.fn(() => Promise.resolve()),
  retryItems: vi.fn((itemIds: number[]) => Promise.resolve(itemIds)),
}));

vi.mock('@features/queue/publicApi', () => ({
  getQueueItemDetailOptions: (itemId: number) => ({
    queryFn: () => Promise.resolve(null),
    queryKey: ['queue', 'item-detail', itemId],
  }),
  getQueueReadModelOptions: () => ({ queryFn: () => Promise.resolve(null), queryKey: ['queue'] }),
  queueCommands: commands,
}));
vi.mock('./queueDataStore', async (importOriginal) => ({
  ...(await importOriginal<typeof QueueDataStore>()),
  refreshQueue: () => Promise.resolve(),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const item = (overrides: Partial<QueueItemReadModel> = {}): QueueItemReadModel => ({
  batchId: 'batch-1',
  createdAt: '2026-06-27T00:00:00Z',
  fieldValues: [{ fieldName: 'prompt', nodePath: 'positive_prompt', value: 'A castle at dusk' }],
  id: 7,
  resultImageNames: [],
  sessionId: 'session-1',
  status: 'pending',
  updatedAt: '2026-06-27T00:00:00Z',
  userId: 'user-1',
  ...overrides,
});

const adapter = createTestQueueUiAdapter;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  host = document.createElement('div');
  host.style.cssText = 'width:420px;';
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  setServerRemoteWorkersEnabled(undefined);
});

const render = async (ui: QueueUiAdapter, ...queueItems: QueueItemReadModel[]) => {
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <QueueUiProvider adapter={ui}>
          <div role="list">
            {queueItems.map((queueItem) => (
              <QueueItemRow key={queueItem.id} item={queueItem} />
            ))}
          </div>
        </QueueUiProvider>
      </ChakraProvider>
    )
  );
};

const primary = () => host.querySelector<HTMLElement>('[data-list-primary]')!;

describe('QueueItemRow', () => {
  it('is a list item whose row button discloses details while the cancel control stays beside it', async () => {
    await render(adapter(), item());

    const card = host.querySelector<HTMLElement>('[role="list"] > [role="listitem"]')!;

    expect(card).not.toBeNull();
    expect(card.querySelector('[role="presentation"] [data-list-primary]')).toBe(primary());
    expect(primary().tagName).toBe('BUTTON');
    expect(primary().getAttribute('aria-expanded')).toBe('false');
    // A row reads by what it made; its id stays alongside.
    expect(primary().textContent).toContain('A castle at dusk');
    expect(primary().textContent).toContain('#7');
    expect(card.textContent).not.toContain('common.prompt');

    const cancel = host.querySelector<HTMLButtonElement>('button[aria-label="widgets.queue.cancelItem"]')!;

    expect(cancel).not.toBeNull();
    expect(primary().contains(cancel)).toBe(false);
    expect(card.contains(cancel)).toBe(true);

    await act(() => cancel.click());
    expect(primary().getAttribute('aria-expanded')).toBe('false');

    await act(() => primary().click());
    expect(primary().getAttribute('aria-expanded')).toBe('true');
    // The details stay inside the list item, so they read as part of the row.
    expect(card.textContent).toContain('common.prompt');
    expect(primary().textContent).toContain('A castle at dusk');

    await act(() => primary().click());
    expect(primary().getAttribute('aria-expanded')).toBe('false');
    expect(card.textContent).not.toContain('common.prompt');
  });

  it('shows why a failed row failed on one line without expanding it', async () => {
    await render(
      adapter(),
      item({ errorMessage: 'CUDA out of memory\nTraceback (most recent call last)', status: 'failed' })
    );

    const card = host.querySelector<HTMLElement>('[role="listitem"]')!;

    expect(card.textContent).toContain('CUDA out of memory');
    expect(card.textContent).not.toContain('Traceback');
  });

  it('says which model a running item waits on before its first step', async () => {
    await render(
      adapter({ loadingModel: { getLabel: () => 'SDXL Base', subscribe: () => () => undefined } }),
      item({ status: 'in_progress' })
    );

    expect(host.textContent).toContain('Loading SDXL Base…');
  });

  it('lets a waiting workflow-call parent be canceled from its own row', async () => {
    commands.cancelItem.mockClear();
    await render(
      adapter(),
      item({ id: 11, status: 'waiting', device: null, startedAt: '2026-06-27T00:00:01Z', hydration: 'full' })
    );

    const cancel = host.querySelector<HTMLButtonElement>('button[aria-label="widgets.queue.cancelItem"]')!;

    expect(cancel).not.toBeNull();
    // A short visible status; the full one names its dot.
    expect(host.textContent).toContain('widgets.queue.waitingOnCall');
    expect(host.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
      'widgets.queue.waitingOnCalledWorkflow'
    );
    await act(() => cancel.click());
    expect(commands.cancelItem).toHaveBeenCalledWith(11);
  });

  it('distinguishes fresh and requeued remote waits from an ambiguous status event', async () => {
    await render(
      adapter(),
      item({ id: 21, status: 'waiting', device: null, startedAt: null, hydration: 'summary' }),
      item({
        id: 22,
        status: 'waiting',
        device: 'remote:Remote',
        startedAt: '2026-06-27T00:00:01Z',
        hydration: 'full',
      }),
      item({ id: 23, status: 'waiting', device: null, startedAt: '2026-06-27T00:00:01Z' })
    );

    const rows = [...host.querySelectorAll<HTMLElement>('[role="listitem"]')];
    expect(rows).toHaveLength(3);
    for (const row of rows.slice(0, 2)) {
      expect(row.textContent).toContain('widgets.queue.waitingForWorker');
      expect(row.textContent).not.toContain('widgets.queue.waitingOnCall');
      expect(row.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
        'widgets.queue.waitingForRemoteWorker'
      );
    }
    expect(rows[2]?.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe('widgets.queue.waiting');
  });

  it('preserves native waiting labels before hydration when Remote Workers is disabled', async () => {
    setServerRemoteWorkersEnabled(false);
    await render(
      adapter(),
      item({ id: 31, status: 'waiting' }),
      item({ id: 32, status: 'waiting', device: null, startedAt: '2026-06-27T00:00:01Z', hydration: 'full' }),
      item({ id: 33, status: 'waiting', device: 'remote:Remote', startedAt: '2026-06-27T00:00:01Z', hydration: 'full' })
    );
    const rows = [...host.querySelectorAll<HTMLElement>('[role="listitem"]')];
    expect(rows).toHaveLength(3);
    for (const row of rows.slice(0, 2)) {
      expect(row.textContent).toContain('widgets.queue.waitingOnCall');
      expect(row.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
        'widgets.queue.waitingOnCalledWorkflow'
      );
    }
    expect(rows[2]?.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
      'widgets.queue.waitingForRemoteWorker'
    );
  });

  it('offers retry on a failed root item and reports the retried id', async () => {
    const success = vi.fn();
    commands.retryItems.mockClear();
    await render(
      adapter({ notify: { error: () => undefined, info: () => undefined, success } }),
      item({ id: 12, status: 'failed' })
    );

    expect(host.querySelector('button[aria-label="widgets.queue.cancelItem"]')).toBeNull();
    const retry = host.querySelector<HTMLButtonElement>('button[aria-label="widgets.queue.retryItem"]')!;

    expect(retry).not.toBeNull();
    await act(async () => {
      retry.click();
      await Promise.resolve();
    });
    expect(commands.retryItems).toHaveBeenCalledWith([12]);
    expect(success).toHaveBeenCalledWith('widgets.queue.retryQueued', 'widgets.queue.retryQueuedDescription');
  });

  it('retries a Canvas job of a project closed here, and says another tab with it open receives the result', async () => {
    const success = vi.fn();
    const canvasJob = (id: number, projectId: string) =>
      item({ destination: 'canvas', id, origin: buildQueueItemOrigin('run-1', projectId), status: 'failed' });
    const retry = async (queueItem: QueueItemReadModel) => {
      await act(() => root.unmount());
      root = createRoot(host);
      await render(
        adapter({
          isProjectOpen: (projectId) => projectId === 'open-project',
          notify: { error: () => undefined, info: () => undefined, success },
        }),
        queueItem
      );
      await act(async () => {
        host.querySelector<HTMLButtonElement>('button[aria-label="widgets.queue.retryItem"]')!.click();
        await Promise.resolve();
      });
    };
    commands.retryItems.mockClear();

    await retry(canvasJob(15, 'closed-project'));
    expect(commands.retryItems).toHaveBeenCalledWith([15]);
    expect(success).toHaveBeenLastCalledWith(
      'widgets.queue.retryQueued',
      'widgets.queue.retryQueuedProjectClosedDescription'
    );

    await retry(canvasJob(16, 'open-project'));
    expect(success).toHaveBeenLastCalledWith('widgets.queue.retryQueued', 'widgets.queue.retryQueuedDescription');
  });

  it('hides retry on a failed workflow-call child and on rows the viewer cannot manage', async () => {
    await render(adapter(), item({ id: 13, parentItemId: 5, status: 'failed' }));
    expect(host.querySelector('button[aria-label="widgets.queue.retryItem"]')).toBeNull();

    await act(() => root.unmount());
    root = createRoot(host);
    await render(adapter({ canManageItem: () => false }), item({ id: 14, status: 'canceled' }));
    expect(host.querySelector('button[aria-label="widgets.queue.retryItem"]')).toBeNull();
  });

  const openMenu = async () => {
    await act(() =>
      primary().dispatchEvent(
        new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 20, clientY: 20 })
      )
    );

    return vi.waitFor(() => {
      const open = document.querySelector<HTMLElement>('[role="menu"]');
      expect(open).not.toBeNull();
      return open!;
    });
  };
  const RecallEntries = () => <MenuActionItem label="Recall entries" value="recall" onSelect={() => undefined} />;

  it('opens its menu at once and lets Escape close it while the recall entries still load', async () => {
    const itemRecallMenuGroup = createMenuPartLoader(() => new Promise<() => null>(() => {}));
    await render(adapter({ itemRecallMenuGroup }), item());

    const menu = await openMenu();
    // Only menu items while loading: an unavailable one in the entries' place.
    const items = [...menu.children].filter((child) => child.getAttribute('role') !== 'presentation');
    expect(items.map((child) => [child.getAttribute('role'), child.getAttribute('aria-disabled')])).toEqual([
      ['menuitem', 'true'],
    ]);
    expect(menu.textContent).toContain('common.loading');
    expect(menu.getAttribute('aria-busy')).toBe('true');

    await act(() => menu.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' })));
    await vi.waitFor(() => expect(document.querySelector('[role="menu"]')).toBeNull());
  });

  it('says the recall entries could not load, without unmounting the queue, and loads them on a later open', async () => {
    const importer = vi
      .fn<() => Promise<typeof RecallEntries>>()
      .mockRejectedValueOnce(new TypeError('Failed to fetch dynamically imported module'))
      .mockResolvedValue(RecallEntries);
    await render(adapter({ itemRecallMenuGroup: createMenuPartLoader(importer) }), item());

    let menu = await openMenu();
    await vi.waitFor(() => expect(menu.textContent).toContain('common.menuPartLoadFailed'));
    expect(menu.querySelector('[role="menuitem"]')?.getAttribute('aria-disabled')).toBe('true');
    expect(menu.getAttribute('aria-busy')).toBe('false');
    expect(primary().isConnected).toBe(true);

    await act(() => menu.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' })));
    await vi.waitFor(() => expect(document.querySelector('[role="menu"]')).toBeNull());
    menu = await openMenu();

    await vi.waitFor(() => expect(menu.textContent).toContain('Recall entries'));
    expect(importer).toHaveBeenCalledTimes(2);
  });
});
