/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type {
  QueueBatchItem,
  QueueBatchItemPage,
  QueueBatchPage,
  QueueBatchSummary,
  QueueLaneSection,
} from '@features/queue/core/lane';
import type { QueueItemDetailReadModel, QueueStatusReadModel } from '@features/queue/core/types';
import type * as BatchApi from '@features/queue/data/batchApi';

import { ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeAll, beforeEach, describe, expect, it, type Mock, vi } from 'vitest';

const commands = vi.hoisted(() => ({
  cancelBatch: vi.fn(() => Promise.resolve(1)),
  cancelBatchQueued: vi.fn(() => Promise.resolve(1)),
  pauseAfterBatch: vi.fn(() => Promise.resolve()),
  retryBySelector: vi.fn(() => Promise.resolve([1])),
  retryItems: vi.fn(() => Promise.resolve([1])),
  setBatchBand: vi.fn(() => Promise.resolve({})),
}));
const readQueueBatches = vi.hoisted(() => vi.fn());
const readQueueBatchItems = vi.hoisted(() => vi.fn());
const readDetail = vi.hoisted(() => vi.fn<(itemId: number) => QueueItemDetailReadModel | null>(() => null));

vi.mock('@features/queue/publicApi', () => ({
  getQueueItemDetailOptions: (itemId: number) => ({
    queryFn: () => readDetail(itemId),
    queryKey: ['queue', 'item-detail', itemId],
  }),
  queueCommands: commands,
}));
vi.mock('@features/queue/data/batchApi', async (importOriginal) => ({
  ...(await importOriginal<typeof BatchApi>()),
  readQueueBatchItems,
  readQueueBatches,
}));

import { queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { getQueueConfirmation, getQueueConfirmationReturnFocus } from '@features/queue/ui/queueConfirmationStore';
import { createTestQueueUiAdapter, createTestQueueWidgetRuntime } from '@features/queue/ui/queueUiAdapter.testing';
import {
  QUEUE_RECALL_KINDS,
  QueueUiProvider,
  type QueueBatchRecallScope,
  type QueueBatchRecallState,
  type QueueUiAdapter,
  type QueueWidgetRuntime,
} from '@features/queue/ui/QueueUiContext';
import { requestQueueItemReveal } from '@features/queue/ui/queueUiStore';
import { dragWithMouse } from '@platform/browser/mouseDrag.testing';
import { createMenuPartLoader } from '@platform/ui/Menu';

import { openedBatch } from './BatchRow';
import { QueueLaneHeaderLabel } from './LaneHeader';
import { QueueLaneView } from './QueueLaneView';

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  fallbackNS: 'translation',
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const batch = (id: string, overrides: Partial<QueueBatchSummary> = {}): QueueBatchSummary => ({
  avgDurationSeconds: 14,
  batchId: id,
  completedAt: null,
  counts: { canceled: 0, completed: 0, failed: 0, inProgress: 0, pending: 4, total: 4, waiting: 0 },
  createdAt: '2026-12-01T00:00:00Z',
  destination: 'gallery',
  firstError: null,
  origin: null,
  pauseAfter: false,
  priority: 0,
  projectId: null,
  queueId: 'default',
  resultPreview: { refs: [], total: 0 },
  running: [],
  runs: 4,
  sampleFieldValues: [{ fieldName: 'value', nodePath: 'positive_prompt', value: `prompt ${id}` }],
  startedAt: null,
  userDisplayName: null,
  userEmail: null,
  userId: 'me',
  variations: null,
  workflowName: null,
  ...overrides,
});

const sections: Record<QueueLaneSection, QueueBatchSummary[]> = {
  history: [
    batch('done', {
      completedAt: '2026-12-01T00:05:00Z',
      counts: { ...batch('x').counts, completed: 60, pending: 0, total: 60 },
      origin: 'origin-done',
    }),
    batch('broken', {
      counts: { ...batch('x').counts, failed: 1, pending: 0, total: 1 },
      firstError: { errorMessage: 'CUDA out of memory.', errorType: 'torch.OutOfMemoryError', itemId: 42 },
    }),
  ],
  next: [
    batch('harbor'),
    batch('portrait'),
    batch('upscale', {
      sampleFieldValues: [{ fieldName: 'size', nodePath: 'tiles', value: 1024 }],
      workflowName: 'Upscale 4x',
    }),
  ],
  now: [
    batch('castle', {
      counts: { canceled: 0, completed: 4, failed: 0, inProgress: 1, pending: 15, total: 20, waiting: 0 },
      running: [{ device: null, itemId: 7, startedAt: null }],
    }),
  ],
};

const batchItem = (batchId: string, id: number, overrides: Partial<QueueBatchItem> = {}): QueueBatchItem => ({
  batchId,
  completedAt: '2026-12-01T00:00:21Z',
  createdAt: '2026-12-01T00:00:00Z',
  destination: 'gallery',
  device: null,
  errorMessage: null,
  errorType: null,
  fieldValues: [{ fieldName: 'value', nodePath: 'seed', value: 700 + id }],
  id,
  origin: null,
  parentItemId: null,
  priority: 0,
  resultRefs: [{ kind: 'image', name: `${id}.png` }],
  retriedFromItemId: null,
  sessionId: null,
  startedAt: '2026-12-01T00:00:00Z',
  status: 'completed',
  userDisplayName: null,
  userEmail: null,
  userId: 'me',
  ...overrides,
});

const range = (from: number, count: number) => Array.from({ length: count }, (_, index) => from + index);
const batchItems: Record<string, QueueBatchItemPage[]> = {
  broken: [{ items: [batchItem('broken', 42, { resultRefs: null, status: 'failed' })], nextCursor: null, total: 1 }],
  harbor: [
    {
      items: ['a sailor', 'a nun'].map((prompt, index) =>
        batchItem('harbor', 201 + index, {
          fieldValues: [
            { fieldName: 'value', nodePath: 'positive_prompt', value: `portrait of ${prompt}` },
            { fieldName: 'value', nodePath: 'seed', value: 3812055771 + index },
          ],
          resultRefs: null,
          status: 'pending',
        })
      ),
      nextCursor: null,
      total: 2,
    },
  ],
  done: [
    { items: range(101, 50).map((id) => batchItem('done', id)), nextCursor: 'page-2', total: 60 },
    { items: range(151, 10).map((id) => batchItem('done', id)), nextCursor: null, total: 60 },
  ],
  upscale: [{ items: [batchItem('upscale', 300, { status: 'pending' })], nextCursor: null, total: 1 }],
};

const recallState: QueueBatchRecallState = {
  formatScheduler: (scheduler) => scheduler.toUpperCase(),
  isPending: false,
  options: Object.fromEntries(
    QUEUE_RECALL_KINDS.map((kind) => [kind, { available: true, listed: true, reason: null }])
  ) as QueueBatchRecallState['options'],
  submission: {
    negativePrompt: 'blurry',
    positivePrompt: 'portrait of {a sailor|a nun}',
    settings: {
      cfgScale: 6,
      height: 1280,
      loraCount: 2,
      model: 'Juggernaut XL',
      scheduler: 'euler',
      steps: 30,
      width: 1024,
    },
  },
};
const RecallScope: QueueBatchRecallScope = ({ children }) => children(recallState);

const page = (items: QueueBatchSummary[], failed = 0): QueueBatchPage => ({
  items,
  nextCursor: null,
  totals: { all: items.length, canceled: 0, failed },
});

const queueStatus = (isStarted: boolean): QueueStatusReadModel => ({
  processor: { isProcessing: isStarted, isStarted },
  queue: {
    canceled: 0,
    completed: 4,
    failed: 1,
    inProgress: 1,
    pending: 23,
    queueId: 'default',
    total: 29,
    waiting: 0,
  },
});
const STATUS_KEY = ['queue', 'status', 'all'];

let host: HTMLDivElement;
let root: Root;
let client: QueryClient;

// The lane's first open waits on this load; done up front, every open in a test is synchronous.
beforeAll(async () => {
  openedBatch.load();
  await vi.waitFor(() => expect(openedBatch.getSnapshot().status).toBe('loaded'));
});
type Notify = QueueUiAdapter['notify'];
let notify: { [K in keyof Notify]: Mock<Notify[K]> };

beforeEach(() => {
  host = document.createElement('div');
  host.style.cssText = 'width:380px;height:700px;display:flex;flex-direction:column;';
  document.body.append(host);
  root = createRoot(host);
  client = new QueryClient();
  client.setQueryData(STATUS_KEY, queueStatus(true));
  notify = { error: vi.fn(), info: vi.fn(), success: vi.fn(), undoable: vi.fn() };
  readQueueBatches.mockReset();
  readQueueBatches.mockImplementation(({ section, status }: { section: QueueLaneSection; status?: string }) =>
    Promise.resolve(
      section === 'history' && status === 'failed'
        ? page([sections.history[1]!], 1)
        : page(sections[section], section === 'history' ? 1 : 0)
    )
  );
  readQueueBatchItems.mockReset();
  readQueueBatchItems.mockImplementation((batchId: string, { cursor }: { cursor: string | null }) =>
    Promise.resolve(batchItems[batchId]?.[cursor ? 1 : 0] ?? { items: [], nextCursor: null, total: 0 })
  );
  readDetail.mockReset();
  vi.spyOn(queueBackend, 'readStatus').mockResolvedValue(queueStatus(true));
  Object.values(commands).forEach((command) => command.mockClear());
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  vi.restoreAllMocks();
});

const render = async (
  overrides: Partial<QueueUiAdapter> = {},
  runtime: QueueWidgetRuntime = createTestQueueWidgetRuntime(),
  view: 'lane' | 'scope' = 'lane',
  isReady = () => host.querySelectorAll('[data-queue-batch-id]').length === 6
) => {
  await act(() =>
    root.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <QueryClientProvider client={client}>
            <QueueUiProvider
              adapter={createTestQueueUiAdapter({
                batchRecall: createMenuPartLoader(() => Promise.resolve(RecallScope)),
                notify,
                ...overrides,
              })}
            >
              {view === 'lane' ? <QueueLaneView runtime={runtime} /> : <QueueLaneHeaderLabel />}
            </QueueUiProvider>
          </QueryClientProvider>
        </ChakraProvider>
      </I18nextProvider>
    )
  );

  if (view === 'lane') {
    await expect.poll(isReady).toBe(true);
  }
};

const frames = (count: number) =>
  act(async () => {
    for (let left = count; left > 0; left -= 1) {
      await new Promise(requestAnimationFrame);
    }
  });
const refresh = () => act(() => client.invalidateQueries({ queryKey: ['queue', 'batches'] }));

const header = (section: QueueLaneSection) =>
  host.querySelector<HTMLButtonElement>(`[data-lane-section-header="${section}"]`)!;
const headerText = (section: QueueLaneSection) =>
  host.querySelector(`[data-lane-section="${section}"]`)?.textContent ?? '';
const row = (id: string) => host.querySelector<HTMLElement>(`[data-queue-batch-id="${id}"]`)!;
const title = (id: string) => row(id).querySelector<HTMLButtonElement>('button[aria-expanded]')!;
const button = (scope: ParentNode, name: string) =>
  [...scope.querySelectorAll<HTMLButtonElement>('button')].find((element) => element.ariaLabel === name)!;
const menuItem = (name: RegExp) =>
  [...document.querySelectorAll<HTMLElement>('[role^="menuitem"]')].find((item) => name.test(item.textContent ?? ''))!;
const textButton = (scope: ParentNode, text: string) =>
  [...scope.querySelectorAll<HTMLButtonElement>('button')].find((element) => element.textContent === text)!;
const openBatch = async (id: string, ready: () => unknown) => {
  await act(() => title(id).click());
  await expect.poll(ready).toBeTruthy();
};
const description = (element: Element) =>
  (element.getAttribute('aria-describedby') ?? '')
    .split(' ')
    .map((id) => document.getElementById(id)?.textContent)
    .join(' ');

describe('the queue lane', () => {
  it('keeps a collapsed section collapsed across remounts, through the widget state', async () => {
    const runtime = createTestQueueWidgetRuntime();
    await render({}, runtime);

    await act(() => header('now').click());
    expect(header('now').getAttribute('aria-expanded')).toBe('false');
    expect(row('castle')).toBeNull();

    await act(() => root.unmount());
    root = createRoot(host);
    await act(() =>
      root.render(
        <I18nextProvider i18n={i18n}>
          <ChakraProvider value={system}>
            <QueryClientProvider client={client}>
              <QueueUiProvider adapter={createTestQueueUiAdapter({ notify })}>
                <QueueLaneView runtime={runtime} />
              </QueueUiProvider>
            </QueryClientProvider>
          </ChakraProvider>
        </I18nextProvider>
      )
    );
    await expect.poll(() => header('now')?.getAttribute('aria-expanded')).toBe('false');

    await act(() => header('now').click());
    expect(header('now').getAttribute('aria-expanded')).toBe('true');
    expect(runtime.state.getSnapshot().collapsed).toEqual([]);
  });

  it('opens one batch at a time, and closes it on a second click', async () => {
    await render();

    await act(() => title('harbor').click());
    expect(title('harbor').getAttribute('aria-expanded')).toBe('true');

    await act(() => title('portrait').click());
    expect(title('harbor').getAttribute('aria-expanded')).toBe('false');
    expect(title('portrait').getAttribute('aria-expanded')).toBe('true');

    await act(() => title('portrait').click());
    expect(title('portrait').getAttribute('aria-expanded')).toBe('false');

    await openBatch('harbor', () => row('harbor').querySelector('button[aria-pressed]'));
    expect(
      [...row('harbor').querySelectorAll('button[aria-pressed]')].map((line) => line.getAttribute('aria-label'))
    ).toEqual(['Item 1, sailor, seed 3812055771', 'Item 2, nun, seed 3812055772']);
    await act(() => row('harbor').dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' })));
    expect(title('harbor').getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(title('harbor'));
  });

  it('promotes a queued batch to run first, and Undo puts it back in its band', async () => {
    await render();

    await act(() => button(row('portrait'), 'Run first').click());

    expect(commands.setBatchBand).toHaveBeenCalledExactlyOnceWith('portrait', 'first');
    expect(document.activeElement).toBe(title('portrait'));
    await expect.poll(() => notify.undoable.mock.calls.length).toBe(1);
    const [, notice] = notify.undoable.mock.calls[0] as [string, { onUndo: () => void }];
    notice.onUndo();
    expect(commands.setBatchBand).toHaveBeenLastCalledWith('portrait', 'normal');
  });

  it('cancels only the queued rest of a running batch, or the whole batch, from its menu', async () => {
    await render();

    await act(() => button(row('castle'), 'Batch actions').click());
    await act(() => menuItem(/^Cancel queued/).click());
    await act(() => getQueueConfirmation()!.onConfirm());
    expect(commands.cancelBatchQueued).toHaveBeenCalledExactlyOnceWith('castle');
    expect(commands.cancelBatch).not.toHaveBeenCalled();

    await act(() => button(row('castle'), 'Batch actions').click());
    await act(() => menuItem(/^Cancel batch/).click());
    await act(() => getQueueConfirmation()!.onConfirm());
    expect(commands.cancelBatch).toHaveBeenCalledExactlyOnceWith('castle');
  });

  it('moves focus to the next batch when a confirmed cancel removes the focused one', async () => {
    await render();

    await act(() => button(row('portrait'), 'Cancel batch').click());
    expect(document.activeElement).toBe(title('portrait'));
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(page(sections[section].filter((item) => item.batchId !== 'portrait')))
    );
    await act(() => getQueueConfirmation()!.onConfirm());
    await act(() => client.invalidateQueries({ queryKey: ['queue', 'batches'] }));

    await expect.poll(() => row('portrait')).toBeNull();
    await expect.poll(() => document.activeElement).toBe(title('upscale'));
  });

  it('leaves focus outside the lane alone, and hands the confirmation the next batch for when it closes', async () => {
    await render();
    await act(() => button(row('portrait'), 'Cancel batch').click());
    const dialog = Object.assign(document.createElement('div'), { role: 'alertdialog' });
    const field = dialog.appendChild(document.createElement('input'));
    document.body.append(dialog);
    await act(() => field.focus());
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(page(sections[section].filter((item) => item.batchId !== 'portrait')))
    );

    await refresh();
    await expect.poll(() => row('portrait')).toBeNull();
    expect(document.activeElement).toBe(field);
    expect(getQueueConfirmationReturnFocus()).toBe(title('upscale'));

    // Focus that falls to the page for another reason is not pulled back into the lane by a later change.
    dialog.remove();
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(page(sections[section].filter((item) => !['harbor', 'portrait'].includes(item.batchId))))
    );
    await refresh();
    await expect.poll(() => row('harbor')).toBeNull();
    await frames(3);
    expect(document.activeElement).toBe(document.body);
  });

  it('asks for the next page once a refetch of the first settles, not while it runs', async () => {
    const older = batch('older', { completedAt: '2026-11-30T00:00:00Z', counts: { ...batch('x').counts, pending: 0 } });
    const pageTwo = vi.fn<() => Promise<QueueBatchPage>>(() => new Promise(() => {}));
    let releaseFirst: (() => void) | null = null;
    const firstPage = (section: QueueLaneSection) => ({
      ...page(sections[section]),
      nextCursor: section === 'history' ? 'h2' : null,
    });
    readQueueBatches.mockImplementation(({ cursor, section }: { cursor?: string | null; section: QueueLaneSection }) =>
      cursor
        ? pageTwo()
        : section === 'history' && pageTwo.mock.calls.length > 0
          ? new Promise((resolve) => {
              releaseFirst = () => resolve(firstPage(section));
            })
          : Promise.resolve(firstPage(section))
    );
    await render();
    await expect.poll(() => pageTwo.mock.calls.length).toBe(1);

    // The refetch replaces the page-two read in flight; its trigger waits for the refetch.
    pageTwo.mockResolvedValueOnce(page([older]));
    await act(() => {
      void client.invalidateQueries({ queryKey: ['queue', 'batches'] });
    });
    await expect.poll(() => releaseFirst).not.toBeNull();
    await frames(3);
    expect(pageTwo).toHaveBeenCalledTimes(1);

    await act(() => releaseFirst!());
    await expect.poll(() => row('older')).not.toBeNull();
    expect(pageTwo).toHaveBeenCalledTimes(2);
  });

  it('keeps the row in view where it was as batches arrive above it, and leaves a later scroll alone', async () => {
    const done = {
      completedAt: '2026-11-30T00:00:00Z',
      counts: { ...batch('x').counts, completed: 1, pending: 0, total: 1 },
    };
    const older = range(1, 40).map((index) => batch(`old-${index}`, done));
    let queued = sections.next;
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(page(section === 'history' ? older : section === 'next' ? queued : sections[section]))
    );
    await render({}, undefined, 'lane', () => row('old-1') !== null);
    const lane = host.querySelector<HTMLElement>('[data-queue-lane]')!;
    let viewport = lane.parentElement!;
    while (viewport.scrollHeight <= viewport.clientHeight) {
      viewport = viewport.parentElement!;
    }
    await act(() => {
      viewport.scrollTop = 500;
    });
    await frames(3);
    const top = viewport.getBoundingClientRect().top;
    const slots = () => [...lane.querySelectorAll<HTMLElement>('[data-lane-row]')];
    const inView = slots().find((slot) => slot.getBoundingClientRect().bottom > top)!;
    const key = inView.dataset.laneRow!;
    const at = inView.getBoundingClientRect().top;
    const position = () =>
      slots()
        .find((slot) => slot.dataset.laneRow === key)!
        .getBoundingClientRect().top;

    queued = [batch('arrived-1'), batch('arrived-2'), ...queued];
    const height = lane.style.height;
    await refresh();
    await expect.poll(() => lane.style.height).not.toBe(height);
    expect(Math.abs(position() - at)).toBeLessThan(1);

    // The reader scrolls right after the next refresh lands; nothing pulls the view back.
    queued = [batch('arrived-3'), ...queued];
    const grown = lane.style.height;
    await refresh();
    await expect.poll(() => lane.style.height).not.toBe(grown);
    const scrolled = viewport.scrollTop + 150;
    await act(() => {
      viewport.scrollTop = scrolled;
    });
    await frames(20);
    expect(viewport.scrollTop).toBe(scrolled);
  });

  it('tells apart two people’s batches that share a legacy id, in Now and when one is opened', async () => {
    const castle = sections.now[0]!;
    const theirs = {
      ...castle,
      running: [{ device: null, itemId: 8, startedAt: null }],
      userDisplayName: 'Ada',
      userId: 'ada',
    };
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(
        page(section === 'now' ? [castle, theirs] : section === 'next' ? sections.next.slice(0, 2) : sections[section])
      )
    );
    await render({ currentUserId: 'me', queueJobsScope: 'everyone', viewer: 'admin' });
    const titles = () =>
      [...host.querySelectorAll('[data-queue-batch-id="castle"]')].map((element) =>
        element.querySelector<HTMLButtonElement>('button[aria-expanded]')!
      );
    const expanded = () => titles().map((element) => element.getAttribute('aria-expanded'));
    expect(expanded()).toEqual(['false', 'false']);

    await act(() => titles()[1]!.click());
    expect(expanded()).toEqual(['false', 'true']);
  });

  it('says who paused the queue, by role', async () => {
    client.setQueryData(STATUS_KEY, queueStatus(false));
    const badges: string[] = [];

    for (const viewer of ['admin', 'member', 'single'] as const) {
      await render({ viewer });
      badges.push(headerText('now'));
    }

    expect(badges).toEqual([
      expect.stringContaining('Paused for everyone'),
      expect.stringContaining('Paused by an administrator'),
      expect.stringMatching(/Paused$/),
    ]);
  });

  it('filters history to failed batches, and says so in its header until the filter is cleared', async () => {
    await render();

    await act(() => button(host, 'Filter history').click());
    await act(() => menuItem(/^Failed/).click());

    await expect.poll(() => row('done')).toBeNull();
    expect(document.activeElement).toBe(button(host, 'Clear the filter'));
    expect(readQueueBatches).toHaveBeenCalledWith(
      expect.objectContaining({ section: 'history', status: 'failed' }),
      expect.anything()
    );
    expect(headerText('history')).toContain('1 failed');

    await act(() => button(host, 'Clear the filter').click());
    await expect.poll(() => row('done')).not.toBeNull();
  });

  it('opens a batch inline while narrow, and in an inspector beside the lane once the widget is wide', async () => {
    await render();
    await openBatch('done', () => textButton(row('done'), 'Recall'));
    expect(host.querySelector('[data-queue-batch-inspector]')).toBeNull();

    host.style.width = '760px';

    const inspector = () => host.querySelector<HTMLElement>('[data-queue-batch-inspector="done"]');
    await expect.poll(() => inspector() && textButton(inspector()!, 'Recall')).toBeTruthy();
    expect(textButton(row('done'), 'Recall')).toBeUndefined();
    expect(title('done').getAttribute('aria-expanded')).toBe('true');

    await act(() => inspector()!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' })));
    expect(inspector()).toBeNull();
    expect(title('done').getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(title('done'));
  });

  it('moves a queued batch to the band it is dropped on, before the server answers', async () => {
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(
        page(
          section === 'next'
            ? sections.next.map((item) => (item.batchId === 'upscale' ? { ...item, priority: -1 } : item))
            : sections[section]
        )
      )
    );
    let answer: (value: object) => void = () => {};
    commands.setBatchBand.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          answer = resolve;
        })
    );
    await render();
    const order = () =>
      [...host.querySelectorAll('[data-queue-batch-section="next"]')].map((element) =>
        element.getAttribute('data-queue-batch-id')
      );
    expect(order()).toEqual(['harbor', 'portrait', 'upscale']);

    await dragWithMouse(title('harbor'), () => row('upscale'));

    expect(commands.setBatchBand).toHaveBeenCalledExactlyOnceWith('harbor', 'last');
    await expect.poll(order).toEqual(['portrait', 'harbor', 'upscale']);
    await act(() => answer({}));
  });

  it('puts a batch back in its band and reports the error when the server refuses the move', async () => {
    let refuse: (error: Error) => void = () => {};
    commands.setBatchBand.mockImplementationOnce(
      () =>
        new Promise((_, reject) => {
          refuse = reject;
        })
    );
    await render();
    const order = () =>
      [...host.querySelectorAll('[data-queue-batch-section="next"]')].map((element) =>
        element.getAttribute('data-queue-batch-id')
      );

    await act(() => button(row('portrait'), 'Run first').click());
    expect(order()).toEqual(['portrait', 'harbor', 'upscale']);

    await act(() => refuse(new Error('busy')));
    await expect.poll(order).toEqual(['harbor', 'portrait', 'upscale']);
    expect(notify.error).toHaveBeenCalledOnce();
    expect(notify.undoable).not.toHaveBeenCalled();
  });

  it('drags neither running batches nor, for a member, other people’s, and drops nothing into Now', async () => {
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(
        page(
          section === 'next'
            ? sections.next.map((item) => (item.batchId === 'harbor' ? { ...item, userId: 'someone-else' } : item))
            : sections[section]
        )
      )
    );
    await render({ currentUserId: 'me', viewer: 'member' });
    // The First zone of the dragged batch's owner, if a drag started; the row underneath otherwise.
    const firstZoneOr = (owner: string, fallback: string) => () =>
      host.querySelector(`[data-lane-row="band-zone:${owner}:first"]`) ?? row(fallback);

    await dragWithMouse(title('castle'), firstZoneOr('me', 'portrait'));
    await dragWithMouse(title('harbor'), firstZoneOr('someone-else', 'portrait'));
    await dragWithMouse(title('portrait'), () => row('castle'));

    expect(commands.setBatchBand).not.toHaveBeenCalled();
    expect(host.querySelector('[data-lane-row^="band-zone:"]')).toBeNull();
  });

  it('reveals a requested item by opening its batch with the item picked', async () => {
    vi.spyOn(queueBackend, 'getItem').mockResolvedValue({ batchId: 'done', id: 130, status: 'completed' });
    await render();

    await act(() => requestQueueItemReveal(130));

    await expect.poll(() => title('done').getAttribute('aria-expanded')).toBe('true');
    await expect.poll(() => button(row('done'), 'Result #130')?.getAttribute('aria-pressed')).toBe('true');
    expect(row('done').textContent).toContain('#130');
  });
});

describe('an opened batch', () => {
  it('recalls the batch from its own origin, from Recall and from the A key', async () => {
    const handlers = new Map<string, () => unknown>();
    const runtime: QueueWidgetRuntime = {
      ...createTestQueueWidgetRuntime(),
      commands: {
        register: ({ handler, id }) => {
          handlers.set(id, handler);
          return () => handlers.delete(id);
        },
      },
    };
    const recallBatch = vi.fn();
    await render({ recallBatch }, runtime);
    await openBatch('done', () => textButton(row('done'), 'Recall'));

    expect(row('done').textContent).toContain('Juggernaut XL · 1024×1280 · 30 steps · CFG 6 · EULER · 2 LoRAs');
    await act(() => textButton(row('done'), 'Recall').click());
    const target = { fieldValues: sections.history[0]!.sampleFieldValues, origin: 'origin-done', workflowName: null };
    expect(recallBatch).toHaveBeenLastCalledWith(target, 'all');

    expect(row('done').hasAttribute('data-queue-recall-item')).toBe(true);
    await act(() => handlers.get('queue.recallAll')!());
    expect(recallBatch).toHaveBeenCalledTimes(2);
    expect(recallBatch).toHaveBeenLastCalledWith(target, 'all');
  });

  it('keeps Seed unavailable until a result is picked, then shows that result and recalls its seed', async () => {
    const recallBatch = vi.fn();
    await render({ recallBatch });
    await openBatch('done', () => button(row('done'), 'Result #102'));

    await act(() => button(row('done'), 'Recall options').click());
    await expect.poll(() => menuItem(/^Seed/)?.getAttribute('aria-disabled')).toBe('true');
    expect(description(menuItem(/^Seed/))).toContain('Pick a result first; a batch has many seeds.');
    await act(() => document.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' })));

    await act(() => button(row('done'), 'Result #102').click());
    expect(button(row('done'), 'Result #102').getAttribute('aria-pressed')).toBe('true');
    expect(row('done').textContent).toContain('#102');
    expect(row('done').textContent).toContain('802');
    expect(row('done').textContent).toContain('21s');

    await act(() => button(row('done'), 'Recall options').click());
    await expect.poll(() => menuItem(/^Seed/)?.getAttribute('aria-disabled')).toBeNull();
    await act(() => menuItem(/^Seed/).click());
    expect(recallBatch).toHaveBeenLastCalledWith(
      expect.objectContaining({ fieldValues: batchItems.done![0]!.items[1]!.fieldValues }),
      'seed'
    );
  });

  it('loads the next page of results when "+N" asks for more', async () => {
    await render();
    await openBatch('done', () => button(row('done'), 'Show 40 more'));

    expect(row('done').querySelectorAll('button[aria-label^="Result #"]').length).toBe(20);
    await act(() => button(row('done'), 'Show 40 more').click());

    await expect.poll(() => row('done').querySelectorAll('button[aria-label^="Result #"]').length).toBe(60);
    expect(readQueueBatchItems).toHaveBeenLastCalledWith(
      'done',
      expect.objectContaining({ cursor: 'page-2', group: 'finished' }),
      expect.anything()
    );
  });

  it('leads a failed batch with its error, and Retry queues its failed items again', async () => {
    await render();
    await openBatch('broken', () => textButton(row('broken'), 'Retry'));

    expect(row('broken').textContent).toContain('torch.OutOfMemoryError');
    expect(row('broken').textContent).toContain('CUDA out of memory.');
    await act(() => textButton(row('broken'), 'Retry').click());
    expect(commands.retryBySelector).toHaveBeenCalledExactlyOnceWith({ batchId: 'broken', statuses: ['failed'] });
  });

  it('offers a workflow run its named inputs and Open workflow, not recall', async () => {
    const workflow = { nodes: [{ data: { inputs: { size: { label: 'Tile size' } }, label: 'Tiles' }, id: 'tiles' }] };
    readDetail.mockImplementation((itemId) => ({ ...({} as QueueItemDetailReadModel), id: itemId, workflow }));
    const openWorkflow = vi.fn();
    await render({ openWorkflow });
    await openBatch('upscale', () => !textButton(row('upscale'), 'Open workflow')?.disabled);

    expect(row('upscale').textContent).toContain('Tiles · Tile size1024');
    expect(textButton(row('upscale'), 'Recall')).toBeUndefined();
    await act(() => textButton(row('upscale'), 'Open workflow').click());
    expect(openWorkflow).toHaveBeenCalledExactlyOnceWith(workflow, 'Upscale 4x');
  });

  it('opens the workflow of a running batch from its running item before any item list loads', async () => {
    const workflow = { nodes: [] };
    readDetail.mockImplementation((itemId) => ({ ...({} as QueueItemDetailReadModel), id: itemId, workflow }));
    readQueueBatches.mockImplementation(({ section }: { section: QueueLaneSection }) =>
      Promise.resolve(
        page(section === 'now' ? [{ ...sections.now[0]!, workflowName: 'Tiled upscale' }] : sections[section])
      )
    );
    const openWorkflow = vi.fn();
    await render({ openWorkflow });
    await openBatch('castle', () => !textButton(row('castle'), 'Open workflow')?.disabled);

    await act(() => textButton(row('castle'), 'Open workflow').click());
    expect(openWorkflow).toHaveBeenCalledExactlyOnceWith(workflow, 'Tiled upscale');
    expect(readDetail).toHaveBeenCalledWith(7);
  });
});

describe('the queue scope switch', () => {
  it('writes the chosen scope, and offers Everyone only to those who can see it', async () => {
    const setQueueJobsScope = vi.fn();
    await render({ activeProjectId: 'project-1', setQueueJobsScope, viewer: 'admin' }, undefined, 'scope');

    const scopeButton = host.querySelector<HTMLButtonElement>('button')!;
    expect(scopeButton.ariaLabel).toContain(scopeButton.textContent);
    await act(() => scopeButton.click());
    await act(() => menuItem(/^This project/).click());
    expect(setQueueJobsScope).toHaveBeenCalledExactlyOnceWith('active-project');

    await render({ activeProjectId: 'project-1', viewer: 'member' }, undefined, 'scope');
    await act(() => host.querySelector<HTMLButtonElement>('button')!.click());
    expect(menuItem(/^All my projects/)).toBeDefined();
    expect(menuItem(/^Everyone/)).toBeUndefined();
  });
});
