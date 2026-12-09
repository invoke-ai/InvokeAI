/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type { QueueBatchPage, QueueBatchSummary } from '@features/queue/core/lane';
import type { QueueStatusReadModel } from '@features/queue/core/types';
import type * as BatchApi from '@features/queue/data/batchApi';
import type * as QueueDataStore from '@features/queue/ui/queueDataStore';

import { ChakraProvider } from '@chakra-ui/react';
import { activeProgressTargetStore } from '@features/queue/data/activeProgressTargetStore';
import { queueBackend } from '@features/queue/data/httpRealtimeQueueBackend';
import { queueItemProgressStore } from '@features/queue/data/progressStore';
import { clearQueueConfirmation } from '@features/queue/ui/queueConfirmationStore';
import { QueueDataRuntime } from '@features/queue/ui/QueueDataRuntime';
import { createTestQueueUiAdapter } from '@features/queue/ui/queueUiAdapter.testing';
import { QueueUiProvider, type QueueLocalRun } from '@features/queue/ui/QueueUiContext';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

const state = vi.hoisted(() => ({
  isConnected: true,
  localItems: [] as unknown[],
  localRuns: [] as QueueLocalRun[],
  /** Running item ids per Now batch, and the titles of the Next batches. */
  now: [] as number[][],
  next: [] as string[],
  /** The first open item of each Next batch, as its item read finds it. */
  nextItemId: 8,
  status: null as unknown,
}));
const commands = vi.hoisted(() => ({
  cancelItem: vi.fn((id: number) => Promise.resolve({ id, status: 'canceled' })),
  cancelScopedItems: vi.fn(() => Promise.resolve()),
}));
const notify = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn(), undoable: vi.fn() }));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: Record<string, unknown>) => (values ? `${key} ${JSON.stringify(values)}` : key),
  }),
}));
vi.mock('@features/queue/publicApi', () => ({
  createProductionQueueRealtimeRuntime: () => ({ dispose: vi.fn(), start: vi.fn() }),
  getQueueItemDetailOptions: (itemId: number) => ({ queryFn: () => null, queryKey: ['queue', 'item-detail', itemId] }),
  queueCommands: commands,
}));
vi.mock('@features/queue/data/batchApi', async (importOriginal) => ({
  ...(await importOriginal<typeof BatchApi>()),
  readQueueBatchItems: () =>
    Promise.resolve({ items: [{ id: state.nextItemId, status: 'pending' }], nextCursor: null, total: 1 }),
  readQueueBatches: ({ section }: { section: 'history' | 'next' | 'now' }) => Promise.resolve(sectionPage(section)),
}));
vi.mock('@features/queue/data/generationDevicesStore', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  refreshGenerationDevices: vi.fn(),
}));
vi.mock('@features/queue/ui/queueDataStore', async (importOriginal) => ({
  ...(await importOriginal<typeof QueueDataStore>()),
  refreshQueue: () => Promise.resolve(),
}));
vi.mock('@workbench/WorkbenchContext', () => ({
  useActiveProjectSelector: (select: (project: unknown) => unknown) => select({ queue: { items: state.localItems } }),
}));
vi.mock('@workbench/useOpenWorkbenchWidget', () => ({ useOpenWorkbenchWidget: () => vi.fn() }));

const { DocumentTitleProgress } = await import('@workbench/shell/DocumentTitleProgress');
const { QueueCluster } = await import('./QueueCluster');

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let client: QueryClient;
let host: HTMLDivElement;
let root: Root;

const batch = (batchId: string, prompt: string, running: number[] = []): QueueBatchSummary =>
  ({
    avgDurationSeconds: null,
    batchId,
    counts: { canceled: 0, completed: 1, failed: 0, inProgress: running.length, pending: 2, total: 4, waiting: 0 },
    running: running.map((itemId) => ({ device: null, itemId, startedAt: null })),
    sampleFieldValues: [{ fieldName: 'value', nodePath: 'positive_prompt', value: prompt }],
    variations: null,
    workflowName: null,
  }) as unknown as QueueBatchSummary;

function sectionPage(section: 'history' | 'next' | 'now'): QueueBatchPage {
  const items =
    section === 'now'
      ? state.now.map((running, index) => batch(`now-${index}`, `running prompt ${index}`, running))
      : section === 'next'
        ? state.next.map((title, index) => batch(`next-${index}`, title))
        : [];

  return { items, nextCursor: null, totals: { all: items.length, canceled: 0, failed: 0 } };
}

const status = (
  queue: { inProgress: number; pending: number; userInProgress?: number; userPending?: number },
  processor: Partial<QueueStatusReadModel['processor']> = {}
): QueueStatusReadModel => ({
  processor: { isProcessing: queue.inProgress > 0, isStarted: true, ...processor },
  queue: { canceled: 0, completed: 0, failed: 0, queueId: 'default', total: 0, waiting: 0, ...queue },
});

const render = async ({ showDocumentTitle = false }: { showDocumentTitle?: boolean } = {}) => {
  client = new QueryClient();
  client.setQueryData(['queue', 'status', 'all'], state.status);

  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={client}>
          <QueueUiProvider
            adapter={createTestQueueUiAdapter({
              activeProjectId: 'project-1',
              isConnected: state.isConnected,
              localRuns: state.localRuns,
              notify,
              queueJobsScope: 'mine',
            })}
          >
            <QueueCluster />
            {showDocumentTitle ? <DocumentTitleProgress /> : null}
            <QueueDataRuntime />
          </QueueUiProvider>
        </QueryClientProvider>
      </ChakraProvider>
    )
  );
};

const cancelButton = () =>
  host.querySelector<HTMLButtonElement>(
    'button[aria-label="widgets.queue.cancelCurrentItem"], button[aria-label="widgets.queue.cancelNextItem"]'
  )!;
const confirmation = () => document.querySelector('[role="alertdialog"]');
const queueButton = () => host.querySelector<HTMLButtonElement>('button[aria-label^="topbar.queue.openQueue"]')!;
const statusLabel = () => JSON.parse(queueButton().getAttribute('aria-label')!.replace('topbar.queue.openQueue ', ''));

const projectRun = (status: 'completed' | 'pending' | 'running', backendItemIds = [7, 8, 9]) => ({
  backendItemIds,
  cancellable: true,
  id: 'run-1',
  snapshot: {
    destination: 'gallery',
    graph: { id: 'graph', label: 'Graph' },
    presentation: { positivePrompt: 'a fjord at dawn' },
    sourceId: 'generate',
    submittedAt: '2026-06-27T00:00:00Z',
  },
  status,
});

beforeEach(() => {
  state.isConnected = true;
  state.localItems = [];
  state.localRuns = [];
  state.now = [[7]];
  state.next = ['a lighthouse', 'a harbor', 'a ferry'];
  state.nextItemId = 8;
  state.status = status({ inProgress: 1, pending: 33 });
  vi.spyOn(queueBackend, 'readStatus').mockImplementation(() => Promise.resolve(state.status as QueueStatusReadModel));
  notify.error.mockClear();
  notify.info.mockClear();
  notify.success.mockClear();
  commands.cancelItem.mockClear();
  commands.cancelScopedItems.mockClear();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  clearQueueConfirmation();
  await act(() => root.unmount());
  host.remove();
  vi.restoreAllMocks();
  accountLifecycle.invalidate();
  accountLifecycle.activate('queue-cluster-test');
});

describe('QueueCluster', () => {
  it('cancels the running item on a plain click without asking', async () => {
    await render();

    await act(() => userEvent.click(cancelButton()));

    await vi.waitFor(() => expect(commands.cancelItem).toHaveBeenCalledWith(7));
    expect(confirmation()).toBeNull();
    await vi.waitFor(() =>
      expect(notify.success).toHaveBeenCalledExactlyOnceWith('widgets.queue.cancellationRequested', 'running prompt 0')
    );
  });

  it('names and stops the next waiting item between items, while nothing runs', async () => {
    state.now = [];
    state.status = status({ inProgress: 0, pending: 2 });
    await render();

    expect(cancelButton().disabled).toBe(false);
    expect(cancelButton().getAttribute('aria-label')).toBe('widgets.queue.cancelNextItem');
    await act(() => userEvent.click(cancelButton()));

    await vi.waitFor(() => expect(commands.cancelItem).toHaveBeenCalledExactlyOnceWith(8));
  });

  it("stops nothing waiting while someone else's item runs: the × is disabled", async () => {
    state.now = [];
    state.status = status({ inProgress: 1, pending: 3, userInProgress: 0, userPending: 2 });
    await render();

    expect(cancelButton().disabled).toBe(true);
  });

  it('says the cancel failed, so the next click tries the same item again', async () => {
    commands.cancelItem.mockImplementationOnce(() => Promise.reject(new Error('Server unavailable')));
    await render();

    await act(() => userEvent.click(cancelButton()));

    await vi.waitFor(() =>
      expect(notify.error).toHaveBeenCalledExactlyOnceWith(
        'widgets.queue.failedToCancelCurrentItem',
        'Server unavailable'
      )
    );
    await act(() => userEvent.click(cancelButton()));
    await vi.waitFor(() => expect(commands.cancelItem.mock.calls).toEqual([[7], [7]]));
  });

  it('asks before cancelling everything on shift-click, and cancels nothing until confirmed', async () => {
    await render();

    await act(() => userEvent.click(cancelButton(), { modifiers: ['Shift'] } as never));

    await expect.poll(() => confirmation()?.getAttribute('data-state')).toBe('open');
    expect(commands.cancelScopedItems).not.toHaveBeenCalled();
    expect(commands.cancelItem).not.toHaveBeenCalled();
  });

  it("counts the scope's open work as the lane does and names the button with the chip's words", async () => {
    state.status = status({ inProgress: 3, pending: 40, userInProgress: 2, userPending: 33 });
    await render();

    expect(queueButton().textContent).toBe('35');
    expect(statusLabel()).toEqual({
      status: 'widgets.queue.chip.running {"count":2} · widgets.queue.chip.queued {"count":33}',
      total: 35,
    });
    expect(host.querySelector('[aria-live="polite"]')?.textContent).toBe(statusLabel().status);
  });

  it('reads offline work as reconnecting', async () => {
    state.isConnected = false;
    await render();

    expect(statusLabel().status).toBe('widgets.queue.chip.reconnecting · widgets.queue.chip.queued {"count":33}');
    expect(queueButton().querySelector('svg.lucide-cloud-off')).not.toBeNull();
  });

  it('peeks at the running batch and what follows it, reading Now and Next only while shown', async () => {
    await render();
    expect(client.getQueryCache().findAll({ queryKey: ['queue', 'batches'] })).toHaveLength(0);

    await act(() => userEvent.hover(queueButton()));

    await vi.waitFor(() =>
      expect(document.querySelector('[role="tooltip"]')?.textContent).toContain(
        'widgets.queue.peek.thenMore {"count":2,"title":"a lighthouse"}'
      )
    );
    expect(document.querySelector('[role="tooltip"]')?.textContent).toContain('running prompt 0');
  });

  it.each([1, 2])('retains the live tab percentage for sequential image %i of four', async (index) => {
    state.localItems = [{ ...projectRun('running', [7, 8, 9, 10]), completedBackendItemIds: index === 2 ? [7] : [] }];
    queueItemProgressStore.set('run-1', {
      activeItemIndex: index,
      completedItemCount: index - 1,
      message: 'Denoising',
      percentage: 0.6,
      totalItemCount: 4,
    });
    await render({ showDocumentTitle: true });

    expect(document.title).toBe(`60% · ${index}/4 · Invoke`);
  });

  it('uses settled-slot batch positioning in the tab after concurrency is observed', async () => {
    state.localItems = [{ ...projectRun('running', [7, 8, 9, 10]), completedBackendItemIds: [7] }];
    activeProgressTargetStore.observeConcurrency('run-1');
    queueItemProgressStore.set('run-1', {
      activeItemIndex: 3,
      completedItemCount: 1,
      message: 'Denoising',
      percentage: 0.25,
      totalItemCount: 4,
    });
    await render({ showDocumentTitle: true });

    expect(document.title).toBe('25% · 2/4 · Invoke');
  });

  it.each([false, true])(
    'keeps title progress in the correct scope with additional queued work (concurrent: %s)',
    async (concurrent) => {
      state.localItems = [
        { ...projectRun('running', [7, 8, 9, 10]), completedBackendItemIds: [7] },
        { ...projectRun('pending', [11, 12, 13, 14]), id: 'run-2' },
      ];
      if (concurrent) {
        activeProgressTargetStore.observeConcurrency('run-1');
      }
      queueItemProgressStore.set('run-1', {
        activeItemIndex: 2,
        completedItemCount: 1,
        message: 'Denoising',
        percentage: concurrent ? 0.25 : 0.6,
        totalItemCount: 4,
      });
      await render({ showDocumentTitle: true });
      expect(document.title).toBe(concurrent ? '25% · 2/4 · Invoke' : '60% · 2/8 · Invoke');
    }
  );
});
