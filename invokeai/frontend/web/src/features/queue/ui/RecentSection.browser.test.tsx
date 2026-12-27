import { ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act, StrictMode, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, options?: { count?: number }) => (options?.count === undefined ? key : `${key}:${options.count}`),
  }),
}));
vi.mock('@features/queue/publicApi', () => ({
  getQueueItemDetailOptions: (itemId: number) => ({ queryFn: () => null, queryKey: ['queue', 'item-detail', itemId] }),
  getQueueReadModelOptions: () => ({ queryFn: () => null, queryKey: ['queue'], staleTime: Number.POSITIVE_INFINITY }),
  queueCommands: {},
}));

import type { QueueTabRows } from '@features/queue/core/queueTabs';
import type { QueueItemReadModel } from '@features/queue/core/types';

import { createTestQueueUiAdapter } from './queueUiAdapter.testing';
import { QueueUiProvider } from './QueueUiContext';
import { getPendingQueueItemReveal, requestQueueItemReveal } from './queueUiStore';
import { RecentSection } from './RecentSection';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const queueClient = () => {
  const client = new QueryClient();
  client.setQueryData(['queue'], {
    current: null,
    items: [],
    next: null,
    scope: {},
    status: {
      processor: { isProcessing: false, isStarted: true },
      queue: {
        canceled: 0,
        completed: 0,
        failed: 0,
        inProgress: 0,
        pending: 0,
        queueId: 'default',
        total: 0,
        waiting: 0,
      },
    },
  });
  return client;
};

const render = (section: ReactNode, notify = { error: vi.fn(), info: vi.fn(), success: vi.fn() }) =>
  act(() =>
    root.render(
      <StrictMode>
        <ChakraProvider value={system}>
          <QueryClientProvider client={client}>
            <QueueUiProvider adapter={createTestQueueUiAdapter({ notify })}>{section}</QueueUiProvider>
          </QueryClientProvider>
        </ChakraProvider>
      </StrictMode>
    )
  );

let client: QueryClient;

it('says once that an item it was asked to show is not in its list, instead of doing nothing', async () => {
  const notify = { error: vi.fn(), info: vi.fn(), success: vi.fn() };
  client = queueClient();
  requestQueueItemReveal(99);
  const request = getPendingQueueItemReveal();

  await render(<RecentSection filter="all" revealRequest={request} revealUnavailable rows={null} />, notify);

  expect(notify.info).toHaveBeenCalledOnce();
  expect(notify.info).toHaveBeenCalledWith(
    'widgets.queue.revealUnavailable',
    'widgets.queue.revealUnavailableDescription'
  );
  expect(getPendingQueueItemReveal()).toBeNull();
});

it('says how many rows show when a requested page lands, and nothing as jobs move rows', async () => {
  client = queueClient();
  // Current-batch rows count toward the rows shown without rendering here.
  const rows = (count: number): QueueTabRows => ({
    currentBatch: Array.from({ length: count }, () => null as unknown as QueueItemReadModel),
    currentBatchCount: count,
    hasMore: false,
    rest: [],
    restCount: 0,
  });
  const status = () => host.querySelector('[role="status"]')?.textContent;

  await render(<RecentSection filter="all" loadState="loading" rows={rows(50)} />);
  expect(status()).toBe('');
  await render(<RecentSection filter="all" loadState="idle" rows={rows(70)} />);
  expect(status()).toBe('widgets.queue.rowsShown:70');

  await render(<RecentSection filter="all" loadState="idle" rows={rows(69)} />);
  expect(status()).toBe('widgets.queue.rowsShown:70');
});
