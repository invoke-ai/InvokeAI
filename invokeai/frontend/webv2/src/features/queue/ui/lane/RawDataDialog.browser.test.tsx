import type { QueueBatchItem } from '@features/queue/core/lane';
import type { QueueItemDetailReadModel } from '@features/queue/core/types';
import type * as QueuePublicApi from '@features/queue/publicApi';

import { ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { RawDataDialog, type RawDataTarget } from './RawDataDialog';

vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));
const readDetail = vi.hoisted(() => vi.fn<(itemId: number) => Promise<QueueItemDetailReadModel>>());
vi.mock('@features/queue/publicApi', async (importOriginal) => ({
  ...(await importOriginal<typeof QueuePublicApi>()),
  getQueueItemDetailOptions: (itemId: number) => ({
    queryFn: () => readDetail(itemId),
    queryKey: ['queue', 'item-detail', itemId],
  }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const item = (id: number, status: QueueBatchItem['status']) => ({ batchId: 'batch-9', id, status }) as QueueBatchItem;
const items = [item(9, 'failed'), item(10, 'completed')];
const detail = (workflow: Record<string, unknown> | null): QueueItemDetailReadModel => ({
  errorMessage: 'Out of memory',
  errorTraceback: 'Traceback…',
  errorType: 'OutOfMemoryError',
  fieldValues: null,
  graph: { id: 'graph-9' },
  id: 9,
  priority: 0,
  results: {},
  sessionId: 'session-9',
  status: 'failed',
  workflow,
});
const finished: QueueItemDetailReadModel = {
  ...detail(null),
  errorMessage: null,
  errorTraceback: null,
  errorType: null,
  status: 'completed',
};

let host: HTMLDivElement;
let root: Root;
let client: QueryClient;

/** Renders the dialog as its owner would, taking each change it asks for. */
const show = (target: RawDataTarget | null) =>
  root.render(
    <ChakraProvider value={system}>
      <QueryClientProvider client={client}>
        <RawDataDialog items={items} target={target} title="a lighthouse at dusk" onChange={show} />
      </QueryClientProvider>
    </ChakraProvider>
  );
const open = (target: RawDataTarget) => show(target);

beforeEach(async () => {
  readDetail.mockReset();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

  await act(() => show(null));
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const button = (label: string) =>
  [...document.querySelectorAll('button')].find(
    (candidate) => candidate.textContent?.includes(label) || candidate.ariaLabel === label
  );
const dialogText = () => document.querySelector('[role="dialog"]')?.textContent ?? '';
const selectedView = () => document.querySelector('[role="dialog"] [role="tab"][aria-selected="true"]')?.textContent;

describe('the raw-data dialog', () => {
  it('reads the saved execution data only when opened, and offers a retry when the read fails', async () => {
    readDetail.mockRejectedValueOnce(new Error('Queue item 9 not found'));

    expect(readDetail).not.toHaveBeenCalled();

    await act(() => open({ itemId: 9, view: null }));

    await vi.waitFor(() => expect(dialogText()).toContain('widgets.queue.detailLoadFailed'));
    expect(document.querySelector('[role="dialog"] [role="alert"]')?.textContent).toContain('Queue item 9 not found');

    readDetail.mockResolvedValueOnce(detail(null));
    const retry = button('common.retry')!;
    retry.focus();
    await act(() => retry.click());

    await vi.waitFor(() => expect(dialogText()).toContain('widgets.queue.detailViews.graph'));
    // The Retry button is gone; focus lands on the view now shown instead of falling to the page.
    expect(document.activeElement?.getAttribute('role')).toBe('tab');
    expect(document.activeElement?.getAttribute('aria-selected')).toBe('true');
    expect(dialogText()).not.toContain('widgets.queue.detailViews.workflow');
    expect(readDetail).toHaveBeenCalledTimes(2);
  });

  it('opens a failed item on its error, with the traceback as text rather than inside the JSON', async () => {
    readDetail.mockResolvedValue(detail(null));
    await act(() => open({ itemId: 9, view: null }));

    await vi.waitFor(() => expect(dialogText()).toContain('Traceback…'));
    expect(selectedView()).toBe('widgets.queue.detailViews.error');
    expect(dialogText()).toContain('OutOfMemoryError');
    expect(dialogText()).toContain('Out of memory');
    expect(document.querySelector('[role="region"][aria-label="widgets.queue.tracebackLabel"]')).not.toBeNull();
  });

  it('opens a finished item on its saved data, offering no Error view without an error', async () => {
    readDetail.mockResolvedValue(finished);
    await act(() => open({ itemId: 10, view: null }));

    await vi.waitFor(() => expect(dialogText()).toContain('widgets.queue.detailViews.graph'));
    expect(selectedView()).toBe('widgets.queue.detailViews.item');
    expect(dialogText()).not.toContain('widgets.queue.detailViews.error');
  });

  it('adds a Workflow view when the batch embedded one', async () => {
    readDetail.mockResolvedValue(detail({ name: 'Upscale' }));
    await act(() => open({ itemId: 9, view: null }));

    await vi.waitFor(() => expect(dialogText()).toContain('widgets.queue.detailViews.workflow'));
  });

  it('steps through the batch’s loaded items, keeping the chosen view where the next item has it', async () => {
    readDetail.mockImplementation((itemId) => Promise.resolve(itemId === 9 ? detail(null) : finished));
    await act(() => open({ itemId: 9, view: 'graph' }));
    await vi.waitFor(() => expect(selectedView()).toBe('widgets.queue.detailViews.graph'));

    expect(button('widgets.queue.lane.previousItem')!.disabled).toBe(true);
    await act(() => button('widgets.queue.lane.nextItem')!.click());

    await vi.waitFor(() => expect(readDetail).toHaveBeenLastCalledWith(10));
    await vi.waitFor(() => expect(selectedView()).toBe('widgets.queue.detailViews.graph'));
    expect(button('widgets.queue.lane.nextItem')!.disabled).toBe(true);

    await act(() => button('widgets.queue.lane.previousItem')!.click());
    await vi.waitFor(() => expect(dialogText()).toContain('widgets.queue.detailViews.error'));
  });
});
