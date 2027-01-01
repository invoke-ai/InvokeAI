import type { QueueItemReadModel } from '@features/queue/contracts';
import type * as QueuePublicApi from '@features/queue/publicApi';
import type { QueueItemDetailReadModel } from '@features/queue/react';
import type { Project } from '@workbench/projectContracts';

import { ChakraProvider } from '@chakra-ui/react';
import { buildQueueItemOrigin } from '@features/queue/contracts';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { QueueItemActions } from './QueueItemActions';

vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));
const location = vi.hoisted(() => ({ open: vi.fn(), reveal: vi.fn(), project: null as unknown as Project }));
vi.mock('@workbench/WorkbenchContext', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useActiveProjectSelector: <T,>(select: (project: Project) => T) => select(location.project),
  useWorkbenchQueries: () => ({ getSnapshot: () => ({ activeProject: location.project }) }),
}));
vi.mock('@workbench/useOpenWorkbenchWidget', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useOpenWorkbenchWidget: () => location.open,
}));
vi.mock('@features/workflow/react', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  revealWorkflowNode: location.reveal,
}));
const readDetail = vi.hoisted(() => vi.fn<(itemId: number) => Promise<QueueItemDetailReadModel>>());
vi.mock('@features/queue/publicApi', async (importOriginal) => ({
  ...(await importOriginal<typeof QueuePublicApi>()),
  getQueueItemDetailOptions: (itemId: number) => ({
    queryFn: () => readDetail(itemId),
    queryKey: ['queue', 'item-detail', itemId],
  }),
}));

// Recall has its own coverage (`app/QueueItemRecall.browser.test.tsx`); these cases are about the saved data.
vi.mock('./useQueueItemRecall', () => ({
  useQueueItemRecall: () => ({ capabilities: {}, isPending: true, reasons: {}, recall: () => Promise.resolve() }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const item = { batchId: 'batch-9', id: 9, status: 'failed' } as QueueItemReadModel;
const detail = (workflow: Record<string, unknown> | null): QueueItemDetailReadModel => ({
  failedSourceNodeId: null,
  errorMessage: 'Out of memory',
  errorTraceback: 'Traceback…',
  errorType: 'OutOfMemoryError',
  graph: { id: 'graph-9' },
  id: 9,
  priority: 0,
  results: {},
  sessionId: 'session-9',
  status: 'failed',
  workflow,
});

let host: HTMLDivElement;
let root: Root;
let client: QueryClient;

beforeEach(() => {
  readDetail.mockReset();
  client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const render = async (shown: QueueItemReadModel = item) => {
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <QueryClientProvider client={client}>
          <QueueItemActions item={shown} />
        </QueryClientProvider>
      </ChakraProvider>
    )
  );
};

const button = (label: string) =>
  [...document.querySelectorAll('button')].find((candidate) => candidate.textContent?.includes(label));
const dialogText = () => document.querySelector('[role="dialog"]')?.textContent ?? '';

describe('QueueItemActions details', () => {
  const project = (workflowId = 'workflow', nodeId = 'failed-node'): Project =>
    ({
      id: 'project',
      queue: {
        items: [
          {
            id: 'run',
            backendItemIds: [10],
            retriedBackendItemIds: [8, 9],
            status: 'running',
            snapshot: { backendSubmission: { kind: 'workflow', projectWorkflowId: 'workflow' } },
          },
        ],
      },
      workflows: {
        activeWorkflowId: workflowId,
        entries: [{ document: { id: workflowId, nodes: [{ id: nodeId }] } }],
      },
    }) as unknown as Project;
  const failed = { ...item, id: 10, origin: buildQueueItemOrigin('run', 'project'), sessionId: 'session-10' };

  beforeEach(() => {
    location.project = project();
    location.open.mockClear().mockReturnValue({ ok: true, region: 'center' });
    location.reveal.mockClear();
  });

  it('shows the failed node after View error and reveals it only if the center editor opens', async () => {
    let resolveDetail!: (value: QueueItemDetailReadModel) => void;
    readDetail.mockReturnValue(
      new Promise((resolve) => {
        resolveDetail = resolve;
      })
    );
    await render(failed);
    const viewError = button('widgets.queue.viewError')!;
    expect(button('widgets.queue.locateFailedNode')).toBeUndefined();
    resolveDetail({ ...detail(null), id: failed.id, sessionId: failed.sessionId, failedSourceNodeId: 'failed-node' });
    await vi.waitFor(() => expect(button('widgets.queue.locateFailedNode')).toBeDefined());
    expect(viewError.compareDocumentPosition(button('widgets.queue.locateFailedNode')!)).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING
    );

    const locate = () => act(() => button('widgets.queue.locateFailedNode')!.click());
    location.project = project('copy');
    await locate();
    expect(location.open).not.toHaveBeenCalled();

    location.project = project();
    location.open.mockReturnValueOnce({ ok: false, reason: 'unavailable' });
    await locate();
    expect(location.open).toHaveBeenCalledOnce();
    expect(location.reveal).not.toHaveBeenCalled();

    await locate();
    expect(location.open).toHaveBeenCalledTimes(2);
    expect(location.open).toHaveBeenLastCalledWith('workflow', {
      preferredRegions: ['center'],
      requireCenterView: true,
    });
    expect(location.reveal).toHaveBeenCalledExactlyOnceWith('failed-node', {
      projectId: 'project',
      workflowId: 'workflow',
    });
  });

  it.each([
    { ...failed, id: 9, sessionId: 'session-9' },
    { ...failed, id: 11, retriedFromItemId: 8, hydration: 'summary' as const, sessionId: '' },
  ])('shows the original failure or a retry made during another retry (item $id)', async (row) => {
    readDetail.mockResolvedValue({
      ...detail(null),
      id: row.id,
      sessionId: `session-${row.id}`,
      failedSourceNodeId: 'failed-node',
    });
    await render(row);
    await vi.waitFor(() => expect(button('widgets.queue.locateFailedNode')).toBeDefined());
  });

  it('hides the action when the node is removed or another copy of the workflow is active', async () => {
    readDetail.mockResolvedValue({
      ...detail(null),
      id: failed.id,
      sessionId: failed.sessionId,
      failedSourceNodeId: 'failed-node',
    });
    await render(failed);
    await vi.waitFor(() => expect(button('widgets.queue.locateFailedNode')).toBeDefined());

    location.project = project('workflow', 'other-node');
    await render({ ...failed });
    expect(button('widgets.queue.locateFailedNode')).toBeUndefined();

    location.project = project('copy');
    await render({ ...failed });
    expect(button('widgets.queue.locateFailedNode')).toBeUndefined();
  });

  it.each([
    { ...failed, origin: buildQueueItemOrigin('run', 'other') },
    { ...failed, origin: buildQueueItemOrigin('other', 'project') },
    { ...failed, parentItemId: 5 },
  ])('does not fetch location for an unrelated or nested item', async (unrelated) => {
    await render(unrelated);
    expect(readDetail).not.toHaveBeenCalled();
    expect(button('widgets.queue.locateFailedNode')).toBeUndefined();
  });

  it('reads the saved execution data only when opened, and offers a retry when the read fails', async () => {
    readDetail.mockRejectedValueOnce(new Error('Queue item 9 not found'));
    await render();

    expect(readDetail).not.toHaveBeenCalled();

    await act(() => button('widgets.queue.viewError')!.click());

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
    await render();

    await act(() => button('widgets.queue.viewError')!.click());

    await vi.waitFor(() => expect(dialogText()).toContain('Traceback…'));
    const selected = document.querySelector('[role="dialog"] [role="tab"][aria-selected="true"]');
    expect(selected?.textContent).toBe('widgets.queue.detailViews.error');
    expect(dialogText()).toContain('OutOfMemoryError');
    expect(dialogText()).toContain('Out of memory');
    expect(document.querySelector('[role="region"][aria-label="widgets.queue.tracebackLabel"]')).not.toBeNull();
  });

  it('opens a finished item on its saved data, offering no Error view without an error', async () => {
    readDetail.mockResolvedValue({ ...detail(null), errorMessage: null, errorTraceback: null, errorType: null });
    await render({ ...item, status: 'completed' });

    await act(() => button('common.viewJson')!.click());

    await vi.waitFor(() => expect(dialogText()).toContain('widgets.queue.detailViews.graph'));
    const selected = document.querySelector('[role="dialog"] [role="tab"][aria-selected="true"]');
    expect(selected?.textContent).toBe('widgets.queue.detailViews.item');
    expect(dialogText()).not.toContain('widgets.queue.detailViews.error');
  });

  it('adds a Workflow view when the batch embedded one', async () => {
    readDetail.mockResolvedValue(detail({ name: 'Upscale' }));
    await render();

    await act(() => button('widgets.queue.viewError')!.click());

    await vi.waitFor(() => expect(dialogText()).toContain('widgets.queue.detailViews.workflow'));
  });
});
