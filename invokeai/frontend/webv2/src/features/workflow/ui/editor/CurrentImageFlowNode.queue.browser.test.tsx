import type { GalleryUiAdapter } from '@features/gallery/react';
import type { QueueItem } from '@features/queue/contracts';
import type { ProjectGraphState } from '@features/workflow/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';

import { activeProgressTargetStore } from '@features/queue/data/activeProgressTargetStore';
import { progressImageStore } from '@features/queue/data/progressImageStore';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  createCoordinatorHarness,
  createCurrentImageTestGraph,
  createCurrentImageTestI18n,
  createProjectAdapter,
  makeQueueItem,
  renderCurrentImageFlowNode,
  resetQueueStores,
} from './currentImageFlowNode.testing';

const testMocks = vi.hoisted(() => ({
  translate: ((key: string) => key) as (key: string, options?: Record<string, unknown>) => string,
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: testMocks.translate,
  }),
}));

const i18n = await createCurrentImageTestI18n();
testMocks.translate = (key, options) => i18n.t(key, options as never) as unknown as string;

const { graph: currentImageGraph } = createCurrentImageTestGraph('current-image-queue-test');

const createLiveQueueAdapter = (initialQueueItems: readonly QueueItem[]) => {
  let queueItems = initialQueueItems;
  const listeners = new Set<() => void>();
  const baseAdapter = createProjectAdapter({
    graph: currentImageGraph,
    queueItems,
  });
  let snapshot = baseAdapter.project.getSnapshot();

  const adapter = {
    ...baseAdapter,
    project: {
      getSnapshot: () => snapshot,
      subscribe: (listener: () => void) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    },
  } as unknown as WorkflowUiAdapter;

  const setQueueItems = (next: readonly QueueItem[]) => {
    queueItems = next;
    snapshot = createProjectAdapter({ graph: currentImageGraph, queueItems }).project.getSnapshot();
    for (const listener of listeners) {
      listener();
    }
  };

  return { adapter, setQueueItems };
};

describe('CurrentImageFlowNode with production queue coordinator', () => {
  let host: HTMLDivElement;
  let root: Root;
  const openItemContextMenu = vi.fn();
  const galleryAdapter = { openItemContextMenu } as unknown as GalleryUiAdapter;

  beforeEach(() => {
    resetQueueStores();
    openItemContextMenu.mockReset();
    host = document.createElement('div');
    host.style.cssText = 'width: 800px; height: 600px;';
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    resetQueueStores();
  });

  const renderNode = (
    adapter: WorkflowUiAdapter,
    { graph = currentImageGraph, zoom = 1 }: { graph?: ProjectGraphState; zoom?: number } = {}
  ) => renderCurrentImageFlowNode({ adapter, galleryAdapter, graph, root, zoom });

  it('tracks live frames, other-project isolation, and slot percentages across parallel slots and settling handoff', async () => {
    let releaseRouting!: () => void;
    const routingPromise = new Promise<void>((resolve) => {
      releaseRouting = resolve;
    });
    const { coordinator, emit } = createCoordinatorHarness([601, 602], () => routingPromise);
    const attempt1Frame = 'data:image/png;base64,YXR0ZW1wdDE=';
    const attempt2Frame = 'data:image/png;base64,YXR0ZW1wdDI=';

    try {
      coordinator.connect();
      await coordinator.submitGenerate('batch-transitions', {
        batchCount: 2,
        destination: 'gallery',
        graph: { edges: [], id: 'g', nodes: {} },
        origin: 'webv2:p:project-a:q:batch-transitions',
      } as never);

      await renderNode(
        createProjectAdapter({
          graph: currentImageGraph,
          queueItems: [makeQueueItem('batch-transitions', [601, 602])],
        })
      );

      await act(() => {
        const foreignTarget = { itemIndex: 1, queueItemId: 'other-project-run' };
        activeProgressTargetStore.set(foreignTarget);
        progressImageStore.set({ dataUrl: 'data:image/png;base64,FOREIGN', height: 64, width: 64 }, foreignTarget);
        activeProgressTargetStore.markFramed(foreignTarget);
        progressImageStore.setProgress({ message: 'Other project', percentage: 0.55 }, foreignTarget);
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('common.status.waiting')
      );
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')).toBeNull();
      expect(host.querySelector('img[src*="FOREIGN"]')).toBeNull();

      await act(() => {
        emit('invocation_progress', {
          image: { dataURL: attempt1Frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 601,
          message: 'Denoising',
          percentage: 0.88,
          revision: 1,
          session_id: 'session-1',
        });
      });
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('88%');

      await act(() => {
        emit('invocation_progress', {
          image: { dataURL: attempt2Frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 601,
          message: 'Denoising',
          percentage: 0.95,
          revision: 1,
          session_id: 'session-2',
        });
        emit('queue_item_status_changed', { item_id: 601, status: 'completed', status_sequence: 3 });
        emit('invocation_progress', {
          invocation_source_id: 'denoise',
          item_id: 602,
          message: 'Denoising 2',
          percentage: 0.24,
          revision: 1,
          session_id: 'session-3',
        });
      });

      expect(host.querySelector('img')?.getAttribute('src')).toBe(attempt2Frame);
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('');
      expect(host.querySelector('[data-testid="current-image-progress-badge"] .chakra-spinner')).not.toBeNull();

      await act(async () => {
        releaseRouting();
        await Promise.resolve();
      });
      await vi.waitFor(() =>
        expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('24%')
      );
    } finally {
      releaseRouting();
      coordinator.dispose();
    }
  });

  it('shows per-slot progress instead of aggregated batch progress when slots run concurrently', async () => {
    const { coordinator, emit } = createCoordinatorHarness([701, 702]);
    const slot1Frame = 'data:image/png;base64,c2xvdDE=';
    const slot2Frame = 'data:image/png;base64,c2xvdDI=';

    try {
      coordinator.connect();
      await coordinator.submitGenerate('batch-concurrent', {
        batchCount: 2,
        destination: 'gallery',
        graph: { edges: [], id: 'g', nodes: {} },
        origin: 'webv2:p:project-a:q:batch-concurrent',
      } as never);

      await renderNode(
        createProjectAdapter({
          graph: currentImageGraph,
          queueItems: [makeQueueItem('batch-concurrent', [701, 702])],
        })
      );

      await act(() => {
        emit('queue_item_status_changed', {
          batch_id: 'batch-test',
          batch_status: { completed: 0, failed: 0, in_progress: 2, pending: 0, total: 2 },
          item_id: 701,
          status: 'in_progress',
          status_sequence: 1,
        });
        emit('queue_item_status_changed', {
          batch_id: 'batch-test',
          batch_status: { completed: 0, failed: 0, in_progress: 2, pending: 0, total: 2 },
          item_id: 702,
          status: 'in_progress',
          status_sequence: 1,
        });
      });

      await act(() => {
        emit('invocation_progress', {
          image: { dataURL: slot1Frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 701,
          message: 'Denoising 1',
          percentage: 0.42,
          revision: 1,
          session_id: 'session-1',
        });
        emit('invocation_progress', {
          image: { dataURL: slot2Frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 702,
          message: 'Denoising 2',
          percentage: 0.76,
          revision: 1,
          session_id: 'session-2',
        });
      });

      expect(host.querySelector('img')?.getAttribute('src')).toBe(slot2Frame);
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('76%');

      await act(async () => {
        emit('queue_item_status_changed', {
          batch_id: 'batch-test',
          batch_status: { completed: 1, failed: 0, in_progress: 1, pending: 0, total: 2 },
          item_id: 702,
          status: 'completed',
          status_sequence: 2,
        });
        await Promise.resolve();
      });

      await vi.waitFor(() => {
        expect(host.querySelector('img')?.getAttribute('src')).toBe(slot1Frame);
        expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('42%');
      });
    } finally {
      coordinator.dispose();
    }
  });

  it('shows Waiting for pending and backend-queued runs and clears without flashing after completion', async () => {
    let releaseRouting!: () => void;
    const routingPromise = new Promise<void>((resolve) => {
      releaseRouting = resolve;
    });
    const { adapter, setQueueItems } = createLiveQueueAdapter([
      makeQueueItem('pending-run', undefined, { sourceId: 'workflow', status: 'pending' }),
    ]);
    let markRoutingSettled!: () => void;
    const routingSettled = new Promise<void>((resolve) => {
      markRoutingSettled = resolve;
    });
    const { coordinator, emit } = createCoordinatorHarness([601], async () => {
      await routingPromise;
      setQueueItems([
        makeQueueItem('backend-queued', [601], {
          completedBackendItemIds: [601],
          sourceId: 'workflow',
          status: 'running',
        }),
      ]);
      markRoutingSettled();
    });
    const frame = 'data:image/png;base64,c2xvdDg=';

    try {
      await renderNode(adapter);
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('common.status.waiting')
      );

      coordinator.connect();
      await coordinator.submitGenerate('backend-queued', {
        batchCount: 1,
        destination: 'gallery',
        graph: { edges: [], id: 'g', nodes: {} },
        origin: 'webv2:p:project-a:q:backend-queued',
      } as never);

      await act(() => {
        setQueueItems([makeQueueItem('backend-queued', [601], { sourceId: 'workflow', status: 'running' })]);
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('common.status.waiting')
      );

      await act(() => {
        emit('invocation_progress', {
          image: { dataURL: frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 601,
          message: 'Denoising',
          percentage: 0.5,
          revision: 1,
          session_id: 'session-601',
        });
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('widgets.workflow.generating')
      );
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('50%');

      await act(() => {
        emit('queue_item_status_changed', { item_id: 601, status: 'completed', status_sequence: 1 });
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('widgets.workflow.generating')
      );

      await act(async () => {
        releaseRouting();
        await routingSettled;
        await Promise.resolve();
      });
      await vi.waitFor(() => expect(host.querySelector('[data-testid="current-image-progress-badge"]')).toBeNull());
      expect(host.querySelector('[data-node-status-indicator="true"]')).toBeNull();
    } finally {
      releaseRouting();
      coordinator.dispose();
    }
  });

  it('shows Waiting for a backend-queued canvas run in the same project before any slot starts', async () => {
    await renderNode(
      createProjectAdapter({
        graph: currentImageGraph,
        queueItems: [makeQueueItem('canvas-queued', [604], { sourceId: 'canvas', status: 'running' })],
      })
    );

    expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
      i18n.t('common.status.waiting')
    );
    expect(host.querySelector('[data-testid="current-image-progress-badge"]')).toBeNull();
  });

  it('clears status cleanly when a run fails or is cancelled through the coordinator', async () => {
    const { adapter, setQueueItems } = createLiveQueueAdapter([
      makeQueueItem('failing-run', [602], { sourceId: 'workflow', status: 'running' }),
    ]);
    const failingHarness = createCoordinatorHarness([602]);
    const cancelledHarness = createCoordinatorHarness([603]);
    const frame = 'data:image/png;base64,ZmFpbA==';

    try {
      failingHarness.coordinator.connect();
      await failingHarness.coordinator.submitGenerate('failing-run', {
        batchCount: 1,
        destination: 'gallery',
        graph: { edges: [], id: 'g', nodes: {} },
        origin: 'webv2:p:project-a:q:failing-run',
      } as never);

      await renderNode(adapter);
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('common.status.waiting')
      );

      await act(() => {
        failingHarness.emit('invocation_progress', {
          image: { dataURL: frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 602,
          message: 'Denoising',
          percentage: 0.3,
          revision: 1,
          session_id: 'session-602',
        });
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('widgets.workflow.generating')
      );

      await act(() => {
        failingHarness.emit('queue_item_status_changed', {
          error_message: 'Out of memory',
          item_id: 602,
          status: 'failed',
          status_sequence: 2,
        });
        setQueueItems([makeQueueItem('failing-run', [602], { sourceId: 'workflow', status: 'failed' })]);
      });
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')).toBeNull();
      expect(host.querySelector('[data-node-status-indicator="true"]')).toBeNull();

      cancelledHarness.coordinator.connect();
      await cancelledHarness.coordinator.submitGenerate('cancelled-run', {
        batchCount: 1,
        destination: 'gallery',
        graph: { edges: [], id: 'g', nodes: {} },
        origin: 'webv2:p:project-a:q:cancelled-run',
      } as never);

      await act(() => {
        setQueueItems([makeQueueItem('cancelled-run', [603], { sourceId: 'workflow', status: 'running' })]);
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('common.status.waiting')
      );

      await act(() => {
        cancelledHarness.emit('invocation_progress', {
          image: { dataURL: frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 603,
          message: 'Denoising',
          percentage: 0.4,
          revision: 1,
          session_id: 'session-603',
        });
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('widgets.workflow.generating')
      );
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('40%');

      await act(() => {
        cancelledHarness.emit('queue_item_status_changed', {
          item_id: 603,
          status: 'canceled',
          status_sequence: 2,
        });
        setQueueItems([
          makeQueueItem('cancelled-run', [603], {
            cancelledBackendItemIds: [603],
            sourceId: 'workflow',
            status: 'running',
          }),
        ]);
      });
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')).toBeNull();
      expect(host.querySelector('[data-node-status-indicator="true"]')).toBeNull();

      await act(() => {
        setQueueItems([makeQueueItem('cancelled-run', [603], { sourceId: 'workflow', status: 'cancelled' })]);
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')).toBeNull();
    } finally {
      failingHarness.coordinator.dispose();
      cancelledHarness.coordinator.dispose();
    }
  });
});
