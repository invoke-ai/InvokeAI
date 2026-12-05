import type { GalleryUiAdapter } from '@features/gallery/react';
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
  SAMPLE_VIDEO,
} from './currentImageFlowNode.testing';

const testMocks = vi.hoisted(() => ({
  canCopyImage: vi.fn<() => boolean>(() => true),
  copyImage: vi.fn<(blob: Blob) => Promise<void>>(() => Promise.resolve()),
  refreshProtectedMediaCookie: vi.fn<() => Promise<boolean>>().mockResolvedValue(false),
  translate: ((key: string) => key) as (key: string, options?: Record<string, unknown>) => string,
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: testMocks.translate,
  }),
}));

vi.mock('@features/identity', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  refreshProtectedMediaCookie: testMocks.refreshProtectedMediaCookie,
}));

vi.mock('@platform/browser/clipboard', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  canCopyImage: () => testMocks.canCopyImage(),
  copyImage: (blob: Blob) => testMocks.copyImage(blob),
}));

const i18n = await createCurrentImageTestI18n();
testMocks.translate = (key, options) => i18n.t(key, options as never) as unknown as string;

const { graph: currentImageGraph } = createCurrentImageTestGraph('current-image-queue-test');

describe('CurrentImageFlowNode with production queue coordinator', () => {
  let host: HTMLDivElement;
  let root: Root;
  const openItemContextMenu = vi.fn();
  const galleryAdapter = { openItemContextMenu } as unknown as GalleryUiAdapter;

  beforeEach(() => {
    resetQueueStores();
    openItemContextMenu.mockReset();
    testMocks.canCopyImage.mockReset().mockReturnValue(true);
    testMocks.copyImage.mockReset().mockResolvedValue(undefined);
    testMocks.refreshProtectedMediaCookie.mockReset().mockResolvedValue(false);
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
    await import('./CurrentImageVideoSurface');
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
          galleryValues: { selectedImage: SAMPLE_VIDEO },
          graph: currentImageGraph,
          queueItems: [makeQueueItem('batch-transitions', [601, 602])],
        })
      );

      await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });
      const initialVideo = host.querySelector('video')!;
      Object.defineProperty(initialVideo, 'readyState', {
        configurable: true,
        value: HTMLMediaElement.HAVE_CURRENT_DATA,
      });
      Object.defineProperty(initialVideo, 'videoWidth', { configurable: true, value: 64 });
      Object.defineProperty(initialVideo, 'videoHeight', { configurable: true, value: 64 });
      await act(() => initialVideo.dispatchEvent(new Event('loadeddata')));
      expect(
        host.querySelector('[data-testid="current-image-copy-video-frame"]')?.getAttribute('aria-disabled')
      ).toBeNull();

      // Another project's active progress and live frames must never leak into this project's Current Image node.
      await act(() => {
        const foreignTarget = { itemIndex: 1, queueItemId: 'other-project-run' };
        activeProgressTargetStore.set(foreignTarget);
        progressImageStore.set({ dataUrl: 'data:image/png;base64,FOREIGN', height: 64, width: 64 }, foreignTarget);
        activeProgressTargetStore.markFramed(foreignTarget);
        progressImageStore.setProgress({ message: 'Other project', percentage: 0.55 }, foreignTarget);
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')).toBeNull();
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
      // Settling slot 601 keeps its frame clean without overlaying slot 602's percentage onto it.
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('');
      expect(host.querySelector('[data-testid="current-image-progress-badge"] .chakra-spinner')).not.toBeNull();

      // Once slot 601 finishes settling, slot 602 becomes active and shows its 24% progress.
      await act(async () => {
        releaseRouting();
        await Promise.resolve();
      });
      await vi.waitFor(() =>
        expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('24%')
      );

      // When slot 602 finishes and the video remounts, copy availability resets until the new element decodes.
      await act(async () => {
        emit('queue_item_status_changed', { item_id: 602, status: 'completed', status_sequence: 4 });
        await Promise.resolve();
      });
      await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });
      expect(host.querySelector('[data-testid="current-image-copy-video-frame"]')?.getAttribute('aria-disabled')).toBe(
        'true'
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
      expect(activeProgressTargetStore.hasObservedConcurrency('batch-concurrent')).toBe(true);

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

  it('shows Waiting only for pending workflow items and never flashes Waiting after slot completion while still running', async () => {
    let releaseRouting!: () => void;
    const routingPromise = new Promise<void>((resolve) => {
      releaseRouting = resolve;
    });
    const { coordinator, emit } = createCoordinatorHarness([801], () => routingPromise);
    const frame = 'data:image/png;base64,c2xvdDg=';

    try {
      // Pending Canvas and Generate items must not show Waiting in the Workflow Current Image node.
      await renderNode(
        createProjectAdapter({
          graph: currentImageGraph,
          queueItems: [
            makeQueueItem('canvas-pending', [810], { sourceId: 'canvas', status: 'pending' }),
            makeQueueItem('generate-pending', [811], { sourceId: 'generate', status: 'pending' }),
          ],
        })
      );
      expect(host.querySelector('[data-node-status-indicator="true"]')).toBeNull();

      // A pending workflow item shows Waiting.
      await renderNode(
        createProjectAdapter({
          graph: currentImageGraph,
          queueItems: [makeQueueItem('workflow-pending', [801], { sourceId: 'workflow', status: 'pending' })],
        })
      );
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('common.status.waiting')
      );

      // Once running, active and settling slots show Generating...
      coordinator.connect();
      await coordinator.submitGenerate('workflow-running', {
        batchCount: 1,
        destination: 'gallery',
        graph: { edges: [], id: 'g', nodes: {} },
        origin: 'webv2:p:project-a:q:workflow-running',
      } as never);

      await renderNode(
        createProjectAdapter({
          graph: currentImageGraph,
          queueItems: [makeQueueItem('workflow-running', [801], { sourceId: 'workflow', status: 'running' })],
        })
      );

      await act(() => {
        emit('invocation_progress', {
          image: { dataURL: frame, height: 2, width: 2 },
          invocation_source_id: 'denoise',
          item_id: 801,
          message: 'Denoising',
          percentage: 0.5,
          revision: 1,
          session_id: 'session-801',
        });
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('widgets.workflow.generating')
      );
      expect(host.querySelector('[data-testid="current-image-progress-badge"]')?.textContent).toBe('50%');

      // While settling (backend item completed, result routing still pending), the node stays in Generating...
      await act(() => {
        emit('queue_item_status_changed', { item_id: 801, status: 'completed', status_sequence: 1 });
      });
      expect(host.querySelector('[data-node-status-indicator="true"]')?.textContent).toBe(
        i18n.t('widgets.workflow.generating')
      );

      // After slot settlement finishes while queueItem.status is still 'running' (before routeRunResults ends),
      // the node must show neither Generating... nor Waiting.
      await act(async () => {
        releaseRouting();
        await Promise.resolve();
      });
      await vi.waitFor(() => expect(host.querySelector('[data-testid="current-image-progress-badge"]')).toBeNull());
      expect(host.querySelector('[data-node-status-indicator="true"]')).toBeNull();
    } finally {
      releaseRouting();
      coordinator.dispose();
    }
  });
});
