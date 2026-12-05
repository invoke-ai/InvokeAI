import type { GalleryUiAdapter } from '@features/gallery/react';
import type { QueueItem } from '@features/queue/contracts';
import type { ProjectGraphState } from '@features/workflow/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';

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

const { graph: currentImageGraph, node: currentImageNode } = createCurrentImageTestGraph('current-image-node-test');

const createStatefulResizeAdapter = (initialGraph: ProjectGraphState = currentImageGraph) => {
  let liveGraph: ProjectGraphState = initialGraph;
  const listeners = new Set<() => void>();
  const editGraph = vi.fn((action: { height?: number; nodeId: string; type: string; width?: number }) => {
    if (action.type === 'setCurrentImageNodeSize') {
      liveGraph = {
        ...liveGraph,
        nodes: liveGraph.nodes.map((node) =>
          node.id === action.nodeId && node.type === 'current_image'
            ? { ...node, data: { ...node.data, height: action.height, width: action.width } }
            : node
        ),
      };
      for (const listener of listeners) {
        listener();
      }
    }
  });
  let currentSnapshot = {
    activeWorkflow: { document: liveGraph },
    activeWorkflowId: liveGraph.id,
    galleryValues: {},
    id: 'project-a',
    isWorkflowRunning: false,
    projectGraph: liveGraph,
    queueItems: [] as readonly QueueItem[],
    workflowValues: {},
    workflows: [{ document: liveGraph }],
  };
  const adapter = createProjectAdapter({ editGraph, graph: initialGraph, projectId: 'project-a', queueItems: [] });
  adapter.project = {
    getSnapshot: () => {
      if (currentSnapshot.projectGraph !== liveGraph) {
        currentSnapshot = {
          ...currentSnapshot,
          activeWorkflow: { document: liveGraph },
          projectGraph: liveGraph,
          workflows: [{ document: liveGraph }],
        };
      }
      return currentSnapshot;
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  } as unknown as WorkflowUiAdapter['project'];

  return { adapter, editGraph };
};

const nextFrame = () =>
  act(
    () =>
      new Promise<void>((resolve) => {
        requestAnimationFrame(() => resolve());
      })
  );

describe('CurrentImageFlowNode resize, compact header, and video controls', () => {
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

  it('updates rendered size, size pill, and separator ARIA values during zoom-aware drag and commits synchronously without snap-back', async () => {
    const { adapter, editGraph } = createStatefulResizeAdapter();

    await renderNode(adapter, { zoom: 0.5 });

    const shell = host.querySelector<HTMLElement>('[data-workflow-node-shell="true"]')!;
    const handle = host.querySelector<HTMLElement>('[data-testid="current-image-node-resize-handle"]')!;
    expect(handle.getAttribute('role')).toBe('separator');
    expect(handle.getAttribute('aria-valuemin')).toBe('200');
    expect(handle.getAttribute('aria-valuemax')).toBe('1600');
    expect(handle.getAttribute('aria-valuenow')).toBe('320');
    expect(host.querySelector('[data-testid="current-image-node-reset-size"]')).toBeNull();

    await act(() => {
      handle.dispatchEvent(
        new PointerEvent('pointerdown', {
          bubbles: true,
          button: 0,
          buttons: 1,
          clientX: 100,
          clientY: 100,
          pointerId: 1,
        })
      );
      window.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, buttons: 1, clientX: 160, clientY: 140, pointerId: 1 })
      );
    });
    await nextFrame();
    expect(handle.hasAttribute('data-dragging')).toBe(true);
    expect(getComputedStyle(shell).width).toBe('440px');
    expect(getComputedStyle(shell).height).toBe('400px');
    expect(Math.round(shell.getBoundingClientRect().width)).toBe(220);
    expect(Math.round(shell.getBoundingClientRect().height)).toBe(200);
    expect(host.querySelector('[data-testid="current-image-node-reset-size"]')?.textContent).toBe('440×400 ↺');
    expect(handle.getAttribute('aria-valuenow')).toBe('440');
    expect(handle.getAttribute('aria-valuetext')).toBe(
      i18n.t('widgets.floating.resizeValue', { height: 400, width: 440 })
    );

    // Even before ReactFlow re-renders `data.documentNode`, the synchronous project store keeps 440x400 with zero snap-back.
    await act(() => {
      window.dispatchEvent(
        new PointerEvent('pointerup', { bubbles: true, buttons: 0, clientX: 160, clientY: 140, pointerId: 1 })
      );
    });
    expect(handle.hasAttribute('data-dragging')).toBe(false);
    expect(editGraph).toHaveBeenCalledExactlyOnceWith(
      { height: 400, nodeId: currentImageNode.id, type: 'setCurrentImageNodeSize', width: 440 },
      { projectId: 'project-a', workflowId: currentImageGraph.id }
    );
    expect(getComputedStyle(shell).width).toBe('440px');
    expect(getComputedStyle(shell).height).toBe('400px');

    // Immediate keyboard step right after drag release starts from the committed 440x400 size (no stale commit window).
    await act(() => {
      handle.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'ArrowRight' }));
    });
    expect(getComputedStyle(shell).width).toBe('472px');

    // Dragging back to the initial 320x320 size commits cleanly right away.
    await act(() => {
      handle.dispatchEvent(
        new PointerEvent('pointerdown', {
          bubbles: true,
          button: 0,
          buttons: 1,
          clientX: 200,
          clientY: 200,
          pointerId: 2,
        })
      );
      window.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, buttons: 1, clientX: 124, clientY: 160, pointerId: 2 })
      );
      window.dispatchEvent(
        new PointerEvent('pointerup', { bubbles: true, buttons: 0, clientX: 124, clientY: 160, pointerId: 2 })
      );
    });
    expect(getComputedStyle(shell).width).toBe('320px');
    expect(getComputedStyle(shell).height).toBe('320px');
  });

  it('ignores sub-threshold pointer jitter, cancels on Escape, and aborts cleanly on unmount', async () => {
    const editGraph = vi.fn();
    const adapter = createProjectAdapter({
      editGraph,
      graph: currentImageGraph,
      projectId: 'project-a',
      queueItems: [],
    });

    await renderNode(adapter, { zoom: 0.5 });

    const shell = host.querySelector<HTMLElement>('[data-workflow-node-shell="true"]')!;
    const handle = host.querySelector<HTMLElement>('[data-testid="current-image-node-resize-handle"]')!;

    await act(() => {
      handle.dispatchEvent(
        new PointerEvent('pointerdown', {
          bubbles: true,
          button: 0,
          buttons: 1,
          clientX: 100,
          clientY: 100,
          pointerId: 1,
        })
      );
      window.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, buttons: 1, clientX: 101, clientY: 100, pointerId: 1 })
      );
    });
    await nextFrame();
    await act(() => {
      window.dispatchEvent(
        new PointerEvent('pointerup', { bubbles: true, buttons: 0, clientX: 101, clientY: 100, pointerId: 1 })
      );
    });
    expect(editGraph).not.toHaveBeenCalled();

    await act(() => {
      handle.dispatchEvent(
        new PointerEvent('pointerdown', {
          bubbles: true,
          button: 0,
          buttons: 1,
          clientX: 100,
          clientY: 100,
          pointerId: 3,
        })
      );
      window.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, buttons: 1, clientX: 180, clientY: 180, pointerId: 3 })
      );
    });
    await nextFrame();
    await act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Escape' }));
    });
    expect(editGraph).not.toHaveBeenCalled();
    expect(getComputedStyle(shell).width).toBe('320px');

    await act(() => {
      handle.dispatchEvent(
        new PointerEvent('pointerdown', {
          bubbles: true,
          button: 0,
          buttons: 1,
          clientX: 100,
          clientY: 100,
          pointerId: 4,
        })
      );
      window.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, buttons: 1, clientX: 150, clientY: 150, pointerId: 4 })
      );
    });
    await nextFrame();
    await act(() => {
      root.render(null);
    });
    await act(() => {
      window.dispatchEvent(
        new PointerEvent('pointerup', { bubbles: true, buttons: 0, clientX: 150, clientY: 150, pointerId: 4 })
      );
    });
    expect(editGraph).not.toHaveBeenCalled();
  });

  it('supports keyboard resize steps, clamping, and double-click reset against live store state', async () => {
    const { adapter, editGraph } = createStatefulResizeAdapter();

    await renderNode(adapter, { zoom: 0.5 });

    const shell = host.querySelector<HTMLElement>('[data-workflow-node-shell="true"]')!;
    const handle = host.querySelector<HTMLElement>('[data-testid="current-image-node-resize-handle"]')!;
    for (const [init, expected] of [
      [{ key: 'ArrowRight' }, { height: 320, width: 352 }],
      [
        { key: 'ArrowDown', shiftKey: true },
        { height: 384, width: 352 },
      ],
      [{ key: 'Home' }, { height: 160, width: 200 }],
      [{ key: 'End' }, { height: 1600, width: 1600 }],
    ] as const) {
      await act(() => {
        handle.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init }));
      });
      expect(editGraph).toHaveBeenLastCalledWith(
        { nodeId: currentImageNode.id, type: 'setCurrentImageNodeSize', ...expected },
        { projectId: 'project-a', workflowId: currentImageGraph.id }
      );
      expect(getComputedStyle(shell).width).toBe(`${expected.width}px`);
      expect(getComputedStyle(shell).height).toBe(`${expected.height}px`);
    }

    await act(() => {
      handle.dispatchEvent(new MouseEvent('dblclick', { bubbles: true, cancelable: true }));
    });
    expect(editGraph).toHaveBeenLastCalledWith(
      { height: undefined, nodeId: currentImageNode.id, type: 'setCurrentImageNodeSize', width: undefined },
      { projectId: 'project-a', workflowId: currentImageGraph.id }
    );
    expect(getComputedStyle(shell).width).toBe('320px');
    expect(getComputedStyle(shell).height).toBe('320px');

    // Verify Home cancels an in-flight drag when already saved at min size without emitting a redundant edit.
    const minGraph: ProjectGraphState = {
      ...currentImageGraph,
      nodes: [{ ...currentImageNode, data: { ...currentImageNode.data, height: 160, width: 200 } }],
    };
    const { adapter: minAdapter, editGraph: minEditGraph } = createStatefulResizeAdapter(minGraph);
    await renderNode(minAdapter, { graph: minGraph, zoom: 0.5 });
    const minShell = host.querySelector<HTMLElement>('[data-workflow-node-shell="true"]')!;
    const minHandle = host.querySelector<HTMLElement>('[data-testid="current-image-node-resize-handle"]')!;
    await act(() => {
      minHandle.dispatchEvent(
        new PointerEvent('pointerdown', {
          bubbles: true,
          button: 0,
          buttons: 1,
          clientX: 100,
          clientY: 100,
          pointerId: 7,
        })
      );
      window.dispatchEvent(
        new PointerEvent('pointermove', { bubbles: true, buttons: 1, clientX: 160, clientY: 140, pointerId: 7 })
      );
    });
    await nextFrame();
    expect(getComputedStyle(minShell).width).toBe('320px');

    await act(() => {
      minHandle.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Home' }));
    });
    expect(minHandle.hasAttribute('data-dragging')).toBe(false);
    expect(getComputedStyle(minShell).width).toBe('200px');
    expect(minEditGraph).not.toHaveBeenCalled();
  });

  it('hides status labels at compact width, collapses reset to an icon, leaves canvas wheel zoom unblocked, and integrates video copy and failure UI', async () => {
    await import('./CurrentImageVideoSurface');
    testMocks.canCopyImage.mockReturnValue(false);
    const editGraph = vi.fn();
    const minSizedGraph: ProjectGraphState = {
      ...currentImageGraph,
      nodes: [{ ...currentImageNode, data: { ...currentImageNode.data, height: 160, width: 200 } }],
    };
    const { coordinator, emit } = createCoordinatorHarness([911]);

    try {
      coordinator.connect();
      await coordinator.submitGenerate('run-min', {
        batchCount: 1,
        destination: 'gallery',
        graph: { edges: [], id: 'g', nodes: {} },
        origin: 'webv2:p:project-a:q:run-min',
      } as never);

      const adapter = createProjectAdapter({
        editGraph,
        galleryValues: { selectedImage: SAMPLE_VIDEO },
        graph: minSizedGraph,
        queueItems: [makeQueueItem('run-min', [911], { status: 'pending' })],
      });

      await renderNode(adapter, { graph: minSizedGraph });
      await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });

      const video = host.querySelector('video')!;
      const videoSurface = video.closest('.nodrag.nopan');
      expect(videoSurface).not.toBeNull();
      expect(videoSurface!.classList.contains('nowheel')).toBe(false);
      expect(host.querySelector('.nowheel')).toBeNull();

      const shell = host.querySelector<HTMLElement>('[data-workflow-node-shell="true"]')!;
      expect(Math.round(shell.getBoundingClientRect().width)).toBe(200);
      expect(Math.round(shell.getBoundingClientRect().height)).toBe(160);
      const waitingIndicator = host.querySelector<HTMLElement>('[data-node-status-indicator="true"]')!;
      expect(waitingIndicator.textContent).toBe(i18n.t('common.status.waiting'));
      expect(Math.round(waitingIndicator.getBoundingClientRect().width)).toBeLessThanOrEqual(1);

      await act(() => {
        emit('queue_item_status_changed', { item_id: 911, status: 'in_progress', status_sequence: 1 });
      });
      const generatingIndicator = host.querySelector<HTMLElement>('[data-node-status-indicator="true"]')!;
      expect(generatingIndicator.textContent).toBe(i18n.t('widgets.workflow.generating'));
      expect(Math.round(generatingIndicator.getBoundingClientRect().width)).toBeLessThanOrEqual(1);
      expect(
        host.querySelector<HTMLElement>('[data-testid="current-image-node-title"]')!.getBoundingClientRect().width
      ).toBeGreaterThanOrEqual(48);

      const resetButton = host.querySelector<HTMLButtonElement>('[data-testid="current-image-node-reset-size"]')!;
      expect(resetButton.textContent).toBe('');
      await act(() => resetButton.click());
      expect(editGraph).toHaveBeenCalledExactlyOnceWith(
        { height: undefined, nodeId: currentImageNode.id, type: 'setCurrentImageNodeSize', width: undefined },
        { projectId: 'project-a', workflowId: minSizedGraph.id }
      );
      expect(document.activeElement).toBe(host.querySelector('[data-testid="current-image-node-resize-handle"]'));

      const copyButton = host.querySelector<HTMLButtonElement>('[data-testid="current-image-copy-video-frame"]')!;
      expect(copyButton.disabled).toBe(false);
      expect(copyButton.getAttribute('aria-disabled')).toBe('true');
      expect(document.getElementById(copyButton.getAttribute('aria-describedby')!)?.textContent).toBe(
        i18n.t('common.copyUnavailable')
      );

      await act(() => video.dispatchEvent(new Event('error')));
      await vi.waitFor(() => expect(host.querySelector('[data-testid="current-image-video-failure"]')).not.toBeNull());

      testMocks.canCopyImage.mockReturnValue(true);
      await act(() => root.render(null));
      await renderNode(adapter, { graph: minSizedGraph });
      await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });
      const secureCopyButton = host.querySelector<HTMLButtonElement>('[data-testid="current-image-copy-video-frame"]')!;
      expect(secureCopyButton.getAttribute('aria-disabled')).toBe('true');
      expect(document.getElementById(secureCopyButton.getAttribute('aria-describedby')!)?.textContent).toBe(
        i18n.t('common.videoPlayer.copyCurrentFrameNotReady')
      );

      const secureVideo = host.querySelector('video')!;
      Object.defineProperty(secureVideo, 'readyState', {
        configurable: true,
        value: HTMLMediaElement.HAVE_CURRENT_DATA,
      });
      Object.defineProperty(secureVideo, 'videoWidth', { configurable: true, value: 64 });
      Object.defineProperty(secureVideo, 'videoHeight', { configurable: true, value: 64 });
      const drawImageSpy = vi.spyOn(CanvasRenderingContext2D.prototype, 'drawImage').mockImplementation(() => {});
      try {
        await act(() => secureVideo.dispatchEvent(new Event('loadeddata')));
        expect(secureCopyButton.getAttribute('aria-disabled')).toBeNull();
        await act(async () => {
          secureCopyButton.click();
          await Promise.resolve();
        });
        await vi.waitFor(() => expect(testMocks.copyImage).toHaveBeenCalledOnce());
        expect(adapter.notifications.success).toHaveBeenCalledWith(
          i18n.t('common.videoPlayer.copyCurrentFrameSuccess')
        );
      } finally {
        drawImageSpy.mockRestore();
      }
    } finally {
      coordinator.dispose();
    }
  });
});
