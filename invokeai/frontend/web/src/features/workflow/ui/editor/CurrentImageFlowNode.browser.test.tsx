import type { DragStartEvent } from '@dnd-kit/core';
import type { GalleryUiAdapter } from '@features/gallery/react';
import type { QueueItem } from '@features/queue/contracts';
import type { ProjectGraphState } from '@features/workflow/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';
import type * as DeferredModuleModule from '@platform/react/deferredModule';

import { activeProgressTargetStore } from '@features/queue/data/activeProgressTargetStore';
import { progressImageStore } from '@features/queue/data/progressImageStore';
import { act, type MouseEvent as ReactMouseEvent, type ProfilerOnRenderCallback } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { commands, userEvent } from 'vitest/browser';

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

declare module 'vitest/browser' {
  interface BrowserCommands {
    mouseDragPath: (points: readonly { x: number; y: number }[], frameWidth: number) => Promise<void>;
  }
}

const testMocks = vi.hoisted(() => ({
  canCopyImage: vi.fn<() => boolean>(() => true),
  copyImage: vi.fn<(blob: Blob) => Promise<void>>(() => Promise.resolve()),
  deferredFails: false,
  deferredResetters: [] as Array<() => void>,
  refreshProtectedMediaCookie: vi.fn<() => Promise<boolean>>().mockResolvedValue(false),
  resetDeferredModules() {
    this.deferredFails = false;
    for (const reset of this.deferredResetters) {
      reset();
    }
  },
  translate: ((key: string) => key) as (key: string, options?: Record<string, unknown>) => string,
}));

vi.mock('@platform/react/deferredModule', async (importOriginal) => {
  const actual = await importOriginal<typeof DeferredModuleModule>();
  return {
    ...actual,
    createDeferredModule: <Module,>(importModule: () => Promise<Module>) => {
      const make = () =>
        actual.createDeferredModule(() =>
          testMocks.deferredFails
            ? Promise.reject(new TypeError('Failed to fetch dynamically imported module'))
            : importModule()
        );
      let current = make();
      testMocks.deferredResetters.push(() => {
        current = make();
      });
      return {
        Deferred: (props: Parameters<typeof current.Deferred>[0]) => current.Deferred(props),
        load: () => current.load(),
        preload: () => current.preload(),
      };
    },
  };
});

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

const outputImage = (width: number, height: number): string => {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d')!;
  context.fillStyle = '#4c8bf5';
  context.fillRect(0, 0, width, height);
  return canvas.toDataURL();
};

const makeGalleryImage = (name: string) => ({
  height: 2,
  imageName: name,
  imageUrl: `${outputImage(2, 2)}#${name}`,
  queuedAt: '2026-01-01T00:00:00Z',
  sourceQueueItemId: 'queue-item',
  thumbnailUrl: outputImage(1, 1),
  width: 2,
});

const createStatefulProjectAdapter = ({
  galleryValues = {},
  initialGraph = currentImageGraph,
  queueItems = [],
}: {
  galleryValues?: Record<string, unknown>;
  initialGraph?: ProjectGraphState;
  queueItems?: readonly QueueItem[];
} = {}) => {
  let liveGraph: ProjectGraphState = initialGraph;
  let liveGalleryValues = galleryValues;
  let liveQueueItems = queueItems;
  const listeners = new Set<() => void>();
  const notify = () => {
    for (const listener of listeners) {
      listener();
    }
  };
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
      notify();
    }
  });
  let currentSnapshot = createProjectAdapter({
    editGraph,
    galleryValues: liveGalleryValues,
    graph: liveGraph,
    projectId: 'project-a',
    queueItems: liveQueueItems,
  }).project.getSnapshot();

  const adapter = createProjectAdapter({
    editGraph,
    galleryValues: liveGalleryValues,
    graph: initialGraph,
    projectId: 'project-a',
    queueItems: liveQueueItems,
  });
  adapter.project = {
    getSnapshot: () => {
      if (
        currentSnapshot.projectGraph !== liveGraph ||
        (currentSnapshot.galleryValues as Record<string, unknown>) !== liveGalleryValues ||
        currentSnapshot.queueItems !== liveQueueItems
      ) {
        currentSnapshot = createProjectAdapter({
          editGraph,
          galleryValues: liveGalleryValues,
          graph: liveGraph,
          projectId: 'project-a',
          queueItems: liveQueueItems,
        }).project.getSnapshot();
      }
      return currentSnapshot;
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  } as unknown as WorkflowUiAdapter['project'];

  const setGalleryValues = (nextGalleryValues: Record<string, unknown>, nextQueueItems: readonly QueueItem[] = []) => {
    liveGalleryValues = nextGalleryValues;
    liveQueueItems = nextQueueItems;
    notify();
  };

  return { adapter, editGraph, setGalleryValues };
};

const nextFrame = () =>
  act(
    () =>
      new Promise<void>((resolve) => {
        requestAnimationFrame(() => resolve());
      })
  );

describe('CurrentImageFlowNode', () => {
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
    testMocks.deferredFails = false;
    testMocks.resetDeferredModules();
  });

  const renderNode = (
    adapter: WorkflowUiAdapter,
    {
      graph = currentImageGraph,
      onDragStart,
      onNodeContextMenu,
      onRender,
      zoom = 1,
    }: {
      graph?: ProjectGraphState;
      onDragStart?: (event: DragStartEvent) => void;
      onNodeContextMenu?: (event: ReactMouseEvent, node: unknown) => void;
      onRender?: ProfilerOnRenderCallback;
      zoom?: number;
    } = {}
  ) =>
    renderCurrentImageFlowNode({
      adapter,
      galleryAdapter,
      graph,
      host,
      onDragStart,
      onNodeContextMenu,
      onRender,
      root,
      zoom,
    });

  const shownImage = () => host.querySelector<HTMLImageElement>('.react-flow__node img')?.src ?? null;

  const dragGalleryMedia = async (source: Element) => {
    const { left, top, width, height } = source.getBoundingClientRect();
    const from = { x: left + width / 2, y: top + height / 2 };

    try {
      await commands.mouseDragPath([from, { x: from.x + 30, y: from.y + 30 }], window.innerWidth);
    } finally {
      // dnd-kit removes its document click blocker asynchronously after a drop.
      await vi.waitFor(() => {
        const reachedHost = vi.fn();
        host.addEventListener('click', reachedHost);
        host.dispatchEvent(new MouseEvent('click', { bubbles: true }));
        host.removeEventListener('click', reachedHost);
        expect(reachedHost).toHaveBeenCalledOnce();
      });
    }
  };

  it('updates rendered size, size pill, and separator ARIA values during zoom-aware drag and commits synchronously without snap-back', async () => {
    const { adapter, editGraph } = createStatefulProjectAdapter();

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

    const resetButton = host.querySelector<HTMLButtonElement>('[data-testid="current-image-node-reset-size"]')!;
    expect(resetButton.textContent).toBe('440×400');
    expect(resetButton.getAttribute('aria-label')).toContain('440×400');
    expect(handle.getAttribute('aria-valuenow')).toBe('440');
    expect(handle.getAttribute('aria-valuetext')).toBe(
      i18n.t('widgets.floating.resizeValue', { height: 400, width: 440 })
    );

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

    await act(() => {
      handle.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'ArrowRight' }));
    });
    expect(getComputedStyle(shell).width).toBe('472px');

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
    const { adapter, editGraph } = createStatefulProjectAdapter();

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

    const minGraph: ProjectGraphState = {
      ...currentImageGraph,
      nodes: [{ ...currentImageNode, data: { ...currentImageNode.data, height: 160, width: 200 } }],
    };
    const { adapter: minAdapter, editGraph: minEditGraph } = createStatefulProjectAdapter({ initialGraph: minGraph });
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

  it('hides status labels visually and collapses the reset button to an icon at compact width', async () => {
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
        graph: minSizedGraph,
        queueItems: [makeQueueItem('run-min', [911], { status: 'running' })],
      });

      await renderNode(adapter, { graph: minSizedGraph });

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
    } finally {
      coordinator.dispose();
    }
  });

  it('allows canvas wheel zoom over the video player normally and blocks it while fullscreen', async () => {
    await import('./CurrentImageVideoSurface');
    const adapter = createProjectAdapter({
      galleryValues: { selectedImage: SAMPLE_VIDEO },
      graph: currentImageGraph,
    });

    await renderNode(adapter);
    await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });

    const video = host.querySelector('video')!;
    const viewport = host.querySelector<HTMLElement>('.react-flow__viewport')!;
    const rect = video.getBoundingClientRect();
    const initialTransform = viewport.style.transform;

    await act(() => {
      video.dispatchEvent(
        new WheelEvent('wheel', {
          bubbles: true,
          cancelable: true,
          clientX: rect.left + rect.width / 2,
          clientY: rect.top + rect.height / 2,
          deltaY: -100,
        })
      );
    });
    const zoomedTransform = viewport.style.transform;
    expect(zoomedTransform).not.toBe(initialTransform);

    const playerRoot = video.parentElement!;
    const originalFullscreenDescriptor = Object.getOwnPropertyDescriptor(document, 'fullscreenElement');
    let fullscreenElement: Element | null = playerRoot;
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, get: () => fullscreenElement });
    try {
      await act(() => {
        document.dispatchEvent(new Event('fullscreenchange'));
      });

      await act(() => {
        video.dispatchEvent(
          new WheelEvent('wheel', {
            bubbles: true,
            cancelable: true,
            clientX: rect.left + rect.width / 2,
            clientY: rect.top + rect.height / 2,
            deltaY: -100,
          })
        );
      });
      expect(viewport.style.transform).toBe(zoomedTransform);

      fullscreenElement = null;
      await act(() => {
        document.dispatchEvent(new Event('fullscreenchange'));
      });

      await act(() => {
        video.dispatchEvent(
          new WheelEvent('wheel', {
            bubbles: true,
            cancelable: true,
            clientX: rect.left + rect.width / 2,
            clientY: rect.top + rect.height / 2,
            deltaY: -100,
          })
        );
      });
      expect(viewport.style.transform).not.toBe(zoomedTransform);
    } finally {
      if (originalFullscreenDescriptor) {
        Object.defineProperty(document, 'fullscreenElement', originalFullscreenDescriptor);
      } else {
        delete (document as { fullscreenElement?: Element | null }).fullscreenElement;
      }
      await act(() => {
        document.dispatchEvent(new Event('fullscreenchange'));
      });
    }
  });

  it('resets custom size from the header button and returns focus to the resize handle', async () => {
    const editGraph = vi.fn();
    const minSizedGraph: ProjectGraphState = {
      ...currentImageGraph,
      nodes: [{ ...currentImageNode, data: { ...currentImageNode.data, height: 160, width: 200 } }],
    };
    const adapter = createProjectAdapter({ editGraph, graph: minSizedGraph });

    await renderNode(adapter, { graph: minSizedGraph });

    const resetButton = host.querySelector<HTMLButtonElement>('[data-testid="current-image-node-reset-size"]')!;
    await act(() => resetButton.click());
    expect(editGraph).toHaveBeenCalledExactlyOnceWith(
      { height: undefined, nodeId: currentImageNode.id, type: 'setCurrentImageNodeSize', width: undefined },
      { projectId: 'project-a', workflowId: minSizedGraph.id }
    );
    expect(document.activeElement).toBe(host.querySelector('[data-testid="current-image-node-resize-handle"]'));
  });

  it('reports video copy availability, renders failure overlay, copies decoded frames, and resets availability on remount', async () => {
    await import('./CurrentImageVideoSurface');
    testMocks.canCopyImage.mockReturnValue(false);
    const { adapter, setGalleryValues } = createStatefulProjectAdapter({
      galleryValues: { selectedImage: SAMPLE_VIDEO },
    });

    await renderNode(adapter);
    await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });

    const copyButton = host.querySelector<HTMLButtonElement>('[data-testid="current-image-copy-video-frame"]')!;
    expect(copyButton.disabled).toBe(false);
    expect(copyButton.getAttribute('aria-disabled')).toBe('true');
    expect(document.getElementById(copyButton.getAttribute('aria-describedby')!)?.textContent).toBe(
      i18n.t('common.copyUnavailable')
    );

    const video = host.querySelector('video')!;
    await act(() => video.dispatchEvent(new Event('error')));
    await vi.waitFor(() => expect(host.querySelector('[data-testid="current-image-video-failure"]')).not.toBeNull());

    testMocks.canCopyImage.mockReturnValue(true);
    await act(() => root.render(null));
    await renderNode(adapter);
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
      expect(adapter.notifications.success).toHaveBeenCalledWith(i18n.t('common.videoPlayer.copyCurrentFrameSuccess'));
    } finally {
      drawImageSpy.mockRestore();
    }

    // Live progress unmounts the video surface; when it finishes and remounts, copy availability resets until decode.
    const liveRun = makeQueueItem('live-interrupt', [920]);
    await act(() => {
      activeProgressTargetStore.markFramed({ itemIndex: 1, queueItemId: 'live-interrupt' });
      progressImageStore.set(
        { dataUrl: outputImage(2, 2), height: 2, width: 2 },
        { itemIndex: 1, queueItemId: 'live-interrupt' }
      );
      setGalleryValues({ selectedImage: SAMPLE_VIDEO }, [liveRun]);
    });
    expect(host.querySelector('video')).toBeNull();

    await act(() => {
      resetQueueStores();
      setGalleryValues({ selectedImage: SAMPLE_VIDEO }, []);
    });
    await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });
    expect(host.querySelector('[data-testid="current-image-copy-video-frame"]')?.getAttribute('aria-disabled')).toBe(
      'true'
    );
  });

  it('shows the gallery’s selected image and falls back to the latest image when only an unmatched selection name is set', async () => {
    const recent = makeGalleryImage('recent.png');
    const chosen = makeGalleryImage('chosen.png');
    const { adapter, setGalleryValues } = createStatefulProjectAdapter({
      galleryValues: { recentImages: [recent, chosen] },
    });

    await renderNode(adapter);
    await vi.waitFor(() => expect(shownImage()).toBe(recent.imageUrl));

    await act(() => setGalleryValues({ recentImages: [recent, chosen], selectedImageName: 'image:chosen.png' }));
    await vi.waitFor(() => expect(shownImage()).toBe(chosen.imageUrl));

    await act(() => setGalleryValues({ recentImages: [recent, chosen], selectedImageName: 'video:clip.mp4' }));
    await vi.waitFor(() => expect(shownImage()).toBe(recent.imageUrl));
  });

  it('offers the shown image as a gallery drag source', async () => {
    const recent = makeGalleryImage('recent.png');
    const onDragStart = vi.fn();
    const { adapter } = createStatefulProjectAdapter({ galleryValues: { recentImages: [recent] } });

    await renderNode(adapter, { onDragStart });
    await vi.waitFor(() => expect(shownImage()).toBe(recent.imageUrl));
    await dragGalleryMedia(host.querySelector('.react-flow__node img')!);
    expect(onDragStart).toHaveBeenCalledOnce();
    expect(onDragStart.mock.calls[0]![0].active.data.current).toEqual({
      items: [{ kind: 'image', name: 'recent.png' }],
      kind: 'gallery-item',
    });

    const source = host.querySelector('.react-flow__node img')!.closest<HTMLElement>('.nodrag');
    expect(source).not.toBeNull();
    expect(source!.getAttribute('tabindex')).toBeNull();
    expect(source!.getAttribute('role')).toBeNull();
  });

  it("opens the shown image's menu from a header button the keyboard reaches, only while an image is shown", async () => {
    const recent = makeGalleryImage('recent.png');
    const chosen = makeGalleryImage('chosen.png');
    const { adapter, setGalleryValues } = createStatefulProjectAdapter({ galleryValues: { recentImages: [recent] } });
    const menuButton = () => host.querySelector<HTMLButtonElement>('button[aria-label="Image actions"]');

    await renderNode(adapter);
    await vi.waitFor(() => expect(shownImage()).toBe(recent.imageUrl));

    const flowNode = host.querySelector<HTMLElement>('.react-flow__node')!;
    flowNode.focus();
    expect(document.activeElement).toBe(flowNode);
    await act(() => userEvent.keyboard('{Tab}'));
    expect(document.activeElement).toBe(menuButton());
    await act(() => userEvent.keyboard('{Enter}'));

    const button = menuButton()!.getBoundingClientRect();
    expect(openItemContextMenu).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ ref: { kind: 'image', name: 'recent.png' }, x: button.left, y: button.bottom })
    );
    expect(openItemContextMenu.mock.lastCall![0].returnFocus()).toBe(menuButton());

    await act(() => userEvent.click(menuButton()!));
    expect(openItemContextMenu).toHaveBeenCalledTimes(2);
    expect(openItemContextMenu.mock.lastCall![0]).toMatchObject({ x: button.left, y: button.bottom });

    openItemContextMenu.mockClear();
    const imageEl = host.querySelector<HTMLImageElement>('.react-flow__node img')!;
    await act(() => {
      imageEl.dispatchEvent(
        new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 64, clientY: 72 })
      );
    });
    expect(openItemContextMenu).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ ref: { kind: 'image', name: 'recent.png' }, x: 64, y: 72 })
    );

    openItemContextMenu.mockClear();
    const liveRun = makeQueueItem('live-run', [901]);
    await act(() => {
      activeProgressTargetStore.markFramed({ itemIndex: 1, queueItemId: 'live-run' });
      progressImageStore.set(
        { dataUrl: outputImage(1, 1), height: 1, width: 1 },
        { itemIndex: 1, queueItemId: 'live-run' }
      );
      setGalleryValues({ recentImages: [chosen] }, [liveRun]);
    });
    expect(host.textContent).toContain(i18n.t('widgets.workflow.generating'));
    expect(menuButton()).toBeNull();
    const liveImageEl = host.querySelector<HTMLImageElement>('.react-flow__node img')!;
    await act(() => {
      liveImageEl.dispatchEvent(
        new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 64, clientY: 72 })
      );
    });
    expect(openItemContextMenu).not.toHaveBeenCalled();

    await act(() => {
      resetQueueStores();
      setGalleryValues({});
    });
    expect(menuButton()).toBeNull();
  });

  it("opens a selected video's media menu from both the header button and right-click", async () => {
    await import('./CurrentImageVideoSurface');
    const nodeMenuOpened = vi.fn();
    const onNodeContextMenu = vi.fn((event: ReactMouseEvent) => {
      if (event.defaultPrevented) {
        return;
      }
      event.preventDefault();
      nodeMenuOpened();
    });
    const { adapter, setGalleryValues } = createStatefulProjectAdapter({
      galleryValues: { selectedImage: SAMPLE_VIDEO },
    });
    const menuButton = () => host.querySelector<HTMLButtonElement>('button[aria-label="Image actions"]');

    await renderNode(adapter, { onNodeContextMenu });
    await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });

    await act(() => userEvent.click(menuButton()!));
    expect(openItemContextMenu).toHaveBeenCalledWith(
      expect.objectContaining({ item: SAMPLE_VIDEO, ref: { kind: 'video', name: 'clip.mp4' } })
    );

    openItemContextMenu.mockClear();
    const video = host.querySelector('video')!;
    await act(() => {
      video.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 80, clientY: 90 }));
    });
    expect(openItemContextMenu).toHaveBeenCalledWith(
      expect.objectContaining({ item: SAMPLE_VIDEO, ref: { kind: 'video', name: 'clip.mp4' }, x: 80, y: 90 })
    );

    openItemContextMenu.mockClear();
    nodeMenuOpened.mockClear();
    const grip = host.querySelector<HTMLElement>('[data-testid="current-image-media-drag-grip"]')!;
    const gripEvent = new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 95, clientY: 40 });
    await act(() => {
      grip.dispatchEvent(gripEvent);
    });
    expect(gripEvent.defaultPrevented).toBe(true);
    expect(nodeMenuOpened).not.toHaveBeenCalled();
    expect(openItemContextMenu).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ item: SAMPLE_VIDEO, ref: { kind: 'video', name: 'clip.mp4' }, x: 95, y: 40 })
    );

    openItemContextMenu.mockClear();
    const starredVideo = { ...SAMPLE_VIDEO, boardId: 'board-2', hasWorkflow: true, starred: true };
    await act(() => setGalleryValues({ selectedImage: starredVideo }));
    await act(() => {
      video.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 84, clientY: 92 }));
    });
    expect(openItemContextMenu).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ item: starredVideo, ref: { kind: 'video', name: 'clip.mp4' }, x: 84, y: 92 })
    );

    openItemContextMenu.mockClear();
    onNodeContextMenu.mockClear();
    nodeMenuOpened.mockClear();
    const playerRoot = video.parentElement!;
    const originalFullscreenDescriptor = Object.getOwnPropertyDescriptor(document, 'fullscreenElement');
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, get: () => playerRoot });
    try {
      const fullscreenEvent = new MouseEvent('contextmenu', {
        bubbles: true,
        cancelable: true,
        clientX: 120,
        clientY: 130,
      });
      await act(() => {
        video.dispatchEvent(fullscreenEvent);
      });
      expect(openItemContextMenu).not.toHaveBeenCalled();
      expect(onNodeContextMenu).not.toHaveBeenCalled();
      expect(nodeMenuOpened).not.toHaveBeenCalled();
      expect(fullscreenEvent.defaultPrevented).toBe(false);
    } finally {
      if (originalFullscreenDescriptor) {
        Object.defineProperty(document, 'fullscreenElement', originalFullscreenDescriptor);
      } else {
        delete (document as { fullscreenElement?: Element | null }).fullscreenElement;
      }
    }

    nodeMenuOpened.mockClear();
    const resizeHandle = host.querySelector<HTMLElement>('[data-testid="current-image-node-resize-handle"]')!;
    await act(() => {
      resizeHandle.dispatchEvent(
        new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 140, clientY: 150 })
      );
    });
    expect(nodeMenuOpened).toHaveBeenCalledOnce();
  });

  it('offers the shown video as a gallery drag source from its drag grip', async () => {
    await import('./CurrentImageVideoSurface');
    const onDragStart = vi.fn();
    const adapter = createProjectAdapter({
      galleryValues: { selectedImage: SAMPLE_VIDEO },
      graph: currentImageGraph,
    });

    await renderNode(adapter, { onDragStart });
    await vi.waitFor(() => expect(host.querySelector('[data-testid="current-image-media-drag-grip"]')).not.toBeNull(), {
      timeout: 10_000,
    });

    await dragGalleryMedia(host.querySelector('[data-testid="current-image-media-drag-grip"]')!);
    expect(onDragStart).toHaveBeenCalledOnce();
    expect(onDragStart.mock.calls[0]![0].active.data.current).toEqual({
      items: [{ kind: 'video', name: SAMPLE_VIDEO.name }],
      kind: 'gallery-item',
    });
  });

  it('shows an in-place retry error and hides the video copy button when the video surface chunk fails to load', async () => {
    await import('./CurrentImageVideoSurface');
    testMocks.resetDeferredModules();
    testMocks.deferredFails = true;
    const adapter = createProjectAdapter({
      galleryValues: { selectedImage: SAMPLE_VIDEO },
      graph: currentImageGraph,
    });

    try {
      await renderNode(adapter);

      await vi.waitFor(() =>
        expect(host.querySelector('[data-testid="current-image-video-load-error"]')).not.toBeNull()
      );
      const errorOverlay = host.querySelector<HTMLElement>('[data-testid="current-image-video-load-error"]')!;
      expect(errorOverlay.getAttribute('role')).toBe('alert');
      expect(errorOverlay.textContent).toContain(i18n.t('common.videoPlayer.videoFailed'));
      expect(host.querySelector('[data-testid="current-image-copy-video-frame"]')).toBeNull();

      testMocks.deferredFails = false;
      const retryButton = errorOverlay.querySelector<HTMLButtonElement>('button')!;
      await act(() => retryButton.click());

      await vi.waitFor(() => expect(host.querySelector('video')).not.toBeNull(), { timeout: 10_000 });
      expect(host.querySelector('[data-testid="current-image-video-load-error"]')).toBeNull();
      expect(host.querySelector('[data-testid="current-image-copy-video-frame"]')).not.toBeNull();
    } finally {
      testMocks.deferredFails = false;
    }
  });

  it('does not render again for gallery changes that leave the shown image alone', async () => {
    const recent = makeGalleryImage('recent.png');
    const onRender = vi.fn();
    const { adapter, setGalleryValues } = createStatefulProjectAdapter({
      galleryValues: { recentImages: [recent], selectedBoardId: 'a' },
    });

    await renderNode(adapter, { onRender });
    await vi.waitFor(() => expect(shownImage()).toBe(recent.imageUrl));
    // React Flow renders the node again once its initial measurement is available.
    await expect.element(document.querySelector<HTMLElement>('.react-flow__node')!).toBeVisible();
    const settled = onRender.mock.calls.length;

    await act(() => setGalleryValues({ galleryPage: 3, recentImages: [recent], selectedBoardId: 'b' }));
    expect(onRender.mock.calls.length).toBe(settled);

    await act(() => setGalleryValues({ recentImages: [makeGalleryImage('chosen.png')] }));
    expect(onRender.mock.calls.length).toBeGreaterThan(settled);
  });
});
