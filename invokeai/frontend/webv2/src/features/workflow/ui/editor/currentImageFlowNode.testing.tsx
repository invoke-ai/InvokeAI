import type { QueueItem } from '@features/queue/contracts';
import type { ProjectGraphState } from '@features/workflow/contracts';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';
import type { Root } from 'react-dom/client';

/* eslint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-array-as-prop -- each render mounts a fresh flow on purpose */
import { ChakraProvider } from '@chakra-ui/react';
import { DndContext, type DragStartEvent } from '@dnd-kit/core';
import { GalleryUiProvider, type GalleryUiAdapter } from '@features/gallery/react';
import { activeProgressTargetStore } from '@features/queue/data/activeProgressTargetStore';
import { progressImageStore } from '@features/queue/data/progressImageStore';
import { createQueueCoordinator } from '@features/queue/runtime/coordinator';
import { WorkflowUiProvider } from '@features/workflow/ui/WorkflowUiContext';
import { buildCurrentImageNode, createProjectGraph } from '@features/workflow/utility';
import { system } from '@theme/system';
import { ReactFlow } from '@xyflow/react';
import { createInstance } from 'i18next';
import { act, Profiler, type MouseEvent as ReactMouseEvent, type ProfilerOnRenderCallback } from 'react';
import { expect, vi } from 'vitest';

import { CurrentImageFlowNode } from './CurrentImageFlowNode';
import { toFlowNodes } from './flowAdapters';

import '@xyflow/react/dist/style.css';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const nodeTypes = { current_image: CurrentImageFlowNode };

export const SAMPLE_VIDEO = {
  boardId: 'none',
  category: 'general',
  createdAt: '2026-11-23T00:00:00Z',
  durationSeconds: 4,
  fps: 24,
  fullUrl: 'data:audio/wav;base64,UklGRiUAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQEAAACA',
  height: 576,
  isIntermediate: false,
  kind: 'video' as const,
  name: 'clip.mp4',
  starred: false,
  thumbnailUrl: 'data:image/png;base64,c2F2ZWQ=',
  width: 1024,
};

const preferencesSnapshot = {
  reduceMotion: true,
  themeId: 'classic' as const,
  workflowEdgeStyle: 'curved' as const,
  workflowEdgesBehindNodes: false,
  workflowShowMinimap: false,
  workflowSnapToGrid: false,
  workflowValidateConnections: true,
};

export const createCurrentImageTestI18n = async () => {
  const i18n = createInstance();
  await i18n.init({
    fallbackLng: 'en',
    fallbackNS: 'translation',
    interpolation: { escapeValue: false },
    lng: 'en',
    resources: {
      en: { translation: await fetch('/locales/en.json').then((response) => response.json()) },
    },
  });
  return i18n;
};

export const createCurrentImageTestGraph = (graphId: string) => {
  const node = buildCurrentImageNode({ x: 20, y: 20 });
  const graph: ProjectGraphState = {
    ...createProjectGraph(graphId),
    nodes: [node],
  };
  return { graph, node };
};

export const makeQueueItem = (
  id: string,
  backendItemIds?: number[],
  {
    cancelledBackendItemIds,
    completedBackendItemIds,
    sourceId = 'workflow',
    status = 'running',
  }: {
    cancelledBackendItemIds?: number[];
    completedBackendItemIds?: number[];
    sourceId?: QueueItem['snapshot']['sourceId'];
    status?: QueueItem['status'];
  } = {}
): QueueItem =>
  ({
    ...(backendItemIds ? { backendItemIds } : {}),
    ...(cancelledBackendItemIds ? { cancelledBackendItemIds } : {}),
    ...(completedBackendItemIds ? { completedBackendItemIds } : {}),
    id,
    snapshot: {
      destination: sourceId === 'canvas' ? 'canvas' : 'gallery',
      graph: { label: 'Workflow' },
      sourceId,
      submittedAt: '2026-11-25T00:00:00Z',
    },
    status,
  }) as unknown as QueueItem;

export const createProjectAdapter = ({
  editGraph = vi.fn(),
  galleryValues = {},
  graph,
  projectId = 'project-a',
  queueItems = [],
}: {
  editGraph?: ReturnType<typeof vi.fn>;
  galleryValues?: Record<string, unknown>;
  graph: ProjectGraphState;
  projectId?: string;
  queueItems?: readonly QueueItem[];
}): WorkflowUiAdapter => {
  const snapshot = {
    activeWorkflow: { document: graph },
    activeWorkflowId: graph.id,
    galleryValues,
    id: projectId,
    isWorkflowRunning: queueItems.some(
      (item) => item.snapshot.sourceId === 'workflow' && (item.status === 'pending' || item.status === 'running')
    ),
    projectGraph: graph,
    queueItems,
    workflowValues: {},
    workflows: [{ document: graph }],
  };

  return {
    capabilities: { getSnapshot: () => ({ canUseCache: true }), subscribe: () => () => {} },
    commands: {
      addWorkflow: vi.fn(),
      createWorkflow: vi.fn(),
      duplicateWorkflow: vi.fn(),
      editGraph,
      redo: vi.fn(),
      removeWorkflow: vi.fn(),
      renameWorkflow: vi.fn(),
      selectWorkflow: vi.fn(),
      setWorkflowSource: vi.fn(),
      undo: vi.fn(),
    },
    getProjectGraph: () => snapshot.projectGraph,
    nodeExecution: {
      get: () => null,
      getOrigin: () => ({ projectId, workflowId: graph.id }),
      subscribe: () => () => {},
      subscribeOrigin: () => () => {},
    },
    notifications: { error: vi.fn(), info: vi.fn(), success: vi.fn() },
    openAddModels: vi.fn(),
    performance: {
      mark: vi.fn(),
      measure: vi.fn(),
      time: <T,>(_name: string, _source: unknown, callback: () => T) => callback(),
    },
    preferences: { getSnapshot: () => preferencesSnapshot, subscribe: () => () => {} },
    project: { getSnapshot: () => snapshot, subscribe: () => () => {} },
    widgets: { open: vi.fn(), patchValues: vi.fn() },
  } as unknown as WorkflowUiAdapter;
};

export const createCoordinatorHarness = (itemIds: number[], onBackendItemComplete?: () => Promise<void>) => {
  const handlers = new Map<string, Set<(payload: unknown) => void>>();
  const emit = (event: string, payload: unknown) => {
    for (const listener of handlers.get(event) ?? []) {
      listener(payload);
    }
  };
  const backend = {
    connect: vi.fn(),
    disconnect: vi.fn(),
    enqueueGenerate: vi.fn().mockResolvedValue({
      batchId: 'batch-test',
      enqueued: itemIds.length,
      itemIds,
      requested: itemIds.length,
    }),
    getItem: vi.fn(),
    getResultImageNames: vi.fn().mockResolvedValue([]),
    listItemsByOrigin: vi.fn().mockResolvedValue([]),
    on: (event: string, listener: (payload: unknown) => void) => {
      const set = handlers.get(event) ?? new Set();
      set.add(listener);
      handlers.set(event, set);
      return () => set.delete(listener);
    },
    onConnectionChange: () => () => {},
    readActiveItemIds: vi.fn().mockResolvedValue({ executingRootItemIds: [], itemIds: [] }),
    readProgressPreviews: vi.fn().mockResolvedValue([]),
  };
  const coordinator = createQueueCoordinator(
    { onBackendItemComplete, onGalleryRefresh: vi.fn() },
    {
      backend: backend as never,
      modelLoads: { completed: vi.fn(), reset: vi.fn(), started: vi.fn() },
      nodeExecution: {
        clearAll: vi.fn(),
        completed: vi.fn(),
        failed: vi.fn(),
        progress: vi.fn(),
        setOrigin: vi.fn(),
        settleRunning: vi.fn(),
        started: vi.fn(),
      },
      sweepIntervalMs: 60_000,
    }
  );
  return { coordinator, emit };
};

export const resetQueueStores = (): void => {
  activeProgressTargetStore.clear();
  progressImageStore.clear();
};

export const renderCurrentImageFlowNode = async ({
  adapter,
  galleryAdapter,
  graph,
  host,
  onDragStart,
  onNodeContextMenu,
  onRender,
  root,
  zoom = 1,
}: {
  adapter: WorkflowUiAdapter;
  galleryAdapter: GalleryUiAdapter;
  graph: ProjectGraphState;
  host: HTMLElement;
  onDragStart?: (event: DragStartEvent) => void;
  onNodeContextMenu?: (event: ReactMouseEvent, node: unknown) => void;
  onRender?: ProfilerOnRenderCallback;
  root: Root;
  zoom?: number;
}) => {
  const flow = (
    <ReactFlow
      defaultViewport={{ x: 0, y: 0, zoom }}
      edges={[]}
      nodes={toFlowNodes(graph, [])}
      nodeTypes={nodeTypes}
      onNodeContextMenu={onNodeContextMenu}
    />
  );

  await act(() => {
    root.render(
      <ChakraProvider value={system}>
        <WorkflowUiProvider adapter={adapter}>
          <GalleryUiProvider adapter={galleryAdapter}>
            <DndContext onDragStart={onDragStart}>
              {onRender ? (
                <Profiler id="current-image-flow" onRender={onRender}>
                  {flow}
                </Profiler>
              ) : (
                flow
              )}
            </DndContext>
          </GalleryUiProvider>
        </WorkflowUiProvider>
      </ChakraProvider>
    );
  });

  // React Flow keeps freshly mounted nodes `visibility: hidden` until its ResizeObserver measures them; wait for
  // measurement so focus calls and layout assertions are deterministic under isolated runs.
  await vi.waitFor(() => {
    const nodeElement = host.querySelector<HTMLElement>('.react-flow__node-current_image');
    expect(nodeElement).not.toBeNull();
    expect(getComputedStyle(nodeElement!).visibility).not.toBe('hidden');
  });
};
